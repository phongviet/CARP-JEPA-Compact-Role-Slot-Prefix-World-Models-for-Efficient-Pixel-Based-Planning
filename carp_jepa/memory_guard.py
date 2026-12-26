"""Strict WSL2 / vmmem RAM and Linux Page-Cache Guard.

Prevents the two primary causes of persistent vmmem bloat on WSL2:
1. Linux page-cache accumulation (`buff/cache`) when streaming large HDF5 / `.blocks`
   or memmapped files (solved via explicit `os.posix_fadvise(..., POSIX_FADV_DONTNEED)`).
2. Fragmented glibc arenas, lingering CUDA caching blocks, or orphaned subprocesses
   (solved via `malloc_trim(0)`, `gc.collect()`, `num_workers=0`, and signal/atexit hooks).
"""

from __future__ import annotations

import atexit
import ctypes
import gc
import os
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

GIB = float(1 << 30)
MIB = float(1 << 20)

try:
    _libc = ctypes.CDLL("libc.so.6")
    _has_malloc_trim = hasattr(_libc, "malloc_trim")
except OSError:
    _libc = None
    _has_malloc_trim = False


@dataclass(frozen=True)
class MemorySnapshot:
    rss_mib: float
    hwm_mib: float
    mem_total_mib: float
    mem_avail_mib: float
    page_cache_mib: float
    cuda_alloc_mib: float
    cuda_reserved_mib: float

    def format_short(self) -> str:
        return (
            f"RSS={self.rss_mib:.0f}MiB | Avail={self.mem_avail_mib:.0f}MiB | "
            f"PageCache={self.page_cache_mib:.0f}MiB | "
            f"VRAM={self.cuda_alloc_mib:.0f}/{self.cuda_reserved_mib:.0f}MiB"
        )


def get_memory_snapshot() -> MemorySnapshot:
    meminfo: dict[str, int] = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split(":")
            if len(parts) == 2:
                key = parts[0].strip()
                val_kb = int(parts[1].strip().split()[0])
                meminfo[key] = val_kb

    rss_kb = 0
    hwm_kb = 0
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kb = int(line.split()[1])

    cuda_alloc = 0.0
    cuda_res = 0.0
    try:
        import torch
        if torch.cuda.is_available():
            cuda_alloc = torch.cuda.memory_allocated() / MIB
            cuda_res = torch.cuda.memory_reserved() / MIB
    except Exception:
        pass

    cached_kb = meminfo.get("Cached", 0) + meminfo.get("Buffers", 0)
    return MemorySnapshot(
        rss_mib=rss_kb / 1024.0,
        hwm_mib=hwm_kb / 1024.0,
        mem_total_mib=meminfo.get("MemTotal", 0) / 1024.0,
        mem_avail_mib=meminfo.get("MemAvailable", 0) / 1024.0,
        page_cache_mib=cached_kb / 1024.0,
        cuda_alloc_mib=cuda_alloc,
        cuda_reserved_mib=cuda_res,
    )


def drop_file_page_cache(
    target: Union[int, Path, str],
    offset: int = 0,
    length: int = 0,
) -> None:
    """Advise the Linux kernel to immediately evict file pages from the WSL2 page cache."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    if isinstance(target, int):
        try:
            os.posix_fadvise(target, max(0, offset), max(0, length), os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
    else:
        p = Path(target)
        if not p.is_file():
            return
        try:
            fd = os.open(str(p), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, max(0, offset), max(0, length), os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass


def trim_process_memory(empty_cuda: bool = False) -> None:
    """Collect Python cyclic garbage, return free glibc heap pages to OS, and optionally clear CUDA cache."""
    gc.collect()
    if _has_malloc_trim and _libc is not None:
        try:
            _libc.malloc_trim(0)
        except Exception:
            pass
    if empty_cuda:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class MemoryGuard:
    """Runtime RAM/VRAM/PageCache ceiling guard with automatic exit cleanup."""

    def __init__(
        self,
        max_rss_gib: float = 3.2,
        min_avail_gib: float = 2.0,
        name: str = "carp-jepa",
    ) -> None:
        snap0 = get_memory_snapshot()
        if snap0.mem_avail_mib > 20.0 * 1024.0:
            max_rss_gib = max(max_rss_gib, 24.0)
        self.max_rss_mib = max_rss_gib * 1024.0
        self.min_avail_mib = min_avail_gib * 1024.0
        self.name = name
        self._tracked_files: list[Path] = []
        self._baseline: Optional[MemorySnapshot] = None

    def register_temp_or_data_file(self, path: Union[Path, str]) -> None:
        p = Path(path).resolve()
        if p not in self._tracked_files:
            self._tracked_files.append(p)

    def __enter__(self) -> "MemoryGuard":
        trim_process_memory(empty_cuda=True)
        self._baseline = get_memory_snapshot()
        atexit.register(self.cleanup)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cleanup()

    def check(self, tag: str = "", trim: bool = False) -> MemorySnapshot:
        if trim:
            trim_process_memory(empty_cuda=False)
        snap = get_memory_snapshot()
        if snap.rss_mib > self.max_rss_mib:
            trim_process_memory(empty_cuda=True)
            snap = get_memory_snapshot()
            if snap.rss_mib > self.max_rss_mib:
                raise MemoryError(
                    f"[{self.name}:{tag}] Process RSS {snap.rss_mib:.0f} MiB exceeded cap {self.max_rss_mib:.0f} MiB"
                )
        if snap.mem_avail_mib < self.min_avail_mib:
            for f in self._tracked_files:
                drop_file_page_cache(f)
            trim_process_memory(empty_cuda=True)
            snap = get_memory_snapshot()
            if snap.mem_avail_mib < self.min_avail_mib:
                raise MemoryError(
                    f"[{self.name}:{tag}] System MemAvailable {snap.mem_avail_mib:.0f} MiB fell below floor {self.min_avail_mib:.0f} MiB"
                )
        return snap

    def cleanup(self) -> None:
        for f in self._tracked_files:
            drop_file_page_cache(f)
        trim_process_memory(empty_cuda=True)


def install_clean_signal_handlers(guard: Optional[MemoryGuard] = None) -> None:
    """Ensure SIGTERM/SIGINT flush page cache and release GPU/heap cleanly."""
    def _handler(signum, _frame):
        if guard is not None:
            guard.cleanup()
        else:
            trim_process_memory(empty_cuda=True)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


if __name__ == "__main__":
    snap0 = get_memory_snapshot()
    print("Initial memory snapshot:", snap0.format_short())
    trim_process_memory(empty_cuda=True)
    snap1 = get_memory_snapshot()
    print("After trim_process_memory:", snap1.format_short())
