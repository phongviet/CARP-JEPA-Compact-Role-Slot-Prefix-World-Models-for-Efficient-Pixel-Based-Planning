"""WSL2 Page-Cache-Safe Data Pipeline & Disjoint Clip Store for CARP-JEPA.

Key guarantees:
1. Never uses `np.memmap` over large files and never spawns forked DataLoader workers.
2. Uses `PageCacheSafeIndexedFile` (evicting read zstd chunks via `POSIX_FADV_DONTNEED`
   immediately after reading) when extracting from `.blocks` archives.
3. Serves random training clips via `os.pread` + `os.posix_fadvise(..., POSIX_FADV_DONTNEED)`
   into reusable buffers so Linux `buff/cache` (and Windows `vmmem`) stays flat.
4. Enforces strict episode-level disjointness against all CEM evaluation episodes
   (`sample_starts` across seeds `40..55`) and separates `train` vs `val_probe` episodes.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import shutil
import tarfile
import time
from typing import Any, Optional

import h5py
import hdf5plugin  # noqa: F401 - registers LZ4/Blosc HDF5 filters
import numpy as np
import requests
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
import zstandard

from .memory_guard import GIB, drop_file_page_cache, trim_process_memory

LEWM_REPRO_ROOT = Path(os.environ.get("LEWM_REPRO_ROOT", "/home/phong/research/JEPA-LWM/lewm-reproduction"))
WIN_TEMP_SCRATCH = Path(os.environ.get("CARP_SCRATCH_DIR", "/mnt/c/Users/Admin/AppData/Local/Temp/carp-jepa-scratch"))
BLOCK_SIZE = 16 << 20


class PageCacheSafeIndexedFile(io.RawIOBase):
    """Seekable compressed HDF5 backing store that evicts Linux page cache on every read."""

    def __init__(self, index_path: Path, max_cached: int = 4) -> None:
        self.index_path = Path(index_path)
        self.metadata = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.block_size = int(self.metadata["block_size"])
        self.length = int(self.metadata["size"])
        self.offsets = self.metadata["positions"]
        self.blocks_path = self.index_path.parent / self.metadata["file"]
        self.handle = self.blocks_path.open("rb")
        self.fd = self.handle.fileno()
        self.cursor = 0
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.max_cached = max_cached
        self.decoder = zstandard.ZstdDecompressor()

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.cursor

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        bases = {os.SEEK_SET: 0, os.SEEK_CUR: self.cursor, os.SEEK_END: self.length}
        offset += bases[whence]
        if offset < 0:
            raise ValueError("Negative seek")
        self.cursor = offset
        return self.cursor

    def _block(self, number: int) -> bytes:
        if number not in self.cache:
            start, end = self.offsets[number : number + 2]
            length = end - start
            encoded = os.pread(self.fd, length, start)
            drop_file_page_cache(self.fd, start, length)
            if len(encoded) != length:
                raise OSError("Incomplete compressed block read")
            self.cache[number] = self.decoder.decompress(encoded)
            if len(self.cache) > self.max_cached:
                self.cache.popitem(last=False)
        self.cache.move_to_end(number)
        return self.cache[number]

    def readinto(self, target) -> int:
        mv = memoryview(target).cast("B")
        left = max(0, min(len(mv), self.length - self.cursor))
        done = 0
        while done < left:
            number, start = divmod(self.cursor, self.block_size)
            block = self._block(number)
            count = min(left - done, len(block) - start)
            if count <= 0:
                raise OSError("Invalid decompressed block length")
            mv[done : done + count] = memoryview(block)[start : start + count]
            self.cursor += count
            done += count
        return done

    def close(self) -> None:
        if not self.closed:
            drop_file_page_cache(self.fd, 0, 0)
            self.handle.close()
            self.cache.clear()
        super().close()


def compute_eval_episode_set(h5: h5py.File, offset: int = 25, n: int = 50, seeds=range(40, 56)) -> set[int]:
    """Exact reproduction of `evaluate.py:sample_starts` across seeds to guarantee zero train/eval overlap."""
    col = "episode_idx" if "episode_idx" in h5 else "ep_idx"
    episodes = h5[col][:].reshape(-1)
    steps = h5["step_idx"][:].reshape(-1)
    _, inverse = np.unique(episodes, return_inverse=True)
    maxima = np.zeros(inverse.max() + 1, dtype=steps.dtype)
    np.maximum.at(maxima, inverse, steps)
    valid = np.flatnonzero(steps <= maxima[inverse] - offset)

    eval_eps: set[int] = set()
    for s in seeds:
        starts = np.sort(valid[np.random.default_rng(s).choice(len(valid) - 1, size=n, replace=False)])
        eval_eps.update(int(e) for e in episodes[starts])
    return eval_eps


HF_TAR_ZST_URLS = {
    "tworoom": "https://huggingface.co/datasets/quentinll/lewm-tworooms/resolve/main/tworoom.tar.zst",
    "cube": "https://huggingface.co/datasets/quentinll/lewm-cube/resolve/main/cube_single_expert.tar.zst",
    "reacher": "https://huggingface.co/datasets/quentinll/lewm-reacher/resolve/main/reacher.tar.zst",
}


def stage_task_h5_if_needed(task: str, scratch_dir: Path = WIN_TEMP_SCRATCH) -> Path:
    """Stream `<task>.tar.zst` from HuggingFace directly to `scratch_dir/<task>.h5`."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    out_h5 = scratch_dir / f"{task}.h5"
    if out_h5.exists() and out_h5.stat().st_size > 1_000_000:
        return out_h5
    url = HF_TAR_ZST_URLS[task]
    tmp = out_h5.with_suffix(".h5.partial")
    tmp.unlink(missing_ok=True)
    print(f"[stage] Streaming {url} -> {out_h5}...", flush=True)
    with requests.get(url, stream=True, timeout=(20, 180)) as resp:
        resp.raise_for_status()
        with zstandard.ZstdDecompressor().stream_reader(resp.raw, read_size=1 << 20) as dec:
            with tarfile.open(fileobj=dec, mode="r|", bufsize=4 << 20) as tar:
                entry = next((m for m in tar if m.name.endswith(".h5")), None)
                if entry is None:
                    raise ValueError(f"No .h5 file found in {url}")
                with tar.extractfile(entry) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=4 << 20)
    tmp.rename(out_h5)
    drop_file_page_cache(out_h5)
    return out_h5


def stage_tworoom_h5_if_needed(scratch_dir: Path = WIN_TEMP_SCRATCH) -> Path:
    return stage_task_h5_if_needed("tworoom", scratch_dir=scratch_dir)


def stage_task_blocks_if_needed(task: str, scratch_dir: Path = WIN_TEMP_SCRATCH) -> Path:
    """Stream `<task>.tar.zst` into seekable 16 MiB zstd blocks (~3.2x smaller than raw .h5)."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    out_blocks = scratch_dir / f"{task}.blocks"
    index_path = out_blocks.with_suffix(".index.json")
    if index_path.exists() and out_blocks.exists():
        return index_path
    url = HF_TAR_ZST_URLS[task]
    tmp = out_blocks.with_suffix(".blocks.partial")
    tmp.unlink(missing_ok=True)
    offsets = [0]
    byte_count = 0
    print(f"[stage-blocks] Streaming {url} -> {out_blocks}...", flush=True)

    def _comp(blk: bytes) -> bytes:
        return zstandard.ZstdCompressor(level=3).compress(blk)

    with requests.get(url, stream=True, timeout=(20, 180)) as resp:
        resp.raise_for_status()
        with zstandard.ZstdDecompressor().stream_reader(resp.raw, read_size=1 << 20) as dec:
            with tarfile.open(fileobj=dec, mode="r|", bufsize=4 << 20) as tar:
                entry = next((m for m in tar if m.name.endswith(".h5")), None)
                if entry is None:
                    raise ValueError(f"No .h5 file found in {url}")
                member_name = Path(entry.name).name
                with tar.extractfile(entry) as src, tmp.open("wb") as packed, ThreadPoolExecutor(4) as pool:
                    while blocks := [b for _ in range(4) if (b := src.read(BLOCK_SIZE))]:
                        byte_count += sum(map(len, blocks))
                        for enc in pool.map(_comp, blocks):
                            packed.write(enc)
                            offsets.append(packed.tell())
    tmp.rename(out_blocks)
    drop_file_page_cache(out_blocks)
    index_path.write_text(
        json.dumps(
            {
                "file": out_blocks.name,
                "member": member_name,
                "source_archive": url.split("/")[-1],
                "source_sha256": None,
                "block_size": BLOCK_SIZE,
                "size": byte_count,
                "positions": offsets,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[stage-blocks] Done {out_blocks}: {out_blocks.stat().st_size / GIB:.2f} GiB compressed ({byte_count / GIB:.2f} GiB raw)", flush=True)
    return index_path


def stage_pusht_blocks_if_needed(scratch_dir: Path = WIN_TEMP_SCRATCH) -> Path:
    """Stream `pusht_expert_train.h5.zst` into seekable 16 MiB zstd blocks on Windows C: scratch."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    out_blocks = scratch_dir / "pusht.blocks"
    index_path = out_blocks.with_suffix(".index.json")
    if index_path.exists() and out_blocks.exists():
        return index_path
    url = "https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst"
    tmp = out_blocks.with_suffix(".blocks.partial")
    tmp.unlink(missing_ok=True)
    offsets = [0]
    byte_count = 0
    print(f"[stage] Streaming {url} -> {out_blocks}...", flush=True)

    def _comp(blk: bytes) -> bytes:
        return zstandard.ZstdCompressor(level=5).compress(blk)

    with requests.get(url, stream=True, timeout=(20, 120)) as resp:
        resp.raise_for_status()
        with zstandard.ZstdDecompressor().stream_reader(resp.raw, read_size=1 << 20) as dec, \
             tmp.open("wb") as packed, ThreadPoolExecutor(4) as pool:
            while blocks := [b for _ in range(4) if (b := dec.read(BLOCK_SIZE))]:
                byte_count += sum(map(len, blocks))
                for enc in pool.map(_comp, blocks):
                    if shutil.disk_usage(out_blocks.parent).free < 16 * int(GIB) + len(enc):
                        raise OSError("Windows C: free-space floor reached while staging PushT")
                    packed.write(enc)
                    offsets.append(packed.tell())
    tmp.rename(out_blocks)
    drop_file_page_cache(out_blocks)
    index_path.write_text(
        json.dumps(
            {
                "file": out_blocks.name,
                "member": "pusht_expert_train.h5",
                "source_archive": "pusht_expert_train.h5.zst",
                "source_sha256": None,
                "block_size": BLOCK_SIZE,
                "size": byte_count,
                "positions": offsets,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return index_path


def _extract_task_probes(task: str, h5: h5py.File, row_indices: np.ndarray) -> dict[str, np.ndarray]:
    """Extract ground-truth physical probe targets for evaluation & linear/MLP probing only."""
    out: dict[str, np.ndarray] = {}
    if task == "tworoom":
        out["agent_pos"] = h5["proprio"][row_indices].astype(np.float32)
    elif task == "pusht":
        st = h5["state"][row_indices].astype(np.float32)
        out["agent_pos"] = st[:, :2]
        out["block_pos"] = st[:, 2:4]
        out["block_angle"] = np.stack([np.sin(st[:, 4]), np.cos(st[:, 4])], axis=-1).astype(np.float32)
    elif task == "reacher":
        out["qpos"] = h5["qpos"][row_indices].astype(np.float32)
        out["qvel"] = h5["qvel"][row_indices].astype(np.float32)
        out["finger_pos"] = h5["finger_pos"][row_indices].astype(np.float32)
    elif task == "cube":
        out["block_pos"] = h5["privileged_block_0_pos"][row_indices].astype(np.float32)
        out["effector_pos"] = h5["proprio_effector_pos"][row_indices].astype(np.float32)
        out["gripper_opening"] = h5["proprio_gripper_opening"][row_indices].reshape(-1, 1).astype(np.float32)
        out["gripper_contact"] = h5["proprio_gripper_contact"][row_indices].reshape(-1, 1).astype(np.float32)
        out["joint_vel"] = h5["proprio_joint_vel"][row_indices].astype(np.float32)
    return out


def build_disjoint_clip_store(
    task: str,
    store_dir: Path,
    n_train_eps: int = 360,
    n_val_eps: int = 60,
    n_frames_ep: int = 24,
    image_size: int = 224,
) -> Path:
    """Build a compact, pread-served disjoint episode store (`<= 1.3 GiB` at 224x224).

    Never overlaps any evaluation episode across seeds `40..55`.
    """
    out_dir = store_dir / f"{task}_img{image_size}_f{n_frames_ep}"
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    backing: Optional[PageCacheSafeIndexedFile] = None
    h5_direct_path: Optional[Path] = None
    try:
        if task in ("reacher", "cube"):
            idx_local = LEWM_REPRO_ROOT / f"data/{task}.index.json"
            if idx_local.exists():
                backing = PageCacheSafeIndexedFile(idx_local, max_cached=4)
                h5 = h5py.File(backing, "r", rdcc_nbytes=32 * (1 << 20))
            elif os.environ.get("CARP_USE_BLOCKS") == "1":
                idx_p = stage_task_blocks_if_needed(task)
                backing = PageCacheSafeIndexedFile(idx_p, max_cached=4)
                h5 = h5py.File(backing, "r", rdcc_nbytes=32 * (1 << 20))
            else:
                h5_direct_path = stage_task_h5_if_needed(task)
                h5 = h5py.File(h5_direct_path, "r", rdcc_nbytes=32 * (1 << 20))
        elif task == "tworoom":
            h5_direct_path = stage_tworoom_h5_if_needed()
            h5 = h5py.File(h5_direct_path, "r", rdcc_nbytes=32 * (1 << 20))
        elif task == "pusht":
            idx_p = stage_pusht_blocks_if_needed()
            backing = PageCacheSafeIndexedFile(idx_p, max_cached=4)
            h5 = h5py.File(backing, "r", rdcc_nbytes=32 * (1 << 20))
        else:
            raise ValueError(f"Unsupported task: {task}")

        with h5:
            eval_eps = compute_eval_episode_set(h5)
            all_actions = h5["action"][:]
            scaler = StandardScaler().fit(all_actions[~np.isnan(all_actions).any(axis=1)])
            act_dim = int(all_actions.shape[1])
            del all_actions

            ep_lens = h5["ep_len"][:]
            ep_offs = h5["ep_offset"][:]
            min_env_len = 5 * (n_frames_ep - 1) + 6  # e.g., 24 frames -> 121 env steps

            # Fallback if TwoRoom has shorter episodes (e.g., ~90-100 steps -> 18 frames)
            candidates = [
                i for i in range(len(ep_lens))
                if (i not in eval_eps) and int(ep_lens[i]) >= min_env_len
            ]
            while len(candidates) < (n_train_eps + n_val_eps) and n_frames_ep > 14:
                n_frames_ep -= 2
                min_env_len = 5 * (n_frames_ep - 1) + 6
                candidates = [
                    i for i in range(len(ep_lens))
                    if (i not in eval_eps) and int(ep_lens[i]) >= min_env_len
                ]

            need = min(len(candidates), n_train_eps + n_val_eps)
            rng_ep = np.random.default_rng(42)
            if len(candidates) > need:
                chosen_idx = np.sort(rng_ep.choice(len(candidates), size=need, replace=False))
                selected = [candidates[int(idx)] for idx in chosen_idx]
            else:
                selected = list(candidates)
            actual_val = min(n_val_eps, max(20, need // 7))
            actual_train = need - actual_val

            stride_steps = [5 * k for k in range(n_frames_ep)]
            n_blocks = n_frames_ep - 1

            bin_path = out_dir / "frames.u8.bin"
            actions_arr = np.zeros((need, n_blocks, 5 * act_dim), dtype=np.float32)
            probe_accum: dict[str, list[np.ndarray]] = {}

            with bin_path.open("wb") as bf:
                # Stream sequentially in small 8-episode batches to bound peak RAM < 200 MiB
                for start_i in range(0, need, 8):
                    end_i = min(start_i + 8, need)
                    batch_eps = selected[start_i:end_i]
                    for local_k, ep_id in enumerate(batch_eps):
                        idx_out = start_i + local_k
                        off = int(ep_offs[ep_id])
                        span = stride_steps[-1] + 5
                        ep_px = h5["pixels"][off : off + span]
                        ep_act = h5["action"][off : off + span]

                        sub_px = ep_px[stride_steps]  # [F, 224, 224, 3] uint8
                        if image_size != sub_px.shape[1]:
                            t_px = torch.from_numpy(sub_px).permute(0, 3, 1, 2).float()
                            t_px = F.interpolate(t_px, size=(image_size, image_size), mode="bilinear", align_corners=False)
                            sub_px = t_px.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()

                        bf.write(np.ascontiguousarray(sub_px, dtype=np.uint8).tobytes())

                        for b_idx, st in enumerate(stride_steps[:-1]):
                            blk = ep_act[st : st + 5]
                            actions_arr[idx_out, b_idx] = scaler.transform(blk).reshape(-1).astype(np.float32)

                        abs_rows = np.array([off + s for s in stride_steps], dtype=np.int64)
                        ep_probes = _extract_task_probes(task, h5, abs_rows)
                        for pk, pv in ep_probes.items():
                            probe_accum.setdefault(pk, []).append(pv)

                    bf.flush()
                    drop_file_page_cache(bf.fileno(), 0, 0)
                    trim_process_memory(empty_cuda=False)

            np.save(out_dir / "actions.npy", actions_arr)
            np.savez(out_dir / "action_scaler.npz", mean=scaler.mean_, scale=scaler.scale_)
            np.savez(
                out_dir / "probes.npz",
                **{pk: np.stack(pv_list, axis=0) for pk, pv_list in probe_accum.items()},
            )
            meta = {
                "task": task,
                "n_total_eps": need,
                "n_train_eps": actual_train,
                "n_val_eps": actual_val,
                "n_frames_ep": n_frames_ep,
                "n_blocks_ep": n_blocks,
                "image_size": image_size,
                "raw_act_dim": act_dim,
                "block_act_dim": 5 * act_dim,
                "selected_episodes": selected,
                "excluded_eval_count": len(eval_eps),
                "seconds": round(time.perf_counter() - t0, 1),
            }
            meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            print(
                f"[data] Built {task} disjoint store: {actual_train} train + {actual_val} val eps, "
                f"{n_frames_ep} frames @ {image_size}px ({bin_path.stat().st_size / (1<<20):.1f} MiB) in {meta['seconds']}s",
                flush=True,
            )
    finally:
        if backing is not None:
            backing.close()
        if h5_direct_path is not None:
            drop_file_page_cache(h5_direct_path)
        trim_process_memory(empty_cuda=False)

    return out_dir


class PreadClipSampler:
    """Zero-mmap, zero-page-cache-bloat random/sequential clip reader using `os.pread`."""

    def __init__(self, store_dir: Path, split: str = "train") -> None:
        self.store_dir = Path(store_dir)
        self.meta: dict[str, Any] = json.loads((self.store_dir / "meta.json").read_text(encoding="utf-8"))
        self.image_size = int(self.meta["image_size"])
        self.n_frames_ep = int(self.meta["n_frames_ep"])
        self.block_act_dim = int(self.meta["block_act_dim"])

        n_train = int(self.meta["n_train_eps"])
        n_total = int(self.meta["n_total_eps"])
        if split == "train":
            self.ep_start, self.ep_end = 0, n_train
        elif split == "val":
            self.ep_start, self.ep_end = n_train, n_total
        else:
            raise ValueError(f"Unknown split {split}")

        self.n_eps = self.ep_end - self.ep_start
        self.actions = np.load(self.store_dir / "actions.npy")[self.ep_start : self.ep_end]
        probes_raw = np.load(self.store_dir / "probes.npz")
        self.probes = {k: probes_raw[k][self.ep_start : self.ep_end] for k in probes_raw.files}

        self.bin_path = self.store_dir / "frames.u8.bin"
        self.fd = os.open(str(self.bin_path), os.O_RDONLY)
        self.frame_bytes = self.image_size * self.image_size * 3
        self.ep_bytes = self.n_frames_ep * self.frame_bytes

    def read_episode_clip(self, rel_ep_idx: int, start_frame: int, num_frames: int) -> np.ndarray:
        """Read `[num_frames, H, W, 3]` uint8 via `os.pread` and immediately evict page cache."""
        abs_ep = self.ep_start + int(rel_ep_idx)
        byte_offset = abs_ep * self.ep_bytes + int(start_frame) * self.frame_bytes
        nbytes = int(num_frames) * self.frame_bytes
        raw = os.pread(self.fd, nbytes, byte_offset)
        drop_file_page_cache(self.fd, byte_offset, nbytes)
        return np.frombuffer(raw, dtype=np.uint8).reshape(num_frames, self.image_size, self.image_size, 3).copy()

    def sample_batch(
        self, batch_size: int, clip_frames: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample `(pixels_u8 [B, T, H, W, 3], actions_f32 [B, T-1, A])`."""
        max_t0 = self.n_frames_ep - clip_frames
        ep_ids = rng.integers(0, self.n_eps, size=batch_size)
        t0_ids = rng.integers(0, max_t0 + 1, size=batch_size)
        px = np.stack(
            [self.read_episode_clip(int(e), int(t0), clip_frames) for e, t0 in zip(ep_ids, t0_ids)],
            axis=0,
        )
        act = np.stack(
            [self.actions[int(e), int(t0) : int(t0) + clip_frames - 1] for e, t0 in zip(ep_ids, t0_ids)],
            axis=0,
        )
        return px, act

    def close(self) -> None:
        if self.fd >= 0:
            drop_file_page_cache(self.fd, 0, 0)
            os.close(self.fd)
            self.fd = -1

    def __enter__(self) -> "PreadClipSampler":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
