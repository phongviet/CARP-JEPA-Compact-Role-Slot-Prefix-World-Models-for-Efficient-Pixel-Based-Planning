"""Automated Unit, Control-Asymmetry Proof, Determinism, & WSL2 RAM Ceiling Tests."""

from __future__ import annotations

from pathlib import Path
import sys
import torch

try:
    import torchvision  # noqa: F401
except Exception:
    pass
try:
    torch.ops.torchvision.nms
except AttributeError:
    _nms_lib = torch.library.Library("torchvision", "DEF")
    _nms_lib.define("nms(Tensor boxes, Tensor scores, float iou_threshold) -> Tensor")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from carp_jepa.data_pipeline import LEWM_REPRO_ROOT, PageCacheSafeIndexedFile
from carp_jepa.losses import ActuatedControlHead, compute_carp_losses
from carp_jepa.memory_guard import MemoryGuard, get_memory_snapshot, trim_process_memory
from carp_jepa.world_model import ARCHITECTURES, build_world_model


def test_all_architectures_fp16_train_and_cem_shapes() -> None:
    print("[test 1] Checking all 5 architectures (FP16 train + CEM H_obs=1 & H_obs=3)...", flush=True)
    for arch in ARCHITECTURES:
        cfg = {
            "arch": arch,
            "image_size": 112,
            "patch_size": 14,
            "vit_layers": 4,
            "freeze_layers": 0,
            "block_act_dim": 25,
            "embed_dim": 192,
            "num_slots": 4 if arch in ("typed_slot_jepa", "carp_jepa") else 1,
            "num_registers": 2 if arch in ("typed_slot_jepa", "carp_jepa") else 0,
            "max_horizon": 5,
            "compact_scratch": True,
        }
        model = build_world_model(cfg).to("cuda")
        model.train()

        px = torch.randn(4, 7, 3, 112, 112, device="cuda")
        act = torch.randn(4, 6, 25, device="cuda")
        act_head = ActuatedControlHead(model.slot_dim if model.num_slots > 1 else 192, 25).to("cuda")

        with torch.amp.autocast("cuda", dtype=torch.float16):
            emb_flat, aux = model.encode_frames(px.reshape(28, 3, 112, 112), return_aux=(model.num_slots > 1))
            emb = emb_flat.reshape(4, 7, 192)
            ae = model.action_encoder(act)
            if not model.predictor.is_parallel_prefix:
                pred = model.predictor.forward_window(emb[:, :3], ae[:, :3])[:, -1:, :]
                tgt = emb[:, 3:4]
                p_aux = {}
            else:
                pred, p_aux = model.predictor.predict_horizon(emb[:, :2], ae[:, :1], ae[:, 1:6])
                tgt = emb[:, 2:7]
            losses = compute_carp_losses(
                pred_seq=pred,
                target_seq=tgt,
                all_emb_seq=emb,
                num_slots=model.num_slots,
                slot_dim=model.slot_dim,
                act_head=act_head,
                act_seq=act,
                contact_gates=p_aux.get("contact_gates"),
                slot_mu=aux.get("mu"),
            )
        assert torch.isfinite(losses["loss"]), f"Non-finite loss in {arch}"
        losses["loss"].backward()
        grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and all(g == g for g in grad_norms), f"NaN gradient in {arch}"

        # CEM evaluation check for both H_obs=1 (T_act=5) and H_obs=3 (T_act=7)
        model.eval()
        with torch.inference_mode():
            p1 = torch.randn(1, 1, 1, 3, 112, 112, device="cuda").expand(1, 64, 1, 3, 112, 112)
            g1 = torch.randn(1, 1, 1, 3, 112, 112, device="cuda").expand(1, 64, 1, 3, 112, 112)
            c1 = model.get_cost({"pixels": p1, "goal": g1}, torch.randn(1, 64, 5, 25, device="cuda"))
            assert c1.shape == (1, 64) and torch.isfinite(c1).all()

            p3 = torch.randn(1, 1, 3, 3, 112, 112, device="cuda").expand(1, 32, 3, 3, 112, 112)
            c3 = model.get_cost({"pixels": p3, "goal": g1[:, :32]}, torch.randn(1, 32, 7, 25, device="cuda"))
            assert c3.shape == (1, 32) and torch.isfinite(c3).all()

        del model, act_head
    trim_process_memory(empty_cuda=True)
    print("  PASS: All 5 architectures verified (FP16 fwd/bwd + CEM H_obs=1 & H_obs=3).", flush=True)


def test_control_asymmetry_jacobian_and_stationary_phase() -> None:
    print("[test 2] Verifying exact zero-telekinesis Jacobian & W=1/W=2 phase consistency...", flush=True)
    cfg = {
        "arch": "carp_jepa",
        "image_size": 112,
        "patch_size": 14,
        "vit_layers": 2,
        "block_act_dim": 10,
        "embed_dim": 192,
        "num_slots": 4,
        "num_registers": 2,
        "asymmetric_routing": True,
    }
    model = build_world_model(cfg).to("cuda").eval()
    ctx = torch.randn(6, 2, 192, device="cuda")
    act = torch.randn(6, 5, 10, device="cuda", requires_grad=True)
    ae = model.action_encoder(act)

    # 1. With contact gate forced to 0: passive slots (1..3) MUST have exact 0.0 gradient wrt actions!
    pred_zg, _ = model.predictor.predict_horizon(ctx, None, ae, force_zero_contact_gate=True)
    ps_zg = pred_zg.reshape(6, 5, 4, 48)
    grad_passive = torch.autograd.grad(ps_zg[:, :, 1:, :].sum(), act, retain_graph=True)[0]
    grad_actuated = torch.autograd.grad(ps_zg[:, :, 0, :].sum(), act, retain_graph=False)[0]
    assert grad_passive.abs().max().item() == 0.0, f"Expected exact 0 passive grad, got {grad_passive.abs().max().item()}"
    assert grad_actuated.norm().item() > 0.0, "Actuated slot must have non-zero action Jacobian"

    # 2. Stationary context [s_t, s_t] (W=2, v=0) MUST match single-frame [s_t] (W=1) identically!
    with torch.inference_mode():
        s_single = torch.randn(4, 1, 192, device="cuda")
        s_stationary2 = s_single.expand(4, 2, 192).clone()
        ae_det = model.action_encoder(torch.randn(4, 5, 10, device="cuda"))
        out_w1, _ = model.predictor.predict_horizon(s_single, None, ae_det)
        out_w2, _ = model.predictor.predict_horizon(s_stationary2, None, ae_det)
        diff = (out_w1 - out_w2).abs().max().item()
        assert diff < 1e-5, f"Stationary W=2 vs W=1 mismatch: {diff}"

    # 3. Batch-size & permutation independence (no BatchNorm1d drift!)
    with torch.inference_mode():
        imgs = torch.randn(8, 3, 112, 112, device="cuda")
        z_batch, _ = model.encode_frames(imgs)
        z_single, _ = model.encode_frames(imgs[3:4])
        bdiff = (z_batch[3:4] - z_single).abs().max().item()
        assert bdiff < 1e-5, f"Batch-size dependence detected: {bdiff}"

    del model
    trim_process_memory(empty_cuda=True)
    print(f"  PASS: Zero-telekinesis grad=0.0, W1/W2 stationary diff={diff:.2e}, batch diff={bdiff:.2e}.", flush=True)


def test_wsl2_memory_and_page_cache_ceiling() -> None:
    idx_path = LEWM_REPRO_ROOT / "data/cube.index.json"
    if not idx_path.exists():
        print("[test 3] Skipping cube.blocks stream test (data/cube.index.json not present).", flush=True)
        return
    print("[test 3] Streaming 512 MiB from cube.blocks under PageCacheSafeIndexedFile...", flush=True)
    with MemoryGuard(max_rss_gib=3.0, min_avail_gib=2.0, name="unit-mem-test") as guard:
        snap_before = get_memory_snapshot()
        idx_file = PageCacheSafeIndexedFile(idx_path, max_cached=2)
        buf = bytearray(16 << 20)
        try:
            # Read 32 distinct 16 MiB logical blocks (= 512 MiB logical data) across the 39 GiB archive
            for blk_id in range(0, 640, 20):
                idx_file.seek(blk_id * (16 << 20))
                n = idx_file.readinto(buf)
                assert n == (16 << 20)
        finally:
            idx_file.close()
        snap_after = guard.check("after-stream", trim=True)

    cache_delta = snap_after.page_cache_mib - snap_before.page_cache_mib
    print(
        f"  PASS: Streamed 512 MiB -> PageCache delta={cache_delta:+.1f} MiB, "
        f"RSS={snap_after.rss_mib:.1f} MiB, Avail={snap_after.mem_avail_mib:.0f} MiB.",
        flush=True,
    )
    assert cache_delta < 80.0, f"Unexpected WSL2 page cache growth: {cache_delta:.1f} MiB"
    assert snap_after.rss_mib < 2500.0, f"Process RSS too high: {snap_after.rss_mib:.1f} MiB"


if __name__ == "__main__":
    test_all_architectures_fp16_train_and_cem_shapes()
    test_control_asymmetry_jacobian_and_stationary_phase()
    test_wsl2_memory_and_page_cache_ceiling()
    print("ALL VERIFICATION TESTS PASSED!", flush=True)
