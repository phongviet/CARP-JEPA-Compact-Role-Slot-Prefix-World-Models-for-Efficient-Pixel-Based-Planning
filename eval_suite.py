"""Comprehensive Evaluation Suite for CARP-JEPA & Architectural Baselines.

Evaluates every model under strict WSL2 RAM & PageCache bounds across 5 publication axes:
1. Efficiency & Compactness: Parameter breakdown, 30x300xH CEM pure dynamics latency,
   full MPC `get_cost` latency, and peak VRAM.
2. Multi-Step Open-Loop Rollout Fidelity: 10-step (50 env steps) variance-normalized
   latent rollout NMSE, physical-state decoded rollout NMSE, least-squares error growth
   slope `gamma`, and velocity-context gain (`W=2` vs `W=1`).
3. Physical State Linear/MLP Probes & Slot Role Disentanglement: Ridge & MLP probes
   on held-out `val` episodes, plus per-slot (`s^(0)` actuated vs `s^(1..K-1)` passive)
   readability and out-of-contact vs in-contact action Jacobian asymmetry.
4. Render-Offset & Visual Nuisance Invariance: Latent drift under photometric shift +
   subpixel roll + background distractor patch.
5. Closed-Loop Zero-Shot Visual-Goal MPC (`CEMSolver` unchanged!): Exact release-protocol
   simulator evaluation with isolated 8-env EGL subprocesses to keep RAM < 3.0 GiB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

os.environ.setdefault("MUJOCO_GL", "egl")

try:
    import torchvision  # noqa: F401
except Exception:
    pass
try:
    torch.ops.torchvision.nms
except AttributeError:
    _nms_lib = torch.library.Library("torchvision", "DEF")
    _nms_lib.define("nms(Tensor boxes, Tensor scores, float iou_threshold) -> Tensor")

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from carp_jepa.data_pipeline import (
    LEWM_REPRO_ROOT,
    PageCacheSafeIndexedFile,
    PreadClipSampler,
    build_disjoint_clip_store,
    stage_pusht_blocks_if_needed,
    stage_task_blocks_if_needed,
    stage_task_h5_if_needed,
    stage_tworoom_h5_if_needed,
)
from carp_jepa.memory_guard import (
    MemoryGuard,
    drop_file_page_cache,
    install_clean_signal_handlers,
    trim_process_memory,
)
from carp_jepa.world_model import ModularJEPAWorldModel, load_world_model


TASKS = {
    "tworoom": (
        "tworoom",
        "swm/TwoRoom-v1",
        ["action", "proprio"],
        {},
        [("_set_state", {"state": "proprio"}), ("_set_goal_state", {"goal_state": "goal_proprio"})],
    ),
    "pusht": (
        "pusht_expert_train",
        "swm/PushT-v1",
        ["action", "proprio", "state"],
        {},
        [("_set_state", {"state": "state"}), ("_set_goal_state", {"goal_state": "goal_state"})],
    ),
    "reacher": (
        "reacher_random",
        "swm/ReacherDMControl-v0",
        ["action"],
        {"task": "qpos_match"},
        [("set_state", {"qpos": "qpos", "qvel": "qvel"}), ("set_target_qpos", {"target_qpos": "goal_qpos"})],
    ),
    "cube": (
        "cube_single_expert",
        "swm/OGBCube-v0",
        ["action"],
        {
            "env_type": "single",
            "ob_type": "states",
            "multiview": False,
            "width": 224,
            "height": 224,
            "visualize_info": False,
            "terminate_at_goal": True,
        },
        [
            ("set_state", {"qpos": "qpos", "qvel": "qvel"}),
            (
                "set_target_pos",
                {
                    "cube_id": 0,
                    "target_pos": "goal_privileged_block_0_pos",
                    "target_quat": "goal_privileged_block_0_quat",
                },
            ),
        ],
    ),
}


def load_any_world_model(ckpt_dir: Path, device: str = "cuda") -> tuple[nn.Module, dict[str, Any]]:
    """Load either our `ModularJEPAWorldModel` or an upstream released LeWM checkpoint."""
    ckpt_dir = Path(ckpt_dir)
    if (ckpt_dir / "model_config.json").exists():
        return load_world_model(ckpt_dir, device=device)
    sys.path.insert(0, str(LEWM_REPRO_ROOT))
    from evaluate import load_model as load_upstream_lewm

    m = load_upstream_lewm(ckpt_dir, LEWM_REPRO_ROOT / "upstream/le-wm", device)
    raw_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    cfg = {
        "arch": "released_lewm",
        "image_size": int(raw_cfg["encoder"]["image_size"]),
        "block_act_dim": int(raw_cfg["action_encoder"]["input_dim"]),
        "embed_dim": int(raw_cfg["projector"]["output_dim"]),
        "num_slots": 1,
    }
    return m, cfg


@torch.inference_mode()
def benchmark_efficiency(model: nn.Module, cfg: dict[str, Any], samples: int = 300, cem_iters: int = 30, horizon: int = 5) -> dict[str, Any]:
    """Measure exact parameter counts, 30x300x5 CEM dynamics latency, full MPC solve latency, and peak VRAM."""
    img_sz = int(cfg.get("image_size", 224))
    act_dim = int(cfg["block_act_dim"])
    emb_dim = int(cfg.get("embed_dim", 192))

    if isinstance(model, ModularJEPAWorldModel):
        enc_p = sum(p.numel() for p in model.encoder.parameters())
        bot_p = sum(p.numel() for p in model.bottleneck.parameters())
        act_p = sum(p.numel() for p in model.action_encoder.parameters())
        pred_p = sum(p.numel() for p in model.predictor.parameters())
    else:
        enc_p = sum(p.numel() for p in model.encoder.parameters())
        bot_p = sum(p.numel() for p in model.projector.parameters())
        act_p = sum(p.numel() for p in model.action_encoder.parameters())
        pred_p = sum(p.numel() for p in model.predictor.parameters()) + sum(p.numel() for p in model.pred_proj.parameters())

    z_ctx = torch.randn(samples, 1, emb_dim, device="cuda")
    a_cand = torch.randn(samples, horizon, act_dim, device="cuda")

    def _run_dynamics_once():
        if isinstance(model, ModularJEPAWorldModel):
            ae = model.action_encoder(a_cand)
            model.predictor.predict_horizon(z_ctx, None, ae)
        else:
            emb = z_ctx.clone()
            for t in range(horizon):
                ae = model.action_encoder(a_cand[:, : t + 1])
                pe = model.predict(emb[:, -3:], ae[:, -3:])[:, -1:]
                emb = torch.cat([emb, pe], dim=1)

    for _ in range(4):
        _run_dynamics_once()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(cem_iters):
        _run_dynamics_once()
    torch.cuda.synchronize()
    dyn_mpc_ms = (time.perf_counter() - t0) * 1000.0

    # Full get_cost 30-iter MPC benchmark with shared candidate image view
    px_base = torch.randn(1, 1, 1, 3, img_sz, img_sz, device="cuda")
    gl_base = torch.randn(1, 1, 1, 3, img_sz, img_sz, device="cuda")
    info = {
        "pixels": px_base.expand(1, samples, 1, 3, img_sz, img_sz),
        "goal": gl_base.expand(1, samples, 1, 3, img_sz, img_sz),
    }
    cands = torch.randn(1, samples, horizon, act_dim, device="cuda")

    def _run_cost_once():
        if isinstance(model, ModularJEPAWorldModel):
            model.get_cost(info, cands)
        else:
            work = {
                "pixels": info["pixels"][:, :1].expand_as(info["pixels"]),
                "goal": info["goal"][:, :1].expand_as(info["goal"]),
                "action": cands[:, :, :1, :],
            }
            model.get_cost(work, cands)

    torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        _run_cost_once()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(cem_iters):
        _run_cost_once()
    torch.cuda.synchronize()
    full_mpc_ms = (time.perf_counter() - t1) * 1000.0
    peak_vram = torch.cuda.max_memory_allocated() / (1 << 20)

    return {
        "total_params": enc_p + bot_p + act_p + pred_p,
        "encoder_params": enc_p,
        "bottleneck_params": bot_p,
        "predictor_params": act_p + pred_p,
        "dynamics_30iter_ms": round(dyn_mpc_ms, 2),
        "full_mpc_30iter_ms": round(full_mpc_ms, 2),
        "peak_mpc_vram_mib": round(peak_vram, 2),
    }


def _encode_sampler_split(
    model: nn.Module, sampler: PreadClipSampler
) -> tuple[np.ndarray, dict[str, np.ndarray], list[np.ndarray]]:
    """Encode all frames in `sampler` into `[N_ep, F, D]` embeddings + optional slot centroids."""
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    embs = []
    mus = []
    with torch.inference_mode():
        for ep_i in range(sampler.n_eps):
            px_u8 = sampler.read_episode_clip(ep_i, 0, sampler.n_frames_ep)
            x = torch.from_numpy(px_u8).to("cuda").permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            if isinstance(model, ModularJEPAWorldModel):
                z, aux = model.encode_frames(x, return_aux=(model.num_slots > 1))
                if "mu" in aux:
                    mus.append(aux["mu"].cpu().numpy())
            else:
                z = model.encode({"pixels": x.unsqueeze(0)})["emb"].squeeze(0)
            embs.append(z.float().cpu().numpy())
    return np.stack(embs, axis=0), sampler.probes, mus


def eval_probes_and_open_loop(
    model: nn.Module,
    cfg: dict[str, Any],
    store_dir: Path,
    rollout_steps: int = 10,
) -> dict[str, Any]:
    """Evaluate physical linear/MLP probes, per-slot disentanglement, and 10-step (50 env step) open-loop rollouts."""
    with PreadClipSampler(store_dir, split="train") as tr_samp, PreadClipSampler(store_dir, split="val") as va_samp:
        z_tr, pr_tr, _ = _encode_sampler_split(model, tr_samp)
        z_va, pr_va, mu_va = _encode_sampler_split(model, va_samp)
        va_acts = va_samp.actions.copy()

    N_tr, F_ep, D = z_tr.shape
    N_va = z_va.shape[0]
    X_tr = z_tr.reshape(N_tr * F_ep, D)
    X_va = z_va.reshape(N_va * F_ep, D)

    x_scaler = StandardScaler().fit(X_tr)
    X_tr_s = x_scaler.transform(X_tr)
    X_va_s = x_scaler.transform(X_va)

    probe_results: dict[str, Any] = {}
    fitted_ridge: dict[str, tuple[Ridge, StandardScaler]] = {}
    num_slots = int(cfg.get("num_slots", 1))
    slot_dim = D // num_slots

    for p_name, y_tr_raw in pr_tr.items():
        y_tr = y_tr_raw.reshape(N_tr * F_ep, -1)
        y_va = pr_va[p_name].reshape(N_va * F_ep, -1)
        # Skip constant targets
        if float(np.std(y_tr)) < 1e-6:
            continue
        y_sc = StandardScaler().fit(y_tr)
        y_tr_s = y_sc.transform(y_tr)
        y_va_s = y_sc.transform(y_va)

        alphas = np.logspace(-3, 5, 17)
        ridge = RidgeCV(alphas=alphas).fit(X_tr_s, y_tr_s)
        pred_lin = ridge.predict(X_va_s)
        nmse_lin = float(np.mean((pred_lin - y_va_s) ** 2))
        y_va_var = max(1e-8, float(np.var(y_va_s)))
        r2_lin = float(1.0 - nmse_lin / y_va_var)

        # Subsample up to 4000 rows for fast MLP probe fitting
        rng_p = np.random.default_rng(0)
        sub_idx = rng_p.choice(len(X_tr_s), size=min(4000, len(X_tr_s)), replace=False)
        mlp = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=120, random_state=0, early_stopping=True)
        mlp.fit(X_tr_s[sub_idx], y_tr_s[sub_idx].squeeze(-1) if y_tr_s.shape[1] == 1 else y_tr_s[sub_idx])
        pred_mlp = mlp.predict(X_va_s).reshape(y_va_s.shape)
        nmse_mlp = float(np.mean((pred_mlp - y_va_s) ** 2))
        r2_mlp = float(1.0 - nmse_mlp / max(1e-8, float(np.var(y_va_s))))

        entry: dict[str, Any] = {
            "linear_nmse": round(nmse_lin, 4),
            "linear_r2": round(r2_lin, 4),
            "ridge_alpha": float(ridge.alpha_),
            "mlp_nmse": round(nmse_mlp, 4),
            "mlp_r2": round(r2_mlp, 4),
        }

        # Per-slot linear readability check (Actuated Slot 0 vs Passive Object Slots 1..K-1)
        if num_slots > 1:
            r0 = RidgeCV(alphas=alphas).fit(X_tr_s[:, :slot_dim], y_tr_s)
            ro = RidgeCV(alphas=alphas).fit(X_tr_s[:, slot_dim:], y_tr_s)
            nmse_s0 = float(np.mean((r0.predict(X_va_s[:, :slot_dim]) - y_va_s) ** 2))
            nmse_sobj = float(np.mean((ro.predict(X_va_s[:, slot_dim:]) - y_va_s) ** 2))
            entry["slot0_actuated_r2"] = round(float(1.0 - nmse_s0 / y_va_var), 4)
            entry["slots_passive_r2"] = round(float(1.0 - nmse_sobj / y_va_var), 4)

        probe_results[p_name] = entry
        fitted_ridge[p_name] = (ridge, y_sc)

    # Open-loop multi-step rollout evaluation (steps 1..rollout_steps => up to 50 raw env steps)
    H_eval = min(rollout_steps, F_ep - 3)
    z_var = float(np.mean((X_va - np.mean(X_va, axis=0, keepdims=True)) ** 2)) + 1e-8

    def _rollout_eval(ctx_w: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        # Start at frame 2 so both W=1 (frame 2) and W=2 (frames 1..2) predict identical targets frames 3..3+H_eval-1!
        ctx_np = z_va[:, 3 - ctx_w : 3, :]  # [N_va, ctx_w, D]
        past_a_np = va_acts[:, 3 - ctx_w : 2, :] if ctx_w >= 2 else None
        fut_a_np = va_acts[:, 2 : 2 + H_eval, :]
        tgt_z = z_va[:, 3 : 3 + H_eval, :]  # [N_va, H_eval, D]

        with torch.inference_mode():
            ct = torch.from_numpy(ctx_np).to("cuda", dtype=torch.float32)
            fa = torch.from_numpy(fut_a_np).to("cuda", dtype=torch.float32)
            if isinstance(model, ModularJEPAWorldModel):
                pa = model.action_encoder(torch.from_numpy(past_a_np).to("cuda")) if past_a_np is not None else None
                fae = model.action_encoder(fa)
                pred_z_t, _ = model.predictor.predict_horizon(ct, pa, fae)
            else:
                emb_b = ct.clone()
                if past_a_np is not None:
                    pa_t = torch.from_numpy(past_a_np).to("cuda", dtype=torch.float32)
                    act_b = torch.cat([pa_t, fa[:, :1]], dim=1)
                else:
                    emb_b = ct[:, -1:, :]
                    act_b = fa[:, :1]
                ps = []
                for k in range(H_eval):
                    ae = model.action_encoder(act_b)
                    nxt = model.predict(emb_b[:, -3:], ae[:, -3:])[:, -1:]
                    ps.append(nxt)
                    if k < H_eval - 1:
                        emb_b = torch.cat([emb_b, nxt], dim=1)
                        act_b = torch.cat([act_b, fa[:, k + 1 : k + 2]], dim=1)
                pred_z_t = torch.cat(ps, dim=1)
            pred_z = pred_z_t.float().cpu().numpy()

        step_nmse = np.mean((pred_z - tgt_z) ** 2, axis=(0, 2)) / z_var  # [H_eval]
        phys_curves: dict[str, np.ndarray] = {}
        for p_name, (ridge_m, y_sc) in fitted_ridge.items():
            gt_p = pr_va[p_name][:, 3 : 3 + H_eval, :]
            step_p_err = []
            for k in range(H_eval):
                zk_s = x_scaler.transform(pred_z[:, k, :])
                pk_hat = ridge_m.predict(zk_s)
                pk_gt = y_sc.transform(gt_p[:, k, :].reshape(N_va, -1))
                step_p_err.append(float(np.mean((pk_hat - pk_gt) ** 2)))
            phys_curves[p_name] = np.array(step_p_err, dtype=np.float64)
        return step_nmse, phys_curves

    nmse_w1, phys_w1 = _rollout_eval(ctx_w=1)
    nmse_w2, phys_w2 = _rollout_eval(ctx_w=2)
    nmse_w3, phys_w3 = _rollout_eval(ctx_w=3)

    raw_steps = np.arange(1, H_eval + 1, dtype=np.float64) * 5.0
    slope_w1 = float(np.polyfit(raw_steps, nmse_w1, 1)[0])
    slope_w2 = float(np.polyfit(raw_steps, nmse_w2, 1)[0])
    slope_w3 = float(np.polyfit(raw_steps, nmse_w3, 1)[0])
    mean_phys_w1 = float(np.mean([np.mean(v) for v in phys_w1.values()])) if phys_w1 else 0.0
    mean_phys_w2 = float(np.mean([np.mean(v) for v in phys_w2.values()])) if phys_w2 else 0.0
    mean_phys_w3 = float(np.mean([np.mean(v) for v in phys_w3.values()])) if phys_w3 else 0.0

    # Control-asymmetry Jacobian diagnostic for slot models
    jacobian_diag: dict[str, Any] = {}
    if isinstance(model, ModularJEPAWorldModel) and model.num_slots > 1 and hasattr(model.predictor, "asymmetric_routing"):
        ct0 = torch.from_numpy(z_va[:8, 2:3, :]).to("cuda", dtype=torch.float32)
        act0 = torch.zeros(8, 5, int(cfg["block_act_dim"]), device="cuda", requires_grad=True)
        ae0 = model.action_encoder(act0)
        p_zero_gate, _ = model.predictor.predict_horizon(ct0, None, ae0, force_zero_contact_gate=True)
        p_slots_zg = p_zero_gate.reshape(8, 5, model.num_slots, model.slot_dim)
        g_obj_zg = torch.autograd.grad(p_slots_zg[:, :, 1:, :].sum(), act0, retain_graph=True)[0]
        g_act_zg = torch.autograd.grad(p_slots_zg[:, :, 0, :].sum(), act0, retain_graph=False)[0]

        act1 = torch.randn(8, 5, int(cfg["block_act_dim"]), device="cuda", requires_grad=True) * 0.5
        ae1 = model.action_encoder(act1)
        p_live, aux_live = model.predictor.predict_horizon(ct0, None, ae1, force_zero_contact_gate=False)
        p_slots_lv = p_live.reshape(8, 5, model.num_slots, model.slot_dim)
        g_obj_lv = torch.autograd.grad(p_slots_lv[:, :, 1:, :].sum(), act1, retain_graph=True)[0]
        g_act_lv = torch.autograd.grad(p_slots_lv[:, :, 0, :].sum(), act1, retain_graph=False)[0]
        jacobian_diag = {
            "zero_gate_passive_grad_norm": float(g_obj_zg.norm().item()),
            "zero_gate_actuated_grad_norm": float(g_act_zg.norm().item()),
            "live_passive_to_actuated_grad_ratio": round(
                float(g_obj_lv.norm().item()) / max(1e-8, float(g_act_lv.norm().item())), 4
            ),
            "mean_contact_gate_activation": round(float(aux_live["contact_gates"].mean().item()), 4),
            "live_exact_zero_gate_frac": round(float((aux_live["contact_gates"] == 0.0).float().mean().item()), 4),
        }

    return {
        "probes": probe_results,
        "open_loop": {
            "horizon_env_steps": raw_steps.tolist(),
            "latent_nmse_w1": [round(float(x), 5) for x in nmse_w1],
            "latent_nmse_w2": [round(float(x), 5) for x in nmse_w2],
            "latent_nmse_w3": [round(float(x), 5) for x in nmse_w3],
            "mean_latent_nmse_w1": round(float(np.mean(nmse_w1)), 5),
            "mean_latent_nmse_w2": round(float(np.mean(nmse_w2)), 5),
            "mean_latent_nmse_w3": round(float(np.mean(nmse_w3)), 5),
            "slope_gamma_w1_per_step": round(slope_w1, 6),
            "slope_gamma_w2_per_step": round(slope_w2, 6),
            "slope_gamma_w3_per_step": round(slope_w3, 6),
            "physical_rollout_nmse_w1": round(mean_phys_w1, 5),
            "physical_rollout_nmse_w2": round(mean_phys_w2, 5),
            "physical_rollout_nmse_w3": round(mean_phys_w3, 5),
            "velocity_context_rel_gain_pct": round(
                100.0 * (mean_phys_w1 - mean_phys_w2) / max(1e-8, mean_phys_w1), 2
            ),
        },
        "control_asymmetry_diag": jacobian_diag,
        "slot_centroid_spread": (
            round(float(np.std(np.concatenate(mu_va, axis=0), axis=0).mean()), 4) if mu_va else None
        ),
    }


@torch.inference_mode()
def eval_robustness(model: nn.Module, cfg: dict[str, Any], store_dir: Path) -> dict[str, float]:
    """Measure normalized latent drift under R003 render offset (+6 RGB + 1px shift) and corner distractor."""
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    with PreadClipSampler(store_dir, split="val") as va_samp:
        frames = np.concatenate([va_samp.read_episode_clip(i, 0, 8) for i in range(min(16, va_samp.n_eps))], axis=0)

    x_clean_255 = torch.from_numpy(frames).to("cuda").permute(0, 3, 1, 2).float()
    # 1. R003 simulator render offset (+6 RGB + 1px roll)
    x_render_255 = torch.roll((x_clean_255 + 6.0).clamp(0.0, 255.0), shifts=(1, 1), dims=(2, 3))
    # 2. Static corner visual distractor patch (12% corner square)
    x_dist_255 = x_clean_255.clone()
    csz = max(8, x_dist_255.size(-1) // 8)
    x_dist_255[:, 0, :csz, :csz] = 240.0
    x_dist_255[:, 1, :csz, :csz] = 30.0
    x_dist_255[:, 2, :csz, :csz] = 200.0

    def _enc(x255: torch.Tensor) -> torch.Tensor:
        xn = (x255 / 255.0 - mean) / std
        if isinstance(model, ModularJEPAWorldModel):
            return model.encode_frames(xn)[0].float()
        return model.encode({"pixels": xn.unsqueeze(0)})["emb"].squeeze(0).float()

    z0 = _enc(x_clean_255)
    z_ren = _enc(x_render_255)
    z_dis = _enc(x_dist_255)

    # Normalize by RMS pairwise distance across distinct states so metric is scale-free
    gen_r = torch.Generator(device=z0.device).manual_seed(0)
    perm = torch.randperm(z0.size(0), device=z0.device, generator=gen_r)
    ref_dist = torch.linalg.norm(z0 - z0[perm], dim=-1).mean().item() + 1e-8
    drift_render = torch.linalg.norm(z_ren - z0, dim=-1).mean().item() / ref_dist
    drift_distractor = torch.linalg.norm(z_dis - z0, dim=-1).mean().item() / ref_dist
    return {
        "normalized_render_offset_drift": round(drift_render, 4),
        "normalized_corner_distractor_drift": round(drift_distractor, 4),
    }


def _open_eval_dataset(task: str, swm, columns: list[str], task_callables):
    """Open HDF5 evaluation dataset with strict PageCacheSafeIndexedFile backing."""
    from stable_worldmodel.data.dataset import Dataset

    if task in ("reacher", "cube"):
        idx_path = LEWM_REPRO_ROOT / f"data/{task}.index.json"
        if idx_path.exists():
            backing = PageCacheSafeIndexedFile(idx_path, max_cached=4)
            h5_f = h5py.File(backing, "r", rdcc_nbytes=32 * (1 << 20))
        elif os.environ.get("CARP_USE_BLOCKS") == "1":
            idx_p = stage_task_blocks_if_needed(task)
            backing = PageCacheSafeIndexedFile(idx_p, max_cached=4)
            h5_f = h5py.File(backing, "r", rdcc_nbytes=32 * (1 << 20))
        else:
            h5_path = stage_task_h5_if_needed(task)
            backing = None
            h5_f = h5py.File(h5_path, "r", rdcc_nbytes=32 * (1 << 20))
    elif task == "pusht":
        idx_path = stage_pusht_blocks_if_needed()
        backing = PageCacheSafeIndexedFile(idx_path, max_cached=4)
        h5_f = h5py.File(backing, "r", rdcc_nbytes=32 * (1 << 20))
    elif task == "tworoom":
        h5_path = stage_tworoom_h5_if_needed()
        backing = None
        h5_f = h5py.File(h5_path, "r", rdcc_nbytes=32 * (1 << 20))
    else:
        raise ValueError(task)

    class BoundedEvalDataset(swm.data.HDF5Dataset):
        def __init__(self):
            self.backing = backing
            self.h5_file = h5_f
            required = {"pixels", "action", "seed", "ep_idx", "episode_idx", "step_idx", *columns}
            for _, parameters in task_callables:
                required.update(
                    value.removeprefix("goal_") for value in parameters.values() if isinstance(value, str)
                )
            self._keys = [name for name in self.h5_file if name in required or name.startswith("variation.")]
            self._cache = {key: self.h5_file[key][:] for key in columns}
            Dataset.__init__(self, self.h5_file["ep_len"][:], self.h5_file["ep_offset"][:])

        def close(self):
            self.h5_file.close()
            if self.backing is not None:
                self.backing.close()
            elif task == "tworoom":
                drop_file_page_cache(stage_tworoom_h5_if_needed())

    return BoundedEvalDataset()


def _round_states(seed: int, total: int, first: int, rounds: int, samples: int, iterations: int, action_dim: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    states = []
    for _ in range(rounds):
        for env in range(total):
            if env == first:
                states.append(gen.get_state())
            for _ in range(iterations):
                torch.randn(1, samples, 5, action_dim, device="cuda", generator=gen)
    return iter(states)


def run_cem_batch_worker(args: argparse.Namespace) -> None:
    """Isolated worker executing at most `batch_end - batch_start <= 8` environments cleanly."""
    guard = MemoryGuard(max_rss_gib=3.4, min_avail_gib=1.8, name=f"cem-{args.task}")
    install_clean_signal_handlers(guard)

    with guard:
        torch.set_num_threads(2)
        torch.manual_seed(args.seed)
        sys.path.insert(0, str(LEWM_REPRO_ROOT / "upstream/swm-release"))
        sys.path.insert(0, str(LEWM_REPRO_ROOT))
        from torchvision.transforms import v2
        import stable_worldmodel as swm
        from evaluate import CandidateImageViews, sample_starts

        _, environment, columns, env_kwargs, task_callables = TASKS[args.task]
        dataset = _open_eval_dataset(args.task, swm, columns, task_callables)
        try:
            rows, episodes, steps = sample_starts(dataset, args.goal_offset, args.episodes, args.seed)
            total_eps = len(rows)
            if args.batch_start is not None:
                sl = slice(args.batch_start, args.batch_end)
                rows, episodes, steps = rows[sl], episodes[sl], steps[sl]

            # Record Cube non-trivial initial error (> 4 cm) for stratified analysis
            nontrivial_flags = None
            if args.task == "cube":
                init_pos = dataset.h5_file["privileged_block_0_pos"][rows]
                goal_pos = dataset.h5_file["privileged_block_0_pos"][rows + args.goal_offset - 1]
                init_err = np.linalg.norm(init_pos - goal_pos, axis=-1)
                nontrivial_flags = (init_err > 0.04).tolist()

            process = {}
            for key in columns:
                vals = dataset.get_col_data(key)
                sc = StandardScaler().fit(vals[~np.isnan(vals).any(axis=1)])
                process[key] = sc
                if key != "action":
                    process["goal_" + key] = sc

            model, cfg = load_any_world_model(args.checkpoint, "cuda")
            img_sz = int(cfg.get("image_size", 224))
            act_block_dim = int(cfg["block_act_dim"])

            transform = v2.Compose([
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                v2.Resize(size=img_sz),
            ])

            plan_cfg = swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5)
            solver_cls = swm.solver.CEMSolver
            if args.batch_start is not None:
                rng_states = _round_states(
                    args.seed,
                    total_eps,
                    args.batch_start,
                    (args.budget + 24) // 25,
                    args.samples,
                    args.cem_iterations,
                    act_block_dim,
                )

                class BatchSeededCEM(swm.solver.CEMSolver):
                    def solve(self, *p, **kw):
                        self.torch_gen.set_state(next(rng_states))
                        return super().solve(*p, **kw)

                solver_cls = BatchSeededCEM

            cost_model = model if isinstance(model, ModularJEPAWorldModel) else CandidateImageViews(model)
            solver = solver_cls(
                model=cost_model,
                batch_size=1,
                n_steps=args.cem_iterations,
                topk=args.elites,
                num_samples=args.samples,
                device="cuda",
                seed=args.seed,
            )
            policy = swm.policy.WorldModelPolicy(
                solver=solver,
                config=plan_cfg,
                process=process,
                transform={"pixels": transform, "goal": transform},
            )

            class CleanEvalWorld(swm.World):
                def reset(self, seed=None, options=None):
                    if isinstance(seed, np.ndarray):
                        seed = [int(np.asarray(v).item()) for v in seed]
                    return super().reset(seed=seed, options=options)

            ctx_hist = int(args.history_size) if args.history_size is not None else int(cfg.get("context_frames", 1))
            fskip = int(args.frame_skip) if args.frame_skip is not None else 1
            world = CleanEvalWorld(
                env_name=environment,
                num_envs=len(episodes),
                max_episode_steps=2 * args.budget,
                image_shape=(224, 224),
                history_size=ctx_hist,
                frame_skip=fskip,
                **env_kwargs,
            )
            world.set_policy(policy)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            metrics = world.evaluate_from_dataset(
                dataset=dataset,
                start_steps=steps.tolist(),
                goal_offset_steps=args.goal_offset,
                eval_budget=args.budget,
                episodes_idx=episodes.tolist(),
                callables=[
                    {
                        "method": method,
                        "args": {
                            k: {"value": v, "in_dataset": isinstance(v, str)}
                            for k, v in params.items()
                        },
                    }
                    for method, params in task_callables
                ],
                save_video=False,
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            outcomes = np.asarray(metrics["episode_successes"], dtype=bool)
            try:
                world.envs.close()
            except Exception:
                pass

            ep_records = []
            for idx_e, (r, ep, st, ok) in enumerate(zip(rows, episodes, steps, outcomes, strict=True)):
                rec = {"row": int(r), "episode": int(ep), "step": int(st), "success": bool(ok)}
                if nontrivial_flags is not None:
                    rec["nontrivial"] = bool(nontrivial_flags[idx_e])
                ep_records.append(rec)

            snap = guard.check("post-cem", trim=True)
            out_data = {
                "task": args.task,
                "arch": cfg["arch"],
                "seed": args.seed,
                "batch_start": args.batch_start,
                "n_evaluated": len(outcomes),
                "n_success": int(outcomes.sum()),
                "success_rate": round(100.0 * int(outcomes.sum()) / max(1, len(outcomes)), 2),
                "eval_seconds": round(elapsed, 2),
                "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1 << 20), 2),
                "peak_rss_mib": round(snap.hwm_mib, 1),
                "episodes": ep_records,
            }
            if nontrivial_flags is not None:
                nt_eps = [e for e in ep_records if e["nontrivial"]]
                out_data["n_nontrivial"] = len(nt_eps)
                out_data["n_nontrivial_success"] = sum(e["success"] for e in nt_eps)
                out_data["nontrivial_success_rate"] = round(
                    100.0 * out_data["n_nontrivial_success"] / max(1, len(nt_eps)), 2
                )

            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(out_data, indent=2) + "\n", encoding="utf-8")
        finally:
            dataset.close()
            trim_process_memory(empty_cuda=True)


def evaluate_closed_loop_cem_safe(args: argparse.Namespace) -> dict[str, Any]:
    """Run CEM closed-loop evaluation in bounded-RAM subprocess batches (`<= 8` envs for 3D MuJoCo)."""
    batch_sz = 8 if args.task in ("cube", "reacher") else min(25, args.episodes)
    tmp_dir = args.output.parent / f"_tmp_batches_{args.output.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    try:
        for b0 in range(0, args.episodes, batch_sz):
            b1 = min(b0 + batch_sz, args.episodes)
            part_file = tmp_dir / f"{b0:03d}_{b1:03d}.json"
            if not part_file.exists():
                cmd = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "cem-worker",
                    args.task,
                    "--checkpoint",
                    str(args.checkpoint),
                    "--episodes",
                    str(args.episodes),
                    "--seed",
                    str(args.seed),
                    "--samples",
                    str(args.samples),
                    "--elites",
                    str(args.elites),
                    "--cem-iterations",
                    str(args.cem_iterations),
                    "--budget",
                    str(args.budget),
                    "--goal-offset",
                    str(args.goal_offset),
                    "--batch-start",
                    str(b0),
                    "--batch-end",
                    str(b1),
                    "--output",
                    str(part_file),
                ]
                subprocess.run(cmd, check=True)
            parts.append(json.loads(part_file.read_text(encoding="utf-8")))

        all_eps = [e for p in parts for e in p["episodes"]]
        n_ok = sum(e["success"] for e in all_eps)
        merged: dict[str, Any] = {
            "task": args.task,
            "arch": parts[0]["arch"],
            "seed": args.seed,
            "checkpoint_sha256": hashlib.file_digest((Path(args.checkpoint) / "weights.pt").open("rb"), "sha256").hexdigest(),
            "n_evaluated": len(all_eps),
            "n_success": n_ok,
            "success_rate": round(100.0 * n_ok / max(1, len(all_eps)), 2),
            "eval_seconds": round(sum(p["eval_seconds"] for p in parts), 2),
            "peak_vram_mib": max(p["peak_vram_mib"] for p in parts),
            "peak_rss_mib": max(p["peak_rss_mib"] for p in parts),
            "episodes": all_eps,
        }
        if args.task == "cube":
            nt = [e for e in all_eps if e.get("nontrivial", False)]
            merged["n_nontrivial"] = len(nt)
            merged["n_nontrivial_success"] = sum(e["success"] for e in nt)
            merged["nontrivial_success_rate"] = round(
                100.0 * merged["n_nontrivial_success"] / max(1, len(nt)), 2
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
        print(
            f"[cem] {args.task} | {merged['arch']} | seed={args.seed} -> "
            f"{n_ok}/{len(all_eps)} ({merged['success_rate']}%) in {merged['eval_seconds']}s "
            f"(peak RSS={merged['peak_rss_mib']}MiB, VRAM={merged['peak_vram_mib']}MiB)",
            flush=True,
        )
        return merged
    finally:
        for f in tmp_dir.glob("*.json"):
            f.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass


def run_full_offline_metrics(args: argparse.Namespace) -> dict[str, Any]:
    """Run Suites 1-4 (Efficiency, Open-Loop 50-Step Curve, Physical Probes, Nuisance Drift)."""
    guard = MemoryGuard(max_rss_gib=3.2, min_avail_gib=2.0, name=f"metrics-{args.task}")
    install_clean_signal_handlers(guard)
    with guard:
        model, cfg = load_any_world_model(args.checkpoint, "cuda")
        img_sz = int(cfg.get("image_size", 224))
        store_dir = build_disjoint_clip_store(
            task=args.task,
            store_dir=args.cache_dir,
            n_train_eps=args.train_episodes,
            n_val_eps=args.val_episodes,
            n_frames_ep=args.frames_per_ep,
            image_size=img_sz,
        )
        eff = benchmark_efficiency(model, cfg)
        probes_ol = eval_probes_and_open_loop(model, cfg, store_dir)
        rob = eval_robustness(model, cfg, store_dir)
        snap = guard.check("done-offline", trim=True)

        report = {
            "task": args.task,
            "arch": cfg["arch"],
            "checkpoint": str(args.checkpoint),
            "efficiency": eff,
            **probes_ol,
            "robustness": rob,
            "memory_post_eval": {
                "rss_mib": round(snap.rss_mib, 1),
                "page_cache_mib": round(snap.page_cache_mib, 1),
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"[offline-eval] {args.task} | {cfg['arch']} | dyn={eff['dynamics_30iter_ms']}ms | "
            f"OL_nmse={report['open_loop']['mean_latent_nmse_w1']} (slope={report['open_loop']['slope_gamma_w1_per_step']}) | "
            f"vel_gain={report['open_loop']['velocity_context_rel_gain_pct']}% | "
            f"render_drift={rob['normalized_render_offset_drift']}",
            flush=True,
        )
        return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_off = sub.add_parser("offline")
    p_off.add_argument("task", choices=TASKS)
    p_off.add_argument("--checkpoint", type=Path, required=True)
    p_off.add_argument("--cache-dir", type=Path, default=THIS_DIR / "cache")
    p_off.add_argument("--train-episodes", type=int, default=360)
    p_off.add_argument("--val-episodes", type=int, default=60)
    p_off.add_argument("--frames-per-ep", type=int, default=24)
    p_off.add_argument("--output", type=Path, required=True)

    for cname in ("cem", "cem-worker"):
        pc = sub.add_parser(cname)
        pc.add_argument("task", choices=TASKS)
        pc.add_argument("--checkpoint", type=Path, required=True)
        pc.add_argument("--output", type=Path, required=True)
        pc.add_argument("--episodes", type=int, default=50)
        pc.add_argument("--seed", type=int, default=42)
        pc.add_argument("--samples", type=int, default=300)
        pc.add_argument("--elites", type=int, default=30)
        pc.add_argument("--cem-iterations", type=int, default=30)
        pc.add_argument("--budget", type=int, default=50)
        pc.add_argument("--goal-offset", type=int, default=25)
        pc.add_argument("--batch-start", type=int, default=None)
        pc.add_argument("--batch-end", type=int, default=None)
        pc.add_argument("--history-size", type=int, default=None)
        pc.add_argument("--frame-skip", type=int, default=None)

    args = p.parse_args()
    if args.cmd == "offline":
        run_full_offline_metrics(args)
    elif args.cmd == "cem":
        evaluate_closed_loop_cem_safe(args)
    elif args.cmd == "cem-worker":
        run_cem_batch_worker(args)


if __name__ == "__main__":
    main()
