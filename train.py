"""RAM-Safe Training Script for CARP-JEPA & Controlled Architectural Baselines.

Supports two complementary experimental tiers on a single 6 GB GTX 1660 Ti:
- Tier 1 (`--mode scratch`): 100% From-Scratch End-to-End training from random
  initialization (full ViT + Bottleneck + Predictor) at matched data/step budget.
- Tier 2 (`--mode trunk_adapt`): Shared lower perceptual ViT layers (`0..freeze_layers-1`)
  loaded from released LeWM weights, while upper ViT layers + Registers + Bottleneck +
  Predictor train from random initialization at native 224x224 resolution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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

from carp_jepa.data_pipeline import LEWM_REPRO_ROOT, PreadClipSampler, build_disjoint_clip_store
from carp_jepa.losses import ActuatedControlHead, compute_carp_losses
from carp_jepa.memory_guard import MemoryGuard, install_clean_signal_handlers, trim_process_memory
from carp_jepa.world_model import ARCHITECTURES, build_world_model


def apply_photometric_jitter(px_float_0_255: torch.Tensor, strength: float) -> torch.Tensor:
    """Mild per-image brightness/channel shift matching R003 EGL-vs-HDF5 render offset."""
    if strength <= 0.0:
        return px_float_0_255
    N = px_float_0_255.size(0)
    shift = (torch.rand(N, 3, 1, 1, device=px_float_0_255.device) * 2.0 - 1.0) * strength
    noise = torch.randn_like(px_float_0_255) * (0.3 * strength)
    return (px_float_0_255 + shift + noise).clamp(0.0, 255.0)


def extract_pretrained_vit_state_dict(task: str) -> dict[str, torch.Tensor]:
    """Load only the `encoder.*` ViT weights from released LeWM checkpoint (`weights_only=True`)."""
    ckpt_path = LEWM_REPRO_ROOT / "checkpoints" / task / "weights.pt"
    full_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    vit_sd = {k[len("encoder.") :]: v for k, v in full_sd.items() if k.startswith("encoder.")}
    del full_sd
    return vit_sd


def count_parameters(model: nn.Module) -> dict[str, int]:
    enc = sum(p.numel() for p in model.encoder.parameters())
    bot = sum(p.numel() for p in model.bottleneck.parameters())
    act = sum(p.numel() for p in model.action_encoder.parameters())
    pred = sum(p.numel() for p in model.predictor.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": enc + bot + act + pred,
        "trainable": trainable,
        "encoder": enc,
        "bottleneck": bot,
        "action_encoder": act,
        "predictor_total": act + pred,
        "predictor_core": pred,
    }


def train(args: argparse.Namespace) -> Path:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)

    guard = MemoryGuard(max_rss_gib=3.2, min_avail_gib=2.0, name=f"train-{args.task}-{args.arch}")
    install_clean_signal_handlers(guard)

    with guard:
        store_dir = build_disjoint_clip_store(
            task=args.task,
            store_dir=args.cache_dir,
            n_train_eps=args.train_episodes,
            n_val_eps=args.val_episodes,
            n_frames_ep=args.frames_per_ep,
            image_size=args.image_size,
        )
        guard.register_temp_or_data_file(store_dir / "frames.u8.bin")

        with PreadClipSampler(store_dir, split="train") as sampler:
            block_act_dim = sampler.block_act_dim
            is_scratch = args.mode == "scratch"
            vit_sd = None if is_scratch else extract_pretrained_vit_state_dict(args.task)

            model_cfg = {
                "arch": args.arch,
                "mode": args.mode,
                "task": args.task,
                "image_size": args.image_size,
                "patch_size": args.patch_size,
                "vit_layers": args.vit_layers,
                "freeze_layers": 0 if is_scratch else args.freeze_layers,
                "block_act_dim": block_act_dim,
                "embed_dim": args.embed_dim,
                "num_slots": args.num_slots if args.arch in ("typed_slot_jepa", "carp_jepa") else 1,
                "num_registers": int(args.num_registers) if args.num_registers is not None else (2 if args.arch in ("typed_slot_jepa", "carp_jepa") else 0),
                "register_inject_layer": 0 if is_scratch else args.freeze_layers,
                "max_horizon": args.horizon,
                "context_frames": args.context_frames,
                "bottleneck_norm": args.bottleneck_norm,
                "spatial_pe": args.spatial_pe,
                "use_dustbin": not args.no_dustbin,
                "use_spatial_moments": not args.no_spatial_moments,
                "use_proximity_gate": bool(args.proximity_gate),
                "seq_operator": args.seq_operator,
                "prefix_depth": args.prefix_depth,
                "interaction_depth": args.interaction_depth,
                "asymmetric_routing": not args.symmetric_actions,
                "hard_sigmoid_zeta": args.hard_sigmoid_zeta,
                "compact_scratch": is_scratch and args.compact_scratch,
                "dropout": args.dropout,
            }

            model = build_world_model(model_cfg, pretrained_vit_sd=vit_sd).to("cuda")
            del vit_sd
            trim_process_memory(empty_cuda=True)
            model.train()

            pcounts = count_parameters(model)
            print(
                f"[init] {args.task} | {args.arch} ({args.mode}) | params={pcounts['total']:,} "
                f"(pred={pcounts['predictor_total']:,}, trainable={pcounts['trainable']:,})",
                flush=True,
            )

            # Optional actuated-slot control grounding head (opt-in ablation only; 0.0 by default for all archs)
            use_act_head = bool(args.act_grounding)
            act_in_dim = model.slot_dim if model.num_slots > 1 else model.embed_dim
            act_head = ActuatedControlHead(act_in_dim, block_act_dim).to("cuda") if use_act_head else None

            # Separate parameter groups: gentler LR on ViT, standard LR on bottleneck & predictor
            vit_params = [p for p in model.encoder.parameters() if p.requires_grad]
            head_params = [
                p for mod in (model.bottleneck, model.action_encoder, model.predictor)
                for p in mod.parameters() if p.requires_grad
            ]
            if act_head is not None:
                head_params.extend(list(act_head.parameters()))

            vit_lr_scale = 0.5 if is_scratch else 0.25
            param_groups = [{"params": head_params, "lr": args.lr}]
            if vit_params:
                param_groups.append({"params": vit_params, "lr": args.lr * vit_lr_scale})

            opt = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
            warmup_steps = max(20, int(0.08 * args.steps))

            def lr_lambda(step_idx: int) -> float:
                if step_idx < warmup_steps:
                    return float(step_idx + 1) / float(warmup_steps)
                prog = float(step_idx - warmup_steps) / float(max(1, args.steps - warmup_steps))
                return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))

            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
            scaler_amp = torch.amp.GradScaler("cuda")

            mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

            w_ctx = max(1, int(args.context_frames))
            T_clip = max(2, w_ctx) + args.horizon  # W=1 -> 7 frames (legacy), W=3 -> 8 frames
            all_trainable = vit_params + head_params

            t0 = time.perf_counter()
            history_log = []
            for step in range(1, args.steps + 1):
                px_u8, act_np = sampler.sample_batch(args.batch_size, T_clip, rng)
                B = px_u8.shape[0]
                px_dev = torch.from_numpy(px_u8).to("cuda", non_blocking=False)
                px_flat = px_dev.reshape(B * T_clip, args.image_size, args.image_size, 3).permute(0, 3, 1, 2).float()
                px_flat = apply_photometric_jitter(px_flat, args.jitter)
                px_norm = (px_flat / 255.0 - mean) / std
                act_t = torch.from_numpy(act_np).to("cuda", dtype=torch.float32)  # [B, T_clip-1, A]

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    emb_flat, aux = model.encode_frames(px_norm, return_aux=(model.num_slots > 1))
                    emb = emb_flat.reshape(B, T_clip, -1)       # [B, 7, D]
                    act_emb = model.action_encoder(act_t)       # [B, 6, 192]

                    if not model.predictor.is_parallel_prefix:
                        # Native LeWM 1-step teacher-forced prediction across mixed context windows (W in {1, 2, 3})
                        preds_1s = []
                        tgts_1s = []
                        w_ctx = 1 if (step % 2 == 1) else 3
                        for t_end in range(1, T_clip - 1):
                            t_st = max(0, t_end + 1 - w_ctx)
                            ew = emb[:, t_st : t_end + 1, :]
                            aw = act_emb[:, t_st : t_end + 1, :]
                            p_next = model.predictor.forward_window(ew, aw)[:, -1:, :]
                            preds_1s.append(p_next)
                            tgts_1s.append(emb[:, t_end + 1 : t_end + 2, :])
                        pred_seq = torch.cat(preds_1s, dim=1)
                        target_seq = torch.cat(tgts_1s, dim=1)
                        p_aux: dict[str, torch.Tensor] = {}
                        masked_pred_seq = None
                    else:
                        if w_ctx == 1:
                            # Legacy W=1 Markov anchor
                            ctx_emb = emb[:, 1:2, :]
                            past_ae = None
                            fut_ae = act_emb[:, 1 : 1 + args.horizon, :]
                            target_seq = emb[:, 2 : 2 + args.horizon, :]
                        else:
                            # Multi-frame context window W (e.g. W=3 -> frames 0..2, actions 2..6, targets 3..7)
                            ctx_emb = emb[:, :w_ctx, :]
                            past_ae = act_emb[:, : w_ctx - 1, :]
                            fut_ae = act_emb[:, w_ctx - 1 : w_ctx - 1 + args.horizon, :]
                            target_seq = emb[:, w_ctx : w_ctx + args.horizon, :]

                        pred_seq, p_aux = model.predictor.predict_horizon(ctx_emb, past_ae, fut_ae)

                        # C-JEPA passive-slot [MASK] completion every 4th step for CARP-JEPA
                        masked_pred_seq = None
                        if (
                            args.arch == "carp_jepa"
                            and (not args.no_cjepa_mask)
                            and (step % 4 == 0)
                        ):
                            masked_pred_seq, _ = model.predictor.predict_horizon(
                                ctx_emb, past_ae, fut_ae, mask_passive_state=True
                            )

                    losses = compute_carp_losses(
                        pred_seq=pred_seq,
                        target_seq=target_seq,
                        all_emb_seq=emb,
                        num_slots=model.num_slots,
                        slot_dim=model.slot_dim,
                        sigreg_weight=args.sigreg_weight,
                        tc_alpha=0.0,
                        act_head=act_head,
                        act_seq=act_t if use_act_head else None,
                        act_weight=args.act_weight if use_act_head else 0.0,
                        contact_gates=p_aux.get("contact_gates"),
                        gate_sparsity_weight=args.gate_sparsity,
                        slot_mu=aux.get("mu"),
                        spatial_div_weight=args.spatial_div,
                        masked_pred_seq=masked_pred_seq,
                        cjepa_mask_weight=args.cjepa_mask_weight,
                    )

                opt.zero_grad(set_to_none=True)
                scaler_amp.scale(losses["loss"]).backward()
                scaler_amp.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                scaler_amp.step(opt)
                scaler_amp.update()
                sched.step()

                if step % args.log_every == 0 or step == 1 or step == args.steps:
                    snap = guard.check(tag=f"step-{step}", trim=(step % (args.log_every * 2) == 0))
                    rec = {
                        "step": step,
                        "loss": round(float(losses["loss"].item()), 5),
                        "pred": round(float(losses["pred"].item()), 5),
                        "reg": round(float(losses["reg"].item()), 5),
                        "act": round(float(losses["act"].item()), 5),
                        "gate": round(float(losses["gate"].item()), 5),
                        "mask": round(float(losses["mask"].item()), 5),
                        "rss_mib": round(snap.rss_mib, 1),
                        "page_cache_mib": round(snap.page_cache_mib, 1),
                        "vram_mib": round(snap.cuda_alloc_mib, 1),
                        "sec": round(time.perf_counter() - t0, 1),
                    }
                    history_log.append(rec)
                    print(
                        f"[{args.task}|{args.arch}|{args.mode}] {step}/{args.steps} "
                        f"loss={rec['loss']:.4f} pred={rec['pred']:.4f} reg={rec['reg']:.4f} "
                        f"act={rec['act']:.4f} gate={rec['gate']:.3f} | {snap.format_short()} ({rec['sec']}s)",
                        flush=True,
                    )

            # Calibrate exact population BatchNorm1d running statistics over 24 clean batches
            # so model.eval() has zero train/eval shift and exact B=1 == B=32 determinism!
            bn_mods = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
            if bn_mods:
                for m in bn_mods:
                    m.reset_running_stats()
                    m.momentum = None  # cumulative moving average
                    m.train()
                with torch.no_grad():
                    for _ in range(24):
                        px_c, _ = sampler.sample_batch(args.batch_size, T_clip, rng)
                        Bc = px_c.shape[0]
                        px_cf = torch.from_numpy(px_c).to("cuda").reshape(Bc * T_clip, args.image_size, args.image_size, 3).permute(0, 3, 1, 2).float()
                        px_cn = (px_cf / 255.0 - mean) / std
                        model.encode_frames(px_cn)
                for m in bn_mods:
                    m.momentum = 0.1

            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            model.eval()
            torch.save(model.state_dict(), out_dir / "weights.pt")
            # Save clean serializable model_config.json (without freeze_layers affecting eval)
            eval_cfg = dict(model_cfg)
            eval_cfg["freeze_layers"] = 0
            (out_dir / "model_config.json").write_text(json.dumps(eval_cfg, indent=2) + "\n", encoding="utf-8")
            (out_dir / "train_summary.json").write_text(
                json.dumps(
                    {
                        "config": model_cfg,
                        "param_counts": pcounts,
                        "steps": args.steps,
                        "batch_size": args.batch_size,
                        "lr": args.lr,
                        "seed": args.seed,
                        "wall_seconds": round(time.perf_counter() - t0, 2),
                        "history": history_log,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"[done] Saved {args.arch} checkpoint to {out_dir} ({time.perf_counter() - t0:.1f}s)", flush=True)
            return out_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["tworoom", "pusht", "reacher", "cube"])
    p.add_argument("arch", choices=ARCHITECTURES)
    p.add_argument("--mode", choices=["scratch", "trunk_adapt"], default="trunk_adapt")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=THIS_DIR / "cache")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--patch-size", type=int, default=14)
    p.add_argument("--vit-layers", type=int, default=12)
    p.add_argument("--freeze-layers", type=int, default=9)
    p.add_argument("--embed-dim", type=int, default=192)
    p.add_argument("--num-slots", type=int, default=2)
    p.add_argument("--num-registers", type=int, default=None)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--context-frames", type=int, default=1)
    p.add_argument("--bottleneck-norm", choices=["bn", "layernorm"], default="bn")
    p.add_argument("--spatial-pe", choices=["none", "sin2d"], default="none")
    p.add_argument("--no-dustbin", action="store_true")
    p.add_argument("--no-spatial-moments", action="store_true")
    p.add_argument("--proximity-gate", action="store_true")
    p.add_argument("--seq-operator", choices=["gated_delta", "transformer"], default="gated_delta")
    p.add_argument("--prefix-depth", type=int, default=2)
    p.add_argument("--interaction-depth", type=int, default=1)
    p.add_argument("--hard-sigmoid-zeta", type=float, default=0.15)
    p.add_argument("--train-episodes", type=int, default=360)
    p.add_argument("--val-episodes", type=int, default=60)
    p.add_argument("--frames-per-ep", type=int, default=24)
    p.add_argument("--jitter", type=float, default=2.5)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--sigreg-weight", type=float, default=0.09)
    p.add_argument("--act-weight", type=float, default=0.15)
    p.add_argument("--gate-sparsity", type=float, default=0.02)
    p.add_argument("--spatial-div", type=float, default=0.02)
    p.add_argument("--cjepa-mask-weight", type=float, default=0.25)
    p.add_argument("--compact-scratch", action="store_true")
    p.add_argument("--symmetric-actions", action="store_true")
    p.add_argument("--no-cjepa-mask", action="store_true")
    p.add_argument("--no-tc-sigreg", action="store_true")
    p.add_argument("--no-act-grounding", action="store_true")
    p.add_argument("--act-grounding", action="store_true")
    p.add_argument("--log-every", type=int, default=150)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
