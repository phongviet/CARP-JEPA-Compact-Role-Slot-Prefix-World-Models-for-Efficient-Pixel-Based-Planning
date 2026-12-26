"""Unified Modular JEPA World Model Compatible with Unchanged `CEMSolver`.

Supports all 5 architectural variants (`lewm_baseline`, `fast_lewm`,
`typed_slot_jepa`, `delta_prefix_jepa`, `carp_jepa`) under a single clean JSON
config + `weights_only=True` state_dict serialization format.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .bottleneck import RegisterViTEncoder, CLSProjectorHead, TypedSlotBottleneck
from .predictors import (
    ActionEmbedder,
    SequentialARPredictor,
    FastPrefixPredictor,
    DeltaPrefixPredictor,
    CARPPredictor,
)

ARCHITECTURES = (
    "lewm_baseline",
    "fast_lewm",
    "typed_slot_jepa",
    "delta_prefix_jepa",
    "carp_jepa",
)


class ModularJEPAWorldModel(nn.Module):
    """Drop-in JEPA world model implementing `encode`, `rollout`, `criterion`, and `get_cost`."""

    def __init__(
        self,
        encoder: RegisterViTEncoder,
        bottleneck: nn.Module,
        action_encoder: ActionEmbedder,
        predictor: nn.Module,
        arch_name: str,
        num_slots: int = 1,
        slot_dim: int = 192,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.bottleneck = bottleneck
        self.action_encoder = action_encoder
        self.predictor = predictor
        self.arch_name = arch_name
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.embed_dim = num_slots * slot_dim

    def encode_frames(
        self, pixels: torch.Tensor, return_aux: bool = False
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Encode `[M, 3, H, W]` normalized float images into `[M, embed_dim]`."""
        cls_tok, patch_toks = self.encoder.forward_features(pixels.float())
        if isinstance(self.bottleneck, TypedSlotBottleneck):
            emb, aux = self.bottleneck(patch_toks)
            return emb, (aux if return_aux else {})
        emb = self.bottleneck(cls_tok)
        return emb, {}

    def encode(self, info: dict[str, Any]) -> dict[str, Any]:
        """LeWM-compatible `encode(info)` over `pixels [B, T, 3, H, W]`."""
        pixels = info["pixels"]
        b, t = pixels.shape[:2]
        flat_px = rearrange(pixels, "b t c h w -> (b t) c h w")
        emb, aux = self.encode_frames(flat_px, return_aux=info.get("return_aux", False))
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b, t=t)
        if aux:
            info["slot_aux"] = aux
        if "action" in info and info["action"] is not None:
            info["act_emb"] = self.action_encoder(info["action"])
        return info

    def rollout(
        self,
        info: dict[str, Any],
        action_sequence: torch.Tensor,
        history_size: int = 3,
    ) -> dict[str, Any]:
        """Roll out candidate action trajectories `action_sequence [B, S, T_act, act_dim]`.

        Handles both `H_obs = 1` (standard release CEM evaluator, `T_act = 5` future steps)
        and `H_obs > 1` (`T_act = (H_obs - 1) + H_fut`, e.g. 2 past + 5 future actions).
        Encodes shared candidate images (`[:, 0]`) once and expands across `S` candidates.
        """
        del history_size  # predictor internally uses available context up to its window
        pixels = info["pixels"]
        H_obs = pixels.size(2)
        B, S, T_act, _ = action_sequence.shape
        max_h = int(getattr(self.predictor, "max_horizon", 5))
        if H_obs > 1 and T_act == max_h:
            n_past_act = 0
            H_fut = T_act
        else:
            n_past_act = H_obs - 1
            H_fut = T_act - n_past_act
        if H_fut <= 0:
            raise ValueError(f"Expected T_act ({T_act}) > H_obs - 1 ({n_past_act})")

        # Encode initial observation window once across the S shared CEM candidates
        init_px = pixels[:, 0]  # [B, H_obs, 3, H, W]
        init_emb = self.encode({"pixels": init_px})["emb"]  # [B, H_obs, D]
        ctx_emb = init_emb.unsqueeze(1).expand(B, S, H_obs, -1).reshape(B * S, H_obs, -1)

        flat_act = action_sequence.reshape(B * S, T_act, -1)
        all_act_emb = self.action_encoder(flat_act)  # [BS, T_act, D_a]
        past_act_emb = all_act_emb[:, :n_past_act, :] if n_past_act > 0 else None
        fut_act_emb = all_act_emb[:, n_past_act:, :]  # [BS, H_fut, D_a]

        pred_fut, _ = self.predictor.predict_horizon(ctx_emb, past_act_emb, fut_act_emb)
        full_traj = torch.cat([ctx_emb, pred_fut], dim=1)  # [BS, H_obs + H_fut, D]
        info["predicted_emb"] = rearrange(full_traj, "(b s) t d -> b s t d", b=B, s=S)
        return info

    def criterion(self, info_dict: dict[str, Any]) -> torch.Tensor:
        """Unchanged LeWM terminal Euclidean goal-matching cost `[B, S]`."""
        pred_emb = info_dict["predicted_emb"]  # [B, S, T_tot, D]
        goal_emb = info_dict["goal_emb"]       # [B, 1, D] or [B, S, 1, D]
        if goal_emb.ndim == 3:
            g_last = goal_emb[:, -1:, :].unsqueeze(1)  # [B, 1, 1, D]
        else:
            g_last = goal_emb[..., -1:, :]
        p_last = pred_emb[..., -1:, :]
        return F.mse_loss(p_last, g_last.expand_as(p_last).detach(), reduction="none").sum(dim=(-2, -1))

    def get_cost(self, info_dict: dict[str, Any], action_candidates: torch.Tensor) -> torch.Tensor:
        """Compute CEM cost `[B, S]` for `action_candidates [B, S, H, act_dim]`."""
        device = action_candidates.device
        # Transfer only the unique candidate-0 slice to GPU and expand as zero-copy view
        px = info_dict["pixels"][:, :1].to(device).expand_as(info_dict["pixels"])
        gl = info_dict["goal"][:, :1].to(device)
        work = {"pixels": px}
        goal_out = self.encode({"pixels": gl[:, 0]})
        work["goal_emb"] = goal_out["emb"]  # [B, T_g, D]
        work = self.rollout(work, action_candidates)
        return self.criterion(work)


def build_world_model(config: dict[str, Any], pretrained_vit_sd: Optional[dict[str, torch.Tensor]] = None) -> ModularJEPAWorldModel:
    """Instantiate any of the 5 benchmarked architectures from a clean JSON-serializable dict."""
    arch = config["arch"]
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture '{arch}', expected one of {ARCHITECTURES}")

    img_size = int(config.get("image_size", 224))
    patch_size = int(config.get("patch_size", 14))
    vit_layers = int(config.get("vit_layers", 12))
    freeze_layers = int(config.get("freeze_layers", 0))
    act_dim = int(config["block_act_dim"])
    embed_dim = int(config.get("embed_dim", 192))
    compact_scratch = bool(config.get("compact_scratch", False))

    uses_slots = arch in ("typed_slot_jepa", "carp_jepa")
    num_registers = int(config.get("num_registers", 2 if uses_slots else 0))
    register_inject_layer = int(config.get("register_inject_layer", freeze_layers))
    num_slots = int(config.get("num_slots", 2 if uses_slots else 1))
    slot_dim = embed_dim // num_slots

    encoder = RegisterViTEncoder(
        image_size=img_size,
        patch_size=patch_size,
        hidden_size=192,
        num_layers=vit_layers,
        num_heads=3,
        intermediate_size=768,
        num_registers=num_registers,
        freeze_layers=freeze_layers,
        register_inject_layer=register_inject_layer,
    )
    if pretrained_vit_sd is not None:
        encoder.load_pretrained_vit(pretrained_vit_sd)

    if uses_slots:
        grid_size = img_size // patch_size
        bottleneck: nn.Module = TypedSlotBottleneck(
            in_dim=192,
            num_slots=num_slots,
            slot_dim=slot_dim,
            grid_size=grid_size,
            norm_type=str(config.get("bottleneck_norm", "bn")),
            spatial_pe=str(config.get("spatial_pe", "none")),
            use_dustbin=bool(config.get("use_dustbin", True)),
            use_spatial_moments=bool(config.get("use_spatial_moments", True)),
        )
    else:
        bn_mode = str(config.get("bottleneck_norm", "bn"))
        bottleneck = CLSProjectorHead(
            in_dim=192,
            out_dim=embed_dim,
            hidden_dim=1024 if compact_scratch else 2048,
            use_batchnorm=bool(config.get("use_batchnorm", bn_mode == "bn")),
        )

    action_encoder = ActionEmbedder(act_dim=act_dim, emb_dim=192)
    ctx_frames = int(config.get("context_frames", 1))

    if arch in ("lewm_baseline", "typed_slot_jepa"):
        predictor: nn.Module = SequentialARPredictor(
            embed_dim=embed_dim,
            num_frames=3,
            depth=4 if compact_scratch else int(config.get("ar_depth", 6)),
            heads=8 if compact_scratch else int(config.get("ar_heads", 16)),
            dim_head=32 if compact_scratch else int(config.get("ar_dim_head", 64)),
            mlp_dim=768 if compact_scratch else int(config.get("ar_mlp_dim", 2048)),
            proj_hidden_dim=768 if compact_scratch else 2048,
            dropout=float(config.get("dropout", 0.1)),
        )
    elif arch == "fast_lewm":
        predictor = FastPrefixPredictor(
            embed_dim=embed_dim,
            max_horizon=int(config.get("max_horizon", 5)),
            prefix_depth=3,
            prefix_heads=6,
            pred_depth=4 if compact_scratch else 6,
            mlp_hidden=768 if compact_scratch else int(config.get("fast_mlp_hidden", 1536)),
            dropout=float(config.get("dropout", 0.1)),
        )
    elif arch == "delta_prefix_jepa":
        predictor = DeltaPrefixPredictor(
            embed_dim=embed_dim,
            max_horizon=int(config.get("max_horizon", 5)),
            context_frames=ctx_frames,
            prefix_depth=2,
            delta_depth=2,
            dropout=float(config.get("dropout", 0.05)),
        )
    elif arch == "carp_jepa":
        predictor = CARPPredictor(
            num_slots=num_slots,
            slot_dim=slot_dim,
            act_emb_dim=192,
            max_horizon=int(config.get("max_horizon", 5)),
            context_frames=ctx_frames,
            prefix_depth=int(config.get("prefix_depth", 2)),
            interaction_depth=int(config.get("interaction_depth", 1)),
            asymmetric_routing=bool(config.get("asymmetric_routing", True)),
            hard_sigmoid_zeta=float(config.get("hard_sigmoid_zeta", 0.15)),
            use_proximity_gate=bool(config.get("use_proximity_gate", False)),
            seq_operator=str(config.get("seq_operator", "gated_delta")),
            dropout=float(config.get("dropout", 0.05)),
        )
    else:
        raise ValueError(arch)

    return ModularJEPAWorldModel(
        encoder=encoder,
        bottleneck=bottleneck,
        action_encoder=action_encoder,
        predictor=predictor,
        arch_name=arch,
        num_slots=num_slots,
        slot_dim=slot_dim,
    )


def _remap_vit_state_dict(sd: dict[str, torch.Tensor], model: nn.Module) -> dict[str, torch.Tensor]:
    """Remap ViT state_dict keys transparently between transformers 4.x and 5.x."""
    model_keys = set(model.state_dict().keys())
    if all(k in model_keys for k in sd):
        return sd
    has_v5_model = any(k.startswith("encoder.vit.layers.") for k in model_keys)
    has_v5_sd = any(k.startswith("encoder.vit.layers.") for k in sd)
    if has_v5_model == has_v5_sd:
        return sd
    v5_to_v4 = [
        (".attention.q_proj.", ".attention.attention.query."),
        (".attention.k_proj.", ".attention.attention.key."),
        (".attention.v_proj.", ".attention.attention.value."),
        (".attention.o_proj.", ".attention.output.dense."),
        (".mlp.fc1.", ".intermediate.dense."),
        (".mlp.fc2.", ".output.dense."),
    ]
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k
        if has_v5_sd and not has_v5_model and nk.startswith("encoder.vit.layers."):
            nk = "encoder.vit.encoder.layer." + nk[len("encoder.vit.layers."):]
            for a, b in v5_to_v4:
                nk = nk.replace(a, b)
        elif (not has_v5_sd) and has_v5_model and nk.startswith("encoder.vit.encoder.layer."):
            nk = "encoder.vit.layers." + nk[len("encoder.vit.encoder.layer."):]
            for a, b in v5_to_v4:
                nk = nk.replace(b, a)
        out[nk] = v
    return out


def load_world_model(ckpt_dir: Path, device: str | torch.device = "cuda") -> tuple[ModularJEPAWorldModel, dict[str, Any]]:
    """Safely load a trained `ModularJEPAWorldModel` using `weights_only=True`."""
    cfg = json.loads((ckpt_dir / "model_config.json").read_text(encoding="utf-8"))
    model = build_world_model(cfg)
    sd = torch.load(ckpt_dir / "weights.pt", map_location="cpu", weights_only=True)
    sd = _remap_vit_state_dict(sd, model)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval().requires_grad_(False), cfg
