"""Visual Encoder & Role-Typed Spatial-Moment Bottleneck Modules for CARP-JEPA.

Includes:
- `RegisterViTEncoder`: ViT-Tiny/14 backbone with optional learnable Nuisance Register
  tokens (Darcet et al., ICLR 2024) and configurable lower-trunk layer freezing.
- `TypedSlotBottleneck`: Single-pass competitive cross-attention over spatial patches
  with a learnable background dustbin sink (tau_bg) and differentiable 2D spatial
  moments (centroid mu_xy + spread sigma_xy), using across-batch BatchNorm1d.
- `CLSProjectorHead`: Standard global `[CLS]` projector head (`LayerNorm` by default
  to avoid BatchNorm1d small-batch instability, or `BatchNorm1d` for legacy parity).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTConfig, ViTModel


class RegisterViTEncoder(nn.Module):
    """ViT-Tiny encoder with optional Nuisance Register tokens and partial trunk freezing."""

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 14,
        hidden_size: int = 192,
        num_layers: int = 12,
        num_heads: int = 3,
        intermediate_size: int = 768,
        num_registers: int = 2,
        freeze_layers: int = 0,
        register_inject_layer: int | None = None,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_registers = num_registers
        self.freeze_layers = freeze_layers
        self.register_inject_layer = freeze_layers if register_inject_layer is None else int(register_inject_layer)

        cfg = ViTConfig(
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            intermediate_size=intermediate_size,
            image_size=image_size,
            patch_size=patch_size,
        )
        self.vit = ViTModel(cfg, add_pooling_layer=False, use_mask_token=False)

        if num_registers > 0:
            self.registers = nn.Parameter(torch.randn(1, num_registers, hidden_size) * 0.02)
        else:
            self.register_parameter("registers", None)

        self.apply_freeze_policy()

    def _vit_layers(self) -> nn.ModuleList:
        return self.vit.encoder.layer if hasattr(self.vit, "encoder") else self.vit.layers

    @staticmethod
    def _run_layer(layer: nn.Module, h: torch.Tensor) -> torch.Tensor:
        out = layer(h)
        return out[0] if isinstance(out, tuple) else out

    def apply_freeze_policy(self) -> None:
        if self.freeze_layers <= 0:
            return
        for p in self.vit.embeddings.parameters():
            p.requires_grad_(False)
        for layer in self._vit_layers()[: self.freeze_layers]:
            for p in layer.parameters():
                p.requires_grad_(False)

    def load_pretrained_vit(self, vit_state_dict: dict[str, torch.Tensor]) -> None:
        model_keys = set(self.vit.state_dict().keys())
        sd = vit_state_dict
        if not all(k in model_keys for k in sd):
            has_v5_model = any(k.startswith("layers.") for k in model_keys)
            has_v5_sd = any(k.startswith("layers.") for k in sd)
            if has_v5_model != has_v5_sd:
                v5_to_v4 = [
                    (".attention.q_proj.", ".attention.attention.query."),
                    (".attention.k_proj.", ".attention.attention.key."),
                    (".attention.v_proj.", ".attention.attention.value."),
                    (".attention.o_proj.", ".attention.output.dense."),
                    (".mlp.fc1.", ".intermediate.dense."),
                    (".mlp.fc2.", ".output.dense."),
                ]
                remapped = {}
                for k, v in sd.items():
                    nk = k
                    if has_v5_sd and not has_v5_model and nk.startswith("layers."):
                        nk = "encoder.layer." + nk[len("layers."):]
                        for a, b in v5_to_v4:
                            nk = nk.replace(a, b)
                    elif (not has_v5_sd) and has_v5_model and nk.startswith("encoder.layer."):
                        nk = "layers." + nk[len("encoder.layer."):]
                        for a, b in v5_to_v4:
                            nk = nk.replace(b, a)
                    remapped[nk] = v
                sd = remapped
        self.vit.load_state_dict(sd, strict=True)
        self.apply_freeze_policy()

    def forward_features(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `[M, 3, H, W]` images into `(cls_token [M, D], patch_tokens [M, N, D])`.

        Register tokens participate in self-attention inside the trainable ViT layers to
        absorb global illumination/render-offset artifacts, then are discarded cleanly.
        """
        M = pixels.size(0)
        inject_at = self.register_inject_layer
        layers = self._vit_layers()
        if inject_at > 0:
            if self.freeze_layers > 0:
                with torch.no_grad():
                    h = self.vit.embeddings(pixels, interpolate_pos_encoding=True)
                    for layer in layers[:inject_at]:
                        h = self._run_layer(layer, h)
                h = h.detach()
            else:
                h = self.vit.embeddings(pixels, interpolate_pos_encoding=True)
                for layer in layers[:inject_at]:
                    h = self._run_layer(layer, h)
            if self.num_registers > 0 and self.registers is not None:
                regs = self.registers.expand(M, -1, -1).to(dtype=h.dtype)
                h = torch.cat([h[:, :1], regs, h[:, 1:]], dim=1)
            for layer in layers[inject_at:]:
                h = self._run_layer(layer, h)
        else:
            h = self.vit.embeddings(pixels, interpolate_pos_encoding=True)
            if self.num_registers > 0 and self.registers is not None:
                regs = self.registers.expand(M, -1, -1).to(dtype=h.dtype)
                h = torch.cat([h[:, :1], regs, h[:, 1:]], dim=1)
            for layer in layers:
                h = self._run_layer(layer, h)

        h = self.vit.layernorm(h)
        cls_tok = h[:, 0]
        patch_toks = h[:, 1 + self.num_registers :]
        return cls_tok, patch_toks


class CLSProjectorHead(nn.Module):
    """Global `[CLS]` MLP projector using across-batch BatchNorm1d (LeWM §3.1 anti-collapse)."""

    def __init__(
        self,
        in_dim: int = 192,
        out_dim: int = 192,
        hidden_dim: int = 1024,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        norm = nn.BatchNorm1d(hidden_dim) if use_batchnorm else nn.LayerNorm(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=not use_batchnorm),
            norm,
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, cls_tok: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            return self.net(cls_tok.float())


class TypedSlotBottleneck(nn.Module):
    """Single-pass Role-Typed Competitive Cross-Attention Slot Bottleneck.

    - Fixed role-indexed queries `q_0 (actuated)` and `q_{1..K-1} (passive objects)`
      eliminate slot permutation ambiguity between `o_t` and `o_g` (zero Hungarian matching).
    - Learnable dustbin sink `dustbin_logit` absorbs uninformative static background patches.
    - Differentiable 2D spatial moments `(mu_x, mu_y, sigma_x, sigma_y)` provide linear
      sub-patch localization for small objects alongside pooled visual features.
    - Uses BatchNorm1d with population statistics calibrated after training.
    - Computed in explicit FP32 to prevent FP16 underflow on Turing GPUs.
    """

    def __init__(
        self,
        in_dim: int = 192,
        num_slots: int = 2,
        slot_dim: int = 96,
        grid_size: int = 16,
        mlp_ratio: int = 4,
        norm_type: str = "bn",
        spatial_pe: str = "none",
        use_dustbin: bool = True,
        use_spatial_moments: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.embed_dim = num_slots * slot_dim
        self.hidden = mlp_ratio * slot_dim
        self.norm_type = norm_type
        self.spatial_pe = spatial_pe
        self.use_dustbin = bool(use_dustbin)
        self.use_spatial_moments = bool(use_spatial_moments)

        self.norm_f = nn.LayerNorm(in_dim)
        # Distinct orthogonal-initialized role queries
        q_init = torch.empty(num_slots, in_dim)
        nn.init.orthogonal_(q_init)
        self.queries = nn.Parameter(q_init * 0.5)
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(10.0)))
        self.dustbin_logit = nn.Parameter(torch.tensor(0.0))

        self.to_k = nn.Linear(in_dim, in_dim, bias=False)
        self.to_v = nn.Linear(in_dim, in_dim, bias=False)

        # Vectorized per-slot projectors (1 batched kernel)
        self.w1 = nn.Parameter(torch.empty(num_slots, in_dim + 4, self.hidden))
        nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
        if norm_type == "layernorm":
            self.bn1 = None
            self.ln1 = nn.LayerNorm(self.hidden)
            self.b1 = nn.Parameter(torch.zeros(num_slots, self.hidden))
        else:
            self.bn1 = nn.BatchNorm1d(num_slots * self.hidden)
            self.ln1 = None
            self.register_parameter("b1", None)
        self.w2 = nn.Parameter(torch.empty(num_slots, self.hidden, slot_dim))
        nn.init.kaiming_uniform_(self.w2, a=math.sqrt(5))
        self.b2 = nn.Parameter(torch.zeros(num_slots, slot_dim))

        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, grid_size, dtype=torch.float32),
            torch.linspace(-1.0, 1.0, grid_size, dtype=torch.float32),
            indexing="ij",
        )
        coords = torch.stack([xs, ys], dim=-1).reshape(-1, 2)  # [N, 2]
        # [x, y, x^2, y^2] Fourier-polynomial spatial basis
        coord_feats = torch.cat([coords, coords.square()], dim=-1)  # [N, 4]
        self.register_buffer("coords", coords)
        self.register_buffer("coord_feats", coord_feats)
        self.register_buffer("sin2d_pe", self._build_sin2d_pe(coords, in_dim))

    @staticmethod
    def _build_sin2d_pe(coords: torch.Tensor, dim: int) -> torch.Tensor:
        """Fixed 2D sinusoidal positional embedding `[N, dim]` over normalized coords in [-1, 1]."""
        half = dim // 2
        q = half // 2
        omega = torch.exp(torch.linspace(0.0, math.log(16.0), q, device=coords.device, dtype=torch.float32)) * math.pi
        ax = coords[:, 0:1] * omega.unsqueeze(0)
        ay = coords[:, 1:2] * omega.unsqueeze(0)
        pe = torch.cat([torch.sin(ax), torch.cos(ax), torch.sin(ay), torch.cos(ay)], dim=-1)
        if pe.size(-1) < dim:
            pe = F.pad(pe, (0, dim - pe.size(-1)))
        return pe * 0.25

    def _get_coords(self, n_patches: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if n_patches == self.coords.size(0):
            return self.coords, self.coord_feats, self.sin2d_pe
        g = int(round(n_patches ** 0.5))
        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, g, device=device, dtype=torch.float32),
            torch.linspace(-1.0, 1.0, g, device=device, dtype=torch.float32),
            indexing="ij",
        )
        c = torch.stack([xs, ys], dim=-1).reshape(-1, 2)
        return c, torch.cat([c, c.square()], dim=-1), self._build_sin2d_pe(c, self.in_dim)

    def forward(
        self, patch_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Map `patch_tokens [M, N, D]` -> `(flat_slots [M, K*slot_dim], aux_dict)`."""
        with torch.amp.autocast("cuda", enabled=False):
            pt = patch_tokens.float()
            M, N, _ = pt.shape
            coords, coord_feats, sin2d_pe = self._get_coords(N, pt.device)

            f = self.norm_f(pt)
            k = F.normalize(self.to_k(f), dim=-1)                            # [M, N, D]
            qn = F.normalize(self.queries, dim=-1)                           # [K, D]
            v = self.to_v(pt)                                                # [M, N, D]
            if self.spatial_pe == "sin2d":
                v = v + sin2d_pe.unsqueeze(0)

            scale = self.logit_scale.exp().clamp(max=50.0)
            logits = torch.einsum("kd,mnd->mkn", qn, k) * scale              # [M, K, N]
            if self.use_dustbin:
                sink = self.dustbin_logit.view(1, 1, 1).expand(M, 1, N)
                all_probs = torch.softmax(torch.cat([logits, sink], dim=1), dim=1)  # [M, K+1, N]
                slot_assign = all_probs[:, : self.num_slots, :]              # [M, K, N]
                dustbin_mass = all_probs[:, self.num_slots, :]               # [M, N]
            else:
                slot_assign = torch.softmax(logits, dim=1)                   # [M, K, N]
                dustbin_mass = torch.zeros(M, N, device=pt.device, dtype=pt.dtype)

            # Spatial probability distribution per slot over the N patches
            denom = slot_assign.sum(dim=-1, keepdim=True) + 1e-5
            weights = slot_assign / denom                                    # [M, K, N]

            pooled = torch.einsum("mkn,mnd->mkd", weights, v)                # [M, K, D]
            mu = torch.einsum("mkn,nc->mkc", weights, coords)                # [M, K, 2]
            diff2 = (coords.view(1, 1, N, 2) - mu.unsqueeze(2)).square()
            sigma = torch.sqrt((weights.unsqueeze(-1) * diff2).sum(dim=2) + 1e-5)  # [M, K, 2]

            if self.use_spatial_moments:
                slot_in = torch.cat([pooled, mu, sigma], dim=-1)             # [M, K, D+4]
            else:
                slot_in = torch.cat([pooled, torch.zeros_like(mu), torch.zeros_like(sigma)], dim=-1)
            h1 = torch.einsum("mkd,kde->mke", slot_in, self.w1)              # [M, K, hidden]
            if self.ln1 is not None:
                h1 = self.ln1(h1 + self.b1.unsqueeze(0))
            else:
                h1 = self.bn1(h1.reshape(M, self.num_slots * self.hidden)).reshape(M, self.num_slots, self.hidden)
            h1 = F.gelu(h1)
            slots = torch.einsum("mke,kes->mks", h1, self.w2) + self.b2.unsqueeze(0)  # [M, K, slot_dim]
            flat = slots.reshape(M, self.embed_dim)                          # [M, K*slot_dim]

        aux = {
            "slots": slots,
            "attn_weights": weights,
            "slot_assign": slot_assign,
            "dustbin_mass": dustbin_mass,
            "mu": mu,
            "sigma": sigma,
        }
        return flat, aux
