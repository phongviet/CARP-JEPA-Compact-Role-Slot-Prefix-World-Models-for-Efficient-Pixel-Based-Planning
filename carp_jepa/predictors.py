"""Dynamics Predictors for CARP-JEPA and Controlled Architectural Baselines.

Implements four cleanly isolated predictor architectures sharing a unified rollout API:
1. `SequentialARPredictor` (`B0` LeWM & `M1` TypedSlot-JEPA): Causal AdaLN-Zero Transformer
   unrolled step-by-step autoregressively across horizon `H`.
2. `FastPrefixPredictor` (`B1` Fast-LeWM, arXiv:2606.26217): 1-frame Markov anchor +
   3-layer Causal Action-Prefix Transformer + 6-layer Parallel AdaLN-Zero Residual MLP.
3. `DeltaPrefixPredictor` (`M2` DeltaPrefix-JEPA): Velocity-aware multi-frame phase anchor +
   Causal Action-Prefix Transformer + Gated-Delta State-Space Horizon Scan (ICLR 2025).
4. `CARPPredictor` (`M3` CARP-JEPA, Ours): Hard Control-Asymmetric Action-Prefix routing
   (actions drive slot 0 only; passive object slots have zero direct action port) +
   Contact-Gated Cross-Slot Coupling + a causal Gated-Delta scan executed sequentially
   over the horizon inside one predictor call.
"""

from __future__ import annotations

import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class ActionEmbedder(nn.Module):
    """Maps continuous action blocks `[B, T, act_dim]` -> `[B, T, emb_dim]`."""

    def __init__(self, act_dim: int, emb_dim: int = 192, mlp_scale: int = 4) -> None:
        super().__init__()
        self.patch_embed = nn.Conv1d(act_dim, act_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(act_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        x = actions.float().permute(0, 2, 1)
        x = self.patch_embed(x).permute(0, 2, 1)
        return self.embed(x)


class CausalSelfAttention(nn.Module):
    """Scaled dot-product causal self-attention."""

    def __init__(self, dim: int, heads: int = 6, dim_head: int = 32, dropout: float = 0.0) -> None:
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        h = self.norm(x)
        q, k, v = self.to_qkv(h).chunk(3, dim=-1)
        q = rearrange(q, "b t (h d) -> b h t d", h=self.heads)
        k = rearrange(k, "b t (h d) -> b h t d", h=self.heads)
        v = rearrange(v, "b t (h d) -> b h t d", h=self.heads)
        drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=is_causal)
        return self.to_out(rearrange(out, "b h t d -> b t (h d)"))


class FeedForwardBlock(nn.Module):
    def __init__(self, dim: int, mlp_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AdaLNConditionalBlock(nn.Module):
    """DiT-style AdaLN-Zero conditional Transformer block (used in LeWM)."""

    def __init__(self, dim: int, heads: int, dim_head: int, mlp_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForwardBlock(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        sh_a, sc_a, gt_a, sh_m, sc_m, gt_m = self.adaLN(c).chunk(6, dim=-1)
        x = x + gt_a * self.attn(_modulate(self.norm1(x), sh_a, sc_a), is_causal=True)
        x = x + gt_m * self.mlp(_modulate(self.norm2(x), sh_m, sc_m))
        return x


class StandardCausalBlock(nn.Module):
    """Unconditioned causal Transformer block (used inside Action-Prefix encoders)."""

    def __init__(self, dim: int, heads: int, dim_head: int, mlp_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForwardBlock(dim, mlp_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x, is_causal=True)
        x = x + self.mlp(x)
        return x


# ============================================================================
# 1. Baseline B0 / M1: Sequential Autoregressive Predictor (LeWM style)
# ============================================================================


class SequentialARPredictor(nn.Module):
    """Autoregressive 1-step Transformer predictor unrolled sequentially over horizon H."""

    is_parallel_prefix: bool = False

    def __init__(
        self,
        embed_dim: int = 192,
        num_frames: int = 3,
        depth: int = 6,
        heads: int = 16,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        proj_hidden_dim: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_frames = num_frames
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, embed_dim) * 0.02)
        self.layers = nn.ModuleList([
            AdaLNConditionalBlock(embed_dim, heads=heads, dim_head=dim_head, mlp_dim=mlp_dim, dropout=dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.pred_proj = nn.Sequential(
            nn.Linear(embed_dim, proj_hidden_dim),
            nn.LayerNorm(proj_hidden_dim),
            nn.GELU(),
            nn.Linear(proj_hidden_dim, embed_dim),
        )

    def forward_window(self, ctx_emb: torch.Tensor, ctx_act_emb: torch.Tensor) -> torch.Tensor:
        T = ctx_emb.size(1)
        x = ctx_emb + self.pos_embedding[:, :T]
        for blk in self.layers:
            x = blk(x, ctx_act_emb)
        x = self.norm(x)
        B = x.size(0)
        return self.pred_proj(x.reshape(B * T, -1)).reshape(B, T, -1)

    def predict_horizon(
        self,
        ctx_emb: torch.Tensor,
        past_act_emb: Optional[torch.Tensor],
        fut_act_emb: torch.Tensor,
        **_kwargs,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Autoregressively roll out `H = fut_act_emb.size(1)` future embeddings."""
        B, W, D = ctx_emb.shape
        H = fut_act_emb.size(1)
        emb_buf = ctx_emb
        if W > 1 and past_act_emb is not None and past_act_emb.size(1) == W - 1:
            act_buf = torch.cat([past_act_emb, fut_act_emb[:, :1]], dim=1)
            rem_acts = fut_act_emb[:, 1:]
        else:
            # W == 1 (or single-frame fallback)
            emb_buf = ctx_emb[:, -1:, :]
            act_buf = fut_act_emb[:, :1]
            rem_acts = fut_act_emb[:, 1:]

        preds = []
        HS = self.num_frames
        for step in range(H):
            ew = emb_buf[:, -HS:]
            aw = act_buf[:, -HS:]
            nxt = self.forward_window(ew, aw)[:, -1:, :]
            preds.append(nxt)
            if step < H - 1:
                emb_buf = torch.cat([emb_buf, nxt], dim=1)
                act_buf = torch.cat([act_buf, rem_acts[:, step : step + 1]], dim=1)

        return torch.cat(preds, dim=1), {}


# ============================================================================
# 2. Baseline B1: Fast-LeWM Parallel Action-Prefix Predictor (arXiv:2606.26217)
# ============================================================================


class AdaLNResidualMLPBlock(nn.Module):
    """AdaLN-Zero modulated residual MLP block used in Fast-LeWM's parallel predictor."""

    def __init__(self, dim: int = 192, hidden_dim: int = 1024, cond_dim: int = 192, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 3 * dim),
        )
        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.mod(p).chunk(3, dim=-1)
        return x + gate * self.ff(_modulate(self.norm(x), shift, scale))


class FastPrefixPredictor(nn.Module):
    """Fast-LeWM (Gao & Xu, 2026): 1-frame Markov anchor + parallel action-prefix MLP."""

    is_parallel_prefix: bool = True

    def __init__(
        self,
        embed_dim: int = 192,
        max_horizon: int = 10,
        prefix_depth: int = 3,
        prefix_heads: int = 6,
        pred_depth: int = 6,
        mlp_hidden: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.max_horizon = max_horizon
        self.state_mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )
        self.prefix_pos = nn.Parameter(torch.randn(1, max_horizon + 1, embed_dim) * 0.02)
        self.prefix_blocks = nn.ModuleList([
            StandardCausalBlock(embed_dim, heads=prefix_heads, dim_head=embed_dim // prefix_heads, mlp_dim=4 * embed_dim, dropout=dropout)
            for _ in range(prefix_depth)
        ])
        self.prefix_norm = nn.LayerNorm(embed_dim)

        self.pred_blocks = nn.ModuleList([
            AdaLNResidualMLPBlock(dim=embed_dim, hidden_dim=mlp_hidden, cond_dim=embed_dim, dropout=dropout)
            for _ in range(pred_depth)
        ])
        self.out_norm = nn.LayerNorm(embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def _predict_segment(self, z_anchor: torch.Tensor, fut_act_emb: torch.Tensor) -> torch.Tensor:
        B, H, D = fut_act_emb.shape
        s_tok = self.state_mlp(z_anchor).unsqueeze(1)  # [B, 1, D]
        seq = torch.cat([s_tok, fut_act_emb], dim=1) + self.prefix_pos[:, : H + 1]
        for blk in self.prefix_blocks:
            seq = blk(seq)
        p_toks = self.prefix_norm(seq[:, 1:, :])  # [B, H, D]

        x = z_anchor.unsqueeze(1).expand(B, H, D)
        for pblk in self.pred_blocks:
            x = pblk(x, p_toks)
        return self.out_proj(self.out_norm(x))

    def predict_horizon(
        self,
        ctx_emb: torch.Tensor,
        past_act_emb: Optional[torch.Tensor],
        fut_act_emb: torch.Tensor,
        **_kwargs,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del past_act_emb  # Fast-LeWM is strictly 1-frame Markov on z_t
        z_curr = ctx_emb[:, -1, :]
        H = fut_act_emb.size(1)
        if H <= self.max_horizon:
            return self._predict_segment(z_curr, fut_act_emb), {}
        # Segment chaining beyond trained max_horizon (Fast-LeWM §4.2)
        segs = []
        anchor = z_curr
        for s in range(0, H, self.max_horizon):
            chunk = fut_act_emb[:, s : s + self.max_horizon]
            pred_seg = self._predict_segment(anchor, chunk)
            segs.append(pred_seg)
            anchor = pred_seg[:, -1, :]
        return torch.cat(segs, dim=1), {}


# ============================================================================
# 3. Gated-Delta State-Space Operator (ICLR 2025 Cross-Field Core) & M2 Predictor
# ============================================================================


class GatedDeltaHorizonBlock(nn.Module):
    """Action/Interaction-Conditioned Gated-Delta State-Space Block across horizon tau=1..H.

    Adapts the Gated Delta Rule (Yang et al., ICLR 2025, arXiv:2412.06464) to latent
    world-model horizon evolution:
        M_tau = alpha_tau * M_{tau-1} * (I - beta_tau * k_tau k_tau^T) + beta_tau * v_tau k_tau^T
        o_tau = M_tau q_tau
    - `alpha_tau in (0, 1)` controls associative-memory decay.
    - `beta_tau in (0, 1)` controls targeted rank-1 delta-rule writes.
    """

    def __init__(self, dim: int, heads: int = 4, head_dim: int = 24, mlp_ratio: int = 3, dropout: float = 0.05) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim

        self.norm_in = nn.LayerNorm(dim)
        self.init_u = nn.Linear(dim, inner, bias=False)
        self.init_k = nn.Linear(dim, inner, bias=False)

        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_alpha = nn.Linear(dim, heads, bias=True)
        self.to_beta = nn.Linear(dim, heads, bias=True)
        self.to_gate = nn.Linear(dim, inner, bias=True)
        nn.init.constant_(self.to_alpha.bias, 1.5)  # start near smooth retention (~0.82)

        self.out_norm = nn.LayerNorm(inner)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))
        self.ffn = FeedForwardBlock(dim, mlp_ratio * dim, dropout=dropout)

    def forward(self, u_seq: torch.Tensor, anchor_phase: torch.Tensor) -> torch.Tensor:
        """Propagate `u_seq [B, H, D]` causally across `H` steps seeded by `anchor_phase [B, D]`."""
        with torch.amp.autocast("cuda", enabled=False):
            uf = self.norm_in(u_seq.float())
            cf = anchor_phase.float()
            B, H, _ = uf.shape
            hd = self.heads
            dh = self.head_dim

            # Seed initial associative matrix memory M_0 from velocity-aware phase anchor
            u0 = self.init_u(cf).view(B, hd, dh)
            k0 = F.normalize(self.init_k(cf).view(B, hd, dh), p=2.0, dim=-1, eps=1e-6)
            M = torch.einsum("bhi,bhj->bhij", u0, k0)  # [B, hd, dh, dh]

            q, k, v = self.to_qkv(uf).chunk(3, dim=-1)
            q = F.normalize(q.view(B, H, hd, dh), p=2.0, dim=-1, eps=1e-6) * (dh ** -0.5)
            k = F.normalize(k.view(B, H, hd, dh), p=2.0, dim=-1, eps=1e-6)
            v = v.view(B, H, hd, dh)

            alpha = torch.sigmoid(self.to_alpha(uf)).unsqueeze(-1)  # [B, H, hd, 1]
            beta = torch.sigmoid(self.to_beta(uf)).unsqueeze(-1)    # [B, H, hd, 1]
            out_gate = F.silu(self.to_gate(uf))                     # [B, H, hd*dh]

            outs = []
            for tau in range(H):
                kt = k[:, tau]          # [B, hd, dh]
                vt = v[:, tau]          # [B, hd, dh]
                qt = q[:, tau]          # [B, hd, dh]
                at = alpha[:, tau]      # [B, hd, 1]
                bt = beta[:, tau]       # [B, hd, 1]

                # Decay memory + compute prediction along key kt
                M_dec = at.unsqueeze(-1) * M
                v_old = torch.einsum("bhij,bhj->bhi", M_dec, kt)
                delta = bt * (vt - v_old)
                M = M_dec + torch.einsum("bhi,bhj->bhij", delta, kt)
                ot = torch.einsum("bhij,bhj->bhi", M, qt)
                outs.append(ot.reshape(B, hd * dh))

            scan_out = torch.stack(outs, dim=1)  # [B, H, inner]
            y = u_seq.float() + self.to_out(self.out_norm(scan_out) * out_gate)
            y = y + self.ffn(y)
        return y


class DeltaPrefixPredictor(nn.Module):
    """M2 Baseline: Global latent + Velocity-Aware Phase Anchor + Gated-Delta Prefix Scan."""

    is_parallel_prefix: bool = True

    def __init__(
        self,
        embed_dim: int = 192,
        max_horizon: int = 10,
        context_frames: int = 1,
        prefix_depth: int = 2,
        delta_depth: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.max_horizon = max_horizon
        self.context_frames = max(1, int(context_frames))
        # Bias-free velocity projection so v=0 (W=1) gives exact identity c_t = z_t
        self.vel_proj = nn.Sequential(
            nn.Linear(embed_dim, 2 * embed_dim, bias=False),
            nn.GELU(),
            nn.Linear(2 * embed_dim, embed_dim, bias=False),
        )
        self.state_tok_proj = nn.Linear(embed_dim, embed_dim)
        self.prefix_pos = nn.Parameter(torch.randn(1, max_horizon + self.context_frames, embed_dim) * 0.02)
        self.prefix_blocks = nn.ModuleList([
            StandardCausalBlock(embed_dim, heads=6, dim_head=32, mlp_dim=3 * embed_dim, dropout=dropout)
            for _ in range(prefix_depth)
        ])
        self.prefix_norm = nn.LayerNorm(embed_dim)

        self.delta_blocks = nn.ModuleList([
            GatedDeltaHorizonBlock(dim=embed_dim, heads=4, head_dim=32, mlp_ratio=3, dropout=dropout)
            for _ in range(delta_depth)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 2 * embed_dim),
            nn.GELU(),
            nn.Linear(2 * embed_dim, embed_dim),
        )

    def _predict_segment(self, z_ctx: torch.Tensor, fut_act_emb: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            zctx = z_ctx.float()
            zc = zctx[:, -1, :]
            vc = (zctx[:, -1, :] - zctx[:, -2, :]) if zctx.size(1) >= 2 else torch.zeros_like(zc)
            fa = fut_act_emb.float()
            B, H, _ = fa.shape
            W_eff = zctx.size(1)
            c_t = zc + self.vel_proj(vc)
            if W_eff == 1:
                state_toks = self.state_tok_proj(c_t).unsqueeze(1)
            else:
                state_toks = self.state_tok_proj(zctx)
            seq = torch.cat([state_toks, fa], dim=1) + self.prefix_pos[:, : W_eff + H]
            for blk in self.prefix_blocks:
                seq = blk(seq)
            h = self.prefix_norm(seq[:, W_eff:, :])
            for dblk in self.delta_blocks:
                h = dblk(h, c_t)
            return zc.unsqueeze(1) + self.head(h)

    def predict_horizon(
        self,
        ctx_emb: torch.Tensor,
        past_act_emb: Optional[torch.Tensor],
        fut_act_emb: torch.Tensor,
        **_kwargs,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del past_act_emb
        z_ctx = ctx_emb[:, -self.context_frames :, :]
        H = fut_act_emb.size(1)
        if H <= self.max_horizon:
            return self._predict_segment(z_ctx, fut_act_emb), {}
        segs = []
        buf = z_ctx
        for s in range(0, H, self.max_horizon):
            chunk = fut_act_emb[:, s : s + self.max_horizon]
            p_seg = self._predict_segment(buf, chunk)
            segs.append(p_seg)
            buf = torch.cat([buf, p_seg], dim=1)[:, -self.context_frames :, :]
        return torch.cat(segs, dim=1), {}


# ============================================================================
# 4. Proposed M3: CARPPredictor (Control-Asymmetric Role-Slot Prefix + Gated-Delta)
# ============================================================================


class ContactGatedInteractionLayer(nn.Module):
    """Within-horizon directed contact-gated cross-slot coupling + per-slot Gated-Delta scan."""

    def __init__(
        self,
        num_slots: int,
        slot_dim: int,
        dropout: float = 0.05,
        hard_sigmoid_zeta: float = 0.15,
        use_proximity_gate: bool = False,
        seq_operator: str = "gated_delta",
    ) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.hard_sigmoid_zeta = float(hard_sigmoid_zeta)
        self.use_proximity_gate = bool(use_proximity_gate)
        self.seq_operator = str(seq_operator)

        self.norm_slot = nn.LayerNorm(slot_dim)
        gate_in_dim = 3 * slot_dim + (3 if self.use_proximity_gate else 0)
        if self.use_proximity_gate:
            self.pos_head = nn.Linear(slot_dim, 2)
        else:
            self.pos_head = None

        # Gate takes [h_m, h_j, h_m - h_j (, pos_m - pos_j, ||pos_m - pos_j||_2)] -> (0, 1)^{slot_dim}
        self.gate_net = nn.Sequential(
            nn.Linear(gate_in_dim, 2 * slot_dim),
            nn.GELU(),
            nn.Linear(2 * slot_dim, slot_dim),
        )
        # Neutral bias when soft gate (zeta==0) to avoid starving contact; negative bias for sparse hard-sigmoid
        nn.init.constant_(self.gate_net[-1].bias, -1.5 if self.hard_sigmoid_zeta > 0.0 else 0.0)

        self.msg_net = nn.Sequential(
            nn.Linear(2 * slot_dim, 2 * slot_dim),
            nn.GELU(),
            nn.Linear(2 * slot_dim, slot_dim),
        )
        if self.seq_operator == "transformer":
            self.delta_scan = None
            self.tf_scan = StandardCausalBlock(
                dim=slot_dim,
                heads=4,
                dim_head=max(12, slot_dim // 2),
                mlp_dim=3 * slot_dim,
                dropout=dropout,
            )
        else:
            self.tf_scan = None
            self.delta_scan = GatedDeltaHorizonBlock(
                dim=slot_dim,
                heads=4,
                head_dim=max(12, slot_dim // 2),
                mlp_ratio=3,
                dropout=dropout,
            )

    def forward(
        self,
        h_slots: torch.Tensor,
        phase_slots: torch.Tensor,
        force_zero_contact_gate: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update `h_slots [B, H, K, d_s]` with `phase_slots [B, K, d_s]`.

        Returns `(updated_h_slots [B, H, K, d_s], obj_from_act_gates [B, H, K-1, d_s])`.
        """
        B, H, K, ds = h_slots.shape
        hn = self.norm_slot(h_slots)

        if K > 1:
            # Broadcast all pairs (m <- j): target m on dim 2, source j on dim 3
            hm = hn.unsqueeze(3).expand(B, H, K, K, ds)
            hj = hn.unsqueeze(2).expand(B, H, K, K, ds)
            diff = hm - hj
            if self.use_proximity_gate and self.pos_head is not None:
                pos = self.pos_head(hn)  # [B, H, K, 2]
                dpos = pos.unsqueeze(3) - pos.unsqueeze(2)  # [B, H, K, K, 2]
                dist = torch.sqrt(dpos.square().sum(dim=-1, keepdim=True) + 1e-6)  # [B, H, K, K, 1]
                gate_in = torch.cat([hm, hj, diff, dpos, dist], dim=-1)
            else:
                gate_in = torch.cat([hm, hj, diff], dim=-1)
            raw_sig = torch.sigmoid(self.gate_net(gate_in))
            if self.hard_sigmoid_zeta > 0.0:
                z = self.hard_sigmoid_zeta
                raw_gates = torch.clamp(raw_sig * (1.0 + 2.0 * z) - z, 0.0, 1.0)
            else:
                raw_gates = raw_sig
            if force_zero_contact_gate:
                raw_gates = torch.zeros_like(raw_gates)

            msgs = self.msg_net(torch.cat([hm, hj], dim=-1))
            off_diag = (~torch.eye(K, dtype=torch.bool, device=h_slots.device)).view(1, 1, K, K, 1)
            gated_msgs = (raw_gates * msgs) * off_diag
            agg = gated_msgs.sum(dim=3) / float(K - 1)  # [B, H, K, ds]
            h_coupled = h_slots + agg
            # Gates from actuated slot j=0 into passive object slots m=1..K-1
            obj_gates = raw_gates[:, :, 1:, 0, :]
        else:
            h_coupled = h_slots
            obj_gates = torch.zeros(B, H, 0, ds, device=h_slots.device)

        # Causal horizon scan across tau=1..H for all B*K slot streams simultaneously
        h_flat = rearrange(h_coupled, "b h k d -> (b k) h d")
        if self.tf_scan is not None:
            h_scanned = self.tf_scan(h_flat)
        else:
            c_flat = rearrange(phase_slots, "b k d -> (b k) d")
            h_scanned = self.delta_scan(h_flat, c_flat)
        return rearrange(h_scanned, "(b k) h d -> b h k d", b=B, k=K), obj_gates


class CARPPredictor(nn.Module):
    """Control-Asymmetric Role-Slot Prefix + Gated-Delta Predictor (CARP-JEPA).

    Key structural properties:
    1. External actions `a_{t:t+H-1}` enter ONLY the actuated slot stream `k = 0`
       (unless `asymmetric_routing=False` for ablation).
    2. Passive object slots `m = 1..K-1` start from their current state repeated over the
       horizon and receive action effects only through `ContactGatedInteractionLayer`.
    3. All `H` future horizons are returned by one predictor call; the causal Gated-Delta
       scan inside that call iterates sequentially over the horizon.
    """

    is_parallel_prefix: bool = True

    def __init__(
        self,
        num_slots: int = 2,
        slot_dim: int = 96,
        act_emb_dim: int = 192,
        max_horizon: int = 10,
        context_frames: int = 1,
        prefix_depth: int = 2,
        interaction_depth: int = 1,
        asymmetric_routing: bool = True,
        hard_sigmoid_zeta: float = 0.15,
        use_proximity_gate: bool = False,
        seq_operator: str = "gated_delta",
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.embed_dim = num_slots * slot_dim
        self.act_emb_dim = act_emb_dim
        self.max_horizon = max_horizon
        self.context_frames = max(1, int(context_frames))
        self.asymmetric_routing = asymmetric_routing

        self.mask_slot_token = nn.Parameter(torch.randn(1, 1, slot_dim) * 0.02)
        if self.context_frames > 1:
            self.ctx_vel_proj = nn.Linear(slot_dim, slot_dim, bias=False)
            nn.init.zeros_(self.ctx_vel_proj.weight)
        else:
            self.ctx_vel_proj = None

        # Causal Action-Prefix Transformer (compact width = act_emb_dim = 192, 6 heads)
        self.s0_to_prefix = nn.Linear(slot_dim, act_emb_dim)
        self.prefix_pos = nn.Parameter(torch.randn(1, max_horizon + self.context_frames, act_emb_dim) * 0.02)
        self.prefix_blocks = nn.ModuleList([
            StandardCausalBlock(act_emb_dim, heads=6, dim_head=act_emb_dim // 6, mlp_dim=3 * act_emb_dim, dropout=dropout)
            for _ in range(prefix_depth)
        ])
        self.prefix_norm = nn.LayerNorm(act_emb_dim)
        self.prefix_to_s0 = nn.Linear(act_emb_dim, slot_dim)

        if not asymmetric_routing:
            self.sym_to_slots = nn.ModuleList([
                nn.Linear(act_emb_dim, slot_dim) for _ in range(num_slots - 1)
            ])

        self.interaction_layers = nn.ModuleList([
            ContactGatedInteractionLayer(
                num_slots=num_slots,
                slot_dim=slot_dim,
                dropout=dropout,
                hard_sigmoid_zeta=hard_sigmoid_zeta,
                use_proximity_gate=use_proximity_gate,
                seq_operator=seq_operator,
            )
            for _ in range(interaction_depth)
        ])

        # Vectorized per-slot residual MLP heads
        self.head_norm = nn.LayerNorm(slot_dim)
        self.head_w1 = nn.Parameter(torch.empty(num_slots, slot_dim, 3 * slot_dim))
        nn.init.kaiming_uniform_(self.head_w1, a=math.sqrt(5))
        self.head_b1 = nn.Parameter(torch.zeros(num_slots, 3 * slot_dim))
        self.head_w2 = nn.Parameter(torch.empty(num_slots, 3 * slot_dim, slot_dim))
        nn.init.kaiming_uniform_(self.head_w2, a=math.sqrt(5))
        self.head_b2 = nn.Parameter(torch.zeros(num_slots, slot_dim))

    def _predict_segment(
        self,
        s_ctx: torch.Tensor,
        fut_act_emb: torch.Tensor,
        force_zero_contact_gate: bool = False,
        mask_passive_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict `[B, H, K, d_s]` slots in one call with a causal horizon scan."""
        with torch.amp.autocast("cuda", enabled=False):
            sctx = s_ctx.float()  # [B, W_eff, K, ds]
            fa = fut_act_emb.float()
            B, H, _ = fa.shape
            W_eff = sctx.size(1)
            K, ds = self.num_slots, self.slot_dim

            if mask_passive_state and K > 1:
                sctx = torch.cat([sctx[:, :, :1, :], self.mask_slot_token.view(1, 1, 1, ds).expand(B, W_eff, K - 1, ds)], dim=2)

            sc = sctx[:, -1]  # [B, K, ds]
            if self.ctx_vel_proj is not None and W_eff >= 2:
                phase_slots = sc + self.ctx_vel_proj(sc - sctx[:, -2])
            else:
                phase_slots = sc  # [B, K, ds]

            # 1. Causal Action-Prefix stream on Actuated Slot k = 0 (all W_eff history tokens)
            s0_toks = self.s0_to_prefix(sctx[:, :, 0, :])  # [B, W_eff, D_a]
            seq = torch.cat([s0_toks, fa], dim=1) + self.prefix_pos[:, : W_eff + H]
            for blk in self.prefix_blocks:
                seq = blk(seq)
            p_toks = self.prefix_norm(seq[:, W_eff:, :])  # [B, H, D_a]
            h0 = phase_slots[:, 0:1, :] + self.prefix_to_s0(p_toks)  # [B, H, ds]

            # 2. Initialize passive object slots (zero action input when asymmetric_routing=True)
            slot_trajs = [h0]
            for m in range(1, K):
                iner = phase_slots[:, m : m + 1, :].expand(B, H, ds)
                if not self.asymmetric_routing:
                    iner = iner + self.sym_to_slots[m - 1](p_toks)
                slot_trajs.append(iner)
            h_slots = torch.stack(slot_trajs, dim=2)  # [B, H, K, ds]

            # 3. Contact-gated cross-slot coupling + causal Gated-Delta horizon scan
            gates_accum = []
            for ilayer in self.interaction_layers:
                h_slots, g_obj = ilayer(h_slots, phase_slots, force_zero_contact_gate=force_zero_contact_gate)
                gates_accum.append(g_obj)

            # 4. Vectorized per-slot residual state prediction
            hn = self.head_norm(h_slots)
            hd = F.gelu(torch.einsum("btkd,kdm->btkm", hn, self.head_w1) + self.head_b1.view(1, 1, K, -1))
            delta = torch.einsum("btkm,kms->btks", hd, self.head_w2) + self.head_b2.view(1, 1, K, ds)
            pred_slots = sc.unsqueeze(1) + delta  # [B, H, K, ds]
            all_gates = torch.stack(gates_accum, dim=0)  # [L, B, H, K-1, ds]

        return pred_slots, all_gates

    def predict_horizon(
        self,
        ctx_emb: torch.Tensor,
        past_act_emb: Optional[torch.Tensor],
        fut_act_emb: torch.Tensor,
        force_zero_contact_gate: bool = False,
        mask_passive_state: bool = False,
        mask_passive_velocity: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del past_act_emb
        mask_flag = mask_passive_state or mask_passive_velocity
        B, W, _ = ctx_emb.shape
        K, ds = self.num_slots, self.slot_dim
        slots_ctx = ctx_emb.reshape(B, W, K, ds)[:, -self.context_frames :, :, :]

        H = fut_act_emb.size(1)
        if H <= self.max_horizon:
            pred_slots, gates = self._predict_segment(
                slots_ctx,
                fut_act_emb,
                force_zero_contact_gate=force_zero_contact_gate,
                mask_passive_state=mask_flag,
            )
            return pred_slots.reshape(B, H, K * ds), {"contact_gates": gates}

        segs = []
        gates_list = []
        buf = slots_ctx
        for st in range(0, H, self.max_horizon):
            chunk = fut_act_emb[:, st : st + self.max_horizon]
            p_seg, g_seg = self._predict_segment(
                buf,
                chunk,
                force_zero_contact_gate=force_zero_contact_gate,
                mask_passive_state=mask_flag,
            )
            segs.append(p_seg.reshape(B, p_seg.size(1), K * ds))
            gates_list.append(g_seg)
            buf = torch.cat([buf, p_seg], dim=1)[:, -self.context_frames :, :, :]
        return torch.cat(segs, dim=1), {"contact_gates": torch.cat(gates_list, dim=2)}
