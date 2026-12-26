"""Self-Supervised Pixel-Only Losses & Regularizers for CARP-JEPA.

All computations execute in explicit FP32 to ensure exact characteristic-function
statistics on GTX 1660 Ti (Turing) even when the outer loop uses FP16 autocast.
"""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


def sigreg_loss(z: torch.Tensor, num_slices: int = 512, knots: int = 17) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regularizer (Epps-Pulley univariate normality test).

    Args:
        z: `[N, D]` batch of latent vectors (`N >= 4`).
    """
    with torch.amp.autocast("cuda", enabled=False):
        zf = z.float()
        N, D = zf.shape
        proj = torch.randn(D, num_slices, device=zf.device, dtype=torch.float32)
        proj = proj / (proj.norm(p=2, dim=0, keepdim=True) + 1e-8)
        s = zf @ proj  # [N, K]

        t = torch.linspace(0.0, 3.0, knots, device=zf.device, dtype=torch.float32)
        dt = 3.0 / (knots - 1)
        w = torch.full((knots,), 2.0 * dt, device=zf.device, dtype=torch.float32)
        w[0] = dt
        w[-1] = dt
        phi = torch.exp(-0.5 * t.square())
        weights = w * phi

        st = s.unsqueeze(-1) * t.view(1, 1, -1)  # [N, K, M]
        err = (st.cos().mean(dim=0) - phi.view(1, -1)).square() + st.sin().mean(dim=0).square()
        stat = (err @ weights) * float(N)

        # Non-vanishing marginal std floor + off-diagonal decorrelation safeguard:
        # breaks constant-vector collapse on the sphere where pure Epps-Pulley has zero mean gradient
        zc = zf - zf.mean(dim=0, keepdim=True)
        std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
        std_hinge = F.relu(0.95 - std).mean()
        cov = (zc.T @ zc) / max(1.0, float(N - 1))
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_pen = off_diag.square().sum() / max(1.0, float(D * (D - 1)))
        return stat.mean() + 8.0 * std_hinge + 2.0 * cov_pen


def tc_sigreg_loss(z_seq: torch.Tensor, num_slices: int = 512, alpha_tc: float = 0.5) -> torch.Tensor:
    """Hybrid Global + Temporally-Centered SIGReg on `[B, T, D]` slot trajectories.

    Encourages passive object slots to capture across-time dynamic state variations
    rather than memorizing static per-episode table/wall textures.
    """
    with torch.amp.autocast("cuda", enabled=False):
        zf = z_seq.float()
        B, T, D = zf.shape
        l_global = sigreg_loss(zf.reshape(B * T, D), num_slices=num_slices)
        if T <= 1 or alpha_tc <= 0.0:
            return l_global
        centered = zf - zf.mean(dim=1, keepdim=True)
        # Scale by sqrt(T / (T - 1)) so unit-variance dynamic innovations match N(0, 1)
        scale = (float(T) / float(T - 1)) ** 0.5
        l_tc = sigreg_loss((centered * scale).reshape(B * T, D), num_slices=num_slices)
        return (1.0 - alpha_tc) * l_global + alpha_tc * l_tc


class ActuatedControlHead(nn.Module):
    """Training-only inverse control readout on the actuated slot displacement `s_{t+1}^{(0)} - s_t^{(0)}`."""

    def __init__(self, slot_dim: int, act_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(slot_dim, 4 * slot_dim),
            nn.LayerNorm(4 * slot_dim),
            nn.GELU(),
            nn.Linear(4 * slot_dim, act_dim),
        )

    def forward(self, ds0: torch.Tensor) -> torch.Tensor:
        return self.net(ds0.float())


def slot_spatial_diversity_loss(mu: torch.Tensor, min_dist: float = 0.25) -> torch.Tensor:
    """Mild repulsive hinge preventing two distinct entity slots from collapsing onto the exact same pixel centroid."""
    # mu: [M, K, 2]
    with torch.amp.autocast("cuda", enabled=False):
        muf = mu.float()
        K = muf.size(1)
        if K <= 1:
            return torch.zeros((), device=muf.device)
        diff = muf.unsqueeze(2) - muf.unsqueeze(1)  # [M, K, K, 2]
        dist = torch.sqrt(diff.square().sum(dim=-1) + 1e-6)  # [M, K, K]
        eye_mask = ~torch.eye(K, dtype=torch.bool, device=muf.device).unsqueeze(0)
        pair_dists = dist.masked_select(eye_mask)
        return F.relu(min_dist - pair_dists).mean()


def compute_carp_losses(
    pred_seq: torch.Tensor,
    target_seq: torch.Tensor,
    all_emb_seq: torch.Tensor,
    num_slots: int = 1,
    slot_dim: int = 192,
    sigreg_weight: float = 0.09,
    tc_alpha: float = 0.0,
    act_head: Optional[ActuatedControlHead] = None,
    act_seq: Optional[torch.Tensor] = None,
    act_weight: float = 0.15,
    contact_gates: Optional[torch.Tensor] = None,
    gate_sparsity_weight: float = 2e-3,
    slot_mu: Optional[torch.Tensor] = None,
    spatial_div_weight: float = 0.02,
    masked_pred_seq: Optional[torch.Tensor] = None,
    cjepa_mask_weight: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Unified loss computation for CARP-JEPA and all architectural baselines."""
    with torch.amp.autocast("cuda", enabled=False):
        pred_f = pred_seq.float()
        tgt_f = target_seq.float()
        emb_f = all_emb_seq.float()

        # 1. Dense multi-horizon prediction MSE (gradients flow through both pred & target, LeWM style!)
        loss_pred = F.mse_loss(pred_f, tgt_f)

        # 2. Regularization (per-slot role-aware SIGReg/TC-SIGReg or global SIGReg)
        B, T, D = emb_f.shape
        if num_slots > 1:
            slots_seq = emb_f.reshape(B, T, num_slots, slot_dim)
            reg_s0 = sigreg_loss(slots_seq[:, :, 0, :].reshape(B * T, slot_dim), num_slices=256)
            reg_objs = [
                tc_sigreg_loss(slots_seq[:, :, m, :], num_slices=256, alpha_tc=tc_alpha)
                for m in range(1, num_slots)
            ]
            loss_reg = (reg_s0 + sum(reg_objs)) / float(num_slots)
        else:
            loss_reg = sigreg_loss(emb_f.reshape(B * T, D), num_slices=512)

        total = loss_pred + sigreg_weight * loss_reg

        # 3. Actuated-slot control grounding (strictly on slot 0 displacement)
        loss_act = torch.zeros((), device=emb_f.device)
        if act_head is not None and act_seq is not None and act_weight > 0.0:
            s0_seq = emb_f.reshape(B, T, num_slots, slot_dim)[:, :, 0, :] if num_slots > 1 else emb_f
            ds0 = s0_seq[:, 1:, :] - s0_seq[:, :-1, :]  # [B, T-1, d0]
            a_hat = act_head(ds0.reshape(-1, ds0.size(-1)))
            loss_act = F.mse_loss(a_hat, act_seq.float().reshape(-1, act_seq.size(-1)))
            total = total + act_weight * loss_act

        # 4. Sparse contact-gate prior
        loss_gate = torch.zeros((), device=emb_f.device)
        if contact_gates is not None and gate_sparsity_weight > 0.0:
            loss_gate = contact_gates.float().mean()
            total = total + gate_sparsity_weight * loss_gate

        # 5. Spatial slot centroid diversity
        loss_div = torch.zeros((), device=emb_f.device)
        if slot_mu is not None and num_slots > 1 and spatial_div_weight > 0.0:
            loss_div = slot_spatial_diversity_loss(slot_mu)
            total = total + spatial_div_weight * loss_div

        # 6. C-JEPA masked-slot counterfactual interaction loss (on passive object slots)
        loss_mask = torch.zeros((), device=emb_f.device)
        if masked_pred_seq is not None and num_slots > 1 and cjepa_mask_weight > 0.0:
            Hm = masked_pred_seq.size(1)
            mp = masked_pred_seq.float().reshape(B, Hm, num_slots, slot_dim)[:, :, 1:, :]
            mt = tgt_f[:, :Hm, :].reshape(B, Hm, num_slots, slot_dim)[:, :, 1:, :].detach()
            loss_mask = F.mse_loss(mp, mt)
            total = total + cjepa_mask_weight * loss_mask

    return {
        "loss": total,
        "pred": loss_pred.detach(),
        "reg": loss_reg.detach(),
        "act": loss_act.detach(),
        "gate": loss_gate.detach(),
        "div": loss_div.detach(),
        "mask": loss_mask.detach(),
    }
