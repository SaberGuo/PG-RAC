"""Layer-3 Conflict-Free Safety Amortization & Layer-4 Drag-Consistent Innovation Utilities.

Implements Equations (22)-(30) of the IEEE T-RO paper:
1. Smooth swept discrete-time control barrier function (DT-CBF) safety loss `J_safe`.
2. Corridor-gated goal-progress loss `J_prog` and adaptive imitation gate `g_corr`.
3. Analytical linear rotor-drag de-aliasing tap and antisymmetric SiLU bilinear polarization
   for exact nominal neutrality (`Delta a_psi == 0` when `z_{k,0:2} == 0`).
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


def swept_dt_cbf_safety_loss(
    positions: torch.Tensor,
    obstacle_signed_dist_fn,
    *,
    d_safe: float = 0.42,
    d_infl: float = 2.15,
    tau_infl: float = 0.35,
    gamma: float = 0.88,
    tau_c: float = 0.08,
    d_n: float = 0.10,
    z_floor: float = 0.60,
    tau_z: float = 0.08,
    w_cbf: float = 14.0,
    w_z: float = 4.0,
    w_clr: float = 8.0,
) -> torch.Tensor:
    """Compute composite smooth swept DT-CBF safety loss `J_safe` over rollout positions `[B, K+1, 3]`."""
    d_all = obstacle_signed_dist_fn(positions)  # [B, K+1]
    d_k = d_all[:, :-1]
    d_next = d_all[:, 1:]
    delta_p = (positions[:, 1:] - positions[:, :-1]).norm(dim=-1)
    d_swept = torch.minimum(d_k, d_next) - 0.5 * delta_p

    r_cbf = (
        tau_c
        * F.softplus(((1.0 - gamma) * (d_safe - d_k) - (d_next - d_k)) / tau_c)
        * torch.sigmoid((d_infl - d_k) / tau_infl)
    )
    loss_cbf = w_cbf * (r_cbf / d_n).square().mean()
    loss_alt = w_z * (tau_z * F.softplus((z_floor - positions[:, 1:, 2]) / tau_z)).square().mean()
    loss_clr = w_clr * (0.08 / d_n * F.softplus((d_safe - d_swept) / 0.08)).square().mean()
    return loss_cbf + loss_alt + loss_clr


def corridor_gated_progress_loss(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    goal_xy: torch.Tensor,
    v_des: torch.Tensor,
    d_swept: torch.Tensor,
    horizon_s: float,
    *,
    c_far: float = 0.85,
    tau_far: float = 0.25,
    beta_0: float = 0.25,
) -> torch.Tensor:
    """Compute proximity-modulated goal progress loss `J_prog` without teacher velocity locking."""
    dir_vec = goal_xy - positions[:, 0, :2]
    d_hat = dir_vec / dir_vec.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
    g_far = torch.sigmoid((d_swept.detach() - c_far) / tau_far)
    beta_k = beta_0 + (1.0 - beta_0) * g_far

    v_along = (velocities[:, 1:, :2] * d_hat[:, None, :]).sum(dim=-1)
    step_shortfall = beta_k * F.relu(v_des[:, None] - v_along)
    disp_along = ((positions[:, -1, :2] - positions[:, 0, :2]) * d_hat).sum(dim=-1)
    disp_shortfall = F.relu(v_des * horizon_s - disp_along) / max(horizon_s, 1.0e-3)
    return 0.5 * step_shortfall.square().mean() + 0.5 * disp_shortfall.square().mean()


def corridor_imitation_weight(
    update_idx: int,
    total_updates: int,
    c_0: torch.Tensor,
    c_fwd_0: torch.Tensor,
    *,
    lambda_0: float = 0.70,
    lambda_1: float = 0.05,
    c_bc: float = 1.20,
    tau_bc: float = 0.18,
    c_open: float = 0.70,
    tau_open: float = 0.12,
) -> torch.Tensor:
    """Compute per-sample corridor-gated imitation weight `lambda_BC` satisfying Proposition 3(3)."""
    g_corr = torch.maximum(
        torch.sigmoid((c_0 - c_bc) / tau_bc),
        torch.sigmoid((c_fwd_0 - c_open) / tau_open),
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * max(0, update_idx - 1) / max(1, total_updates - 1)))
    sched = lambda_1 + (lambda_0 - lambda_1) * cosine
    return g_corr * sched


@torch.no_grad()
def apply_drag_consistent_innovation_tap(
    policy: nn.Module,
    *,
    mass_kg: float = 1.10,
    k_f: float = 8.54858e-06,
    rotor_drag: float = 8.06428e-05,
    innovation_gain: float = 14.0,
) -> float:
    """Install the analytical linear rotor-drag subtraction tap into `memory_encoder.conv[0]` (Proposition 3(4))."""
    hover_omega = math.sqrt(mass_kg * 9.81 / 4.0 / k_f)
    k_drag_lin = 4.0 * rotor_drag * hover_omega / mass_kg
    w_tap = (0.5 * k_drag_lin) * (innovation_gain / 3.0)

    w0 = policy.memory_encoder.conv[0].weight
    for ax in (0, 1):
        w0[ax, 18 + ax, :] = +w_tap
        w0[3 + ax, 18 + ax, :] = -w_tap
    # Remove redundant fault-availability shortcut into yaw-frame wind residual head
    policy.memory_ff[0].weight[:, 21:25] = 0.0
    return float(k_drag_lin)
