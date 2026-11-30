"""Standalone Differentiable Dynamics Propagators for L3 (Analytic) and L4 (PG-RAC Hybrid Neural ODE).

Implements the exact Lie-midpoint SO(3) rigid-body kinematics, linear rotor drag, asymmetric
first-order motor lag with abrupt single-rotor outage (`\nu_i = 0`), and the history-conditioned
aerodynamic residual wrench `\Phi_\phi` analyzed in Section III-C and Section V-A of the paper.
"""
from __future__ import annotations

import json
from pathlib import Path
import torch
from torch import nn


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def quat_exp(rotvec: torch.Tensor) -> torch.Tensor:
    half_angle = 0.5 * torch.linalg.vector_norm(rotvec, dim=-1, keepdim=True)
    scale = torch.where(half_angle > 1.0e-8, torch.sin(half_angle) / half_angle.clamp_min(1.0e-8), 1.0 - half_angle.square() / 6.0)
    return torch.cat((torch.cos(half_angle), 0.5 * scale * rotvec), dim=-1)


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1.0e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def _mlp(widths: list[int]) -> nn.Sequential:
    layers = []
    for i, (a, b) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(widths) - 2:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class HybridResidualNODE(nn.Module):
    """Unified differentiable propagator supporting L3 (`enable_residual=False`) and L4 (`enable_residual=True`)."""

    def __init__(
        self,
        physics_spec_path: str | Path | None = None,
        latent_dim: int = 8,
        hidden_dim: int = 128,
        max_dv_mps2: float = 2.5,
        enable_residual: bool = True,
    ):
        super().__init__()
        spec_path = (
            Path(physics_spec_path)
            if physics_spec_path is not None
            else Path(__file__).resolve().parents[1] / "configs" / "PHYSICS_SPEC.json"
        )
        spec = json.loads(spec_path.read_text())

        self.mass = float(spec["mass_kg"])
        self.k_f = float(spec["motor_constant"])
        self.max_speed = float(spec["motor_max_radps"])
        self.max_force = self.k_f * (self.max_speed ** 2)
        self.tau_up = float(spec["motor_tau_up_s"])
        self.tau_down = float(spec["motor_tau_down_s"])
        self.rotor_drag = float(spec["rotor_drag"])
        self.rolling_moment = float(spec["rolling_moment"])
        self.dt_default = float(spec["physics_dt_s"])

        J = torch.tensor(spec["inertia_body_kgm2"], dtype=torch.float32).reshape(3, 3)
        self.register_buffer("inertia", J)
        self.register_buffer("inv_inertia", torch.linalg.inv(J))
        self.register_buffer("G", torch.tensor(spec["torque_per_N"], dtype=torch.float32).reshape(3, 4))
        self.register_buffer("arms", torch.tensor(spec["rotor_centers_body_m"], dtype=torch.float32))
        self.register_buffer("gravity", torch.tensor([0.0, 0.0, -float(spec["gravity_plant_mps2"])], dtype=torch.float32))
        rotor_jz = torch.tensor(spec["rotor_inertia_zz_kgm2"], dtype=torch.float32)
        spin_signs = torch.tensor(spec["spin_signs"], dtype=torch.float32)
        self.register_buffer("rotor_momentum_coeff", rotor_jz * spin_signs * float(spec["rotor_slowdown"]))

        self.enable_residual = bool(enable_residual)
        self.latent_dim = int(latent_dim)
        self.max_dv_mps2 = float(max_dv_mps2)

        self.history_conv = nn.Sequential(
            nn.Conv1d(30, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(64, 64, 3, padding=1),
            nn.SiLU(),
        )
        self.history_head = nn.Sequential(_mlp([64 * 16, 128, self.latent_dim]), nn.Tanh())
        self.res_net = _mlp([self.latent_dim + 7, hidden_dim, hidden_dim, 3])
        nn.init.normal_(self.res_net[-1].weight, std=1.0e-3)
        nn.init.zeros_(self.res_net[-1].bias)

    def encode_history(self, hist_25: torch.Tensor) -> torch.Tensor:
        rot9 = quat_to_rotmat(hist_25[..., 21:25]).flatten(-2)
        feat30 = torch.cat((hist_25[..., :21], rot9), dim=-1)
        lead = feat30.shape[:-2]
        x = feat30.reshape(-1, 16, 30).transpose(1, 2)
        return self.history_head(self.history_conv(x).flatten(1)).reshape(*lead, self.latent_dim)

    def target_rotor_speed(self, u: torch.Tensor, av: torch.Tensor) -> torch.Tensor:
        u_clamped = u.clamp(0.0, self.max_force)
        # Smooth exact derivative away from zero command
        return av * torch.sqrt((u_clamped + 1.0e-12) / self.k_f)

    def analytic_acceleration(self, s: torch.Tensor, u: torch.Tensor, av: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        R = quat_to_rotmat(s[..., 6:10])
        w = s[..., 10:13]
        om = s[..., 13:17].clamp_min(0.0)
        vb = (R.transpose(-1, -2) @ s[..., 3:6, None]).squeeze(-1)
        arms = self.arms.expand(*w.shape[:-1], 4, 3)
        local = vb[..., None, :] + torch.linalg.cross(w[..., None, :].expand_as(arms), arms)
        perp = torch.cat((local[..., :2], torch.zeros_like(local[..., :1])), dim=-1)
        drag = -self.rotor_drag * om[..., None] * perp
        thrust = self.k_f * om.square()
        force = torch.cat((torch.zeros_like(vb[..., :2]), thrust.sum(-1, keepdim=True)), dim=-1) + drag.sum(-2)
        dv = (R @ force[..., None]).squeeze(-1) / self.mass + self.gravity

        torque = (
            thrust @ self.G.T
            + torch.linalg.cross(arms, drag).sum(-2)
            - self.rolling_moment * (om[..., None] * perp).sum(-2)
        )
        tgt = self.target_rotor_speed(u, av)
        tau = torch.where(tgt > om, self.tau_up, self.tau_down)
        dom = (tgt - om) / tau
        H = torch.cat((torch.zeros_like(w[..., :2]), (om * self.rotor_momentum_coeff).sum(-1, keepdim=True)), dim=-1)
        dH = torch.cat((torch.zeros_like(w[..., :2]), (dom * self.rotor_momentum_coeff).sum(-1, keepdim=True)), dim=-1)
        Iw = (self.inertia @ w[..., None]).squeeze(-1)
        dw = (self.inv_inertia @ (torque - torch.linalg.cross(w, Iw + H) - dH)[..., None]).squeeze(-1)
        return dv, dw

    def residual_acceleration(self, s: torch.Tensor, av: torch.Tensor, h_off: torch.Tensor | None) -> torch.Tensor:
        if not self.enable_residual or h_off is None:
            return torch.zeros_like(s[..., 3:6])
        R = quat_to_rotmat(s[..., 6:10])
        vb = (R.transpose(-1, -2) @ s[..., 3:6, None]).squeeze(-1) / 5.0
        z_gate = torch.tanh(2.5 * h_off.norm(dim=-1, keepdim=True))
        raw = self.res_net(torch.cat((h_off, vb, av.clamp(0.0, 1.0)), dim=-1))
        return z_gate * self.max_dv_mps2 * torch.tanh(raw / self.max_dv_mps2)

    def step(
        self,
        s: torch.Tensor,
        u: torch.Tensor,
        av: torch.Tensor,
        h_off: torch.Tensor | None = None,
        dt: float | None = None,
    ) -> torch.Tensor:
        """One 4 ms Lie-midpoint + exact motor-lag step preserving Proposition 2(3) cosine bounds."""
        dt_s = float(self.dt_default if dt is None else dt)
        tgt = self.target_rotor_speed(u, av)
        om = s[..., 13:17].clamp_min(0.0)
        tau = torch.where(tgt > om, self.tau_up, self.tau_down)
        half_om = tgt + (om - tgt) * torch.exp(torch.as_tensor(-0.5 * dt_s, device=s.device) / tau)
        end_om = tgt + (om - tgt) * torch.exp(torch.as_tensor(-dt_s, device=s.device) / tau)

        dv_res = self.residual_acceleration(s.detach() if not self.training else s, av, h_off)
        dv1, dw1 = self.analytic_acceleration(s, u, av)
        dv1 = dv1 + dv_res

        mid = torch.cat(
            (
                s[..., :3] + 0.5 * dt_s * s[..., 3:6],
                s[..., 3:6] + 0.5 * dt_s * dv1,
                quat_mul(s[..., 6:10], quat_exp(0.5 * dt_s * s[..., 10:13])),
                s[..., 10:13] + 0.5 * dt_s * dw1,
                half_om,
            ),
            dim=-1,
        )
        dv2, dw2 = self.analytic_acceleration(mid, u, av)
        dv2 = dv2 + dv_res
        q_next = quat_mul(s[..., 6:10], quat_exp(dt_s * mid[..., 10:13]))
        q_next = q_next / q_next.norm(dim=-1, keepdim=True).clamp_min(1.0e-12)
        return torch.cat(
            (s[..., :3] + dt_s * mid[..., 3:6], s[..., 3:6] + dt_s * dv2, q_next, s[..., 10:13] + dt_s * dw2, end_om),
            dim=-1,
        )
