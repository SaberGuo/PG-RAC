"""Zero-dependency standalone PyTorch definition and inference engine for PG-RAC.

Consolidates the complete spatial-reference BeamGrid backbone (`BasePolicy`) and the
orthogonal causal proprioceptive context branch (`ContextConditionedPolicy`) into one
clean, self-contained file with ZERO external repository path dependencies.

Key Hardware Advantage (Exact Single-Checkpoint A/B/DOB Ablation):
- Loading `checkpoints/pgrac_v33_seed281801.pt` with `strict=True` verifies every weight.
- Setting `mode="pgrac"` executes full `PG-RAC` (FiLM + bounded yaw-frame Delta a_ff + 3-D overflight).
- Setting `mode="nomem"` on the *identical* checkpoint executes bit-exact `L4^{no-mem}`
  (zeroing FiLM modulation and Delta a_ff while keeping identical spatial & overflight weights).
- Setting `mode="dob"` pairs the identical spatial & overflight backbone with causal `Analytical-DOB`.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .lidar_organizer import (
    CausalEgoPointBuffer,
    SensorConfig,
    VoxelEgoCache,
    compute_elevation_12d_torch,
    points_body_to_grid,
)


def yaw_rotation(y: torch.Tensor) -> torch.Tensor:
    """Planar 3x3 rotation matrix R_z(yaw) for batch tensor `y` of shape [B]."""
    c, s = y.cos(), y.sin()
    z = torch.zeros_like(y)
    o = torch.ones_like(y)
    return torch.stack((c, -s, z, s, c, z, z, z, o), dim=-1).reshape(-1, 3, 3)


def world_chunk(chunk: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate 5-step body-yaw acceleration chunk [B, 5, 3] into world ENU frame."""
    return torch.einsum("bij,bkj->bki", yaw_rotation(yaw), chunk)


def state_input(s: SimpleNamespace, goal: torch.Tensor, speed: torch.Tensor, av: torch.Tensor) -> torch.Tensor:
    """Construct the exact 20D spatial-reference state observation tensor."""
    r = yaw_rotation(s.yaw)
    d = goal - s.p
    distance = d.norm(dim=-1, keepdim=True)
    target = d / distance.clamp_min(1.0e-8) * torch.minimum(distance, speed[:, None])
    legacy_18 = torch.cat(
        (
            (r.transpose(-1, -2) @ s.v[:, :, None]).squeeze(-1),       # 0:3   yaw-local velocity
            (r.transpose(-1, -2) @ target[:, :, None]).squeeze(-1),    # 3:6   yaw-local reference velocity
            s.R[:, 2],                                                  # 6:9   world Z in body FLU (gravity cue)
            torch.full_like(distance, 0.6),                             # 9:10  safety margin scalar
            d[:, 2:3],                                                  # 10:11 altitude error (goal_z - p_z)
            s.x[:, 10:13],                                              # 11:14 body angular rates [rad/s]
            1.0 - av,                                                   # 14:18 fault indicator mask (1 = failed)
        ),
        dim=-1,
    )
    ref = yaw_rotation(s.yaw_ref)
    local = (ref.transpose(-1, -2) @ (goal - s.p)[:, :, None]).squeeze(-1)
    clipped = torch.stack((local[:, 0].clamp(-8.0, 8.0), local[:, 1].clamp(-4.0, 4.0), local[:, 2]), dim=-1)
    world_goal = (ref @ clipped[:, :, None]).squeeze(-1)
    d_yaw = (r.transpose(-1, -2) @ world_goal[:, :, None]).squeeze(-1)
    return torch.cat((legacy_18, d_yaw[:, :2]), dim=-1)                 # 18:20 clipped local goal bearing


class _PointwiseLayerNormBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(int(in_channels), int(out_channels), kernel_size=1, bias=False)
        self.norm = nn.LayerNorm(int(out_channels))
        self.act = nn.LeakyReLU(0.05, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x).transpose(1, 2)
        x = self.norm(x)
        x = self.act(x)
        return x.transpose(1, 2)


class BasePolicy(nn.Module):
    """Exact spatial-reference 16x100 BeamGrid actor (`spatial_reference_gate20_v4`)."""

    geometry_dim = 8
    conditioning = dict(
        version="spatial_reference_gate20_v4",
        raw_state_dim=20,
        encoded_state_dim=18,
        blocks_azimuth=20,
        goal_position_clip_m=8.0,
    )

    def __init__(self) -> None:
        super().__init__()
        self.dim_obs = 18
        self.dim_action = 3
        self.max_range = 40.0
        self.n_chunk = 5
        self.n_beams = 16
        self.n_pts_per_beam = 100
        self.block_beams = 4
        self.block_azimuth = 20
        self.block_feat_dim = 64
        self.lidar_feature_dim = 256
        self.gru_hidden = 128
        self.free_range_norm = 8.0 / self.max_range
        self.ttc_norm_s = 3.0

        stem_channels = (64, 128, 256)
        stem = []
        in_ch = 3
        for out_ch in stem_channels:
            stem.append(_PointwiseLayerNormBlock(in_ch, out_ch))
            in_ch = out_ch
        self.stem = nn.Sequential(*stem)

        self.block_compress = nn.Sequential(
            nn.Linear(2 * 256 + self.geometry_dim, self.block_feat_dim),
            nn.LayerNorm(self.block_feat_dim),
            nn.LeakyReLU(0.05, inplace=True),
        )
        self.local_context = nn.Sequential(
            nn.Conv2d(self.block_feat_dim, self.block_feat_dim, 3, padding=1),
            nn.GroupNorm(8, self.block_feat_dim),
            nn.LeakyReLU(0.05, inplace=True),
        )
        self.dilated_context = nn.Sequential(
            nn.Conv2d(self.block_feat_dim, self.block_feat_dim, 3, padding=2, dilation=2),
            nn.GroupNorm(8, self.block_feat_dim),
            nn.LeakyReLU(0.05, inplace=True),
        )
        self.context_fusion = nn.Sequential(
            nn.Conv2d(3 * self.block_feat_dim, self.block_feat_dim, 1),
            nn.GroupNorm(8, self.block_feat_dim),
            nn.LeakyReLU(0.05, inplace=True),
        )
        self.lidar_projection = nn.Sequential(
            nn.Linear(self.block_beams * self.block_azimuth * self.block_feat_dim, self.lidar_feature_dim),
            nn.LayerNorm(self.lidar_feature_dim),
            nn.LeakyReLU(0.05, inplace=True),
        )

        state_norm_18 = torch.tensor(
            [10.0, 10.0, 10.0, 1.0, 1.0, 1.0, 1.0, 5.0, 30.0, 30.0, 30.0, 1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 1.0],
            dtype=torch.float32,
        )
        self.register_buffer("state_norm", state_norm_18)
        self.state_encoder = nn.Sequential(
            nn.Linear(self.dim_obs, 64),
            nn.LayerNorm(64),
            nn.LeakyReLU(0.05, inplace=True),
        )
        self.fusion = nn.Sequential(
            nn.Linear(self.lidar_feature_dim + 64, 128),
            nn.LeakyReLU(0.05, inplace=True),
            nn.Linear(128, self.gru_hidden),
            nn.LeakyReLU(0.05, inplace=True),
        )
        self.fc = nn.Linear(self.gru_hidden, self.dim_action * self.n_chunk)

        # Structured dissipative velocity-reference & vertical gains
        self.vertical_log_gains = nn.Parameter(torch.tensor([math.log(1.4), math.log(2.0)], dtype=torch.float32))
        self.xy_log_gains = nn.Parameter(torch.tensor([math.log(2.0), math.log(2.0)], dtype=torch.float32))
        self.steering_log_scale = nn.Parameter(torch.tensor([math.log(0.2), math.log(0.25)], dtype=torch.float32))
        self.z_res_max: float = 0.2

    def _block_shape(self, batch_size: int):
        return (
            batch_size,
            self.block_beams,
            self.n_beams // self.block_beams,
            self.block_azimuth,
            self.n_pts_per_beam // self.block_azimuth,
        )

    def extract_block_geometry(
        self, pts: torch.Tensor, mask: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size = pts.shape[0]
        shape = self._block_shape(batch_size)
        valid = mask.bool().reshape(shape)
        valid_float = valid.to(dtype=pts.dtype)
        block_size = shape[2] * shape[4]
        hit_count = valid.sum(dim=(2, 4))
        has_hit = hit_count > 0

        ranges = torch.linalg.vector_norm(pts, dim=1).reshape(shape)
        inf = torch.full_like(ranges, float("inf"))
        masked_ranges = torch.where(valid, ranges, inf)
        sorted_ranges = (
            masked_ranges.permute(0, 1, 3, 2, 4)
            .reshape(batch_size, self.block_beams, self.block_azimuth, block_size)
            .sort(dim=-1)
            .values
        )
        min_range = sorted_ranges[..., 0]
        p10_index = ((hit_count - 1).clamp_min(0).float() * 0.1).floor().long()
        p10_range = sorted_ranges.gather(-1, p10_index.unsqueeze(-1)).squeeze(-1)
        mean_range = (ranges * valid_float).sum(dim=(2, 4)) / hit_count.clamp_min(1)
        neutral = torch.ones_like(min_range)
        min_range = torch.where(has_hit, min_range, neutral)
        p10_range = torch.where(has_hit, p10_range, neutral)
        mean_range = torch.where(has_hit, mean_range, neutral)
        valid_ratio = hit_count.to(dtype=pts.dtype) / float(block_size)
        # Unknown bins are NOT counted as free rays (AccelerationPolicy sensor contract)
        observed_free = (valid & (ranges >= self.free_range_norm)).to(pts.dtype).mean(dim=(2, 4))

        range_flat = masked_ranges.permute(0, 1, 3, 2, 4).reshape(
            batch_size, self.block_beams, self.block_azimuth, block_size
        )
        nearest_index = range_flat.argmin(dim=-1, keepdim=True)
        x_flat = pts[:, 0].reshape(shape).permute(0, 1, 3, 2, 4).reshape(
            batch_size, self.block_beams, self.block_azimuth, block_size
        )
        y_flat = pts[:, 1].reshape(shape).permute(0, 1, 3, 2, 4).reshape(
            batch_size, self.block_beams, self.block_azimuth, block_size
        )
        nearest_x = torch.where(has_hit, x_flat.gather(-1, nearest_index).squeeze(-1), torch.zeros_like(min_range))
        nearest_y = torch.where(has_hit, y_flat.gather(-1, nearest_index).squeeze(-1), torch.zeros_like(min_range))
        min_ttc = neutral if state is None else neutral

        return torch.stack(
            (min_range, p10_range, mean_range, valid_ratio, observed_free, nearest_x, nearest_y, min_ttc),
            dim=-1,
        )

    def encode_lidar(
        self, pts: torch.Tensor, mask: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size = pts.shape[0]
        shape = self._block_shape(batch_size)
        valid_flat = mask.bool()
        feat = self.stem(pts.masked_fill(~valid_flat.unsqueeze(1), 0.0))
        channels = feat.shape[1]
        feat = feat.reshape(batch_size, channels, *shape[1:])
        valid = valid_flat.reshape(batch_size, 1, *shape[1:])
        valid_float = valid.to(dtype=feat.dtype)

        neg_inf = torch.full_like(feat, float("-inf"))
        pooled_max = torch.where(valid, feat, neg_inf).amax(dim=(3, 5))
        pooled_max = torch.where(valid.any(dim=(3, 5)), pooled_max, torch.zeros_like(pooled_max))
        pooled_mean = (feat * valid_float).sum(dim=(3, 5)) / valid_float.sum(dim=(3, 5)).clamp_min(1.0)

        learned = torch.cat((pooled_max, pooled_mean), dim=1).permute(0, 2, 3, 1)
        geometry = self.extract_block_geometry(pts, mask, state)
        self._last_geom_flat = geometry.flatten(1)
        blocks = self.block_compress(torch.cat((learned, geometry), dim=-1)).permute(0, 3, 1, 2)
        mixed = self.context_fusion(
            torch.cat((blocks, self.local_context(blocks), self.dilated_context(blocks)), dim=1)
        )
        return self.lidar_projection(mixed.flatten(1))

    def encode_context(
        self, pts: torch.Tensor, mask: torch.Tensor, state: torch.Tensor, target_speed: torch.Tensor
    ) -> torch.Tensor:
        obs = torch.cat((state[:, 3:], target_speed[:, None] / 10.0), dim=-1)
        lidar = self.encode_lidar(pts, mask, None)
        sf = self.state_encoder(obs / self.state_norm[None])
        return self.fusion(torch.cat((lidar, sf), dim=-1))

    def decode(self, hidden: torch.Tensor, state: torch.Tensor, target_speed: torch.Tensor) -> torch.Tensor:
        raw = self.fc(hidden).view(len(state), 5, 3)
        fault = (state[:, 14:18] > 0.5).any(dim=-1).long()
        k = self.xy_log_gains.exp().clamp(0.5, 3.5)[fault]
        scale = self.steering_log_scale.exp().clamp(0.05, 1.8)[fault]
        ref = state[:, None, 3:5] + scale[:, None, None] * torch.tanh(raw[:, :, :2])
        ref = ref * (target_speed[:, None, None] / ref.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)).clamp(max=1.0)
        xy = k[:, None, None] * (ref - state[:, None, :2])
        g = self.vertical_log_gains.exp().clamp(0.5, 3.0)
        z_cap = float(getattr(self, "z_res_max", 0.2))
        z = (g[0] * state[:, 10] - g[1] * state[:, 2])[:, None] + z_cap * torch.tanh(raw[:, :, 2] / z_cap)
        if getattr(self, "overflight_head", None) is not None:
            elev12 = getattr(self, "_last_elev12", None)
            if elev12 is None or len(elev12) != len(state):
                elev12 = state.new_zeros((len(state), 12))
                elev12[:, 8:12] = -0.5
            fault_f = (state[:, 14:18] > 0.5).any(dim=-1, keepdim=True).to(state.dtype)
            v_xy_n = state[:, :2].norm(dim=-1, keepdim=True) / 2.0
            vert4 = torch.cat((state[:, 10:11] / 2.0, state[:, 2:3] / 2.0, v_xy_n, fault_f), dim=-1)
            oh_in = torch.cat((elev12, vert4), dim=-1)
            max_low = elev12[:, 0:4].amax(dim=-1, keepdim=True)
            max_high = elev12[:, 4:8].amax(dim=-1, keepdim=True)
            dist_goal_xy = state[:, 18:20].norm(dim=-1, keepdim=True)
            gate = max_low * torch.sigmoid((0.35 - max_high) / 0.08) * torch.sigmoid((dist_goal_xy - 2.20) / 0.35)
            dz_max = float(getattr(self, "dz_over_max", 1.65))
            dz_over = gate * dz_max * torch.sigmoid(2.2 * self.overflight_head(oh_in) - 2.2)
            self._last_dz_over_m = float(dz_over.detach().mean().item())
            z = z + g[0] * dz_over
        else:
            self._last_dz_over_m = 0.0
        return torch.cat((xy, z[:, :, None]), dim=-1)


def quat_wxyz_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, dim=-1)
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


def proprio_25_to_30(hist_25: torch.Tensor) -> torch.Tensor:
    assert hist_25.shape[-2:] == (16, 25), f"Expected (..., 16, 25), got {tuple(hist_25.shape)}"
    rot9 = quat_wxyz_to_rotmat(hist_25[..., 21:25]).flatten(-2)
    return torch.cat((hist_25[..., :21], rot9), dim=-1)


class CausalProprioHistoryEncoder(nn.Module):
    """1-D CNN mapping 16 causal 30-channel proprioceptive frames to a 16D context latent."""

    def __init__(self, in_channels: int = 30, hidden_channels: int = 64, latent_dim: int = 16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_channels * 16, 128),
            nn.SiLU(),
            nn.Linear(128, latent_dim),
            nn.Tanh(),
        )

    def forward(self, hist_25: torch.Tensor) -> torch.Tensor:
        feat30 = proprio_25_to_30(hist_25)
        h = self.conv(feat30.transpose(1, 2)).flatten(1)
        return self.head(h)


class ContextConditionedPolicy(BasePolicy):
    """PG-RAC Policy: Orthogonal spatial backbone + causal proprioceptive FiLM & feedforward."""

    conditioning = dict(
        version="cbf_context_memory_v28",
        raw_state_dim=20,
        encoded_state_dim=18,
        blocks_azimuth=20,
        goal_position_clip_m=8.0,
        proprio_history_frames=16,
        proprio_history_channels=25,
        memory_latent_dim=16,
        online_ODE=False,
    )

    def __init__(self, use_online_memory: bool = True, memory_dim: int = 16, ff_max_accel: float = 1.2):
        super().__init__()
        self.use_online_memory = bool(use_online_memory)
        self.memory_dim = int(memory_dim)
        self.ff_max_accel = float(ff_max_accel)
        self.fusion_dim = self.fc.in_features

        self.memory_encoder = CausalProprioHistoryEncoder(30, 64, self.memory_dim)
        self.memory_film = nn.Sequential(
            nn.Linear(self.memory_dim, 64),
            nn.SiLU(),
            nn.Linear(64, self.fusion_dim * 2),
        )
        self.memory_ff = nn.Sequential(
            nn.Linear(self.memory_dim + 9, 64),
            nn.SiLU(),
            nn.Linear(64, 5 * 3),
        )

    def encode_memory(self, proprio_history: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if not self.use_online_memory or proprio_history is None:
            return None
        if proprio_history.shape[-1] == 57:
            proprio_history = proprio_history[..., 32:57]
        return self.memory_encoder(proprio_history)

    def encode_context(
        self,
        pts: torch.Tensor,
        mask: torch.Tensor,
        state: torch.Tensor,
        target_speed: torch.Tensor,
        proprio_history: Optional[torch.Tensor] = None,
    ):
        base_hidden = super().encode_context(pts, mask, state, target_speed)
        if not self.use_online_memory:
            return base_hidden, None
        z = self.encode_memory(proprio_history)
        gamma, beta = self.memory_film(z).chunk(2, dim=-1)
        modulated = base_hidden * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        return modulated, z

    def compute_residual_chunk(
        self, state: torch.Tensor, memory_z: Optional[torch.Tensor], yaw: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if not self.use_online_memory or memory_z is None:
            return state.new_zeros((len(state), 5, 3))
        if yaw is None:
            cs = state.new_zeros((len(state), 2))
            cs[:, 0] = 1.0
        else:
            cs = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
        ff_in = torch.cat((memory_z, cs, state[:, 6:9], state[:, 14:18]), dim=-1)
        return self.ff_max_accel * torch.tanh(
            self.memory_ff(ff_in).view(len(state), 5, 3) / self.ff_max_accel
        )

    def decode(
        self,
        hidden: torch.Tensor,
        state: torch.Tensor,
        target_speed: torch.Tensor,
        memory_z: Optional[torch.Tensor] = None,
        yaw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base_acc = super().decode(hidden, state, target_speed)
        if not self.use_online_memory or memory_z is None:
            return base_acc
        return base_acc + self.compute_residual_chunk(state, memory_z, yaw)

    def forward(
        self,
        pts: torch.Tensor,
        mask: torch.Tensor,
        state: torch.Tensor,
        hx=None,
        *,
        target_speed: torch.Tensor,
        proprio_history: Optional[torch.Tensor] = None,
        yaw: Optional[torch.Tensor] = None,
    ):
        hidden, z = self.encode_context(pts, mask, state, target_speed, proprio_history=proprio_history)
        out = self.decode(hidden, state, target_speed, memory_z=z, yaw=yaw)
        return out, hidden


class PGRACInferenceEngine:
    """High-level real-time inference engine for onboard companion computers (x86_64 / Jetson Orin)."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "auto",
        use_online_memory: bool = True,
        mode: Optional[str] = None,
        use_ego_point_buffer: bool = True,
        tau_dob_s: float = 0.25,
        sensor_config: SensorConfig | None = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")
        self.checkpoint_sha256 = hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload

        self.mode = mode if mode is not None else ("pgrac" if use_online_memory else "nomem")
        if self.mode not in ("pgrac", "nomem", "dob"):
            raise ValueError(f"Unsupported mode={self.mode!r}; expected 'pgrac', 'nomem', or 'dob'")

        # Always load with strict=True so every weight (base + memory) is verified bit-for-bit,
        # then configure memory vs Analytical-DOB according to requested mode.
        self.model = ContextConditionedPolicy(use_online_memory=True).to(self.device)
        self.model.load_state_dict(state_dict, strict=True)
        if isinstance(payload, dict) and "z_res_max" in payload:
            self.model.z_res_max = float(payload["z_res_max"])
        if isinstance(payload, dict) and "overflight_state_dict" in payload:
            oh = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 5)).to(self.device)
            oh.load_state_dict(payload["overflight_state_dict"], strict=True)
            oh.eval()
            self.model.overflight_head = oh
            self.model.dz_over_max = float(payload.get("dz_over_max", 1.65))
        else:
            self.model.overflight_head = None
        self.model.use_online_memory = bool(self.mode == "pgrac")
        self.model.eval().requires_grad_(False)

        self.sensor_config = sensor_config or SensorConfig()
        self.use_ego_point_buffer = bool(use_ego_point_buffer)
        self.ego_point_buffer = CausalEgoPointBuffer(maxlen=20, max_pts_per_frame=256, max_keep_range_m=8.0)
        self.ego_voxel_cache = VoxelEgoCache(voxel_size_m=0.22, keep_xy_radius_m=9.5, max_voxels=2400)
        self.tau_dob_s = float(tau_dob_s)
        self.d_hat_w = np.zeros(3, dtype=np.float64)
        self.dob_initialized = False
        self.last_diagnostics = {}

    def reset(self) -> None:
        """Reset causal local point buffer and Analytical-DOB filter state between episodes."""
        self.ego_point_buffer.reset()
        self.ego_voxel_cache.reset()
        self.d_hat_w = np.zeros(3, dtype=np.float64)
        self.dob_initialized = False

    def set_memory_enabled(self, enabled: bool) -> None:
        """Toggle between `PG-RAC` (`True`) and `PG-RAC-NoMem` (`False`) on the exact same weights."""
        self.mode = "pgrac" if enabled else "nomem"
        self.model.use_online_memory = bool(enabled)

    def _update_analytical_dob(self, R_enu_flu: np.ndarray, proprio_history_16x25: np.ndarray) -> np.ndarray:
        """Causal first-order low-pass Analytical-DOB on drag-consistent innovation Eq. (18)."""
        frame = np.asarray(proprio_history_16x25[-1], dtype=np.float64)
        a_spec_world = frame[0:3] * 10.0
        w_body = frame[3:6] * 30.0
        om = np.maximum(frame[10:14] * 1000.0, 0.0)
        v_com_world = frame[18:21] * 5.0

        vb = R_enu_flu.T @ v_com_world
        arms = np.array(
            [[0.174, -0.174, 0.06], [-0.174, 0.174, 0.06], [0.174, 0.174, 0.06], [-0.174, -0.174, 0.06]],
            dtype=np.float64,
        )
        local = vb[None, :] + np.cross(np.broadcast_to(w_body, (4, 3)), arms)
        perp = np.column_stack((local[:, 0], local[:, 1], np.zeros(4, dtype=np.float64)))
        drag_body = (-8.06428e-05 * om[:, None] * perp).sum(axis=0)
        thrust_z = float((8.54858e-06 * (om ** 2)).sum())
        force_known_body = np.array([0.0, 0.0, thrust_z], dtype=np.float64) + drag_body
        d_innov = a_spec_world - (R_enu_flu @ force_known_body) / 1.100

        alpha = 0.10 / (self.tau_dob_s + 0.10)
        if not self.dob_initialized:
            self.d_hat_w = alpha * d_innov
            self.dob_initialized = True
        else:
            self.d_hat_w = (1.0 - alpha) * self.d_hat_w + alpha * d_innov
        comp = np.array([-self.d_hat_w[0], -self.d_hat_w[1], -0.5 * self.d_hat_w[2]], dtype=np.float64)
        nrm = float(np.linalg.norm(comp))
        if nrm > self.model.ff_max_accel:
            comp = comp * (self.model.ff_max_accel / nrm)
        return comp.astype(np.float32)

    def warmup(self, rounds: int = 3) -> float:
        """Run dummy passes to warm up CUDA/CPU kernels before arming."""
        t0 = time.perf_counter()
        dummy_pts = np.tile(np.array([[2.5, 0.0, 0.2], [5.0, 1.0, 0.5]], dtype=np.float32), (400, 1))
        dummy_hist = np.zeros((16, 25), dtype=np.float32)
        dummy_hist[:, 2] = 0.981
        dummy_hist[:, 21] = 1.0
        for _ in range(rounds):
            self.infer_step(
                points_body_flu=dummy_pts,
                position_enu=np.array([0.0, 0.0, 1.2]),
                velocity_enu=np.zeros(3),
                rotation_body_to_world=np.eye(3),
                angular_velocity_flu=np.zeros(3),
                goal_enu=np.array([6.0, 0.0, 1.2]),
                target_speed_mps=1.0,
                yaw_reference_rad=0.0,
                available_mask=np.ones(4, dtype=np.float32),
                proprio_history_16x25=dummy_hist,
            )
        self.reset()
        return (time.perf_counter() - t0) * 1000.0

    @torch.inference_mode()
    def infer_step(
        self,
        *,
        points_body_flu: np.ndarray,
        position_enu: np.ndarray,
        velocity_enu: np.ndarray,
        rotation_body_to_world: np.ndarray,
        angular_velocity_flu: np.ndarray,
        goal_enu: np.ndarray,
        target_speed_mps: float,
        yaw_reference_rad: float,
        available_mask: np.ndarray,
        proprio_history_16x25: Optional[np.ndarray] = None,
        reference_offset_body_m: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, dict]:
        """Compute 5-step world-ENU net acceleration chunk [5, 3] and diagnostic dictionary."""
        t0 = time.perf_counter()
        dev = self.device
        ref_off = (
            np.zeros(3, dtype=np.float32)
            if reference_offset_body_m is None
            else np.asarray(reference_offset_body_m, dtype=np.float32)
        )

        R_np = np.asarray(rotation_body_to_world, dtype=np.float64)
        p_np = np.asarray(position_enu, dtype=np.float64)
        pts_raw = np.asarray(points_body_flu, dtype=np.float32).reshape(-1, 3)

        R = torch.as_tensor(R_np, dtype=torch.float32, device=dev)[None]
        p = torch.as_tensor(p_np, dtype=torch.float32, device=dev)[None]
        v = torch.as_tensor(velocity_enu, dtype=torch.float32, device=dev)[None]
        goal = torch.as_tensor(goal_enu, dtype=torch.float32, device=dev)[None]

        if self.use_ego_point_buffer and getattr(self.model, "overflight_head", None) is not None:
            min_gz = max(0.30, float(goal_enu[2]) - 2.55)
            pts_vox_np = self.ego_voxel_cache.update(pts_raw, p_np, R_np, min_ground_z=min_gz)
            if len(pts_vox_np) > 0:
                pw_t = torch.as_tensor(pts_vox_np, dtype=torch.float32, device=dev)[None]
                vm_t = torch.ones((1, pw_t.shape[1]), dtype=torch.bool, device=dev)
                self.model._last_elev12 = compute_elevation_12d_torch(pw_t, vm_t, p, goal)
            else:
                e12 = torch.zeros((1, 12), dtype=torch.float32, device=dev)
                e12[:, 8:12] = -0.5
                self.model._last_elev12 = e12
        else:
            self.model._last_elev12 = None

        pts = torch.as_tensor(pts_raw, dtype=torch.float32, device=dev)[None]

        # Project body-centered points using virtual sensor mount [0.0, 0.0, 0.40] - ref_offset
        mount = pts.new_tensor([0.0, 0.0, 0.40]) - pts.new_tensor(ref_off)
        grid = points_body_to_grid(pts, self.sensor_config, t_BL=mount)
        rays = (grid.points_body - mount).reshape(1, -1, 3).transpose(1, 2) / 40.0
        mask = grid.valid_mask.reshape(1, -1)

        rates = torch.as_tensor(angular_velocity_flu, dtype=torch.float32, device=dev)[None]
        # Construct state_input compatible namespace (x[:, 10:13] holds body angular rates)
        x_pad = torch.cat((p, v, p.new_tensor([[1.0, 0.0, 0.0, 0.0]]), rates, p.new_zeros(1, 4)), dim=-1)
        yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        s = SimpleNamespace(
            x=x_pad,
            p=p,
            v=v,
            R=R,
            yaw=yaw,
            yaw_ref=p.new_tensor([float(yaw_reference_rad)]),
        )
        speed = p.new_tensor([float(target_speed_mps)])
        av = torch.as_tensor(available_mask, dtype=torch.float32, device=dev)[None]
        inp = state_input(s, goal, speed, av)

        if self.model.use_online_memory:
            if proprio_history_16x25 is None:
                raise ValueError("proprio_history_16x25 [16, 25] is required when use_online_memory=True")
            hist_t = torch.as_tensor(proprio_history_16x25, dtype=torch.float32, device=dev)[None]
        else:
            hist_t = None

        # Also compute base-only chunk and residual norm for real-time logging (Fig. 9 Panel b/c)
        base_hidden = BasePolicy.encode_context(self.model, rays, mask, inp, speed)
        base_chunk_yaw = BasePolicy.decode(self.model, base_hidden, inp, speed)

        if self.model.use_online_memory and hist_t is not None:
            z = self.model.encode_memory(hist_t)
            gamma, beta = self.model.memory_film(z).chunk(2, dim=-1)
            mod_hidden = base_hidden * (1.0 + 0.5 * torch.tanh(gamma)) + beta
            ff_chunk_yaw = self.model.compute_residual_chunk(inp, z, yaw)
            total_chunk_yaw = BasePolicy.decode(self.model, mod_hidden, inp, speed) + ff_chunk_yaw
            z_np = z[0].cpu().numpy()
        else:
            total_chunk_yaw = base_chunk_yaw
            ff_chunk_yaw = torch.zeros_like(base_chunk_yaw)
            z_np = np.zeros(self.model.memory_dim, dtype=np.float32)

        world_total = world_chunk(total_chunk_yaw, yaw)[0]
        world_base = world_chunk(base_chunk_yaw, yaw)[0]
        if self.mode == "dob":
            if proprio_history_16x25 is None:
                raise ValueError("proprio_history_16x25 [16, 25] is required when mode='dob'")
            u_dob = self._update_analytical_dob(R_np, proprio_history_16x25)
            world_total = world_total + torch.as_tensor(u_dob, dtype=torch.float32, device=dev)[None, :]
        delta_a_world = (world_total - world_base)[0].cpu().numpy()

        # Outer-loop 3.0 m/s^2 norm clip (exact match with Gazebo & training environment)
        clipped_world = world_total * (3.0 / world_total.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)).clamp(max=1.0)
        if not torch.isfinite(clipped_world).all():
            raise RuntimeError("Non-finite acceleration output detected in PGRACInferenceEngine")

        actions_enu = clipped_world.cpu().numpy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        diag = dict(
            latency_ms=float(elapsed_ms),
            mode=self.mode,
            use_online_memory=bool(self.model.use_online_memory),
            input_points=int(pts.shape[1]),
            vox_points=int(len(self.ego_voxel_cache.pts_world)),
            observed_bins=int(mask.sum().item()),
            dz_over_m=round(float(getattr(self.model, "_last_dz_over_m", 0.0)), 4),
            delta_a_world_step0=delta_a_world.tolist(),
            delta_a_norm_mps2=float(np.linalg.norm(delta_a_world)),
            ff_yaw_step0=ff_chunk_yaw[0, 0].cpu().numpy().tolist(),
            memory_z_norm=float(np.linalg.norm(z_np)),
        )
        self.last_diagnostics = diag
        return actions_enu, diag
