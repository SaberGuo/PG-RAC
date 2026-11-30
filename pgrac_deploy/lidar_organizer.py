"""Standalone Livox Mid-360 16x100 ray-grid organizer and ROS2 PointCloud2 parser.

Preserves exact numerical parity with `newton_accel/sensor.py`:
- Sensor (L) and Body (B) frames use FLU (x: forward, y: left, z: up).
- Extrinsics: p_B = R_BL @ p_L + t_BL, default R_BL = Ry(+15 deg).
- Resamples arbitrary unorganized 3-D point clouds into a 16 x 100 elevation/azimuth
  lattice using nearest valid sensor range per bin, keeping `valid_mask=False` on
  unobserved bins (never misinterpreting missing returns as free space).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import ClassVar, NamedTuple
import numpy as np
import torch


@dataclass(frozen=True)
class SensorConfig:
    """Normalization and binning contract for Mid-360 16x100 spherical projection."""

    n_elevation: int = 16
    n_azimuth: int = 100
    min_range: float = 0.1
    max_range: float = 40.0
    frequency_hz: float = 10.0
    azimuth_min_deg: ClassVar[float] = -180.0
    azimuth_max_deg: ClassVar[float] = 180.0
    elevation_min_deg: ClassVar[float] = -7.0
    elevation_max_deg: ClassVar[float] = 52.0

    def __post_init__(self):
        for name in ("n_elevation", "n_azimuth"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("min_range", "max_range", "frequency_hz"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, Real) or not math.isfinite(val):
                raise ValueError(f"{name} must be finite and real")
        if not 0 <= self.min_range < self.max_range:
            raise ValueError("require 0 <= min_range < max_range")


DEFAULT_CONFIG = SensorConfig()


class RayBundle(NamedTuple):
    origin: torch.Tensor
    directions: torch.Tensor


class SensorGrid(NamedTuple):
    ranges: torch.Tensor
    valid_mask: torch.Tensor
    points_body: torch.Tensor
    normalized_ranges: torch.Tensor


def mid360_rotation(pitch_deg: float = 15.0, *, dtype=torch.float32, device=None) -> torch.Tensor:
    """Return R_BL = Ry(+pitch_deg), mapping sensor FLU directions into body FLU."""
    angle = math.radians(float(pitch_deg))
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=dtype, device=device)


def _extrinsics(reference: torch.Tensor, R_BL, t_BL):
    dtype, device = reference.dtype, reference.device
    if R_BL is None:
        rotation = mid360_rotation(15.0, dtype=dtype, device=device)
    else:
        rotation = torch.as_tensor(R_BL, dtype=dtype, device=device)
    translation = (
        torch.zeros(3, dtype=dtype, device=device)
        if t_BL is None
        else torch.as_tensor(t_BL, dtype=dtype, device=device)
    )
    return rotation, translation


def sensor_rays(config: SensorConfig = DEFAULT_CONFIG, *, dtype=torch.float32, device=None) -> torch.Tensor:
    az = -math.pi + (torch.arange(config.n_azimuth, dtype=dtype, device=device) + 0.5) * (
        2.0 * math.pi / config.n_azimuth
    )
    el = math.radians(config.elevation_min_deg) + (
        torch.arange(config.n_elevation, dtype=dtype, device=device) + 0.5
    ) * math.radians(config.elevation_max_deg - config.elevation_min_deg) / config.n_elevation
    el, az = torch.meshgrid(el, az, indexing="ij")
    return torch.stack((el.cos() * az.cos(), el.cos() * az.sin(), el.sin()), dim=-1)


def body_rays(config: SensorConfig = DEFAULT_CONFIG, *, R_BL=None, t_BL=None, dtype=torch.float32, device=None) -> RayBundle:
    rays = sensor_rays(config, dtype=dtype, device=device)
    rotation, translation = _extrinsics(rays, R_BL, t_BL)
    return RayBundle(translation, rays @ rotation.T)


def _point_geometry(points_body: torch.Tensor, config: SensorConfig, R_BL, t_BL, valid_mask):
    rotation, translation = _extrinsics(points_body, R_BL, t_BL)
    finite = torch.isfinite(points_body).all(dim=-1)
    if valid_mask is not None:
        finite = finite & valid_mask.bool()
    safe = torch.where(finite[..., None], points_body, translation)
    local = (safe - translation) @ rotation
    ranges = torch.linalg.vector_norm(local, dim=-1)
    finite = finite & torch.isfinite(local).all(dim=-1) & torch.isfinite(ranges)
    local = torch.where(finite[..., None], local, torch.zeros_like(local))
    azimuth = torch.remainder(torch.atan2(local[..., 1], local[..., 0]) + math.pi, 2.0 * math.pi)
    elevation = torch.atan2(local[..., 2], torch.linalg.vector_norm(local[..., :2], dim=-1))
    lower, upper = math.radians(config.elevation_min_deg), math.radians(config.elevation_max_deg)
    eps = 8.0 * torch.finfo(points_body.dtype).eps
    distance_tol = eps * ranges.abs().clamp_min(config.min_range)
    valid = (
        finite
        & (ranges > 0.0)
        & (ranges >= config.min_range - distance_tol)
        & (ranges <= config.max_range + distance_tol)
        & (elevation >= lower - eps)
        & (elevation <= upper + eps)
    )
    return ranges, azimuth, elevation, valid


def points_body_to_grid(
    points_body: torch.Tensor,
    config: SensorConfig = DEFAULT_CONFIG,
    *,
    R_BL=None,
    t_BL=None,
    valid_mask=None,
) -> SensorGrid:
    """Project (..., N, 3) body FLU points into a 16x100 nearest-return sensor grid."""
    ranges, azimuth, elevation, valid = _point_geometry(points_body, config, R_BL, t_BL, valid_mask)
    h, w = config.n_elevation, config.n_azimuth
    lower = math.radians(config.elevation_min_deg)
    span = math.radians(config.elevation_max_deg - config.elevation_min_deg)
    columns = (azimuth * (w / (2.0 * math.pi))).floor().long().clamp(0, w - 1)
    rows = ((elevation - lower) * (h / span)).floor().long().clamp(0, h - 1)
    batch, n = points_body.shape[:-2], points_body.shape[-2]
    b = math.prod(batch)
    indices = (rows * w + columns).reshape(b, n)
    distances = torch.where(valid, ranges, torch.full_like(ranges, torch.inf)).reshape(b, n)
    nearest = points_body.new_full((b, h * w), torch.inf)
    nearest.scatter_reduce_(1, indices, distances, reduce="amin", include_self=True)

    order = torch.arange(n, device=points_body.device).expand(b, n)
    is_nearest = valid.reshape(b, n) & (distances == nearest.gather(1, indices))
    candidates = torch.where(is_nearest, order, n)
    chosen = torch.full((b, h * w), n, dtype=torch.long, device=points_body.device)
    chosen.scatter_reduce_(1, indices, candidates, reduce="amin", include_self=True)
    observed = chosen < n
    padded = torch.cat((points_body.reshape(b, n, 3), points_body.new_zeros((b, 1, 3))), dim=1)
    hits = padded.gather(1, chosen[..., None].expand(b, h * w, 3))
    bundle = body_rays(config, R_BL=R_BL, t_BL=t_BL, dtype=points_body.dtype, device=points_body.device)
    miss = (bundle.origin + config.max_range * bundle.directions).reshape(1, h * w, 3)
    points = torch.where(observed[..., None], hits, miss).reshape(*batch, h, w, 3)
    metric = torch.where(observed, nearest, config.max_range).reshape(*batch, h, w)
    return SensorGrid(metric, observed.reshape(*batch, h, w), points, metric / config.max_range)


def sensor_points_to_body_flu(
    points_sensor_flu: np.ndarray,
    t_body_sensor_m: np.ndarray,
    pitch_deg: float = 15.0,
) -> np.ndarray:
    """Transform raw Livox Mid-360 points from sensor FLU frame into airframe base_link FLU frame."""
    pts = np.asarray(points_sensor_flu, dtype=np.float32).reshape(-1, 3)
    if len(pts) == 0:
        return pts
    ang = math.radians(float(pitch_deg))
    c, s = math.cos(ang), math.sin(ang)
    R_bl = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    t_bl = np.asarray(t_body_sensor_m, dtype=np.float32).reshape(1, 3)
    return pts @ R_bl.T + t_bl


def pointcloud2_to_xyz_array(msg, min_self_filter_m: float = 0.15) -> np.ndarray:
    """Fast zero-dependency parser for ROS2 `sensor_msgs/msg/PointCloud2` -> (N, 3) float32."""
    n_pts = int(msg.width) * int(msg.height)
    if n_pts <= 0 or len(msg.data) == 0:
        return np.empty((0, 3), dtype=np.float32)
    offsets = {f.name: int(f.offset) for f in msg.fields}
    if not all(k in offsets for k in ("x", "y", "z")):
        raise ValueError(f"PointCloud2 missing x/y/z fields: {list(offsets.keys())}")
    endian = ">" if getattr(msg, "is_bigendian", False) else "<"
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [f"{endian}f4", f"{endian}f4", f"{endian}f4"],
            "offsets": [offsets["x"], offsets["y"], offsets["z"]],
            "itemsize": int(msg.point_step),
        }
    )
    arr = np.ndarray(
        shape=(int(msg.height), int(msg.width)),
        dtype=dtype,
        buffer=memoryview(msg.data),
        strides=(int(msg.row_step), int(msg.point_step)),
    ).reshape(-1)
    xyz = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float32, copy=True)
    valid = np.isfinite(xyz).all(axis=1)
    if min_self_filter_m > 0.0:
        r2 = np.einsum("ij,ij->i", xyz, xyz)
        valid &= r2 >= float(min_self_filter_m) ** 2
    return xyz[valid]
