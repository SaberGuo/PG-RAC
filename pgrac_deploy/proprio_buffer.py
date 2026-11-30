"""Strictly causal 16-frame 25-channel proprioceptive ring buffer & PX4 frame transforms.

Implements:
1. Exact PX4 `VehicleOdometry` / `SensorCombined` (NED world, FRD body) <-> PG-RAC (ENU world, FLU body)
   coordinate conversions.
2. Real-airframe dynamic similarity scaling for custom takeoff mass `m_real` and rotor thrust coefficient
   `k_{f,real}` so that steady-state hover maps to the exact normalized rotor thrust and rotor speed
   operating point seen by the physics-guided proprioceptive encoder (`m_ref = 1.10 kg`), preserving
   nominal neutrality (`||Delta a_ff|| approx 0` in calm air) without retraining!
3. Strictly causal 16-frame x 25-channel history assembly (`10 Hz`, matching `V28Policy`).
"""
from __future__ import annotations

import collections
from dataclasses import dataclass
import math
from typing import Optional
import numpy as np


# Permutation matrices:
# ENU <-> NED: x_enu = y_ned (East), y_enu = x_ned (North), z_enu = -z_ned (Up)
P_ENU_FROM_NED = np.array(
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
    dtype=np.float64,
)
# FLU <-> FRD: x_flu = x_frd (Forward), y_flu = -y_frd (Left), z_flu = -z_frd (Up)
P_FLU_FROM_FRD = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


def quat_wxyz_to_rotmat_np(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1.0e-12)
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat_wxyz_np(R: np.ndarray) -> np.ndarray:
    """Shepperd's method for proper 3x3 rotation matrix -> unit quaternion [w, x, y, z]."""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    if q[0] < 0.0:
        q = -q
    return q / max(np.linalg.norm(q), 1.0e-12)


def px4_ned_frd_to_enu_flu(
    pos_ned: np.ndarray,
    vel_ned: np.ndarray,
    q_ned_frd_wxyz: np.ndarray,
    omega_frd: np.ndarray,
    accel_frd: Optional[np.ndarray] = None,
) -> dict:
    """Convert PX4 VehicleOdometry/SensorCombined (NED/FRD) into PG-RAC (ENU/FLU) coordinates."""
    p_enu = P_ENU_FROM_NED @ np.asarray(pos_ned, dtype=np.float64)
    v_enu = P_ENU_FROM_NED @ np.asarray(vel_ned, dtype=np.float64)
    R_ned_frd = quat_wxyz_to_rotmat_np(q_ned_frd_wxyz)
    # R_enu_flu maps FLU body vectors -> ENU world vectors:
    # v_enu = P_ENU_FROM_NED @ R_ned_frd @ P_FLU_FROM_FRD^T @ v_flu
    R_enu_flu = P_ENU_FROM_NED @ R_ned_frd @ P_FLU_FROM_FRD.T
    q_enu_flu_wxyz = rotmat_to_quat_wxyz_np(R_enu_flu)
    w_flu = P_FLU_FROM_FRD @ np.asarray(omega_frd, dtype=np.float64)
    out = dict(
        position_enu=p_enu,
        velocity_enu=v_enu,
        R_enu_flu=R_enu_flu,
        quat_enu_flu_wxyz=q_enu_flu_wxyz,
        omega_flu=w_flu,
    )
    if accel_frd is not None:
        # PX4 accelerometer measures specific force (f = a - g, so [0, 0, -9.81] in FRD hover -> [0, 0, +9.81] in FLU hover)
        out["specific_force_flu"] = P_FLU_FROM_FRD @ np.asarray(accel_frd, dtype=np.float64)
    return out


def enu_accel_to_px4_ned(accel_enu: np.ndarray, yaw_enu_rad: float) -> tuple[np.ndarray, float]:
    """Convert PG-RAC world-ENU net acceleration [ax, ay, az] and yaw_enu -> PX4 NED TrajectorySetpoint."""
    a_ned = P_ENU_FROM_NED.T @ np.asarray(accel_enu, dtype=np.float64)
    # In ENU, yaw=0 points East (+X_enu) and increases CCW toward North (+Y_enu).
    # In NED, yaw=0 points North (+X_ned) and increases CW toward East (+Y_ned): yaw_ned = pi/2 - yaw_enu.
    yaw_ned = math.atan2(math.sin(0.5 * math.pi - yaw_enu_rad), math.cos(0.5 * math.pi - yaw_enu_rad))
    return a_ned.astype(np.float32), float(yaw_ned)


@dataclass
class AirframeScalingConfig:
    """Dynamic similarity scaling between real hardware airframe and 1.10 kg training reference."""

    ref_mass_kg: float = 1.100
    ref_k_f: float = 8.54858e-06
    ref_max_force_N: float = 8.54858
    ref_max_speed_radps: float = 1000.0

    real_mass_kg: float = 1.100
    real_k_f: float = 8.54858e-06
    com_offset_flu_m: tuple[float, float, float] = (0.013652, 0.0, 0.026685)
    reference_offset_flu_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def mass_ratio_ref_over_real(self) -> float:
        return float(self.ref_mass_kg) / max(float(self.real_mass_kg), 1.0e-4)

    @property
    def rpm_similarity_scale(self) -> float:
        """Scale real rotor speed rad/s into equivalent reference rad/s at identical specific force."""
        return math.sqrt(
            (float(self.ref_mass_kg) / max(float(self.real_mass_kg), 1.0e-4))
            * (float(self.real_k_f) / max(float(self.ref_k_f), 1.0e-12))
        )


class CausalProprioBuffer:
    """Maintains the 16-frame x 25-channel causal proprioceptive ring buffer at 10 Hz."""

    def __init__(self, scaling: Optional[AirframeScalingConfig] = None):
        self.scaling = scaling or AirframeScalingConfig()
        self.com_body = np.asarray(self.scaling.com_offset_flu_m, dtype=np.float64)
        self.ref_offset = np.asarray(self.scaling.reference_offset_flu_m, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self.buffer: collections.deque[np.ndarray] = collections.deque(maxlen=16)
        self.prev_omega: Optional[np.ndarray] = None
        self.prev_stamp: Optional[float] = None

    def push_observation(
        self,
        *,
        stamp_s: float,
        R_enu_flu: np.ndarray,
        quat_enu_flu_wxyz: np.ndarray,
        vel_enu_mps: np.ndarray,
        omega_flu_radps: np.ndarray,
        specific_force_flu_mps2: np.ndarray,
        rotor_speeds_radps: Optional[np.ndarray] = None,
        rotor_forces_real_N: Optional[np.ndarray] = None,
        available_mask_4d: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Push one causal 10 Hz proprioceptive frame and return the [16, 25] float32 window.

        Channel layout (exact match with `V28Policy` / `ContextConditionedPolicy`):
          0:3   world-ENU COM specific force / 10
          3:6   body-FLU angular velocity / 30
          6:10  mass-normalized rotor thrust u_equiv / MAX_FORCE
          10:14 dynamic-similarity rotor speed omega_equiv / MAX_SPEED
          14:18 causally observed rotor availability in {0, 1}^4
          18:21 world-ENU COM velocity / 5
          21:25 unit quaternion (w, x, y, z) in ENU/FLU convention
        """
        R = np.asarray(R_enu_flu, dtype=np.float64).reshape(3, 3)
        q_wxyz = np.asarray(quat_enu_flu_wxyz, dtype=np.float64).reshape(4)
        q_wxyz = q_wxyz / max(np.linalg.norm(q_wxyz), 1.0e-12)
        v = np.asarray(vel_enu_mps, dtype=np.float64).reshape(3)
        w = np.asarray(omega_flu_radps, dtype=np.float64).reshape(3)
        f_body = np.asarray(specific_force_flu_mps2, dtype=np.float64).reshape(3)

        if self.prev_stamp is not None and stamp_s > self.prev_stamp + 1.0e-5 and self.prev_omega is not None:
            alpha = (w - self.prev_omega) / (stamp_s - self.prev_stamp)
        else:
            alpha = np.zeros(3, dtype=np.float64)
        self.prev_omega = w.copy()
        self.prev_stamp = float(stamp_s)

        # Lever-arm compensation from IMU/base origin to COM, rotated to world ENU
        spec_com_body = f_body + np.cross(alpha, self.com_body) + np.cross(w, np.cross(w, self.com_body))
        spec_world_norm = (R @ spec_com_body) / 10.0

        av = (
            np.ones(4, dtype=np.float64)
            if available_mask_4d is None
            else np.asarray(available_mask_4d, dtype=np.float64).reshape(4)
        )

        # Compute mass-equivalent rotor thrust & speed so calm hover matches training trim
        if rotor_speeds_radps is not None:
            omega_real = np.asarray(rotor_speeds_radps, dtype=np.float64).reshape(4)
            omega_equiv = omega_real * self.scaling.rpm_similarity_scale
            if rotor_forces_real_N is not None:
                f_equiv = np.asarray(rotor_forces_real_N, dtype=np.float64).reshape(4) * self.scaling.mass_ratio_ref_over_real
            else:
                f_equiv = self.scaling.ref_k_f * np.square(omega_equiv)
        elif rotor_forces_real_N is not None:
            f_equiv = np.asarray(rotor_forces_real_N, dtype=np.float64).reshape(4) * self.scaling.mass_ratio_ref_over_real
            omega_equiv = np.sqrt(np.clip(f_equiv / self.scaling.ref_k_f, 0.0, None))
        else:
            # Fallback if ESC telemetry is temporarily absent: quasi-static collective estimate
            total_f_equiv = self.scaling.ref_mass_kg * max(float(np.linalg.norm(spec_com_body)), 0.1)
            active = np.maximum(av.sum(), 1.0)
            f_equiv = av * (total_f_equiv / active)
            omega_equiv = np.sqrt(np.clip(f_equiv / self.scaling.ref_k_f, 0.0, None))

        v_com_world = v + R @ np.cross(w, self.com_body - self.ref_offset)

        frame = np.concatenate(
            [
                spec_world_norm,
                w / 30.0,
                f_equiv / self.scaling.ref_max_force_N,
                omega_equiv / self.scaling.ref_max_speed_radps,
                av,
                v_com_world / 5.0,
                q_wxyz,
            ]
        ).astype(np.float32)

        if not self.buffer:
            for _ in range(16):
                self.buffer.append(frame)
        else:
            self.buffer.append(frame)
        return np.stack(self.buffer, axis=0)
