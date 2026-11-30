"""Healthy SO(3) mixer and nonlinear C0 SQP single-rotor-loss allocator for PX4 deployment.

Wraps the compiled `libnative_api.so` / `libnative_api.dylib` solver in `native_c0/`
and outputs both physical rotor thrusts [N] and normalized PX4 `ActuatorMotors` commands
in [0, 1]^4 (`motor 0 = 0.0` during single-rotor cutoff in Regimes F and FW).
"""
from __future__ import annotations

import ctypes as C
import json
import math
from pathlib import Path
import platform
from typing import Optional
import numpy as np


class C0FaultAllocator:
    """Real-time 50 Hz inner-loop allocator supporting healthy SO(3) and Motor-0 C0 SQP."""

    def __init__(
        self,
        config_dir: Optional[str | Path] = None,
        native_lib_path: Optional[str | Path] = None,
        real_mass_kg: Optional[float] = None,
        real_k_f: Optional[float] = None,
        max_rotor_speed_radps: float = 1000.0,
    ):
        pkg_root = Path(__file__).resolve().parents[1]
        default_cfg = pkg_root / "configs" if (pkg_root / "configs").exists() else (pkg_root / "config")
        cfg_dir = Path(config_dir) if config_dir else default_cfg
        self.control_spec = json.loads((cfg_dir / "CONTROL_SPEC.json").read_text())
        self.physics_spec = json.loads((cfg_dir / "PHYSICS_SPEC.json").read_text())

        self.ref_mass_kg = float(self.physics_spec["mass_kg"])
        self.ref_k_f = float(self.physics_spec["motor_constant"])
        self.ref_max_force_N = self.ref_k_f * (float(self.physics_spec["motor_max_radps"]) ** 2)

        self.real_mass_kg = float(real_mass_kg) if real_mass_kg is not None else self.ref_mass_kg
        self.real_k_f = float(real_k_f) if real_k_f is not None else self.ref_k_f
        self.max_rotor_speed_radps = float(max_rotor_speed_radps)

        I = np.asarray(self.physics_spec["inertia_body_kgm2"], dtype=np.float64).reshape(3, 3)
        G = np.vstack(
            [
                np.ones((1, 4), dtype=np.float64),
                np.asarray(self.physics_spec["torque_per_N"], dtype=np.float64).reshape(3, 4),
            ]
        )
        self.inertia = I
        self.inv_G = np.linalg.inv(G)

        self.lib = self._try_load_native_lib(native_lib_path)
        self.reset()

    def _try_load_native_lib(self, explicit_path: Optional[str | Path]):
        native_dir = Path(__file__).resolve().parent / "native_c0"
        ext = "dylib" if platform.system() == "Darwin" else "so"
        cand = Path(explicit_path) if explicit_path else (native_dir / f"libnative_api.{ext}")
        if not cand.exists():
            return None
        lib = C.CDLL(str(cand))
        ptr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
        lib.native_replay.argtypes = [ptr, ptr, ptr, C.c_int, ptr, ptr]
        lib.native_replay.restype = None
        lib.native_fault_map.argtypes = [ptr, ptr, ptr, ptr]
        lib.native_fault_map.restype = None
        return lib

    @property
    def has_native_c0(self) -> bool:
        return self.lib is not None

    def reset(self) -> None:
        trim = np.asarray(self.control_spec["trim_rpm_normalized"], dtype=np.float64)
        self.plan = np.tile(trim, 8)
        self.started = False
        self.last_cost = 0.0

    def compute_healthy_so3(
        self,
        *,
        R_enu_flu: np.ndarray,
        omega_flu_radps: np.ndarray,
        accel_enu_mps2: np.ndarray,
        yaw_ref_rad: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Geometric SO(3) attitude + thrust allocator -> (rotor_forces_N[4], actuator_norm[4])."""
        acc = np.asarray(accel_enu_mps2, dtype=np.float64).reshape(3)
        nrm = np.linalg.norm(acc)
        if nrm > 3.0:
            acc = acc * (3.0 / nrm)
        f_vec = acc + np.array([0.0, 0.0, 9.81], dtype=np.float64)
        up = f_vec / max(np.linalg.norm(f_vec), 1.0e-8)
        heading = np.array([math.cos(yaw_ref_rad), math.sin(yaw_ref_rad), 0.0], dtype=np.float64)
        left = np.cross(up, heading)
        left = left / max(np.linalg.norm(left), 1.0e-8)
        R_des = np.column_stack((np.cross(left, up), left, up))

        R = np.asarray(R_enu_flu, dtype=np.float64).reshape(3, 3)
        w = np.asarray(omega_flu_radps, dtype=np.float64).reshape(3)
        sk = 0.5 * (R_des.T @ R - R.T @ R_des)
        e_R = np.array([sk[2, 1], sk[0, 2], sk[1, 0]], dtype=np.float64)
        mass_scale = self.real_mass_kg / self.ref_mass_kg
        torque = (-e_R * np.array([1.5, 1.5, 0.8]) - w * np.array([0.35, 0.35, 0.25]) + np.cross(w, self.inertia @ w)) * mass_scale
        thrust = self.real_mass_kg * float(np.dot(f_vec, R[:, 2]))
        forces_real = np.clip(self.inv_G @ np.concatenate(([thrust], torque)), 0.05, self.real_k_f * (self.max_rotor_speed_radps ** 2))
        omega_cmd = np.sqrt(np.clip(forces_real / self.real_k_f, 0.0, None))
        u_norm = np.clip(omega_cmd / self.max_rotor_speed_radps, 0.0, 1.0)
        return forces_real.astype(np.float32), u_norm.astype(np.float32)

    def compute_fault_c0_sqp(
        self,
        *,
        position_enu: np.ndarray,
        velocity_enu: np.ndarray,
        quat_enu_flu_wxyz: np.ndarray,
        omega_flu_radps: np.ndarray,
        rotor_speeds_radps: np.ndarray,
        accel_enu_mps2: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Nonlinear C0 SQP spin-center allocator for complete loss of Motor 0 (`nu_0 = 0`).

        Requires compiled `libnative_api.so` / `libnative_api.dylib` (run `bash build_native_c0.sh`).
        Returns `(forces_real_N[4], actuator_motors_norm[4])` with `motor 0 = 0.0`.
        """
        if self.lib is None:
            raise RuntimeError(
                "libnative_api shared library not built yet! Run: bash pgrac_deploy/native_c0/build_native_c0.sh"
            )
        acc = np.asarray(accel_enu_mps2, dtype=np.float64).reshape(3)
        nrm = np.linalg.norm(acc)
        if nrm > 3.0:
            acc = acc * (3.0 / nrm)

        rpm_scale = math.sqrt((self.ref_mass_kg / self.real_mass_kg) * (self.real_k_f / self.ref_k_f))
        omega_equiv = np.asarray(rotor_speeds_radps, dtype=np.float64).reshape(4) * rpm_scale

        x17 = np.concatenate(
            [
                np.asarray(position_enu, dtype=np.float64).reshape(3),
                np.asarray(velocity_enu, dtype=np.float64).reshape(3),
                np.asarray(quat_enu_flu_wxyz, dtype=np.float64).reshape(4),
                np.asarray(omega_flu_radps, dtype=np.float64).reshape(3),
                omega_equiv,
            ]
        )
        x17 = np.ascontiguousarray(x17, dtype=np.float64)
        acc_c = np.ascontiguousarray(acc, dtype=np.float64)
        s = np.empty(16, dtype=np.float64)
        c = np.empty(19, dtype=np.float64)
        self.lib.native_fault_map(x17, acc_c, s, c)

        out_plan = np.empty(24, dtype=np.float64)
        cost = np.empty(1, dtype=np.float64)
        self.lib.native_replay(s, c, np.ascontiguousarray(self.plan, dtype=np.float64), int(self.started), out_plan, cost)
        self.plan = out_plan
        self.started = True
        self.last_cost = float(cost[0])

        # First 3 variables of C0 SQP plan are normalized reference rotor speeds for surviving motors 1, 2, 3
        u_ref_123 = np.clip(out_plan[:3], 0.0, 1.0)
        forces_ref_123 = self.ref_k_f * np.square(1000.0 * u_ref_123)
        forces_real = np.concatenate(([0.0], forces_ref_123 * (self.real_mass_kg / self.ref_mass_kg)))
        omega_real_cmd = np.sqrt(np.clip(forces_real / self.real_k_f, 0.0, None))
        u_norm = np.clip(omega_real_cmd / self.max_rotor_speed_radps, 0.0, 1.0)
        u_norm[0] = 0.0
        return forces_real.astype(np.float32), u_norm.astype(np.float32)
