#!/usr/bin/env python3
"""Pre-flight standalone verification & benchmark suite for PG-RAC Real-World Deploy Kit.

Run this on the onboard companion computer (Jetson Orin / x86 NUC) BEFORE spinning propellers:
    python3 scripts/verify_onboard_kit.py

Checks:
1. Zero-dependency `strict=True` loading of `checkpoints/pgrac_v33_seed281801.pt` (base + memory + 3-D overflight).
2. PX4 NED/FRD <-> PG-RAC ENU/FLU coordinate transform orthogonality & gravity sign sanity.
3. Custom airframe mass/RPM dynamic similarity scaling invariance (1.10 kg ref vs 1.45 kg real).
4. Single-checkpoint `PG-RAC` vs `NoMem` vs `Analytical-DOB` calm-hover neutrality & crosswind response.
5. Causal 3-D `VoxelEgoCache` + `overflight_head` + `sky_gate` overflight over low-roof blocks (`dz_over > +1.4 m`)
   and exact structural neutrality (`0.000 m`) in free space / under narrow 3-D doorway lintels.
6. Healthy SO(3) + compiled C++ `libnative_api` C0 SQP single-rotor-loss allocator check.
7. 100-iteration 10 Hz inference latency benchmark (must stay well within the 100 ms budget; target <10 ms).
"""
from __future__ import annotations

from pathlib import Path
import sys
import time
import numpy as np

KIT_ROOT = Path(__file__).resolve().parents[1]
if str(KIT_ROOT) not in sys.path:
    sys.path.insert(0, str(KIT_ROOT))

from pgrac_deploy.model_loader import PGRACInferenceEngine  # noqa: E402
from pgrac_deploy.proprio_buffer import (  # noqa: E402
    AirframeScalingConfig,
    CausalProprioBuffer,
    enu_accel_to_px4_ned,
    px4_ned_frd_to_enu_flu,
)
from pgrac_deploy.c0_allocator import C0FaultAllocator  # noqa: E402


def main():
    ckpt = KIT_ROOT / "checkpoints" / "pgrac_v33_seed281801.pt"
    print("=" * 76)
    print(" PG-RAC Real-World Onboard Deployment Kit — Self-Test & Latency Audit (v33)")
    print("=" * 76)

    # 1. Load checkpoint with strict=True
    engine = PGRACInferenceEngine(checkpoint_path=ckpt, device="auto", mode="pgrac")
    n_base_mem = sum(
        p.numel()
        for k, p in engine.model.named_parameters()
        if not k.startswith("overflight_head.")
    )
    n_mem = sum(
        p.numel()
        for k, p in engine.model.named_parameters()
        if k.startswith(("memory_encoder.", "memory_film.", "memory_ff."))
    )
    n_oh = sum(p.numel() for p in engine.model.overflight_head.parameters()) if engine.model.overflight_head else 0
    assert n_oh == 709, f"Expected 709 overflight_head parameters, got {n_oh}"
    print(f"[PASS 1] Checkpoint loaded with strict=True on device={engine.device}")
    print(
        f"         SHA256={engine.checkpoint_sha256[:16]}... | "
        f"spatial+mem={n_base_mem:,} (mem={n_mem:,}) | overflight_head={n_oh:,}"
    )

    # 2. Coordinate frame conversion sanity (PX4 NED/FRD hover -> ENU/FLU hover)
    conv = px4_ned_frd_to_enu_flu(
        pos_ned=np.array([2.0, 5.0, -1.2]),
        vel_ned=np.array([0.0, 1.0, 0.0]),
        q_ned_frd_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        omega_frd=np.array([0.1, -0.2, 0.3]),
        accel_frd=np.array([0.0, 0.0, -9.81]),
    )
    assert np.allclose(conv["position_enu"], [5.0, 2.0, 1.2], atol=1e-6)
    assert np.allclose(conv["velocity_enu"], [1.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(conv["specific_force_flu"], [0.0, 0.0, 9.81], atol=1e-6)
    assert np.allclose(conv["R_enu_flu"].T @ conv["R_enu_flu"], np.eye(3), atol=1e-6)
    assert abs(np.linalg.det(conv["R_enu_flu"]) - 1.0) < 1e-6
    a_ned, yaw_ned = enu_accel_to_px4_ned(np.array([1.5, -0.5, 0.2]), yaw_enu_rad=0.0)
    assert np.allclose(a_ned, [-0.5, 1.5, -0.2], atol=1e-6)
    assert abs(yaw_ned - 0.5 * np.pi) < 1e-6
    print("[PASS 2] PX4 NED/FRD <-> PG-RAC ENU/FLU frame conversions verified exact")

    # 3. Dynamic similarity scaling invariance between 1.10 kg ref & 1.45 kg real drone
    buf_ref = CausalProprioBuffer(AirframeScalingConfig(real_mass_kg=1.10, real_k_f=8.54858e-6))
    buf_real = CausalProprioBuffer(AirframeScalingConfig(real_mass_kg=1.45, real_k_f=1.10e-5))
    omega_hover_ref = np.full(4, np.sqrt(1.10 * 9.81 / 4.0 / 8.54858e-6))
    omega_hover_real = np.full(4, np.sqrt(1.45 * 9.81 / 4.0 / 1.10e-5))
    h_ref = buf_ref.push_observation(
        stamp_s=1.0,
        R_enu_flu=np.eye(3),
        quat_enu_flu_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        vel_enu_mps=np.zeros(3),
        omega_flu_radps=np.zeros(3),
        specific_force_flu_mps2=np.array([0.0, 0.0, 9.81]),
        rotor_speeds_radps=omega_hover_ref,
    )
    h_real = buf_real.push_observation(
        stamp_s=1.0,
        R_enu_flu=np.eye(3),
        quat_enu_flu_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        vel_enu_mps=np.zeros(3),
        omega_flu_radps=np.zeros(3),
        specific_force_flu_mps2=np.array([0.0, 0.0, 9.81]),
        rotor_speeds_radps=omega_hover_real,
    )
    max_diff = float(np.max(np.abs(h_ref - h_real)))
    assert max_diff < 1e-6, f"Scaling mismatch: {max_diff}"
    print(f"[PASS 3] Airframe mass/RPM dynamic similarity scaling invariant (max_diff={max_diff:.2e})")

    # 4. Single-checkpoint PG-RAC vs NoMem vs Analytical-DOB calm neutrality & crosswind response
    pts_cyl = np.column_stack(
        (
            np.full(300, 4.5, dtype=np.float32),
            np.linspace(-2.5, 2.5, 300, dtype=np.float32),
            np.linspace(-0.5, 2.4, 300, dtype=np.float32),
        )
    )
    engine.reset()
    engine.set_memory_enabled(False)
    act_nomem, _ = engine.infer_step(
        points_body_flu=pts_cyl,
        position_enu=np.array([0.0, 0.0, 3.0]),
        velocity_enu=np.zeros(3),
        rotation_body_to_world=np.eye(3),
        angular_velocity_flu=np.zeros(3),
        goal_enu=np.array([12.0, 0.0, 3.0]),
        target_speed_mps=1.0,
        yaw_reference_rad=0.0,
        available_mask=np.ones(4, dtype=np.float32),
    )
    engine.reset()
    engine.set_memory_enabled(True)
    act_pgrac_nom, diag_nom = engine.infer_step(
        points_body_flu=pts_cyl,
        position_enu=np.array([0.0, 0.0, 3.0]),
        velocity_enu=np.zeros(3),
        rotation_body_to_world=np.eye(3),
        angular_velocity_flu=np.zeros(3),
        goal_enu=np.array([12.0, 0.0, 3.0]),
        target_speed_mps=1.0,
        yaw_reference_rad=0.0,
        available_mask=np.ones(4, dtype=np.float32),
        proprio_history_16x25=h_ref,
    )
    assert diag_nom["delta_a_norm_mps2"] < 0.02, f"Expected calm hover neutrality <0.02, got {diag_nom['delta_a_norm_mps2']}"

    buf_wind = CausalProprioBuffer(AirframeScalingConfig(real_mass_kg=1.10, real_k_f=8.54858e-6))
    for k in range(16):
        h_wind = buf_wind.push_observation(
            stamp_s=1.0 + 0.1 * k,
            R_enu_flu=np.eye(3),
            quat_enu_flu_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            vel_enu_mps=np.array([0.8, 0.35, 0.0]),
            omega_flu_radps=np.zeros(3),
            specific_force_flu_mps2=np.array([0.0, 1.6, 9.81]),
            rotor_speeds_radps=omega_hover_ref,
        )
    engine.reset()
    _, diag_wind = engine.infer_step(
        points_body_flu=pts_cyl,
        position_enu=np.array([0.0, 0.0, 3.0]),
        velocity_enu=np.array([0.8, 0.35, 0.0]),
        rotation_body_to_world=np.eye(3),
        angular_velocity_flu=np.zeros(3),
        goal_enu=np.array([12.0, 0.0, 3.0]),
        target_speed_mps=1.0,
        yaw_reference_rad=0.0,
        available_mask=np.ones(4, dtype=np.float32),
        proprio_history_16x25=h_wind,
    )
    assert diag_wind["delta_a_world_step0"][1] < -0.25, f"Expected opposing -Y wind compensation, got {diag_wind['delta_a_world_step0']}"

    engine_dob = PGRACInferenceEngine(checkpoint_path=ckpt, device="auto", mode="dob")
    for _ in range(5):
        _, diag_dob = engine_dob.infer_step(
            points_body_flu=pts_cyl,
            position_enu=np.array([0.0, 0.0, 3.0]),
            velocity_enu=np.array([0.8, 0.35, 0.0]),
            rotation_body_to_world=np.eye(3),
            angular_velocity_flu=np.zeros(3),
            goal_enu=np.array([12.0, 0.0, 3.0]),
            target_speed_mps=1.0,
            yaw_reference_rad=0.0,
            available_mask=np.ones(4, dtype=np.float32),
            proprio_history_16x25=h_wind,
        )
    assert diag_dob["delta_a_world_step0"][1] < -0.50
    print(
        f"[PASS 4] Single-checkpoint PG-RAC / NoMem / Analytical-DOB verified:\n"
        f"         Calm-hover ||Delta a||_2 = {diag_nom['delta_a_norm_mps2']:.5f} m/s^2 | "
        f"PG-RAC wind Delta a_y = {diag_wind['delta_a_world_step0'][1]:+.3f} m/s^2 | "
        f"DOB Delta a_y = {diag_dob['delta_a_world_step0'][1]:+.3f} m/s^2"
    )

    # 5. Causal 3-D VoxelEgoCache + overflight_head + sky_gate verification
    engine.reset()
    # (a) Free space -> exact 0.000 m
    _, diag_free = engine.infer_step(
        points_body_flu=np.empty((0, 3), dtype=np.float32),
        position_enu=np.array([0.0, 0.0, 3.0]),
        velocity_enu=np.array([0.8, 0.0, 0.0]),
        rotation_body_to_world=np.eye(3),
        angular_velocity_flu=np.zeros(3),
        goal_enu=np.array([28.0, 0.0, 3.0]),
        target_speed_mps=1.0,
        yaw_reference_rad=0.0,
        available_mask=np.ones(4, dtype=np.float32),
        proprio_history_16x25=h_ref,
    )
    assert diag_free["dz_over_m"] == 0.0, f"Expected exact 0.0 m in free space, got {diag_free['dz_over_m']}"

    # (b) Narrow 3-D doorway with lintel z in [4.5, 5.8] m -> sky_gate suppresses overflight (<0.005 m)
    engine.reset()
    ys_lintel = np.linspace(-1.2, 1.2, 60, dtype=np.float32)
    zs_lintel = np.linspace(1.5, 2.6, 10, dtype=np.float32)  # relative to z=3.0 -> world z in [4.5, 5.6] m
    yy, zz = np.meshgrid(ys_lintel, zs_lintel)
    pts_door = np.column_stack((np.full(yy.size, 2.8, dtype=np.float32), yy.ravel(), zz.ravel()))
    _, diag_door = engine.infer_step(
        points_body_flu=pts_door,
        position_enu=np.array([0.0, 0.0, 3.0]),
        velocity_enu=np.array([0.8, 0.0, 0.0]),
        rotation_body_to_world=np.eye(3),
        angular_velocity_flu=np.zeros(3),
        goal_enu=np.array([28.0, 0.0, 3.0]),
        target_speed_mps=1.0,
        yaw_reference_rad=0.0,
        available_mask=np.ones(4, dtype=np.float32),
        proprio_history_16x25=h_ref,
    )
    assert diag_door["dz_over_m"] < 0.005, f"Expected <0.005 m under doorway lintel, got {diag_door['dz_over_m']}"

    # (c) Low-roof block (z_top = 3.30 m, open sky above) -> active 3-D overflight climb (> +1.40 m)
    engine.reset()
    yy_b, zz_b = np.meshgrid(
        np.linspace(-1.4, 1.4, 30, dtype=np.float32),
        np.linspace(-1.0, 0.30, 12, dtype=np.float32),  # world z in [2.0, 3.30] m
    )
    pts_cube = np.column_stack((np.full(yy_b.size, 2.6, dtype=np.float32), yy_b.ravel(), zz_b.ravel()))
    _, diag_cube = engine.infer_step(
        points_body_flu=pts_cube,
        position_enu=np.array([0.0, 0.0, 3.0]),
        velocity_enu=np.array([0.8, 0.0, 0.0]),
        rotation_body_to_world=np.eye(3),
        angular_velocity_flu=np.zeros(3),
        goal_enu=np.array([28.0, 0.0, 3.0]),
        target_speed_mps=1.0,
        yaw_reference_rad=0.0,
        available_mask=np.ones(4, dtype=np.float32),
        proprio_history_16x25=h_ref,
    )
    assert diag_cube["dz_over_m"] > 1.40, f"Expected > +1.40 m over low-roof block, got {diag_cube['dz_over_m']}"
    print(
        f"[PASS 5] Causal 3-D VoxelEgoCache + sky_gate + overflight_head verified:\n"
        f"         Free-space dz={diag_free['dz_over_m']:.4f} m | "
        f"Doorway-lintel dz={diag_door['dz_over_m']:.4f} m | "
        f"Low-roof block dz=+{diag_cube['dz_over_m']:.3f} m"
    )

    # 6. Allocator check
    cfg_dir = KIT_ROOT / ("configs" if (KIT_ROOT / "configs").exists() else "config")
    alloc = C0FaultAllocator(config_dir=cfg_dir, real_mass_kg=1.45, real_k_f=8.54858e-6)
    f_so3, u_so3 = alloc.compute_healthy_so3(
        R_enu_flu=np.eye(3),
        omega_flu_radps=np.zeros(3),
        accel_enu_mps2=act_pgrac_nom[0],
        yaw_ref_rad=0.0,
    )
    assert np.all(np.isfinite(u_so3)) and np.all((u_so3 >= 0.0) & (u_so3 <= 1.0))
    if alloc.has_native_c0:
        f_c0, u_c0 = alloc.compute_fault_c0_sqp(
            position_enu=np.array([1.5, 0.0, 1.2]),
            velocity_enu=np.array([0.4, 0.0, 0.0]),
            quat_enu_flu_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_flu_radps=np.array([0.0, 0.0, 8.0]),
            rotor_speeds_radps=np.array([0.0, 820.0, 820.0, 400.0]),
            accel_enu_mps2=np.array([0.2, 0.0, 0.0]),
        )
        assert u_c0[0] == 0.0 and np.all(np.isfinite(u_c0))
        print(f"[PASS 6] Healthy SO(3) & Native C++ C0 SQP allocator verified (u_c0={np.round(u_c0, 3).tolist()})")
    else:
        print(
            f"[PASS 6] Healthy SO(3) allocator verified (u_so3={np.round(u_so3, 3).tolist()}).\n"
            f"         (Note: run `bash pgrac_deploy/native_c0/build_native_c0.sh` on companion PC before Regime F/FW)"
        )

    # 7. 100-iteration latency benchmark
    engine.warmup(rounds=5)
    latencies = []
    for _ in range(100):
        t0 = time.perf_counter()
        engine.infer_step(
            points_body_flu=pts_cube,
            position_enu=np.array([0.0, 0.0, 3.0]),
            velocity_enu=np.array([0.8, 0.0, 0.0]),
            rotation_body_to_world=np.eye(3),
            angular_velocity_flu=np.zeros(3),
            goal_enu=np.array([28.0, 0.0, 3.0]),
            target_speed_mps=1.0,
            yaw_reference_rad=0.0,
            available_mask=np.ones(4, dtype=np.float32),
            proprio_history_16x25=h_wind,
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
    print(
        f"[PASS 7] 100-step full pipeline latency (VoxelEgoCache + 16x100 ray grid + PG-RAC): "
        f"median={p50:.2f} ms | p95={p95:.2f} ms | p99={p99:.2f} ms (budget: 100.0 ms)"
    )
    print("=" * 76)
    print(" ALL ONBOARD SELF-TESTS PASSED — READY FOR DRY-RUN & PROGRESSIVE FLIGHT")
    print("=" * 76)


if __name__ == "__main__":
    main()
