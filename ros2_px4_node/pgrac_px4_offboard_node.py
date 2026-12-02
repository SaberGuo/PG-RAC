#!/usr/bin/env python3
"""Production ROS2 PX4 Offboard Deployment Node for PG-RAC (IEEE T-RO Section VII-C).

Supports:
- PX4 v1.14 / v1.15 `uXRCE-DDS` (`px4_msgs`) direct communication OR external ENU odometry (`FAST-LIO2` / MoCap).
- Live Livox Mid-360 `sensor_msgs/msg/PointCloud2` -> 16x100 nearest-return spherical ray grid at 10 Hz.
- Strictly causal 16-frame 25-channel proprioceptive ring buffer with custom airframe mass/RPM scaling.
- Exact single-checkpoint A/B flight toggle:
    `--mode pgrac`  -> Full PG-RAC (`use_online_memory=True`)
    `--mode nomem`  -> Matched spatial baseline `PG-RAC-NoMem` (`use_online_memory=False`, identical weights!)
- Four experimental regimes matching Section VII-C:
    `--regime N`    -> Nominal indoor clutter traversal (v_ref = 1.0 m/s)
    `--regime W`    -> Lateral crosswind fan disturbance (v_ref = 1.0 m/s)
    `--regime F`    -> In-flight single-rotor cutoff (`nu_0 = 0`, v_ref = 0.5 m/s, C0 SQP spin-center)
    `--regime FW`   -> Compound single-rotor cutoff + lateral crosswind (`nu_0 = 0`, v_ref = 0.5 m/s)
- Multi-layer indoor safety supervisor: geofence box, tilt limit, velocity sanity, sensor staleness
  watchdog, and immediate fallback to PX4 `AUTO.LAND` on violation.
- Structured 50 Hz / 10 Hz JSONL blackbox logger (`logs/<timestamp>_<regime>_<mode>.jsonl`) directly
  consumed by `scripts/evaluate_and_plot_fig9.py` to generate Section VII-C statistics & Fig. 9.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import threading
import time
import yaml
import numpy as np

KIT_ROOT = Path(__file__).resolve().parents[1]
if str(KIT_ROOT) not in sys.path:
    sys.path.insert(0, str(KIT_ROOT))

from pgrac_deploy.model_loader import PGRACInferenceEngine  # noqa: E402
from pgrac_deploy.lidar_organizer import (  # noqa: E402
    SensorConfig,
    pointcloud2_to_xyz_array,
    sensor_points_to_body_flu,
)
from pgrac_deploy.proprio_buffer import (  # noqa: E402
    AirframeScalingConfig,
    CausalProprioBuffer,
    enu_accel_to_px4_ned,
    px4_ned_frd_to_enu_flu,
    quat_wxyz_to_rotmat_np,
)
from pgrac_deploy.c0_allocator import C0FaultAllocator  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="PG-RAC Real-World PX4 ROS2 Offboard Node")
    ap.add_argument(
        "--config",
        type=Path,
        default=KIT_ROOT / ("configs" if (KIT_ROOT / "configs").exists() else "config") / "airframe_params.yaml",
        help="Path to airframe & safety YAML configuration",
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=KIT_ROOT / "checkpoints" / "pgrac_v33_seed281801.pt",
        help="Path to trained v33 PG-RAC checkpoint",
    )
    ap.add_argument(
        "--mode",
        choices=["pgrac", "nomem", "dob"],
        default="pgrac",
        help="Controller mode on identical checkpoint: 'pgrac' (online memory ON), 'nomem' (OFF), or 'dob' (Analytical-DOB)",
    )
    ap.add_argument(
        "--regime",
        choices=["N", "W", "F", "FW"],
        default="N",
        help="Experimental regime tag for target speed, fault trigger, and flight log metadata",
    )
    ap.add_argument("--goal-x", type=float, default=7.5, help="Forward goal X in local takeoff ENU [m]")
    ap.add_argument("--goal-y", type=float, default=0.0, help="Lateral goal Y in local takeoff ENU [m]")
    ap.add_argument("--goal-z", type=float, default=None, help="Override cruise altitude Z in ENU [m]")
    ap.add_argument("--device", default="auto", help="PyTorch inference device: auto, cuda, or cpu")
    ap.add_argument(
        "--use-external-odom",
        action="store_true",
        help="Subscribe to nav_msgs/Odometry (ENU/FLU, e.g. FAST-LIO2) in addition to PX4 IMU/ESC",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full sensor subscription, 10 Hz inference, and JSONL logging WITHOUT publishing actuator/offboard commands",
    )
    ap.add_argument(
        "--log-dir",
        type=Path,
        default=KIT_ROOT / "logs",
        help="Output directory for JSONL flight logs",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text())

    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import Bool
        from nav_msgs.msg import Odometry
        from px4_msgs.msg import (
            OffboardControlMode,
            TrajectorySetpoint,
            ActuatorMotors,
            VehicleCommand,
            VehicleOdometry,
            SensorCombined,
            EscStatus,
        )
    except ImportError as exc:
        print(
            f"[ERROR] Missing ROS2 / px4_msgs environment ({exc}).\n"
            "Source your ROS2 Humble/Foxy + px4_msgs workspace first:\n"
            "  source /opt/ros/humble/setup.bash && source ~/px4_ros_com_ws/install/setup.bash",
            file=sys.stderr,
        )
        sys.exit(1)

    sensor_qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
        history=HistoryPolicy.KEEP_LAST,
        depth=5,
    )
    px4_pub_qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )

    class PGRACOffboardNode(Node):
        def __init__(self):
            super().__init__("pgrac_px4_offboard_node")
            self.lock = threading.RLock()
            self.cfg = cfg
            self.dry_run = bool(args.dry_run)
            self.regime = args.regime
            self.mode = args.mode
            self.enable_fault_regime = self.regime in ("F", "FW")

            air = cfg["airframe"]
            lid = cfg["lidar"]
            ctrl = cfg["control"]
            saf = cfg["safety"]
            topics = cfg["ros2_topics"]

            self.takeoff_z = float(args.goal_z if args.goal_z is not None else ctrl["takeoff_height_m"])
            self.target_speed = float(
                ctrl["speed_fault_mps"] if self.enable_fault_regime else ctrl["speed_healthy_mps"]
            )
            self.healthy_exec_mode = str(ctrl["healthy_exec_mode"])
            self.fault_trigger_x = float(ctrl["fault_trigger_x_m"])

            sensor_cfg = SensorConfig(
                n_elevation=int(lid["n_elevation"]),
                n_azimuth=int(lid["n_azimuth"]),
                min_range=float(lid["min_range_m"]),
                max_range=float(lid["max_range_m"]),
                frequency_hz=float(lid["update_rate_hz"]),
            )
            self.t_body_sensor = np.asarray(lid["extrinsic_t_body_sensor_flu_m"], dtype=np.float32)
            self.pitch_sensor_deg = float(lid["extrinsic_pitch_deg"])
            self.spin_center_body = np.asarray(air["spin_center_offset_flu_m"], dtype=np.float32)

            self.engine = PGRACInferenceEngine(
                checkpoint_path=args.checkpoint,
                device=args.device,
                use_online_memory=(self.mode == "pgrac"),
                mode=self.mode,
                sensor_config=sensor_cfg,
            )
            warmup_ms = self.engine.warmup(rounds=3)
            self.get_logger().info(
                f"Loaded {args.checkpoint.name} (sha256={self.engine.checkpoint_sha256[:12]}...) "
                f"| mode={self.mode} | regime={self.regime} | warmup={warmup_ms:.1f} ms"
            )

            scaling = AirframeScalingConfig(
                ref_mass_kg=float(air["ref_mass_kg"]),
                ref_k_f=float(air["ref_motor_constant_N_per_radps2"]),
                ref_max_force_N=float(air["ref_max_force_per_rotor_N"]),
                ref_max_speed_radps=float(air["ref_max_rotor_speed_radps"]),
                real_mass_kg=float(air["mass_kg"]),
                real_k_f=float(air["motor_constant_N_per_radps2"]),
                com_offset_flu_m=tuple(air["com_offset_flu_m"]),
                reference_offset_flu_m=tuple(air["spin_center_offset_flu_m"]),
            )
            self.proprio = CausalProprioBuffer(scaling=scaling)
            self.allocator = C0FaultAllocator(
                config_dir=args.config.parent,
                real_mass_kg=float(air["mass_kg"]),
                real_k_f=float(air["motor_constant_N_per_radps2"]),
                max_rotor_speed_radps=float(air["max_rotor_speed_radps"]),
            )
            if self.enable_fault_regime and not self.allocator.has_native_c0:
                raise RuntimeError(
                    "Regime F/FW selected, but libnative_api is not compiled! "
                    "Run `bash pgrac_deploy/native_c0/build_native_c0.sh` first."
                )

            # Live state variables
            self.origin_enu = None
            self.yaw_origin_rad = 0.0
            self.pos_enu = np.zeros(3, dtype=np.float64)
            self.vel_enu = np.zeros(3, dtype=np.float64)
            self.R_enu_flu = np.eye(3, dtype=np.float64)
            self.quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            self.omega_flu = np.zeros(3, dtype=np.float64)
            self.spec_force_flu = np.array([0.0, 0.0, 9.81], dtype=np.float64)
            self.rotor_speeds_radps = None
            self.last_allocated_forces_N = None
            self.available_mask = np.ones(4, dtype=np.float32)
            self.fault_active = False
            self.fault_stamp = None

            self.last_odom_mono = 0.0
            self.last_lidar_mono = 0.0
            self.latest_points_body = np.empty((0, 3), dtype=np.float32)

            # Current 5-step chunk at 50 Hz (20 ms per step)
            self.current_chunk_enu = np.zeros((5, 3), dtype=np.float32)
            self.chunk_step_idx = 0
            self.phase = "WAIT_SENSORS"  # WAIT_SENSORS -> HOVER_SETTLE -> POLICY_TRACK -> GOAL_HOLD -> ABORT_LAND
            self.hover_start_mono = None
            self.abort_reason = None

            # Structured JSONL logger
            args.log_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_path = args.log_dir / f"flight_{ts}_{self.regime}_{self.mode}.jsonl"
            self.log_file = self.log_path.open("w", encoding="utf-8")
            self._log_event(
                "session_start",
                checkpoint=str(args.checkpoint),
                checkpoint_sha256=self.engine.checkpoint_sha256,
                mode=self.mode,
                regime=self.regime,
                dry_run=self.dry_run,
                target_speed_mps=self.target_speed,
                goal_local_enu=[float(args.goal_x), float(args.goal_y), self.takeoff_z],
                airframe_mass_kg=float(air["mass_kg"]),
            )

            # Subscriptions
            if args.use_external_odom:
                self.create_subscription(Odometry, topics["external_odom_enu"], self._on_ext_odom, sensor_qos)
            else:
                self.create_subscription(VehicleOdometry, topics["px4_vehicle_odometry"], self._on_px4_odom, sensor_qos)
            self.create_subscription(SensorCombined, topics["px4_sensor_combined"], self._on_px4_imu, sensor_qos)
            self.create_subscription(EscStatus, topics["px4_esc_status"], self._on_esc_status, sensor_qos)
            self.create_subscription(PointCloud2, topics["lidar_pointcloud2"], self._on_lidar, sensor_qos)
            self.create_subscription(Bool, "/pgrac/trigger_fault", self._on_manual_fault, 10)

            # Publishers
            self.pub_offboard_mode = self.create_publisher(
                OffboardControlMode, topics["px4_offboard_control_mode"], px4_pub_qos
            )
            self.pub_traj_sp = self.create_publisher(
                TrajectorySetpoint, topics["px4_trajectory_setpoint"], px4_pub_qos
            )
            self.pub_motors = self.create_publisher(
                ActuatorMotors, topics["px4_actuator_motors"], px4_pub_qos
            )
            self.pub_cmd = self.create_publisher(
                VehicleCommand, topics["px4_vehicle_command"], px4_pub_qos
            )

            # Timers: 10 Hz outer policy + 50 Hz inner chunk/allocator & safety watchdog
            self.create_timer(1.0 / float(ctrl["policy_rate_hz"]), self._policy_tick_10hz)
            self.create_timer(1.0 / float(ctrl["inner_loop_rate_hz"]), self._control_tick_50hz)

        def _px4_timestamp_us(self) -> int:
            return int(self.get_clock().now().nanoseconds // 1000)

        def _log_event(self, record_type: str, **payload):
            row = {"type": record_type, "t_wall": time.time(), **payload}
            self.log_file.write(json.dumps(row) + "\n")
            self.log_file.flush()

        def _on_px4_odom(self, msg):
            conv = px4_ned_frd_to_enu_flu(
                pos_ned=np.array(msg.position, dtype=np.float64),
                vel_ned=np.array(msg.velocity, dtype=np.float64),
                q_ned_frd_wxyz=np.array(msg.q, dtype=np.float64),
                omega_frd=np.array(msg.angular_velocity, dtype=np.float64),
            )
            with self.lock:
                self.pos_enu = conv["position_enu"]
                self.vel_enu = conv["velocity_enu"]
                self.R_enu_flu = conv["R_enu_flu"]
                self.quat_wxyz = conv["quat_enu_flu_wxyz"]
                self.omega_flu = conv["omega_flu"]
                self.last_odom_mono = time.monotonic()
                if self.origin_enu is None:
                    self.origin_enu = self.pos_enu.copy()
                    self.yaw_origin_rad = math.atan2(self.R_enu_flu[1, 0], self.R_enu_flu[0, 0])

        def _on_ext_odom(self, msg):
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            v = msg.twist.twist.linear
            w = msg.twist.twist.angular
            q_wxyz = np.array([q.w, q.x, q.y, q.z], dtype=np.float64)
            R = quat_wxyz_to_rotmat_np(q_wxyz)
            with self.lock:
                self.pos_enu = np.array([p.x, p.y, p.z], dtype=np.float64)
                # nav_msgs/Odometry from FAST-LIO2 reports twist in body or world; check child_frame_id
                v_raw = np.array([v.x, v.y, v.z], dtype=np.float64)
                self.vel_enu = v_raw
                self.R_enu_flu = R
                self.quat_wxyz = q_wxyz
                self.omega_flu = np.array([w.x, w.y, w.z], dtype=np.float64)
                self.last_odom_mono = time.monotonic()
                if self.origin_enu is None:
                    self.origin_enu = self.pos_enu.copy()
                    self.yaw_origin_rad = math.atan2(R[1, 0], R[0, 0])

        def _on_px4_imu(self, msg):
            # PX4 SensorCombined accelerometer_m_s2 is FRD specific force
            f_frd = np.array(msg.accelerometer_m_s2, dtype=np.float64)
            w_frd = np.array(msg.gyro_rad, dtype=np.float64)
            with self.lock:
                self.spec_force_flu = np.array([f_frd[0], -f_frd[1], -f_frd[2]], dtype=np.float64)
                self.omega_flu = np.array([w_frd[0], -w_frd[1], -w_frd[2]], dtype=np.float64)

        def _on_esc_status(self, msg):
            count = min(4, int(getattr(msg, "esc_count", 4)))
            if count < 4:
                return
            rpms = [float(msg.esc[i].esc_rpm) for i in range(4)]
            radps = np.asarray(rpms, dtype=np.float64) * (2.0 * math.pi / 60.0)
            with self.lock:
                self.rotor_speeds_radps = radps

        def _on_lidar(self, msg):
            pts_sensor = pointcloud2_to_xyz_array(
                msg, min_self_filter_m=float(self.cfg["lidar"]["min_range_m"])
            )
            pts_body = sensor_points_to_body_flu(
                pts_sensor, self.t_body_sensor, pitch_deg=self.pitch_sensor_deg
            )
            with self.lock:
                self.latest_points_body = pts_body
                self.last_lidar_mono = time.monotonic()

        def _on_manual_fault(self, msg):
            if msg.data and self.enable_fault_regime and not self.fault_active:
                with self.lock:
                    self.fault_active = True
                    self.available_mask[0] = 0.0
                    self.fault_stamp = time.monotonic()
                    self._log_event("fault_triggered", source="manual_topic", pos_local=self._local_pos().tolist())
                    self.get_logger().warn("SINGLE-ROTOR CUTOFF ACTIVATED (Motor 0 = 0.0, C0 SQP engaged)")

        def _local_pos(self) -> np.ndarray:
            if self.origin_enu is None:
                return np.zeros(3, dtype=np.float64)
            d = self.pos_enu - self.origin_enu
            c, s = math.cos(-self.yaw_origin_rad), math.sin(-self.yaw_origin_rad)
            return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]], dtype=np.float64)

        def _goal_world_enu(self) -> np.ndarray:
            c, s = math.cos(self.yaw_origin_rad), math.sin(self.yaw_origin_rad)
            gx, gy = float(args.goal_x), float(args.goal_y)
            return self.origin_enu + np.array([c * gx - s * gy, s * gx + c * gy, self.takeoff_z], dtype=np.float64)

        def _check_safety(self, now_mono: float) -> str | None:
            saf = self.cfg["safety"]
            if now_mono - self.last_odom_mono > float(saf["odom_timeout_s"]):
                return "odometry_timeout"
            if now_mono - self.last_lidar_mono > float(saf["lidar_timeout_s"]):
                return "lidar_timeout"
            lp = self._local_pos()
            if not (saf["geofence_x_min_m"] <= lp[0] <= saf["geofence_x_max_m"]):
                return f"geofence_x_violation({lp[0]:.2f}m)"
            if not (saf["geofence_y_min_m"] <= lp[1] <= saf["geofence_y_max_m"]):
                return f"geofence_y_violation({lp[1]:.2f}m)"
            if self.phase in ("POLICY_TRACK", "GOAL_HOLD") and not (
                saf["geofence_z_min_m"] <= lp[2] <= saf["geofence_z_max_m"]
            ):
                return f"geofence_z_violation({lp[2]:.2f}m)"
            if np.linalg.norm(self.vel_enu) > float(saf["max_speed_mps"]):
                return f"overspeed({np.linalg.norm(self.vel_enu):.2f}m/s)"
            if not self.fault_active:
                cos_tilt = float(np.clip(self.R_enu_flu[2, 2], -1.0, 1.0))
                tilt_deg = math.degrees(math.acos(cos_tilt))
                if tilt_deg > float(saf["max_tilt_deg_healthy"]):
                    return f"excessive_tilt({tilt_deg:.1f}deg)"
            return None

        def _policy_tick_10hz(self):
            now_mono = time.monotonic()
            with self.lock:
                if self.origin_enu is None or self.last_lidar_mono == 0.0:
                    return
                if self.phase == "WAIT_SENSORS":
                    self.phase = "HOVER_SETTLE"
                    self.hover_start_mono = now_mono
                    self.get_logger().info("Sensors healthy -> entering HOVER_SETTLE phase")

                if self.phase == "HOVER_SETTLE" and (now_mono - self.hover_start_mono) >= 3.0:
                    lp = self._local_pos()
                    if abs(lp[2] - self.takeoff_z) < 0.25:
                        self.phase = "POLICY_TRACK"
                        self._log_event("policy_track_started", pos_local=lp.tolist())
                        self.get_logger().info("Hover settled -> engaging PG-RAC outer-loop policy!")

                # Auto fault trigger at x >= fault_trigger_x in Regimes F / FW
                lp = self._local_pos()
                if (
                    self.phase == "POLICY_TRACK"
                    and self.enable_fault_regime
                    and not self.fault_active
                    and lp[0] >= self.fault_trigger_x
                ):
                    self.fault_active = True
                    self.available_mask[0] = 0.0
                    self.fault_stamp = now_mono
                    self._log_event("fault_triggered", source="x_threshold", pos_local=lp.tolist())
                    self.get_logger().warn(f"Reached x={lp[0]:.2f} m -> Motor-0 cutoff engaged!")

                hist_16x25 = self.proprio.push_observation(
                    stamp_s=now_mono,
                    R_enu_flu=self.R_enu_flu,
                    quat_enu_flu_wxyz=self.quat_wxyz,
                    vel_enu_mps=self.vel_enu,
                    omega_flu_radps=self.omega_flu,
                    specific_force_flu_mps2=self.spec_force_flu,
                    rotor_speeds_radps=self.rotor_speeds_radps,
                    rotor_forces_real_N=self.last_allocated_forces_N,
                    available_mask_4d=self.available_mask,
                )

                goal_enu = self._goal_world_enu()
                dist_goal = float(np.linalg.norm(goal_enu[:2] - self.pos_enu[:2]))
                if self.phase == "POLICY_TRACK" and dist_goal <= 0.45:
                    self.phase = "GOAL_HOLD"
                    self._log_event("goal_reached", pos_local=lp.tolist(), dist_goal_m=dist_goal)
                    self.get_logger().info(f"GOAL REACHED (dist={dist_goal:.2f} m) -> holding terminal position!")

                # Spin-center offset alignment (exact match with Gazebo NativeV8Node)
                p_ref = self.pos_enu + self.R_enu_flu @ self.spin_center_body
                v_ref = self.vel_enu + self.R_enu_flu @ np.cross(self.omega_flu, self.spin_center_body)
                pts_centered = self.latest_points_body - self.spin_center_body[None, :]

                chunk_enu, diag = self.engine.infer_step(
                    points_body_flu=pts_centered,
                    position_enu=p_ref,
                    velocity_enu=v_ref,
                    rotation_body_to_world=self.R_enu_flu,
                    angular_velocity_flu=self.omega_flu,
                    goal_enu=goal_enu,
                    target_speed_mps=self.target_speed,
                    yaw_reference_rad=self.yaw_origin_rad,
                    available_mask=self.available_mask,
                    proprio_history_16x25=hist_16x25,
                    reference_offset_body_m=self.spin_center_body,
                )
                self.current_chunk_enu = chunk_enu
                self.chunk_step_idx = 0

                self._log_event(
                    "policy_step",
                    t_mono=now_mono,
                    phase=self.phase,
                    pos_local=lp.tolist(),
                    vel_enu=self.vel_enu.tolist(),
                    quat_wxyz=self.quat_wxyz.tolist(),
                    omega_flu=self.omega_flu.tolist(),
                    available=self.available_mask.tolist(),
                    action_step0_enu=chunk_enu[0].tolist(),
                    **diag,
                )

        def _publish_land_command(self):
            if self.dry_run:
                return
            cmd = VehicleCommand()
            cmd.timestamp = self._px4_timestamp_us()
            cmd.command = VehicleCommand.VEHICLE_CMD_NAV_LAND
            cmd.target_system = 1
            cmd.target_component = 1
            cmd.source_system = 1
            cmd.source_component = 1
            cmd.from_external = True
            self.pub_cmd.publish(cmd)

        def _control_tick_50hz(self):
            now_mono = time.monotonic()
            with self.lock:
                if self.phase == "WAIT_SENSORS":
                    return

                err = self._check_safety(now_mono)
                if err is not None and self.phase != "ABORT_LAND":
                    self.phase = "ABORT_LAND"
                    self.abort_reason = err
                    self._log_event("safety_abort", reason=err, pos_local=self._local_pos().tolist())
                    self.get_logger().error(f"SAFETY WATCHDOG TRIGGERED ({err}) -> commanding AUTO.LAND!")
                    self._publish_land_command()
                    return

                if self.phase == "ABORT_LAND":
                    self._publish_land_command()
                    return

                # Determine desired world-ENU acceleration
                if self.phase == "HOVER_SETTLE":
                    hover_target = self.origin_enu + np.array([0.0, 0.0, self.takeoff_z])
                    acc_enu = np.clip(1.4 * (hover_target - self.pos_enu) - 2.0 * self.vel_enu, -2.5, 2.5)
                elif self.phase == "GOAL_HOLD":
                    goal_target = self._goal_world_enu()
                    acc_enu = np.clip(1.4 * (goal_target - self.pos_enu) - 2.0 * self.vel_enu, -2.5, 2.5)
                else:
                    idx = min(self.chunk_step_idx, 4)
                    acc_enu = self.current_chunk_enu[idx].astype(np.float64)
                    self.chunk_step_idx = min(self.chunk_step_idx + 1, 4)

                if self.dry_run:
                    return

                ts_us = self._px4_timestamp_us()
                use_direct_motors = self.fault_active or (self.healthy_exec_mode == "direct_so3_motors")

                ocm = OffboardControlMode()
                ocm.timestamp = ts_us
                ocm.position = False
                ocm.velocity = False
                ocm.acceleration = not use_direct_motors
                ocm.attitude = False
                ocm.body_rate = False
                ocm.direct_actuator = bool(use_direct_motors)
                self.pub_offboard_mode.publish(ocm)

                if not use_direct_motors:
                    acc_ned, yaw_ned = enu_accel_to_px4_ned(acc_enu, self.yaw_origin_rad)
                    sp = TrajectorySetpoint()
                    sp.timestamp = ts_us
                    sp.position = [math.nan, math.nan, math.nan]
                    sp.velocity = [math.nan, math.nan, math.nan]
                    sp.acceleration = [float(acc_ned[0]), float(acc_ned[1]), float(acc_ned[2])]
                    sp.yaw = float(yaw_ned)
                    self.pub_traj_sp.publish(sp)
                else:
                    if self.fault_active:
                        rpm_est = (
                            self.rotor_speeds_radps
                            if self.rotor_speeds_radps is not None
                            else np.array([0.0, 720.0, 720.0, 720.0], dtype=np.float64)
                        )
                        forces_N, u_norm = self.allocator.compute_fault_c0_sqp(
                            position_enu=self.pos_enu,
                            velocity_enu=self.vel_enu,
                            quat_enu_flu_wxyz=self.quat_wxyz,
                            omega_flu_radps=self.omega_flu,
                            rotor_speeds_radps=rpm_est,
                            accel_enu_mps2=acc_enu,
                        )
                    else:
                        forces_N, u_norm = self.allocator.compute_healthy_so3(
                            R_enu_flu=self.R_enu_flu,
                            omega_flu_radps=self.omega_flu,
                            accel_enu_mps2=acc_enu,
                            yaw_ref_rad=self.yaw_origin_rad,
                        )
                    self.last_allocated_forces_N = forces_N
                    am = ActuatorMotors()
                    am.timestamp = ts_us
                    am.reversible_flags = 0
                    ctrl_arr = [math.nan] * 12
                    for m_i in range(4):
                        ctrl_arr[m_i] = float(u_norm[m_i])
                    am.control = ctrl_arr
                    self.pub_motors.publish(am)

        def destroy_node(self):
            try:
                self.log_file.close()
            except Exception:
                pass
            return super().destroy_node()

    rclpy.init()
    node = PGRACOffboardNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("KeyboardInterrupt -> closing log cleanly.")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
