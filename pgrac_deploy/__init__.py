"""Self-contained real-world deployment package for PG-RAC (IEEE T-RO).

Modules:
- model_loader: Zero-dependency PyTorch definition and loader for PG-RAC (`ContextConditionedPolicy`)
  with single-checkpoint `use_online_memory` A/B toggle (`PG-RAC` vs `PG-RAC-NoMem`).
- lidar_organizer: Livox Mid-360 FLU point-cloud filtering and 16x100 nearest-return ray-grid projection.
- proprio_buffer: Strictly causal 16-frame 25-channel proprioceptive ring buffer, real-airframe mass/RPM
  dynamic similarity scaling, and PX4 NED/FRD <-> ROS2 ENU/FLU frame conversions.
- c0_allocator: Healthy SO(3) thrust/torque mixer and nonlinear C0 SQP single-rotor-loss spin-center allocator.
"""

from .model_loader import ContextConditionedPolicy, PGRACInferenceEngine, state_input, world_chunk
from .lidar_organizer import SensorConfig, points_body_to_grid, pointcloud2_to_xyz_array
from .proprio_buffer import CausalProprioBuffer, px4_ned_frd_to_enu_flu, enu_accel_to_px4_ned

__all__ = [
    "ContextConditionedPolicy",
    "PGRACInferenceEngine",
    "state_input",
    "world_chunk",
    "SensorConfig",
    "points_body_to_grid",
    "pointcloud2_to_xyz_array",
    "CausalProprioBuffer",
    "px4_ned_frd_to_enu_flu",
    "enu_accel_to_px4_ned",
]
