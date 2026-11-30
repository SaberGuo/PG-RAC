#!/usr/bin/env bash
# ==============================================================================
# One-command Real-World Flight Launcher for PG-RAC (PX4 + ROS2 + Livox Mid-360)
# Usage examples:
#   1. Benchtop sensor & latency dry-run (motors never commanded):
#      bash ros2_px4_node/launch_real_flight.sh --regime N --mode pgrac --dry-run
#   2. Nominal clutter flight (PG-RAC vs PG-RAC-NoMem on exact same checkpoint):
#      bash ros2_px4_node/launch_real_flight.sh --regime N --mode pgrac
#      bash ros2_px4_node/launch_real_flight.sh --regime N --mode nomem
#   3. Crosswind fan flight (Regime W):
#      bash ros2_px4_node/launch_real_flight.sh --regime W --mode pgrac
#   4. Single-rotor cutoff over foam/safety net (Regime F / FW):
#      bash ros2_px4_node/launch_real_flight.sh --regime F --mode pgrac
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "/opt/ros/humble/setup.bash" ]]; then
  # shellcheck disable=SC1091
  source "/opt/ros/humble/setup.bash"
elif [[ -f "/opt/ros/foxy/setup.bash" ]]; then
  # shellcheck disable=SC1091
  source "/opt/ros/foxy/setup.bash"
fi

if [[ -n "${PX4_ROS2_WS:-}" && -f "${PX4_ROS2_WS}/install/setup.bash" ]]; then
  # shellcheck disable=SC1091
  source "${PX4_ROS2_WS}/install/setup.bash"
elif [[ -f "${HOME}/px4_ros_com_ws/install/setup.bash" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/px4_ros_com_ws/install/setup.bash"
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

exec python3 "${SCRIPT_DIR}/pgrac_px4_offboard_node.py" "$@"
