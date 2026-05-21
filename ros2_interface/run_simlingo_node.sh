#!/usr/bin/env bash
set -e

# Default paths for the Orin setup. Override any of these before running if needed:
#   ROS2_WS=/workspace/ros2_ws VEHICLE_ROLE=ego ./run_simlingo_node.sh
SIMLINGO_ROOT="${SIMLINGO_ROOT:-/workspace/simlingo}"
ROS2_WS="${ROS2_WS:-/workspace/alpamayo-autoware}"
CKPT_PATH="${CKPT_PATH:-/models/simlingo/simlingo/checkpoints/epoch=013.ckpt}"
VEHICLE_ROLE="${VEHICLE_ROLE:-hero}"

if [ -z "${ROS_DISTRO:-}" ]; then
  for distro in humble foxy galactic iron jazzy; do
    if [ -f "/opt/ros/${distro}/setup.bash" ]; then
      # shellcheck disable=SC1090
      source "/opt/ros/${distro}/setup.bash"
      break
    fi
  done
else
  # shellcheck disable=SC1090
  source "/opt/ros/${ROS_DISTRO}/setup.bash"
fi

if [ -f "${ROS2_WS}/install/setup.bash" ]; then
  # shellcheck disable=SC1090
  source "${ROS2_WS}/install/setup.bash"
else
  echo "ERROR: ${ROS2_WS}/install/setup.bash not found."
  echo "Build the ROS2 workspace first, for example:"
  echo "  cd ${ROS2_WS} && colcon build --packages-select simlingo_ros2"
  exit 1
fi

if [ ! -d "${SIMLINGO_ROOT}" ]; then
  echo "ERROR: SIMLINGO_ROOT does not exist: ${SIMLINGO_ROOT}"
  exit 1
fi

if [ ! -f "${CKPT_PATH}" ]; then
  echo "ERROR: CKPT_PATH does not exist: ${CKPT_PATH}"
  exit 1
fi

export SIMLINGO_ROOT
export CKPT_PATH
export VEHICLE_ROLE
export PYTHONPATH="${SIMLINGO_ROOT}:${PYTHONPATH:-}"

cd "${SIMLINGO_ROOT}"

echo "Starting SimLingo ROS2 node"
echo "  SIMLINGO_ROOT=${SIMLINGO_ROOT}"
echo "  ROS2_WS=${ROS2_WS}"
echo "  CKPT_PATH=${CKPT_PATH}"
echo "  VEHICLE_ROLE=${VEHICLE_ROLE}"

exec ros2 run simlingo_ros2 simlingo_node
