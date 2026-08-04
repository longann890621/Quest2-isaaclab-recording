#!/usr/bin/env bash
set -euo pipefail

ROS_WS="${ROS_WS:-$HOME/ros2_ws}"
QUEST_BRIDGE_PKG_DIR="${QUEST_BRIDGE_PKG_DIR:-$ROS_WS/src/quest_bridge/src/quest_bridge_pkg/quest_bridge_pkg}"

source /opt/ros/humble/setup.bash
source "$ROS_WS/install/setup.bash"

cd "$QUEST_BRIDGE_PKG_DIR"
exec python3 dual_main.py
