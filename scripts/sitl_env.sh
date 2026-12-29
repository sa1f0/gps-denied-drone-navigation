#!/usr/bin/env bash
# Source this inside the existing VM. No ROS setup is needed.
LOCALNAV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARDUPILOT_DIR="${ARDUPILOT_DIR:-$HOME/ardupilot}"
ARDUPILOT_GAZEBO_DIR="${ARDUPILOT_GAZEBO_DIR:-$HOME/ardupilot_gazebo}"
export GZ_SIM_RESOURCE_PATH="$LOCALNAV_ROOT/models:$LOCALNAV_ROOT/worlds:$ARDUPILOT_GAZEBO_DIR/models:$ARDUPILOT_GAZEBO_DIR/worlds:${GZ_SIM_RESOURCE_PATH:-}"
export GZ_SIM_SYSTEM_PLUGIN_PATH="$ARDUPILOT_GAZEBO_DIR/build:${GZ_SIM_SYSTEM_PLUGIN_PATH:-}"
export PYTHONPATH="$LOCALNAV_ROOT:${PYTHONPATH:-}"
export GZ_PARTITION=localnav_sitl
# Gazebo's distro protobuf bindings were generated with an older protoc.
# This allows them to coexist with MAVSDK's protobuf 6 in this VM.
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
# VirtualBox's vmwgfx driver cannot create the required OGRE2 contexts here.
# Override with LOCALNAV_SOFTWARE_RENDERING=0 on a verified working GPU.
export LIBGL_ALWAYS_SOFTWARE="${LOCALNAV_SOFTWARE_RENDERING:-1}"
