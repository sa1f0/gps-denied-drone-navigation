#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/sitl_env.sh"
cd "$LOCALNAV_ROOT"
mkdir -p output/sitl
test -x "$ARDUPILOT_DIR/build/sitl/bin/arducopter"
test -f "$ARDUPILOT_GAZEBO_DIR/build/libArduPilotPlugin.so"
# Isolate parameters and logs from the user's previous simulation.
cd output/sitl
exec "$ARDUPILOT_DIR/build/sitl/bin/arducopter" -S --model JSON --speedup 1 \
 --serial0=udpclient:127.0.0.1:14555 \
 --home=-35.363262,149.165237,584,0 \
 --defaults "$ARDUPILOT_DIR/Tools/autotest/default_params/copter.parm,$ARDUPILOT_DIR/Tools/autotest/default_params/gazebo-iris.parm,$LOCALNAV_ROOT/config/ekf3_external_nav.parm" \
 -I0
