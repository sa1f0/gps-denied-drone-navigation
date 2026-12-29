#!/usr/bin/env bash
# Reset this project's simulated vehicle to the surveyed map origin for each test.
set -euo pipefail
source "$(dirname "$0")/sitl_env.sh"
cd "$LOCALNAV_ROOT"
python3 tools/sim/vm_stop.py
python3 tools/sim/cleanup_mavsdk.py
python3 tools/sim/prepare_world_assets.py
python3 tools/sim/vm_launch.py
# MAVSDK waits for heartbeats on this project's dedicated UDP endpoint.
python3 scripts/run_sitl_mission.py --known-pad-bootstrap
python3 tools/sim/summarize_sitl.py
python3 -c 'import json; r=json.load(open("output/sitl_accuracy.json")); raise SystemExit(0 if r["verified_mission"] else 1)'
python3 tools/sim/plot_sitl.py
