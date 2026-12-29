#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/sitl_env.sh"
cd "$LOCALNAV_ROOT"
python3 tools/sim/prepare_world_assets.py
exec gz sim -r -v3 worlds/local_test_zone.sdf "$@"
