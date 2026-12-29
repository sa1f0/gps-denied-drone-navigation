#!/usr/bin/env bash
# Run inside the extracted package on the companion. No boot-time arming service.
set -euo pipefail
LOCALNAV_PACKAGE_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$LOCALNAV_PACKAGE_ROOT"
python3 -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10+ required; inspect older Jetson OS compatibility before installing"'
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e .
chmod +x bin/localnav
if [ ! -f config/companion.json ]; then
 cp config/companion.example.json config/companion.json
fi
printf '%s\n' 'Installed. Edit config/companion.json, then run: bash bin/localnav doctor'
