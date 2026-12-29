#!/usr/bin/env bash
set -u
uname -a
cat /etc/os-release
command -v gz || true
gz sim --versions || true
python3 -c 'import sys, importlib.util; print(sys.version); print({x:bool(importlib.util.find_spec(x)) for x in ["mavsdk","cv2","numpy","onnxruntime","faiss"]})'
find "$HOME" -maxdepth 4 \( -name ardupilot -o -name ardupilot_gazebo -o -name libArduPilotPlugin.so -o -name arducopter \) -print 2>/dev/null
ps -eo pid,args | grep -E 'arducopter|gz sim|gz-sim|sim_vehicle' | grep -v grep || true
df -h .
python3 -c 'import cv2; print(cv2.__version__); print(cv2.getBuildInformation())' || true
dpkg-query -W 'gz-*' 'libgz-*' 'python3-gz*' 2>/dev/null || true
