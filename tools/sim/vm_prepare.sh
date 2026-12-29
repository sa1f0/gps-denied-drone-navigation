#!/usr/bin/env bash
set -euo pipefail
# Add missing components to the existing VM; do not replace its PX4/ROS installation.
LOCALNAV_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HOME"
if [ ! -d ardupilot/.git ]; then
 git clone --depth 1 --branch Copter-4.6.3 https://github.com/ArduPilot/ardupilot.git ardupilot
fi
cd ardupilot
git submodule update --init --recursive --depth 1
python3 -m pip install --user empy==3.3.4 pyserial pexpect future lxml
./waf configure --board sitl
./waf copter -j4
cd "$HOME"
if [ ! -d ardupilot_gazebo/.git ]; then
 git clone --depth 1 https://github.com/ArduPilot/ardupilot_gazebo.git ardupilot_gazebo
fi
if [ ! -f "$HOME/localnav_deps/install/share/cmake/RapidJSON/RapidJSONConfig.cmake" ]; then
 mkdir -p "$HOME/localnav_deps"
 if [ ! -d "$HOME/localnav_deps/rapidjson/.git" ]; then
  git clone --depth 1 --branch v1.1.0 https://github.com/Tencent/rapidjson.git "$HOME/localnav_deps/rapidjson"
 fi
 cmake -S "$HOME/localnav_deps/rapidjson" -B "$HOME/localnav_deps/rapidjson/build" \
  -DCMAKE_INSTALL_PREFIX="$HOME/localnav_deps/install" -DRAPIDJSON_BUILD_DOC=OFF \
  -DRAPIDJSON_BUILD_EXAMPLES=OFF -DRAPIDJSON_BUILD_TESTS=OFF
 cmake --install "$HOME/localnav_deps/rapidjson/build"
fi
cmake -S ardupilot_gazebo -B ardupilot_gazebo/build -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_PREFIX_PATH="$HOME/localnav_deps/install" \
 -DCMAKE_CXX_FLAGS="-I$HOME/localnav_deps/install/include"
cmake --build ardupilot_gazebo/build -j4
cd "$LOCALNAV_ROOT"
# Reuse existing ML packages, update only the required MAVSDK wrapper.
python3 -m pip install --user mavsdk==3.17.4
git -C "$HOME/ardupilot" rev-parse HEAD
git -C "$HOME/ardupilot_gazebo" rev-parse HEAD
