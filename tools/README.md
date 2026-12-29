# Tools

Run these from the main project folder, for example `python tools/flow/flow_bench.py --help`. The first lines of each file say what it does.

| Folder | For | Start with |
|---|---|---|
| `flow/` | Navigating without a map | `flow_bench.py` replays a recording and scores it |
| `mapping/` | Making a map from a recorded flight or video | `build_ground_map.py` |
| `camera/` | Calibrating the camera | `make_tag_tiles.py`, then `calibrate_from_tiles.py` |
| `station/` | The Windows apps and the programs they start on the Pi | `x500_station.py --demo` |
| `pi/` | Recording and speed tests on the Raspberry Pi | `lab_assistant.py` |
| `field/` | Studying outdoor flights afterwards | `review_x500_navigation.py` |
| `grid/` | The filmed 8 × 8 m grid: labelling, matching, 3D reconstruction | `verify_grid_video.py` |
| `retrieval/` | Recognising a place with a neural network | `build_local_index.py` |
| `sim/` | Preparing and measuring the simulator | `generate_ground_texture.py` |
| `packaging/` | Building the Windows apps and Pi packages | `package_x500_station.py` |

`station/x500_ground_station.py` is the older app. `station/x500_station.py` is the current one.

Nothing in `flow/`, `mapping/`, `camera/`, `field/`, `grid/` or `retrieval/` sends commands to a flight controller. The apps in `station/` can.
