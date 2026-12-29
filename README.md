# GPS-denied drone navigation

A quadcopter that works out where it is from its downward camera. A Raspberry Pi 5 on the drone tracks the ground, combines that with height and heading from the flight controller, and sends its position to ArduPilot.

![The X500 Station app during a simulated vision hold](docs/images/station_hold.png)

*The X500 Station app, playing its built-in demo with made-up data.*

This is a university capstone project and still in progress. **The drone has not yet held its position on vision in a real flight.** The results below say where each number came from.

## Two ways to navigate by camera

| | Without a map | With a map |
|---|---|---|
| **Idea** | Follow the ground from one image to the next | Recognise the place, then line the image up with a map |
| **Methods** | Corner tracking (Lucas-Kanade), RANSAC homography, keyframes, SIFT to recover | Neural network search (ResNet-50, FAISS), then SIFT and RANSAC |
| **Good for** | New places. Error grows slowly with distance | Mapped places. Error does not grow |
| **Start here** | [Optical flow hold](docs/optical_flow_hold.md) | [Simulation guide](docs/simulation/README.md) |

GPS never enters the optical flow estimate. It is used for takeoff, for landing, and to check the result.

## Results so far

| Test | Where | Result |
|---|---|---|
| Hold still on vision for 60 s, five flights | Gazebo simulation | Largest drift 0.04 to 0.16 m (limit 0.5 m) |
| Fly a 2 m square on camera position, GPS off | Gazebo simulation | Waypoint error up to 0.38 m |
| Live tracking speed | Real Pi 5 and camera on a desk | 20 images/s, 64 ms typical delay with live view |
| Camera calibration from 3D-printed tiles | Rendered photos | Lens error up to 0.10% with tilted views |
| Match drone photos to satellite photos | 24 photos of 4 places in Hong Kong | 15 of 24 correct first time (62.5%) |
| Hold position on vision | **Real flight** | **Not tested yet** |

![Five simulated 60 second holds seen from above](docs/images/flow_holds.png)

The simulations had no wind and an ideal lens. In simulation, stopping the Pi mid-hold let the drone drift 3.7 m before it landed itself, so a pilot must be ready to take over. Four places are too few to judge how well the photo matching works in general. More detail: [optical flow results](docs/optical_flow_hold.md#results-so-far) and [matching results](docs/results/architecture_audit.md).

## Hardware

- X500 frame, Pixhawk 6X, ArduCopter 4.7.2
- Raspberry Pi 5 with Camera Module 3, facing down
- Downward rangefinder for height

## Try it

You need Python 3.10 or newer.

```bash
git clone https://github.com/sa1f0/gps-denied-drone-navigation.git
cd gps-denied-drone-navigation
pip install -e .
python -m unittest discover -s tests
```

**See the app without a drone:**

```bash
pip install PySide6-Essentials paramiko
python tools/station/x500_station.py --demo
```

**Make your own calibration tiles** (STL files for a 3D printer):

```bash
python tools/camera/make_tag_tiles.py --output output/my_tiles
```

**Fly the simulation:** needs Ubuntu with ArduPilot and Gazebo Harmonic. See the [optical flow guide](docs/optical_flow_hold.md#simulated-hold).

## What is where

| Folder | Contents |
|---|---|
| [`localnav/`](localnav) | The library: tracking, matching, calibration, flight control links |
| [`tools/`](tools) | Programs you run, grouped by subject |
| [`scripts/`](scripts) | Simulated flights |
| [`research/`](research) | Early work: network training, SIFT and RANSAC experiments |
| [`docs/`](docs) | Guides, hardware notes and results |
| [`tests/`](tests) | Automatic tests. No drone needed |
| [`experiments/`](experiments) | Labels and labelling page for a filmed 8 × 8 m grid |
| [`config/`](config), [`worlds/`](worlds), [`models/`](models) | Settings and simulator files |
| [`deploy/`](deploy), [`bin/`](bin) | Installing the map-based program on the Pi |
| [`launchers/`](launchers) | Double-click shortcuts for Windows |
| [`data/`](data) | Where datasets go. The images are not included |

Trained networks are not in the repository because they are too large for it.

## Safety

This code can arm motors and fly a real drone. Test with the propellers off, keep a pilot on the transmitter, and follow your local rules. Read the [preflight card](docs/hardware/preflight_card.md) first. You use it at your own risk.

## Next

1. Calibrate the real camera with the printed tiles.
2. Carry the drone along a measured path, then hold position in real flight.
3. Add loop closure, the first step to full SLAM (building a map while flying).
4. Write guides to SIFT, RootSIFT, RANSAC and how this project uses them.

## Licence

[MIT](LICENSE). Datasets, map images and third-party software keep their own licences.
