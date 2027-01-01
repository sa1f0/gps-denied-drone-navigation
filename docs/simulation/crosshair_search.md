# Find a crosshair in an unknown area

![A simulated search: the camera on the left, the growing map on the right](../images/crosshair_search.gif)

*A simulated flight, played faster. White: what the camera sees now. Blue: the path. Yellow: the crosshair.*

The drone is told only that there may be a crosshair somewhere in an 8 × 8 m area. It has no map of it and gets no GPS while it searches.

**This has only been flown in simulation.** The finder alone was also tried on photos from a real flight.

## What the drone does

1. It takes off on GPS in the middle of the area and climbs to 1.5 m.
2. It hands over to the camera. From here on, optical flow gives the position and SLAM draws the map and corrects the drift.
3. It flies lanes 1.3 m apart, so every spot is wholly inside at least one photo.
4. Up to five times a second it looks for the crosshair.
5. When five photos put it within 15 cm of the same place, it flies there and hovers for 10 s.
6. It goes back to GPS and lands. If the lanes end without a find, it says so and lands.

With `map_all` it finishes the whole map first and then flies back to where the crosshair was. That is the use for SLAM: the map stays, so the drone can return to any place it has seen.

## How it recognises the crosshair

The height says how large a 30 cm sheet must look. So the photo is first redrawn as if seen from straight above, at a fixed 1.5 cm per pixel. Then only the heading is unknown. The program compares the photo with the crosshair at 12 headings and takes the best one. It must be at least 70% alike, wholly in the photo, and clearly black on white.

**To make one:** a white 30 × 30 cm card with two strips of 48 mm black tape, each 24 cm long, crossed in the middle. For another size, change `side_m` in `CrosshairConfig`.

## Results in simulation

31 December 2026. Gazebo with ArduCopter 4.7.2, one flight per row, each with new ground and a new random place. Gazebo's true position is used only for scoring. The limit is 0.5 m.

| Flight | Found after | Hovered this far from it, typically / at most | Position error at most | Flown | |
|---|---|---|---|---|---|
| Random place 1 | 18 s | 3 cm / 11 cm | 16 cm | 9 m in 31 s | Passed |
| Random place 2 | 73 s | 3 cm / 8 cm | 19 cm | 33 m in 87 s | Passed |
| Random place 3 | 102 s | 2 cm / 7 cm | 17 cm | 46 m in 115 s | Passed |
| Random place 4 | 50 s | 2 cm / 4 cm | 19 cm | 23 m in 63 s | Passed |
| Random place 5 | 8 s | 1 cm / 9 cm | 12 cm | 4 m in 21 s | Passed |
| Random place 6 | 76 s | 2 cm / 6 cm | 23 cm | 35 m in 90 s | Passed |
| Whole map first, then back to it | 62 s | 2 cm / 6 cm | 22 cm | 63 m in 148 s | Passed |
| No crosshair there | Nothing found, correct | – | 19 cm | 54 m in 122 s | Passed |
| Only decoys there | Nothing found, correct | – | 16 cm | 54 m in 122 s | Passed |

The decoys were a white card, a striped card, a crosshair of twice the size and one with black and white swapped.

The hover is closer than the position error because the drone keeps looking at the crosshair and corrects its place.

Limits of this test: the simulated camera has no lens distortion or blur, the height sensor always works, there is no wind, and the light never changes.

### From the app

The [app](../hardware/x500_station.md#find-a-crosshair) flies the same search with the program that runs on the Pi. Six more flights, including one with SLAM killed and one where the pilot took over, are [listed here](../optical_flow_hold.md#the-x500-station-pi-program-flown-in-gazebo). All did what they should.

**On the real Pi 5**, with photos from a real flight at full speed: 14.5 pictures per second with SLAM alone, 14.1 with the search on top. It looked for the crosshair 3.4 times a second and never saw one in 75 looks, which is right, as there was none.

## The finder on real photos

501 photos from the X500's Pi camera, spread over a real flight and a recording on the ground, on a PC. Each was searched at five assumed heights, because those recordings have no usable height. 19 more photo files could not be read.

| Test | Result |
|---|---|
| Plain real ground taken for a crosshair | Never |
| Tape crosses that were really lying there | Two of them found, in 8 photos, though they are blue and red tape without a white card |
| A crosshair drawn into every photo by the computer, some blurred | 501 of 501 found, typically 6 mm off |

Tape crosses can therefore count as crosshairs. Remove old marks before a real search, or they may be found first.

## Fly it yourself

In the Ubuntu VM ([setup](README.md)):

```bash
python3 scripts/run_crosshair_search_sitl.py find_1        # find_1 to find_6, map_all, none, decoys
```

Each flight is saved in `output/crosshair_search_<time>/<case>/`: every photo, the telemetry, the map (`slam_map.jpg`), the true path and the score (`result.json`). To make a video of it, on Windows (`--gif FILE` makes an animation instead):

```powershell
python tools/figures/render_search_mission.py output/crosshair_search_<time>/map_all
```

## Before a real flight

- [Update the Pixhawk from 4.7.2](../hardware/preflight_card.md) to 4.7.3 because of its throttle fault. The search passed [again on 4.7.3](../optical_flow_hold.md#again-on-arducopter-473).
- The height sensor must work at 1.5 m. At that height ours answered about a third of the time, and read about 0.6 m too low.
- The camera needs its real lens calibration.
- The vision hold must first pass on the real drone.

Code: [`crosshair.py`](../../localnav/crosshair.py) finds it, [`crosshair_search.py`](../../localnav/crosshair_search.py) plans the search, [`run_crosshair_search_sitl.py`](../../scripts/run_crosshair_search_sitl.py) flies it.
