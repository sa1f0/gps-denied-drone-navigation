# Mapless flow: setup and commands

Part of [GPS-denied drone navigation](../README.md).

## Set up the 8 m path

Print `output/documents/flow_targets_8m/targets_A4.pdf`: 17 sheets, single-sided, at **100% / actual size** (not "fit to page"). Use matte paper. Your current crosshairs all look the same to the computer. These have crosshair lines plus a unique pattern, so each sheet identifies itself.

1. Measure one printed black square. It should be **150 mm** wide. If not, fix the print scale.
2. Lay a tape in a straight line for 8 m.
3. Put a sheet every 0.5 m, alternating sides. Each sheet's **centre** is 0.25 m from the tape: even numbers left, odd numbers right.
4. Point every **FORWARD** arrow along the path. Use the crosshair lines to square each sheet up.
5. Tape all edges flat. Paper that lifts or curls will spoil the measurement and is unsafe near propellers.
6. Check a few centres again. Aim for within 5 mm. If a sheet can't go in its place, write its real position in a copy of `layout.json`.

```text
forward ↑      0.25 m │ 0.25 m
   1.5 m              │   [3]
   1.0 m        [2]   │
   0.5 m              │   [1]
   0.0 m        [0]   │            ... up to [16] at 8 m
                     tape
```

The ground between sheets needs visible texture such as asphalt, worn concrete or gravel. Plain shiny tiles are a poor surface. The sheets are hidden from the estimator during scoring.

## Record a pass

- Camera locked straight down, or on a [levelled gimbal](hardware/x500_station.md#level-the-gimbal). Tell the app which one it is. A gimbal has never flown with vision, so record a flight by hand first.
- Fixed focus, daylight, exposure about 2 ms.
- Height 1.3 to 1.8 m, so a whole sheet stays in view and the rangefinder stays in range.
- Hold still over sheet 0 for 3 s, travel at about 0.5 m/s to sheet 16, then hold for 3 s.
- Do at least three passes. Use one for tuning and the others for scoring.
- **Carried test:** props off, two people if possible, same height and speed. Keep feet out of the image.

## Score it

```powershell
python tools/flow/flow_bench.py "C:\path\to\session" --layout output/documents/flow_targets_8m/layout.json --calibration calibration/camera.json
```

`calibration/camera.json` comes from [calibrating the lens](hardware/x500_station.md#calibrate-the-lens). Without `--calibration` the tool assumes an ideal 66° lens, which is only good enough for a first look.

Add `--include-disarmed` for a carried test. The pass mark is error never above 0.5 m, at least 95% of frames tracked and at least 7.5 m covered.

`median_height_ratio` in the result compares the rangefinder height with the targets. 1.03 means it reads 3% high.

Sheet positions use the FC's recorded tilt. A 1° tilt error shifts them by about 2.6 cm at 1.5 m, and that error is not visible in the score.

## Make a different path

```powershell
python tools/flow/make_ground_targets.py --length-m 4
```

## Run it live on the Pi

The easiest way is the desktop app: [X500 Station](hardware/x500_station.md). The commands below do the vision part by hand.

The live program records everything needed to replay the run. It never arms, changes mode or changes parameters. It asks the FC for its message rates, and sends position only with `--send`.

```bash
.venv/bin/python -m localnav.flow_runtime --address serial:///dev/ttyACM0:115200 \
  --lens-position YOUR_FOCUS --calibration calibration/camera.json \
  --camera-frd 0.10 0 0.05 --range-frd 0 0 0.03 --exposure-us 2000 --fps 20 --seconds 60
```

- `--camera-frd` and `--range-frd` are positions from the Pixhawk in metres: forward, right, down. The values above are examples. **Measure yours.**
- Use 20 images per second. At 30 the Pi falls behind (see [Results so far](#results-so-far)).
- The output folder replays with `tools/flow/flow_bench.py`, using the same `--camera-frd` and `--range-frd`.

To measure speed with only the camera attached:

```bash
.venv/bin/python tools/flow/flow_camera_timing.py output/timing_test --fps 20
```

## Simulated hold

In the Ubuntu VM, from the project folder:

```bash
python3 scripts/run_flow_hold_sitl.py clean --repeat 5
python3 scripts/run_flow_hold_sitl.py gps_jump delay100 height10 yaw5 loss1s loss_long pi_stops
python3 scripts/run_flow_hold_sitl.py air_calm air_gusty air_rough                 # our real pressure wander and laser faults
python3 scripts/run_flow_hold_sitl.py air_rough --height 3 --laps 1                # a 20 m route at 3 m
python3 scripts/run_flow_hold_sitl.py clean --map-encoders weights/onnx_v2_small   # with map matching
python3 scripts/run_flow_hold_sitl.py clean yaw5 --laps 2                          # a 40 m route instead of a hold
python3 scripts/run_flow_hold_sitl.py clean lean3 slam_dies --laps 4 --slam        # 80 m, corrected by SLAM
```

![Takeoff on GPS, holding on the camera, landing](images/steps/flight.gif)

The simulated drone takes off on GPS, flies 2 m, compares vision with GPS for 5 s, switches to vision, holds, switches back and lands. Results go to a new `output/flow_hold_<time>/` folder.

FC settings for the simulation are in `config/flow_hold_sitl.parm`. **They have not been applied to the real Pixhawk.**

### How the FC learns the camera delay

ArduPilot treats the least-delayed of its recent messages as having no delay. An image is always tens of milliseconds old, so that constant part would be missed. Once a second the Pi also sends a message with quality -1 stamped "now". The FC doesn't use its position, but it does learn the clock difference from it, so the true image age is corrected without tuning `VISO_DELAY_MS`.

## Results so far

Plots are in `output/pictures_and_videos/flow_plots_20261228/`. To redraw them, use the Python in `~/venvs/x500_station`:

```powershell
& "$HOME\venvs\x500_station\Scripts\python.exe" tools/flow/plot_flow_results.py output/simulation/flow_hold_20261228_232739 output/simulation/flow_hold_20261228_234434 --pi-timing output/real_flights/flow_pi_timing_20261228 --output output/my_plots
```

### Simulation (Gazebo, ArduCopter 4.7.2, no wind, ideal lens, sharp ground texture)

Errors use the simulator's true position. The limit is 0.5 m.

| 60 s vision hold | Largest true drift |
|---|---|
| No fault, 5 flights | 0.036 to 0.156 m |
| GPS jumps 33 m | 0.046 m |
| Images 100 ms late | 0.082 m |
| Height reads 10% high | 0.064 m |
| Camera turned 5° | 0.110 m |
| Vision lost for 1 s (3 s grace, not the default) | 0.029 m |
| Vision lost for good, 3 flights | 0.04 to 0.21 m, then back to GPS and landed |
| **Pi stops** | **3.7 m**, landed by itself about 17 s later |

- One of the five clean flights moved 0.16 m suddenly at 55 s, then corrected itself. The computer was busy at that moment, which is the likely cause, but it isn't confirmed.
- These flights were made before the tracker began picking corners in each part of the picture separately. Later flights are listed below.

Three holds repeated with the newer corner picking (`output/simulation/flow_hold_20261229_001908`), all 60 s: no fault 0.061 m, vision lost for 1 s 0.051 m, camera turned 5° 0.081 m.

### Height from air pressure

Flown on 1 January 2027 (Gazebo, ArduCopter 4.7.3, `output/simulation/pressure_height_20270101`). The simulator's air pressure wanders as it did in our own [17 November recording](results/pi_and_real_flight.md#height-from-air-pressure), and the laser reads too low or stays silent as it did that day. The simulated Pixhawk feels the same pressure, so the drone also rises and sinks. "Rough" wandered most: 0.56 m within 10 s. One flight each, limit 0.5 m.

| 60 s vision hold | Largest true drift | True height during the hold |
|---|---|---|
| Gusty air, 1.5 m | 0.068 m | 1.18 to 1.54 m |
| Rough air, 1.5 m | 0.062 m | 1.14 to 1.90 m |
| Calm air, 3 m | 0.045 m | 2.84 to 3.15 m |
| Rough air, 3 m | 0.146 m | 2.76 to 3.47 m |
| Rough air, 5 m | 0.064 m | 4.66 to 5.40 m |
| Rough air, 1.5 m, the app's own program | 0.053 m | |
| The same, with SLAM | 0.225 m | |
| **The older height, calm air, 1.5 m** | never started: vision was not steady | |

The pilot's stick takeover, a GPS jump, losing vision and a stopped Pi passed again too. A crosshair search in rough air found the crosshair and landed 0.44 m from it.

**Routes were not good enough with this.** All four 20 m loops broke the 0.5 m limit, by 0.58 to 1.00 m. Flow multiplies every distance by the height. A hold hardly moves, so it doesn't notice a wrong height. A route does. At 5 m there was a second cause: the Pixhawk's heading jumped by 8 to 12° in a fast turn and stayed wrong. The next section fixes both.

The first 3 m flight failed. Three stray low laser readings in 28 s pulled the height down to 0.5 m. Low readings must now go on for 0.3 s without a gap, and the flights above were made after that fix.

### Routes on the camera

Flown on 1 January 2027 (Gazebo, ArduCopter 4.7.3, `output/simulation/vision_routes_20270101`), without GPS between takeoff and landing.

![22 flights on top of each other](images/vision_routes.png)

**What is new: the camera measures height and heading too.** When the drone climbs, everything on the ground shrinks in the picture, by exactly the share it climbed. When it turns, the picture turns. Compared with one reference photo, that gives both changes ([`ground_motion.py`](../localnav/ground_motion.py)). The laser still says how high the drone is near the ground. The camera carries that up and along, and pressure only stops slow drift ([`height_filter.py`](../localnav/height_filter.py)).

Each flight had different ground, different sensor noise and a different part of our roughest recorded air. Misses are sideways. "Tape" is what you would measure from a tape laid straight ahead of the nose. "Compass" is measured from true north, and is larger because the simulated compass is about 2° wrong.

| Route | Height | Passed | Largest corner miss, tape | Same, compass |
|---|---|---|---|---|
| 5 m line | 1.5 m | 6 of 6 | 0.08 m | 0.21 m |
| 5 m line | 3 m | 5 of 5 | 0.11 m | 0.23 m |
| 5 m square | 1.5 m | 6 of 6 | 0.13 m | 0.34 m |
| 5 m square | 3 m | 5 of 5 | 0.19 m | 0.34 m |

The limit is 0.5 m, by compass. **Two more flights never took off:** in that part of the rough air, the parked Pixhawk believed it was more than 0.5 m high, and the check before takeoff refused. That is intended. Wait and try again.

| Other flights, one each | Largest corner error |
|---|---|
| 20 m loop, rough air, 1.5 m | **0.16 m**, 1.00 m before |
| 20 m loop, rough air, 5 m | **0.17 m**, 0.83 m before |
| 5 m square with SLAM, 1.5 m | 0.27 m by compass, 0.08 m by tape |

The other safety cases were flown again with the new code, one flight each, and all passed: pilot takeover and LAND in the middle of a route, holds with and without SLAM (at most 0.11 m), a GPS jump, lost vision, a lost laptop, SLAM killed, crosshair searches, and the stick takeover on the Pixhawk. **When the Pi stopped completely, the drone drifted 5.3 m before it had landed by itself,** so keep 8 m free and be ready to take over.

The same method on our [real flight of 17 November](results/pi_and_real_flight.md#the-camera-helps-with-the-height), worked out afterwards, is good too, but less exact than here.

```bash
python3 scripts/run_flow_station_sitl.py vision_line vision_square vision_line_3m vision_square_3m --repeat 5
```

### The X500 Station Pi program, flown in Gazebo

The same `flow_station.py` and `flow_mission.py` that run on the Pi, with a simulated camera and Pixhawk (`scripts/run_flow_station_sitl.py`).

| Case | Result |
|---|---|
| Vision hold, 60 s | Passed twice: 0.055 m, and 0.079 m with the newer corner picking |
| LAND pressed during a vision hold | Returned to GPS and landed, 0.10 m |
| Pilot moves the roll stick during a hold | Alt Hold after 0.18 s, position source back on GPS |
| Laptop disconnects during a hold | Finished the 20 s hold and landed, 0.056 m |
| Out and back on GPS | Landed. First try failed: with vision enabled the Pixhawk refused to arm because nothing was sending vision messages. Fixed |

Flown again on 30 December 2026, after the [flight modes page](hardware/x500_station.md#5-flight-modes) was added and every stick could take over (`output/flow_station_sitl_20261230_*`). One flight each, except the hold and the out and back, which flew twice:

| Case | Result |
|---|---|
| Vision hold, 60 s | 0.043 m and 0.068 m |
| Out and back, square, laptop disconnects | Landed as planned |
| Roll, yaw or throttle stick moved slightly during a hold | Alt Hold after 0.18 to 0.19 s, position source back on GPS |
| Pitch stick moved while the drone was landing | Alt Hold after 0.14 s |
| Throttle stick left down after takeoff | Hovered, then landed by itself |
| Read and save mode settings, then try all 11 modes on the ground | All settings read, six changed and checked. Every mode worked except Smart return, which was refused on the ground |
| Change a setting or mode during a mission | Refused |

The first version of the stick takeover asked for a centred throttle before launch. The Pixhawk refused to arm like that, so the pilot now raises the throttle during takeoff.

**With SLAM correcting the drift**, flown on 31 December 2026 (`output/flow_station_sitl_20261231_*`), with the settings the app now uses. One flight each, except the hold:

| Case | Result |
|---|---|
| Vision hold with SLAM, 60 s | 0.064 m and 0.059 m |
| Same without SLAM | 0.051 m |
| SLAM's program killed after 15 s of a 60 s hold | Flow carried on, 0.052 m, and the app was told |
| SLAM's program frozen after 15 s | Flow carried on, 0.050 m, and the app was told |
| LAND pressed during the hold | Returned to GPS and landed, 0.038 m |
| Laptop disconnects during the hold | Finished the 20 s hold and landed, 0.034 m |
| Pilot moves the roll stick | Alt Hold after 0.19 s. Same without SLAM |
| SLAM can't start | Nothing armed, clear message |
| Out and back on GPS, SLAM only watching | Landed. Camera and GPS 0.06 m apart at 95% |

The out and back was first marked as failed. The flight was fine, but the test expected more SLAM answers than such a short flight gives. The test was corrected and it was flown again.

So SLAM is safe here, but a hold this steady leaves it nothing to improve.

**Searches, the check and older cases again**, flown on 31 December 2026 after the app got the [crosshair search](simulation/crosshair_search.md) and the [Check page](hardware/x500_station.md#6-check-the-drone). One flight each:

| Case | Result |
|---|---|
| Search 8 × 8 m | Hovered at most 5 cm from the crosshair, landed 11 cm from it |
| Search 5 × 5 m, whole area first | Hovered at most 13 cm away, landed 4 cm from it |
| Search with no crosshair | "Nothing found", landed. Position error at most 11 cm |
| SLAM's program killed during a search | Still found it, hovered at most 8 cm away |
| LAND pressed during a search | Returned to GPS and landed |
| Pilot moves the roll stick during a search | Alt Hold after 0.17 s, position source back on GPS. The first flight was marked as failed because the scoring expected a finished search. The scoring was corrected and it was flown again |
| Check everything, twice | 4 s each, 1,410 settings. It named the one setting changed in between |
| A stick moved in seven automatic modes | [Alt Hold in 0.2 s or less](hardware/stick_takeover.md) |
| Every older case in the tables above | All passed again. Holds stayed within 10 cm, except one SLAM hold that reached 20 cm for a moment while other tests ran on the same PC. Repeated on a quiet PC, it stayed within 4 cm. The limit is 50 cm |

A [script on the Pixhawk](hardware/stick_takeover.md) now does the same when the Pi has stopped. Also simulation only.

### Again on ArduCopter 4.7.3

4.7.2 has a [throttle fault](hardware/preflight_card.md), so every case of the station program was flown again on simulated 4.7.3, on 31 December 2026 (`output/simulation/flow_station_sitl_20261231_115040`). One flight each, **35 of 35 passed**:

| Cases | Result |
|---|---|
| Vision hold, 60 s | Stayed within 7 cm. With SLAM 10 cm, with SLAM killed 5 cm, with SLAM frozen 8 cm |
| Search for a crosshair, 3 flights | Hovered at most 11 cm from it, landed 7 to 15 cm from it |
| Search with no crosshair | "Nothing found", landed |
| A stick moved during a mission or landing, with the Pi or only the Pixhawk script | Alt Hold after 0.09 to 0.23 s, 12 flights |
| A stick moved in seven automatic modes | Alt Hold after 0.20 s or less, with the Pi and with the script |
| LAND pressed, laptop gone, throttle low, SLAM can't start | Landed, or never took off, as intended |
| Check everything | 4 s, 1,409 settings, found the one changed setting |

The app now flies on vision only with 4.7.3. All of this is simulation. The new version has not flown on our drone yet.

**The Debug page**, on simulated 4.7.3, 2 January 2027 (case `debug`, one run):

| Case | Result |
|---|---|
| Each motor alone, before GPS was ready | The right one of the four turned each time, then disarmed |
| Arm in Guided for 4 seconds, twice | Armed, all four motors idled, disarmed |
| Stop right after arming, Stop while the motors turn, a stick moved | Disarmed each time |
| Cancelled, or a wrong confirmation | Never armed |
| Transmitter lost and back | Both noticed |
| Record by hand, disarmed | Pictures, flow and Pixhawk data saved |
| A normal GPS hover straight afterwards | Took off and landed |

The first version armed and then ran the Pixhawk's motor test. That leaves ArduCopter 4.7 counting itself as armed after the motors stop, so every later arming does nothing until a restart. Arming and single motors are therefore separate tests now. The older Ground Station's motor check (`localnav/guided_bench.py`, `pulse`) still works the old way: **restart the Pixhawk after using it**.

### Real Pi 5 and Camera Module 3 (still scene, nothing sent to a Pixhawk)

| | 20 images/s | 30 images/s |
|---|---|---|
| Achieved | 19.9 | 25.5 |
| Photo to position, typical | 52 ms | 111 ms |
| Photo to position, slow (95%) | 54 ms | 127 ms |

With the app's live picture on as well: 20 images/s, 64 ms typical, 78 ms slow. When tracking is lost, the search slows it to about 15 images/s.

On a recorded flight, where the picture moves, all four cores are needed for 20 images/s. The [Pi tests](results/pi_and_real_flight.md) have those numbers and show that the height sensor is only right below about 0.6 m.

### Not tested yet

Real flight, real ground at flying height, vibration, wind, the real rangefinder's accuracy, and the Pi connected to the Pixhawk while it processes images.
