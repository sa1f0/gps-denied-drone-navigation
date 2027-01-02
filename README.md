# GPS-denied drone navigation

**Can a drone find its position from its camera alone?** GPS can be blocked, jammed or missing indoors. This project gives a quadcopter another way: look down, recognise the ground, and work out where it is.

A neural network finds the right part of the map. SIFT and RANSAC then line the camera photo up with it exactly. Everything is designed to run on a Raspberry Pi 5 on the drone, which sends the position to ArduPilot.

![From camera photo to position](docs/images/workflow.svg)

This is a university capstone project, still in progress. It has flown this way **in simulation**. On the real drone, we have recorded flights and studied them afterwards, but **it has not yet navigated by camera in a real flight**.

## How it works

### 1. A neural network recognises the place

![The matching network](docs/images/network.svg)

A small network, MobileNetV4 or the newer HGNetV2, turns every photo into 512 numbers. Photos of the same place get similar numbers, so finding a place becomes a quick search for the closest match.

A much larger network, DINOv2, taught it which places look alike. On buildings it had never seen, the one we chose picks the right satellite photo out of 951 **84.5% of the time**, and has it in the top five 94.7% of the time. Our first version, a ResNet-50, managed 8.9%.

**[How the network works, and what went wrong first →](docs/guides/neural_network.md)**

### 2. SIFT and RANSAC find the exact position

![Matching points between a drone frame and a phone photo](docs/images/sift_ransac/ransac_matches.jpg)

*A real frame from our drone, matched to a phone photo of the same paving.*

SIFT finds small, recognisable details in both photos. RANSAC finds the one alignment most of them agree on (blue) and ignores the false pairs (orange). If the evidence is weak, the drone reports no position instead of a wrong one.

![Matches voting for one alignment](docs/images/steps/ransac.gif)

*The left view is simulated from the aerial photo on the right, by [LGL, www.lgl-bw.de](docs/images/steps/photos/README.md).*

**[SIFT and RANSAC, step by step →](docs/guides/sift_and_ransac.md)** · **[All 34 animations →](docs/guides/step_by_step.md)**

### 3. Optical flow fills the gaps

Matching to the map takes time, so between matches the drone tracks how the ground moves from photo to photo. The same idea can also hold position in a new place with no map at all. **[Optical flow hold →](docs/optical_flow_hold.md)**

### 4. A filter joins them

Optical flow follows small movements 20 times a second, but drifts. Map matches don't drift, but come late. An extended Kalman filter joins the two. It has passed seven simulated flights, but has not flown on the real drone.

**[How the filter works →](docs/guides/sensor_fusion.md)** · **[Learn how the whole project works →](docs/guides/learning_path.md)**

### 5. The drone makes its own map

![A map made from drone video](docs/images/ground_map.jpg)

*Made from 44 seconds of real drone video. Blue dots are photos from an earlier flight, located on this map.*

Fly over a place once, and the video becomes a map for later flights. All photos are lined up together, so coming back to the same spot removes the drift. On this 8 × 8 m area, measured marks that were kept back as a check were typically 9 cm off, and at most 16 cm.

The Pi camera on our X500 can do it too. Left is the map above, right is the same courtyard from the X500, 12 days later:

![The same courtyard mapped by two cameras](docs/images/pi_camera_map.jpg)

*The Pi map was made on a PC from a small replay video. Its two pieces were placed and sized using the left map.*

**[How the map is made →](docs/guides/mapping.md)**

### 6. Or it draws the map while flying

![The map growing photo by photo](docs/images/steps/slam_map.gif)

*Our live SLAM on a simulated flight over an aerial photo ([LGL, www.lgl-bw.de](docs/images/steps/photos/README.md)).*

This is **SLAM**. No map, markers or GPS are needed beforehand. When the drone recognises ground it has seen before, it corrects its position and the map together. It has corrected a drone's position in simulation, not yet on the real one.

**[How SLAM works →](docs/guides/slam.md)** · **[Test results →](docs/results/slam.md)**

**What it is for:** the drone searches an area it has never seen, draws the map as it goes, finds a crosshair and flies back to it.

![A simulated search for a crosshair](docs/images/crosshair_search.gif)

*Simulated flight, 13 times faster.* **[How the search works →](docs/simulation/crosshair_search.md)** · **[Videos of 34 simulated flights →](docs/simulation/flight_videos.md)**

## Results so far

![Results in six charts](docs/images/results.png)

**[What was measured, and how →](docs/results/pi_and_real_flight.md)**

| Test | Where | Result |
|---|---|---|
| Fly a 2 m square using map matching, GPS off | Simulation | Waypoint error up to 0.38 m |
| Hold still for 60 s using optical flow, five flights | Simulation | Largest drift 0.04 to 0.16 m |
| Same hold with map matching added, seven flights, six with a fault such as wrong height or lost vision | Simulation | Largest drift 0.07 to 0.10 m |
| Fly a 40 m route using optical flow alone, three flights, two with a fault | Simulation | Corner error 0.15 to 0.75 m. One failed the 0.5 m limit |
| Same routes with map matching | Simulation | Corner error 0.06 to 0.12 m |
| Same routes, on a map the drone made itself | Simulation | Five flights, corner error 0.19 to 0.36 m |
| Map an 8 × 8 m area from drone video | Recorded real flight, different drone | 9 cm typical error, 16 cm largest |
| Map the same place with the X500's Pi camera, 12 days later | Recorded real flight, PC | Typically 2 to 4 cm from the first map where features matched, about 25 cm at one corner |
| Find an earlier flight on that map | Same video | 51 of 90 photos found, the right mark all 19 times one was in view |
| Pick the right 3 m piece of that map for a photo, on ground the network never saw | Recorded real flights, PC | In the top 5 for 62 to 65% after training on our own ground, 37 to 41% before |
| Find the X500's position on the 12-day-old map, given a rough position | Recorded real flight, PC | 43 of 80 found with 4 s of photos (34 of 40 west, 9 of 40 east), typically within 10 cm, none wrong |
| Draw a map live from pictures alone (SLAM) | Recorded real flight, on the Pi 5 | Place known in 99.8% of photos, typically 10 to 18 cm off, 20 photos a second. ORB-SLAM3 knew its place in 0 to 51% of the same photos. [More](docs/results/slam.md) |
| Correct optical flow with SLAM on an 80 m route, four cases | Simulation | Safe, but no better than flow alone: corner error 0.19 to 0.66 m, against 0.13 to 0.77 m. The faster SLAM of 2 January: 0.15 and 0.25 m in two flights. A 5° heading error failed the 0.5 m limit both ways. [More](docs/results/slam.md#correcting-the-drone-in-flight-in-simulation) |
| **Fly a 5 m line or square on the camera, without GPS in between** | Simulation, rough air | All 22 flights passed: at most 0.11 m off at the end of the line and 0.19 m at a corner of the square, measured from straight ahead of the nose. Two more were refused before takeoff. [More](docs/optical_flow_hold.md#routes-on-the-camera) |
| Hold for 60 s with SLAM on, flown by the app's Pi program | Simulation | 6 cm at most, twice. Also held when SLAM was killed or frozen in the air. [More](docs/optical_flow_hold.md#the-x500-station-pi-program-flown-in-gazebo) |
| Search an unknown 8 × 8 m area for a crosshair, on vision with SLAM | Simulation, nine flights | Found all 7 and hovered within 11 cm. Nothing found in an empty area or among decoys. [More](docs/simulation/crosshair_search.md) |
| Take over by moving any stick, in seven modes where a computer flies | Simulation, one flight for the Pi and one for the Pixhawk script | Alt Hold within 0.2 s every time. [More](docs/hardware/stick_takeover.md) |
| Check the whole drone with one button | Simulation | 4 s, all 1,410 Pixhawk settings read. [More](docs/hardware/x500_station.md#6-check-the-drone) |
| Show what stops a takeoff, turn one motor, arm in Guided for 4 seconds | Simulation | Every way of stopping it disarmed the drone. [More](docs/hardware/x500_station.md#find-out-what-stops-a-takeoff) |
| Match drone frames to phone photos of the ground | Recorded real flight | 16 of 29 checked frames matched, none to the wrong place |
| Pick the right satellite photo out of 951, new buildings | University-1652 test photos | **86.7%** right first time with the newest network (first version: 8.9%). The best published ones reach 97.6% |
| Find a real drone photo from 466 m on a satellite map of 2,880 pieces | One flight of a public dataset, on a PC | In the top 5 for 67%, guessing 0.7%. [More](docs/guides/neural_network.md#on-a-real-flight-we-had-nothing-to-do-with) |
| Same, out of four places in Hong Kong | 24 photos | 17 of 24 (first version: 15) |
| Track the ground | Real Pi 5, live camera and recorded flight | 20 photos a second, 13 to 16 with map matching |
| Navigate by camera | **Real flight** | **Not tested yet** |

The new networks, the improved matchers and the filter now run on the Pi, but have only flown in simulation. The map-only flight program still uses the first versions by default. The simulations had no wind and an ideal lens. The real map was made afterwards on a PC, not used in flight. The matcher was developed on the same recorded flight it was tested on. More detail: [network](docs/guides/neural_network.md#results), [matching](docs/guides/sift_and_ransac.md#how-it-did-on-a-real-flight), [optical flow](docs/optical_flow_hold.md#results-so-far).

## What we learned

- **Test on new places.** Our first network found 68% of the buildings it trained on, but only 9% of new ones. Without that second test, it would have looked finished.
- **How you train beats how big the model is.** The new network is far more accurate, yet its file is 7 MB against 98 MB for each half of the first one. It learned to match photos instead of naming buildings, and saw each satellite photo in many different ways.
- **Small changes to old methods matter.** The original SIFT settings matched none of the 29 checked flight frames. Better contrast, RootSIFT and stricter matching raised that to 16.
- **"I don't know" is a useful answer.** A wrong position is more dangerous than none, so every match has to pass several checks.

## Hardware

- X500 frame, Pixhawk 6X, ArduCopter (vision flights need 4.7.3)
- Raspberry Pi 5 with Camera Module 3, facing down
- Downward rangefinder for height

The project also has its own desktop app for the camera, telemetry, flight modes, missions, the crosshair search, a one-button check before flight, and updating and setting up the Pixhawk. [Walkthrough with pictures](docs/hardware/x500_station.md).

![The X500 Station app](docs/images/station_hold.png)

*Playing its built-in demo with made-up data.*

## Try it

You need Python 3.10 or newer.

```bash
git clone https://github.com/sa1f0/gps-denied-drone-navigation.git
cd gps-denied-drone-navigation
pip install -e ".[test]"
python -m unittest discover -s tests
```

**See the app without a drone:**

```bash
pip install -e ".[app]"
python tools/station/x500_station.py --demo
```

**Redraw the SIFT and RANSAC pictures** from our photos, or yours:

```bash
pip install -e ".[guides]"
python research/registration/make_guide_figures.py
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

1. Map a place with the calibrated camera, and test optical flow along a measured path.
2. Hold position by camera in a real flight, then fly the [5 m line](docs/hardware/x500_station.md#fly-a-line-or-a-square-on-the-camera).
3. Put the strip matcher in the flight program.
4. Let the live map (SLAM) correct the real drone's position. The [app](docs/hardware/x500_station.md#correct-the-drift-with-slam) has a switch for it, tested in simulation.
5. Fly higher, and tie the live map to a satellite map. [What changes at 30 to 100 m](docs/results/high_altitude.md).

## Licence

[MIT](LICENSE). The photos used in the animations, and the animations made from them, have [their own licences](docs/images/steps/photos/README.md). Datasets, map images and third-party software keep their own licences.
