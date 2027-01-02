# Making a map from the drone's own flight

Part of [GPS-denied drone navigation](../../README.md).

Map matching needs a map. Satellite pictures are too coarse at 1 to 3 m height, so the drone makes its own: fly over the place once, build the map on a computer, and use it on every later flight.

![A map made from drone video](../images/ground_map.jpg)

*Made from 44 seconds of real drone video. White circles and orange squares are measured marks. Blue dots are photos from an earlier flight that were located on this map.*

## How it works

**1. Choose photos.** Optical flow says how far the drone moved. One sharp photo is kept each time it has moved about a fifth of its height or turned 15°.

**2. Find pairs that show the same ground.** Neighbouring photos always overlap. The important pairs are the others: when the drone comes back to a place it saw a minute ago. That is called a **loop closure**. [SIFT, RootSIFT and MAGSAC](sift_and_ransac.md) check every pair.

**3. Solve everything together.** Following the photos one by one adds up small errors, so the end of a loop doesn't meet its start. Instead, all photo positions, heights, headings and tilts are adjusted at once until matching points land on the same spot. This is **bundle adjustment**, here for flat ground.

![Photos laid out and pulled together into one map](../images/steps/mapping.gif)

**4. Throw out wrong pairs.** A wrong pair disagrees with all the others once they are solved together. It is removed and the map is solved again.

**5. Draw the map.** Each spot is taken from the photo that looked at it most directly.

This is the same idea as SLAM for ground texture ([Hart and others, 2023](https://arxiv.org/abs/2303.05946)), but it runs after the flight, not during it. Methods such as [MASt3R-SLAM](https://arxiv.org/abs/2412.12392) build full 3D maps from video, but need a strong graphics card. Flat ground doesn't need that.

## Results

### On real drone video

We filmed an 8 × 8 m area with nine tape marks at measured places. The camera was not calibrated and there was no height or heading, so the lens was solved from the video as well. Four corner marks set the size and direction. The other five only checked the result.

| | Typical error (RMS) | Largest |
|---|---|---|
| Our earlier attempt at a flat map from this video | 2.94 m | |
| **This method** | **0.09 m** | **0.16 m** |

**A second flight.** The same video holds an earlier flight over the same ground, which was not used for the map. We looked for 90 of its photos, one a second, on the finished map:

- **51 were found.** The rest showed too little of the mapped area, were blurred, or were taken on the ground between flights.
- Measured marks were in view 19 times, and **every time the map pointed to the right mark**. It was typically about 5 cm off and at most about 27 cm, read by eye from the pictures. Most of that is the map's own error near two corners.

This was worked out on a PC after the flights. The camera drone was not our X500, and nothing was flown using this map.

**Blur matters less than we expected.** Ten photos from the earlier flight were blurred on purpose until they were softer than typical photos from our X500's camera. At least nine of ten were still found at every step, given roughly where to look. That is a computer test on good photos, so focusing the camera is still worth doing.

### On our X500's own camera

![The same courtyard mapped by two cameras](../images/pi_camera_map.jpg)

*Left: the camera drone on 5 November. Right: the Pi camera on our X500 on 17 November, 12 days later.*

The X500 flew two passes while its Pi 5 recorded from a Camera Module 3. The full recording wasn't at hand, so this map comes from a 600-pixel-wide replay video, about half the original width.

| | Photos joined | Difference from the other camera's map, where features matched |
|---|---|---|
| Pass 1, left piece | 112 of 182 | typically 2 cm, 95% within about 5 cm |
| Pass 2, right piece | 142 of 142 | typically 3 to 4 cm |

- **The shapes come only from the Pi camera.** The replay has no height, so the place, direction and size of each piece were taken from the other map.
- **The numbers are a little flattering.** They count only matching features that agree to within 20 cm (pass 1) or 10 cm (pass 2). At the bottom corner of pass 1, where no features matched, the map is about 25 cm out.
- **The lens had to be given.** Solving it from this video failed, so we used the camera's published 66° angle of view (`--known-lens`).
- **That angle was wrong.** The camera was in a mode that is 48° wide ([why](camera_geometry.md)). This map was fitted to the other map, which hides a wrong size. It has not been drawn again.
- The tape marks differ because they were laid in new spots.

The map was made on a PC, long after the flight. Nothing has been flown using it.

### In the flight simulator

A drone flew a 40 m route on optical flow. The map made from that recording had the right shape to within 6 mm. New flights then used it, on the same route and with the same optical flow:

| Largest error at a corner, limit 0.5 m | Optical flow alone | With a copy of the true ground as map | With the drone's own map |
|---|---|---|---|
| No fault | 0.15 m | 0.06 m | 0.20 m |
| Height reads 10% high | 0.28 m | 0.09 m | 0.20 m |
| Camera turned 5° | **0.75 m, failed** | 0.12 m | 0.36 m |

These flights used MobileNetV4-Small. Two more with HGNetV2-B0 on the drone's own map also passed, at 0.28 m with no fault and 0.19 m with the camera turned. The difference between the networks is no more than the difference between flights, because the network only has to find the first position.

The drone's own map is not the truth. It keeps two errors from the flight that made it:

- **Direction.** Heading was 1.4° off during the mapping flight, so the whole map is turned by 1.4°. That is 12 cm at 5 m, and most of the error above. Apart from that turn, later flights stayed within 5 to 10 cm.
- **Size.** Height decides the size. When height read 10% high, the map came out 5% too large. The camera and the height sensor sit at different heights on the drone, and that difference has to be entered too: leaving it out made the map 8% too small.

Two measured points on the ground fix both. Without them the map still agrees with itself, so the drone can return to the same spot accurately.

There was no wind, and the simulated ground is perfectly flat with plenty of detail. Two other attempts stopped just after takeoff, before the camera was in control, while the PC was busy with other work. Both were repeated and passed.

## Make your own

From a recorded flight:

```bash
pip install -e .
python tools/mapping/build_ground_map.py SESSION --camera-frd 0 0 0.08 --range-frd 0 0 0.195 --output output/my_map
```

`--camera-frd` and `--range-frd` are where the camera and height sensor sit, measured from the Pixhawk: forward, right, down, in metres. **Measure your own.** The numbers above belong to the simulated drone.

From any video that looks straight down:

```bash
python tools/mapping/build_ground_map.py flight.mp4 --start-s 182 --end-s 226 --marks marks.json --output output/my_map
```

If the lens can't be solved, the program stops and says so. Give the camera's horizontal angle of view and add `--known-lens`, for example `--hfov-deg 66 --known-lens` for the Pi Camera Module 3, or `48.2` for Pi recordings made before 2 January 2027.

The first lines of the program explain `marks.json`. Then prepare the map for matching:

```bash
python tools/retrieval/build_local_index.py --map output/my_map/map.json --encoders weights/onnx_v2_small --output output/my_map/index --tile-width-m 3
```

Always read `report.json`. `joined_by_matches` should be close to `photos`. If it isn't, parts of the map rest on optical flow alone.

### Without flying

The drone can be carried instead. Take the **propellers off**. The Pixhawk still gives heading, tilt and height, and it doesn't need to be armed.

1. In [X500 Station](../hardware/x500_station.md), connect the Pi and then the Pixhawk. Check that **height** and **heading** change when you move the drone.
2. On the **Camera** page, start the camera and hold it at the height you will walk with. Press **Focus once and lock**. Turn automatic exposure off and use about 2 ms.
3. On the **Debug** page, press **Start recording**.
4. Carry the drone level, camera straight down, at 1.2 to 1.8 m, with feet and shadows out of the picture. Walk slowly, about 0.5 m/s. Overlap the passes by half, cross your own path and finish where you began.
5. Press **Stop and save**, then **Copy it to this PC**.
6. Build the map, adding `--include-disarmed`:

```bash
python tools/mapping/build_ground_map.py SESSION --include-disarmed --camera-frd F R D --range-frd F R D --output output/my_map
```

**How the camera was mounted matters.** Recordings made with the app store it, and the tool uses it and prints it. For older ones, add `--camera-yaw-deg 180` if the camera faced backwards, as in our November flight, and `--stabilised` if a gimbal kept it level. Leaving it out turns every tilt correction the wrong way round.

**Check the height reading at the height you walk.** On our real flight the sensor was right only below about 0.6 m, and answered less than half the time above 1.2 m ([measurements](../results/pi_and_real_flight.md#the-height-sensor)). We have tested this route with a simulated recording, not yet with a carried drone.

**For a good map:** lock the focus, fly slowly at one height, let neighbouring passes overlap by half, cross your own path several times, and end where you began.

## Watch the map being drawn

`live_map.py` draws a map while you move the camera. It uses pictures only, so no Pixhawk is needed.

```bash
python tools/mapping/live_map.py --pi pi@raspberrypi.local --key ~/.ssh/x500_pi --height-m 1.2
```

The work runs on the Pi and the window opens on your PC. On Windows, double-click `launchers/Live Map.cmd`. The Pi needs this repository in `~/geolocalization-dev`, or name another folder with `--pi-folder`. `--video` and `--webcam` also work.

- **Point the camera straight at one flat surface:** a floor with texture, or a wall with posters. It must stay at the same distance and square to it. Furniture, or turning the camera around the room, breaks it, because the method assumes everything lies in one plane.
- **Come back over your own path.** Each crossing corrects the map. The yellow frame shows what the camera sees now.
- **Use a short shutter**, 2 to 4 ms, with more light. Blur is what loses it when you move fast.
- **Lost?** Go back to a part already on the map. Otherwise a new piece is started, and joined when the two meet.
- `--height-m` only sets the size in metres. **S** saves the picture, **Esc** closes.

The [flight app](../hardware/x500_station.md#4-draw-a-map) has the same map built in, and also uses the Pixhawk's tilt, heading and height when it is connected.

It follows the camera with optical flow and corrects itself with SIFT and RANSAC. The code is in [`localnav/slam_tracker.py`](../../localnav/slam_tracker.py) and [`localnav/slam_map.py`](../../localnav/slam_map.py). [How well it did](../results/slam.md). The first version is still there: add `--version 1`.

## What it can't do

- **It needs flat ground.** Chairs, poles and walls look smeared, as in the picture above.
- **The accurate map isn't live.** A 40 m route takes a few minutes on a PC. The [live one](#watch-the-map-being-drawn) is quicker and rougher.
- **Plain, shiny or repeating floors** give few matches, or wrong ones.

## Where it is in the code

| What | File |
|---|---|
| The method | [`localnav/ground_mapper.py`](../../localnav/ground_mapper.py) |
| The program | [`tools/mapping/build_ground_map.py`](../../tools/mapping/build_ground_map.py) |
| Its checks | [`tests/test_ground_mapper.py`](../../tests/test_ground_mapper.py) |
