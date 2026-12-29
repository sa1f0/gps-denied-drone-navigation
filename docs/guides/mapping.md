# Making a map from the drone's own flight

Part of [GPS-denied drone navigation](../../README.md).

Map matching needs a map. Satellite pictures are too coarse at 1 to 3 m height, so the drone makes its own: fly over the place once, build the map on a computer, and use it on every later flight.

![A map made from drone video](../images/ground_map.jpg)

*Made from 44 seconds of real drone video. White circles and orange squares are measured marks. Blue dots are photos from an earlier flight that were located on this map.*

## How it works

**1. Choose photos.** Optical flow says how far the drone moved. One sharp photo is kept each time it has moved about a fifth of its height or turned 15°.

**2. Find pairs that show the same ground.** Neighbouring photos always overlap. The important pairs are the others: when the drone comes back to a place it saw a minute ago. That is called a **loop closure**. [SIFT, RootSIFT and MAGSAC](sift_and_ransac.md) check every pair.

**3. Solve everything together.** Following the photos one by one adds up small errors, so the end of a loop doesn't meet its start. Instead, all photo positions, heights, headings and tilts are adjusted at once until matching points land on the same spot. This is **bundle adjustment**, here for flat ground.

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

**What didn't work.** Photos our X500 took over the same place 12 days later could not be found: 1 of 29. They are out of focus and close to the ground, and the tape marks had been changed in between. We don't know yet which of these matters most. **Focus the camera and fix its focus before mapping.**

### In the flight simulator

A drone flew a 40 m route on optical flow. The map made from that recording had the right shape to within 6 mm. New flights then used it, on the same route and with the same optical flow:

| Largest error at a corner, limit 0.5 m | Optical flow alone | With a copy of the true ground as map | With the drone's own map |
|---|---|---|---|
| No fault | 0.15 m | 0.06 m | 0.20 m |
| Height reads 10% high | 0.28 m | 0.09 m | 0.20 m |
| Camera turned 5° | **0.75 m, failed** | 0.12 m | 0.36 m |

The drone's own map is not the truth. It keeps two errors from the flight that made it:

- **Direction.** Heading was 1.4° off during the mapping flight, so the whole map is turned by 1.4°. That is 12 cm at 5 m, and most of the error above. Apart from that turn, later flights stayed within 5 to 10 cm.
- **Size.** Height decides the size. When height read 10% high, the map came out 5% too large. The camera and the height sensor sit at different heights on the drone, and that difference has to be entered too: leaving it out made the map 8% too small.

Two measured points on the ground fix both. Without them the map still agrees with itself, so the drone can return to the same spot accurately.

There was no wind, and the simulated ground is perfectly flat with plenty of detail.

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

The first lines of the program explain `marks.json`. Then prepare the map for matching:

```bash
python tools/retrieval/build_local_index.py --map output/my_map/map.json --encoders weights/onnx_v2_small --output output/my_map/index --tile-width-m 3
```

Always read `report.json`. `joined_by_matches` should be close to `photos`. If it isn't, parts of the map rest on optical flow alone.

**For a good map:** lock the focus, fly slowly at one height, let neighbouring passes overlap by half, cross your own path several times, and end where you began.

## What it can't do

- **It needs flat ground.** Chairs, poles and walls look smeared, as in the picture above.
- **It isn't live.** A 40 m route takes a few minutes on a PC. It has not run on the Pi.
- **Plain, shiny or repeating floors** give few matches, or wrong ones.

## Where it is in the code

| What | File |
|---|---|
| The method | [`localnav/ground_mapper.py`](../../localnav/ground_mapper.py) |
| The program | [`tools/mapping/build_ground_map.py`](../../tools/mapping/build_ground_map.py) |
| Its checks | [`tests/test_ground_mapper.py`](../../tests/test_ground_mapper.py) |
