# Camera geometry: from pixels to metres

Part of [GPS-denied drone navigation](../../README.md).

A camera only gives pixels. To say "the drone moved 30 cm north" we need three more things: **the lens**, **the height** and **which way the camera points**. Everything else in this project builds on this page.

## One pixel in metres

![A pixel, the lens and the ground as two triangles](../images/steps/camera.gif)

Light travels in straight lines through the lens. So the ground in view and the image are two triangles with the same shape:

```text
        image      ◄─ pixels ─►
                    \        /
                     \  f   /        f = focal length, in pixels
                      \    /
        lens            ●
                      /    \
                     /  h   \        h = height, in metres
                    /        \
        ground     ◄─ metres ─►
```

```text
metres on the ground = pixels × height ÷ focal length
```

The **focal length in pixels** comes from the lens angle:

```text
f = (image width ÷ 2) ÷ tan(angle of view ÷ 2)
```

For our Pi camera, 66° wide and 1280 pixels across, f is about 986 pixels. At 1.5 m height:

- one pixel is **1.5 mm** of ground
- the whole picture is **1.95 m** wide

This one line explains a lot:

- **Height 10% too high makes every distance 10% too long.** The camera can't notice this by itself. That is why the height sensor matters so much.
- **Flying higher shows more ground but less detail.** At 3 m the picture is twice as wide, and each pixel covers twice as much.
- **A smaller copy of the picture has a smaller f.** At 640 pixels wide, f is half and one pixel is 3 mm.

## The camera matrix

The same thing written as a matrix, called **K**:

```text
        f   0   cx
K  =    0   f   cy        cx, cy = the pixel straight ahead of the lens, near the image centre
        0   0   1
```

K turns a direction into a pixel. Its inverse turns a pixel into a direction, called a **ray**. That is the useful way round for us:

1. Take a pixel and work out its ray with the inverse of K.
2. Turn the ray by the camera's rotation, so it points in real directions: north, east, down.
3. Follow it down until it has dropped by the height. That is the spot on the ground.

`ground_offsets` in [`field_replay.py`](../../localnav/field_replay.py) does exactly this.

## Tilt

![A leaning drone looks at a different spot](../images/steps/tilt.gif)

A drone tilts to move. A tilted camera looks at a different spot without having moved:

| Tilt at 1.5 m height | The view shifts by |
|---|---|
| 1° | 2.6 cm |
| 5° | 13 cm |

So a drone that leans forward 5° looks as if it jumped 13 cm. Step 2 above removes this, using the tilt from the Pixhawk. This is also why **a camera mounted 1° crooked** causes a steady error of 2.6 cm that turns with the drone.

A gimbal removes most of the tilt, but then the *gimbal's* angle has to be known, not the drone's.

## Homography: from one photo of flat ground to another

![A photo shifting, turning, shrinking and slanting](../images/steps/homography.gif)

If the ground is flat, a single 3 × 3 matrix moves every pixel of one photo to its place in another photo, whatever the height, tilt and heading. It is called a **homography**. We use it in three places:

- optical flow warps the old photo to look like the new one before comparing
- RANSAC checks if matched points fit one homography
- the mapper draws all photos on one flat map

It only works for **flat** ground. A chair or a wall breaks the rule, which is why they look smeared on our maps.

## Real lenses bend lines

![A bent grid being straightened](../images/steps/lens.gif)

A real lens is not perfect. Straight lines near the edges of the picture come out slightly curved. This is **distortion**, and it moves pixels by a few to tens of pixels at the edge.

**Calibration** measures f, cx, cy and the distortion for *your* camera. You photograph a pattern of known size from many angles. The computer finds the one lens that explains all the photos.

```bash
python tools/camera/calibrate_camera.py PHOTOS --columns 9 --rows 6 --square-m 0.025
```

`--columns` and `--rows` count the **inner corners** of the checkerboard, not the squares.

- Use **the same image size and locked focus as in flight**. Changing the focus changes f.
- Fill the whole picture over the set, including the corners.
- Tilt the board. If every photo is straight on, the computer can't tell a longer lens from a board that is further away.
- The result gives an error in pixels. Below about 0.5 is good.

**The camera's mode changes f too.** Until 1 January 2027 our programs let the Pi pick a faster mode that reads only the middle two thirds of the sensor. The picture was then 48° wide, not the published 66°. A first lens calibration showed it. New recordings use the whole sensor. Older Pi recordings need `--hfov-deg 48.2`, and distances worked out from them with 66° and a measured height come out about 1.5 times too long.

**Our calibration** of 1 January 2027: f = 960 pixels at 1280 pixels across, so 67.4° wide, with corners fitting to 0.19 pixels. Two halves of its 16 photos agree to 0.2%.

**Focus changes f a little as well.** We made it at focus 2.99 (33 cm) and fly at 0.67 (1.5 m). On a still scene, seven times, that change of focus made the picture 1.4% smaller, give or take 0.1%. The program corrects for it, so the calibration can be used at any focus. Left alone it would be 11 cm in 8 m.

## Try it

```python
import math

def ground(px, py, height, width=1280, high=720, angle=66, pitch=0):
    """Metres forward and right of the point below the camera, for one pixel."""
    f = (width / 2) / math.tan(math.radians(angle / 2))
    right, forward, down = (px - width / 2) / f, (high / 2 - py) / f, 1.0   # the ray
    p = math.radians(pitch)                                                # nose up is positive
    forward, down = forward * math.cos(p) + down * math.sin(p), down * math.cos(p) - forward * math.sin(p)
    return forward / down * height, right / down * height

print(ground(641, 360, 1.5))            # one pixel to the right
print(ground(640, 360, 1.5, pitch=5))   # the centre, nose up by 5 degrees
```

Guess both answers first. Then change the height to 1.65 and see what happens to the first one.

## Check yourself

- The drone climbs from 1 m to 2 m. How much wider is the view, and how much larger is one pixel?
- The lens is really 63° but we use 66°. Are our distances too long or too short?
- Why must the focus be locked before calibrating?

<details><summary>Answers</summary>

- Both double.
- Too long. A narrower lens has a larger f, so the true pixel is smaller than we think: about 6% here.
- Focusing moves the lens, which changes f. The calibration would then belong to a camera you no longer have.

</details>

**Next:** [Optical flow →](optical_flow.md)
