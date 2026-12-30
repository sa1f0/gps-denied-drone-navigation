# How the drone lines up two photos: SIFT and RANSAC

A drone takes a photo of the ground. We have another photo of the same ground, taken earlier. **Where is the drone in that earlier photo?**

This guide shows how the project answers that, one step at a time. All the pictures use one real pair: a frame from our drone's camera in flight, and a phone photo of the same spot.

![The drone frame lands in the wrong place without RANSAC and on the right tiles with it](../images/sift_ransac/alignment.jpg)

*The drone frame laid over the phone photo. Look at the tape cross: with RANSAC, the two crosses land on each other.*

## The idea in short

1. **SIFT** finds small, recognisable points in each photo and describes each one with 128 numbers.
2. **Matching** pairs up points whose numbers are close.
3. **RANSAC** finds the one alignment that most pairs agree on, and drops the rest.
4. **Checks** decide whether to trust the answer. If not, the drone reports no position.

## 1. Find points that can be recognised again

A patch of plain stone looks like any other. A crack, stain or corner doesn't. SIFT (Scale-Invariant Feature Transform) searches a photo for such spots at many sizes.

For each point it stores:

- **where** it is
- **how big** the detail is, so it can be found again from another height
- **which way** it points, so it can be found again after the drone turns

![SIFT points on a drone frame, before and after tuning](../images/sift_ransac/keypoints.jpg)

*Circles show size and lines show direction. The right side shows only the 350 strongest points.*

Our drone frame is slightly blurred and low in contrast. With OpenCV's usual settings, SIFT finds only 24 points, mostly on the tape. Two changes raise that to 3,340:

- **Accept fainter points.** `contrastThreshold` goes from 0.04 to 0.015.
- **Boost local contrast first.** CLAHE brightens and darkens small areas separately, so faint stone texture stands out.

```python
gray = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(gray)
sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=.015)
points, words = sift.detectAndCompute(gray, None)
```

The same two changes on another photo from our drone:

![More SIFT points after boosting contrast](../images/steps/contrast.gif)

How SIFT finds the points:

![Blurring, subtracting and finding points](../images/steps/sift_points.gif)

## 2. Describe each point with 128 numbers

![A patch of ground turned into 128 numbers](../images/steps/sift_words.gif)

SIFT places a 4 × 4 grid over each point, turned to match the point's direction. In each square it measures how strongly the brightness changes in 8 directions. That gives 4 × 4 × 8 = 128 numbers, called a **descriptor**.

![The same stone in two photos, with nearly the same 128 numbers](../images/sift_ransac/descriptor.png)

*The same bit of stone in both photos. The pictures differ in colour, light and sharpness, but the numbers nearly agree.*

### RootSIFT: a small change that helps

In plain SIFT, a few large numbers can decide the whole comparison. RootSIFT evens this out: divide each descriptor by its sum, then take square roots. It needs one line and no training.

```python
words = np.sqrt(words / (words.sum(axis=1, keepdims=True) + 1e-12))
```

The usual distance between two RootSIFT descriptors is the same as comparing the originals with the Hellinger distance, which suits lists of counts like these.

## 3. Pair the points up

![Comparing points between two photos](../images/steps/matching.gif)

For each drone point, find the photo point with the closest descriptor. Paving repeats, so many of these pairs are wrong. Two tests remove most of the bad ones:

- **Ratio test.** Keep a pair only if the best match is clearly closer than the second best (less than 0.8 of its distance). If two places fit about equally well, we can't tell which is right.
- **Both ways.** Keep a pair only if each point is the other's best match.

The original matcher uses FLANN, a fast approximate search. The improved one multiplies the two lists of descriptors together, which compares every pair at once and turned out faster at this size.

## 4. RANSAC: find what most pairs agree on

Some pairs are still wrong. An ordinary best fit uses every pair, so a few bad ones drag it off. In our example, it puts the correct pairs about 40 pixels off. RANSAC (Random Sample Consensus) brings that down to 0.7 pixels.

It works like this:

1. Pick 4 pairs at random.
2. Work out the alignment those 4 pairs imply.
3. Count how many of the other pairs agree with it, to within 3 pixels.
4. Repeat, and keep the alignment with the most agreement.

Pairs that agree are **inliers**. The rest are **outliers** and are dropped.

![141 pairs agree on one alignment, 42 do not](../images/sift_ransac/ransac_matches.jpg)

The same thing in motion. The left view is made from the right one: slanted, darkened and with noise added. The matching test was made less strict, so that many wrong pairs get through:

![Matches voting for one alignment](../images/steps/ransac.gif)

*Photo: [LGL, www.lgl-bw.de](../images/steps/photos/README.md), dl-de/by-2-0, changed.*

### Why 4 pairs?

The alignment is a **homography**: a 3 × 3 grid of numbers that maps one view of a flat surface onto another, including shift, turn, zoom and tilt. It has 8 unknowns. Each pair gives 2 equations (one across, one down), so 4 pairs are enough.

It works only when the ground is close to flat. Walls, trees and people break that rule.

### How many tries?

If a share *w* of the pairs is correct, 4 random pairs are all correct with probability *w*⁴. To be 99.9% sure of at least one good pick:

> tries = log(0.001) ÷ log(1 − *w*⁴)

| Correct pairs | Tries needed |
|---|---|
| 77% (our example) | 16 |
| 50% | 108 |
| 30% | 850 |
| 10% | 69,075 |

This is why the matching tests in step 3 matter. Cleaner pairs make RANSAC faster and safer.

```python
H, mask = cv2.findHomography(source, target, cv2.RANSAC, 3., maxIters=5000, confidence=.999)
```

## 5. Decide whether to trust it

RANSAC nearly always returns *something*, even for photos of two different places. A wrong position is worse than none, because the drone would act on it.

![Two matches checked against the same rules](../images/steps/trust.gif)

*The animation uses the three rules of our live SLAM map, which are looser than the ones below.*

 The live matcher in [`registration.py`](../../localnav/registration.py) says no unless all of these hold:

| Check | Limit | What it catches |
|---|---|---|
| Inliers | at least 16 | Lucky agreement |
| Share of pairs that agree | at least 45% | Confused matching |
| Area the inliers cover | at least 12% of the frame | All points bunched in one corner |
| Typical error | at most 2.5 pixels | A loose fit |
| Size on the ground | 0.55 to 1.8 times what the height predicts | A match at an impossible scale |
| Runner-up | not nearly as good, over 0.75 m away | Two places that look alike |

## What each step adds

The same drone frame, compared with the right photo and with a photo of **a different spot on the same paving**. Each row adds one change to the row above.

| Step | Points in drone frame | Right place: pairs → inliers | Wrong place: pairs → inliers |
|---|---|---|---|
| Plain SIFT | 24 | 9 → 7 | 0 → 0 |
| Accept fainter points | 260 | 67 → 54 | 5 → 0 |
| Boost local contrast | 3,340 | 173 → 122 | 59 → 6 |
| RootSIFT | 3,340 | 183 → 141 | 30 → 7 |
| Match both ways | 3,340 | 116 → 99 | 10 → 5 |

The first changes find more evidence, along with more false pairs. The last two remove the false ones: wrong-place pairs fall from 59 to 10, while the right place keeps 99 inliers.

This is one pair of photos, so it shows how the method works, not how often it works.

## How it did on a real flight

We tried the matcher on 165 frames from a flight on 17 November 2026, comparing each with up to 9 phone photos. In 29 of those frames, a tape marker showed us the right answer.

| | Marked frames matched | Wrong matches in marked frames |
|---|---|---|
| Original matcher (plain SIFT settings) | 0 of 29 | 0 |
| Improved matcher | 16 of 29 | 0 |

Both used the same minimum inlier count, share and coverage. The improved one adds the changes above and MAGSAC, a newer form of RANSAC that depends less on the exact pixel limit.

We then built the improved matcher into the flight program as a separate version. It gives the same 16 of 29 with none wrong, and checks five candidates in about 150 ms on a PC, against 190 ms for the original.

### RANSAC also tells right from wrong

We compared all 29 frames with all 9 photos, before applying the limits:

| | Right place | Wrong place |
|---|---|---|
| Comparisons | 29 | 232 |
| Enough pairs to run RANSAC | 24 | 2 |
| Share of pairs that agreed | 60 to 99% | 31 to 33% |
| Most inliers | 206 | 5 |

So the neural network doesn't have to be right first time. It only has to get the right place onto the shortlist, and RANSAC picks it out.

**Keep in mind:** this was worked out on a computer after the flight, not used to fly. We developed the matcher on this same flight, so a new flight may score lower. The other 13 marked frames got no answer.

## Using what the drone already knows

The matcher above looks at one photo and knows only its height. The drone knows more: its heading, and from [optical flow](optical_flow.md) roughly where it is. A second matcher uses all of it:

- **Heading and height.** SIFT gives every point a direction and a size. In a right pair, both must agree with the heading and height. Most wrong pairs fail here, before RANSAC.
- **Rough position.** Only ground within 1.2 m of where flow says we are is searched.
- **Several photos.** Flow knows how the last photos lie next to each other. They are joined into one strip and matched together, so ground with few details still gives enough points.

We tried it on photos from the X500's Pi camera and a map made by another drone **12 days earlier**. For each of 80 moments we gave it a position that was off by about 0.5 m, a heading off by about 5° and a height off by about 5%:

| Positions found | Concrete with marks, west | Plain slabs, east | Wrong |
|---|---|---|---|
| One photo | 27 of 40 | 0 of 40 | 0 |
| Strip of the last 4 seconds | **29 of 40** | **7 of 40** | 0 |

- Found positions were typically 6 cm off, 95% within about 25 cm, and 40 cm at worst. More than 50 cm would have counted as wrong. The true positions come from matching the two maps, so they have a few centimetres of error too.
- **When we told it a place 2.5 m away from the true one, it gave no position in all 160 tries.** That matters more than the number found.
- An earlier try without heading or a rough position found 7 of 60.
- Plain slabs are still hard. Most of the time there is no answer, and the drone has to rely on flow.

The starting values were the true ones with errors added, because this old video has no height or heading. The method was tuned on this same flight, and a match took 0.5 to 3 s on a busy PC. That is too slow for the Pi as it is, so it is **not in the flight program yet**.

## Where it goes wrong

- **Blur and plain ground.** Without texture, there is nothing to find.
- **Repeating patterns.** Paving tiles look alike. The ratio test and runner-up check help, but can't fix every case.
- **Ground that isn't flat**, or objects standing on it.
- **Large changes**, such as wet ground, strong shadows or new leaves.

## Try it yourself

This redraws the pictures and prints the numbers above. It needs no drone or dataset.

```bash
pip install -e ".[guides]"
python research/registration/make_guide_figures.py
```

To use your own photos, replace the three in [`docs/images/sift_ransac/`](../images/sift_ransac). Results can change slightly between OpenCV versions.

## Where it is in the code

| What | File |
|---|---|
| Matching a camera image to the map in flight | [`localnav/registration.py`](../../localnav/registration.py) |
| The improved version for flight, with every step in this guide | [`localnav/registration_verified.py`](../../localnav/registration_verified.py) |
| The matcher that uses heading, position and several photos | [`localnav/strip_matcher.py`](../../localnav/strip_matcher.py) |
| The same steps for recorded flights | [`localnav/field_registration.py`](../../localnav/field_registration.py) |
| Comparing both on marked frames | [`tools/retrieval/compare_matchers.py`](../../tools/retrieval/compare_matchers.py) |
| The flight comparison | [`tools/retrieval/compare_verification_policies.py`](../../tools/retrieval/compare_verification_policies.py) |

The flight program still uses the original matcher by default. Choose the improved one with `--matcher verified` in simulation. It has flown in simulation as part of [the filter](sensor_fusion.md), but not on the real drone.

## Read more

- D. Lowe, *Distinctive Image Features from Scale-Invariant Keypoints* (2004): SIFT and the ratio test
- M. Fischler and R. Bolles, *Random Sample Consensus* (1981): RANSAC
- R. Arandjelović and A. Zisserman, *Three things everyone should know to improve object retrieval* (2012): RootSIFT
- D. Barath and others, *MAGSAC++, a Fast, Reliable and Accurate Robust Estimator* (2020)

Next: [how the neural network picks which photos to compare](neural_network.md).
