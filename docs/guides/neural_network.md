# The neural network: recognising a place from the air

The network answers one question: **which of these map photos shows the place under the drone?** It narrows a whole map down to a few candidates. [SIFT and RANSAC](sift_and_ransac.md) then find the exact position.

![Drone and satellite photos go through the same small network](../images/network.svg)

There are two versions. **Version 1** (ResNet-50) is still what the flight program uses by default. **Version 2** (December 2026) is far better and faster in tests. Its MobileNetV4-Small has flown in simulation as part of [the filter](sensor_fusion.md), but not on the real drone. Its HGNetV2-B0 is the best at buildings we would use, and has flown two simulated routes on [a map the drone made itself](mapping.md).

## Why a network at all?

SIFT compares small details, so checking every part of a large map is slow, and drone and satellite photos can look very different up close. A network can compare the overall scene in one step. It doesn't give a position, so the two work together.

## How it works

1. A photo is resized to 256 × 256 pixels.
2. The network turns it into **512 numbers**, a kind of fingerprint of the place. They are scaled so that only their direction counts.
3. Two photos are compared by the angle between their fingerprints (cosine similarity). A smaller angle means more alike.

![A photo passing through the network and being compared with map pieces](../images/steps/network.gif)

*In this example the favourite was wrong, and SIFT and RANSAC picked the right one.*

![Arrows compared by direction](../images/steps/search.gif)

Map fingerprints are worked out before the flight and stored in a **FAISS** index. In flight, only the camera photo has to go through the network.

## Results

Each drone photo is compared with every satellite photo in the set. "First" means the right one came out on top. "In top 5" matters most to us, because SIFT and RANSAC check five candidates.

| 951 places, none seen in training | First | In top 5 | Time per photo, same PC |
|---|---|---|---|
| Guessing | 0.1% | 0.5% | |
| ResNet-50 with ImageNet weights, no training by us | 8.3% | 16.9% | |
| Version 1, ResNet-50 | 8.9% | 25.3% | 57.5 ms |
| Version 1, drone half used for both photos | 34.2% | 54.4% | 57.5 ms |
| Version 2, MobileNetV4-Medium | 74.2% | 89.1% | 12.9 ms |
| Version 2, MobileNetV4-Small | 78.8% | 91.9% | **3.2 ms** |
| **Version 2, HGNetV2-B0** | **84.5%** | **94.7%** | about 5 ms |
| Version 2, HGNetV2-B1 | 85.6% | 95.0% | about 7 ms |
| Version 2, RepViT-M0.9 | 85.2% | 95.2% | 12.8 ms |

These are all 37,855 drone photos of the University-1652 test set. Times use two processor threads and no graphics card. On our Pi 5, version 1 takes 226 ms, Small 26 ms and HGNetV2-B0 37 ms ([all timings](../results/pi_and_real_flight.md)).

HGNetV2-B1 and RepViT-M0.9 are about as accurate as B0. We chose B0 because it is the fastest of the three and did best on the buildings held back during training (97.1%, against 95.8% for B1 and 96.8% for RepViT), which is what we choose by, not this test. On our own paving, RepViT put the right photo first least often of the version 2 networks: 6 of 29, and 26 of 29 in the top 5.

Two smaller tests:

| | Version 1 | Version 2, Small | Version 2, HGNetV2-B0 |
|---|---|---|---|
| Our own paving from the air: right photo first, out of 9 | 3 of 29 | **14 of 29** | 10 of 29 |
| Our own paving: in top 5 | 28 of 29 | 29 of 29 | 29 of 29 |
| Four places in Hong Kong: first | 15 of 24 | 17 of 24 | 17 of 24 |

For comparison, large published networks reach about 92 to 94% on the same test, for example [Sample4Geo](https://openaccess.thecvf.com/content/ICCV2023/papers/Deuser_Sample4Geo_Hard_Negative_Sampling_For_Cross-View_Geo-Localisation_ICCV_2023_paper.pdf) and [MobileGeo](https://arxiv.org/html/2510.22582v3). We expect them to be too slow for our Pi.

## What went wrong with version 1

Version 1 found **67.7% of the buildings it was trained on, but only 8.9% of new ones**. It had memorised instead of learning the general skill.

- **It learned the wrong task.** It was trained to name 701 buildings. Naming them doesn't require a fingerprint that works for a building it has never seen.
- **Its satellite half saw too little.** It had separate networks for drone and satellite photos, and the satellite one saw a single photo per building. Using the drone half for both photos gave almost four times as many correct answers with no new training.
- **We measured the wrong thing.** Training kept the version with the lowest training loss, which can't show memorising.

## What version 2 does differently

| | Version 1 | Version 2 |
|---|---|---|
| Network | Two ResNet-50s | **One** small network for both views |
| Learns to | Name the building | Match the drone photo with its satellite photo, against 95 others |
| Satellite photos | Always the same | Turned, zoomed, shifted and recoloured each time |
| Teacher | None | DINOv2, a large general-purpose network, first trained on this task |
| Best version chosen by | Training loss | 70 buildings held back from training |

![Photos of the same place moving together](../images/steps/training.gif)

**The teacher.** DINOv2 found 97% of the held-back buildings first time, but is far too big for the Pi. So the small network also learns to judge which places look alike in the same way DINOv2 does. This is called knowledge distillation.

![A small network copying what a large one thinks](../images/steps/teacher.gif)

We can't say how much each change helped, because we made them together. We do know size alone isn't the answer: Small beat Medium. The choice of network does matter: HGNetV2-B0, trained in exactly the same way as Small, did clearly better on buildings.

**What this doesn't show.** University-1652 shows buildings from an angle. Our camera looks straight down, often at plain ground, which is harder: on our paving, the right photo came first at most half the time, and the best network for buildings was not the best there. So we trained it on our own ground too.

## Teaching it our own ground

All tests above use buildings, or few photos. So we made a harder one from our own flights: 305 photos, 254 of them from the X500's Pi camera, on a map made by another drone on another flight. For the Pi photos, that map is 12 days older. The network has to pick the right 3 m piece out of 66, which overlap.

The networks that do so well on buildings did badly here. The right piece was in the top 5 for only 14 to 54% of the Pi photos, depending on network and side. Guessing gives about 10%. HGNetV2-B0, our pick for buildings, did worse than MobileNetV4-Small.

**What we did.** We continued training for another 500 steps, about two to seven minutes depending on how busy the graphics card is, with three kinds of pairs in every step:

- photos of our ground, with the piece of map they show
- two pieces cut from the same satellite photo, so that it learns ground in general
- buildings, so that it doesn't forget them completely

**A fair test.** We split the courtyard in two, trained on one side and tested on the other, then swapped. The network never saw the ground it was tested on.

Repeating the training two more times with other random starts gave 60 to 73%, so the gain isn't luck.

| MobileNetV4-Small, right piece in top 5 | Before | After | Guessing |
|---|---|---|---|
| Tested on the east side, 166 photos | 41% | **65%** | 12% |
| Tested on the west side, 139 photos | 37% | **62%** | 10% |
| *Right piece first*, east / west | 15% / 9% | 22% / 22% | 2% |

- It learned something about paving that carries over to paving it hasn't seen. But both sides are the same courtyard, so this doesn't show that it works on another campus.
- **Photos of our own ground were needed.** With only satellite pieces and buildings, Small got better on one side and worse on the other.
- The network matters. Trained the same way, HGNetV2-B0 reached 71 to 72% on the Pi photos of the west side but only 40 to 44% on the east. Small reached 72% and 60 to 63%, and is faster, so **Small is now our pick for flying over our own ground.**
- On the side it trained on, it finds nearly every photo. That is memory, not skill, but it is useful: train on the place you will fly over.

**The price: it forgot some buildings.** The final network, trained on the whole courtyard, compared with the one it started from:

| | Before | After |
|---|---|---|
| University-1652, right first time out of 951 | **78.8%** | 68.3% |
| Four places in Hong Kong, first | **17 of 24** | 15 of 24 |

Averaging the weights of the two networks only traded one for the other. So we keep both: the **ground** network for maps the drone made itself, and the general one for satellite maps.

The final network has no accuracy figure of its own for the courtyard, because it has now seen all of it. It has not flown, not even in simulation, and has not run on the Pi. It is the same size as Small, so it should be equally fast.

To do this with your own flights, make the maps with `--save-photos`, then test and train:

```bash
python tools/mapping/build_ground_map.py SESSION --save-photos --output output/my_map
python tools/retrieval/train_on_ground.py weights/onnx_v2_small/checkpoint.pt --flight output/my_map --test-area -4 0 -4 4 --output output/ground_test
python tools/retrieval/train_on_ground.py weights/onnx_v2_small/checkpoint.pt --flight output/my_map --output output/ground_final
```

`--test-area` keeps one part of the map out of training: north from, north to, east from, east to, in metres. If the photos and the map come from the same flight, the test result will be too good.


## Why it doesn't have to be perfect

The network only suggests. SIFT and RANSAC must confirm a suggestion before it becomes a position, so a wrong suggestion usually means no answer, not a wrong one. A smaller flying area also means far fewer tiles to choose between than 951.

## Train and test it yourself

You need the [dataset](../../data/README.md), an NVIDIA graphics card, and the training packages: `pip install -e ".[train]"`. Trained weights are not included. On an RTX 3080, version 2 took about an hour and a half, including the unused Medium network.

```bash
python tools/retrieval/train_matcher.py cache --cache output/run/photos
python tools/retrieval/train_matcher.py train --cache output/run/photos --output output/run/teacher --model teacher --epochs 8 --rate 5e-5
python tools/retrieval/train_matcher.py train --cache output/run/photos --output output/run/small --model small --teacher output/run/teacher/best.pt --places 96 --epochs 12 --rate 6e-4
python tools/retrieval/evaluate_matcher.py output/run/small/best.pt --output output/run/small/export
```

If training is very slow, the graphics card may be full. Add `--save-memory`: RepViT went from 33 minutes a pass to 3, with the same loss.

We stopped the teacher after 3 of its 8 passes, because it had levelled off.

## Where it is in the code

| What | File |
|---|---|
| Version 2: training and testing | [`train_matcher.py`](../../tools/retrieval/train_matcher.py), [`evaluate_matcher.py`](../../tools/retrieval/evaluate_matcher.py) |
| Training on our own ground | [`train_on_ground.py`](../../tools/retrieval/train_on_ground.py) |
| Version 1: training and testing | [`train_classifier.py`](../../research/training/train_classifier.py), [`evaluate_university1652.py`](../../tools/retrieval/evaluate_university1652.py) |
| Saving version 1 for the Pi (ONNX) | [`tools/retrieval/export_encoders.py`](../../tools/retrieval/export_encoders.py) |
| Building the map index | [`tools/retrieval/build_local_index.py`](../../tools/retrieval/build_local_index.py) |
| Searching in flight | [`localnav/retrieval.py`](../../localnav/retrieval.py) |
| The full flight loop | [`localnav/runtime.py`](../../localnav/runtime.py) |

Dataset: Z. Zheng, Y. Wei and Y. Yang, [University-1652](https://github.com/layumi/University1652-Baseline) (2020).
