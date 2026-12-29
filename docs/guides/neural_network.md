# The neural network: recognising a place from the air

The network answers one question: **which of these map photos shows the place under the drone?** It narrows a whole map down to a few candidates. [SIFT and RANSAC](sift_and_ransac.md) then find the exact position.

![Two ResNet-50 halves turn photos into 512 numbers that can be compared](../images/network.svg)

## Why a network at all?

SIFT compares small details, so checking every part of a large map is slow, and drone and satellite photos can look very different up close. A network can compare the overall scene in one step. It doesn't give a position, so the two work together.

## How it works

1. A photo is resized to 256 × 256 pixels.
2. A **ResNet-50**, a well-known image network with 50 layers, turns it into 2,048 numbers.
3. A final layer reduces those to **512 numbers**, a kind of fingerprint of the place. They are scaled so that only their direction counts.
4. Two photos are compared by the angle between their fingerprints (cosine similarity). A smaller angle means more alike.

There are two copies of the network: one for drone photos and one for satellite photos. Each learned its own weights, because the two views look so different.

Map fingerprints are worked out before the flight and stored in a **FAISS** index. In flight, only the camera photo has to go through the network.

## How it was trained

- **Data:** University-1652, with 701 buildings for training. Each has 54 drone photos and one satellite photo.
- **Task:** name the building. Both halves share the same last layer, which has one output per building. To score well, both halves must describe a building in the same way.
- **After training:** that last layer is removed. We only need the fingerprints.

| Stage | What learns | Learning rate | Passes over the data |
|---|---|---|---|
| 1. Warm-up | Only the building-naming layer | 0.003 | 10 |
| 2. Fine-tuning | Everything | 0.0001 | up to 50, keeping the lowest training loss |

Both halves start from ImageNet weights, so they already recognise edges, textures and shapes. The warm-up stops the untrained last layer from spoiling them.

An earlier version used a smaller ResNet-18 with triplet loss: pull matching pairs together and push others apart. The code for both is in [`research/training/`](../../research/training).

## How well it works

Each drone photo is compared with every satellite photo in the set. "First" means the right one came out on top. "In top 5" matters most to us, because SIFT and RANSAC check five candidates.

| Buildings | Way of using it | First | In top 5 |
|---|---|---|---|
| **Seen in training** (701) | Both halves | 67.7% | 89.6% |
| **New** (951 to choose from) | Both halves | **8.9%** | **25.3%** |
| New | Drone half for both photos | **34.2%** | **54.4%** |
| New | ImageNet network, no training by us | 8.3% | 16.9% |
| New | Guessing | 0.1% | 0.5% |

These use all 37,854 training and 37,855 test photos.

### What this tells us

**The network learned its training buildings much better than it learned the general skill.** On new buildings, using both halves is hardly better at naming the right one first than an ImageNet network we never trained.

**The satellite half looks like the weak part.** It saw only 701 different photos, one per building, and probably memorised them. The drone half saw 37,854. Using the drone half for *both* photos gives almost four times as many correct first answers, with no new training.

We checked this on separate photos of four places in Hong Kong. Both halves got 15 of 24 right, and the drone half alone got 19 of 24. With only four places to choose from, guessing would get 6.

The flight program still uses both halves. We found this in December 2026 and have not yet tested the change in flight.

### What we would do next

1. Use one set of weights for both views and measure again.
2. Vary the satellite photos during training: turn, crop and recolour them. The training code does none of this yet.
3. Choose when to stop using buildings held back from training. Today it uses the training loss, which can't show memorising.
4. Train on photos taken straight down. Our camera faces down, but University-1652's drone photos are taken at an angle.

## Why this still helps the drone

The network only suggests. SIFT and RANSAC must confirm a suggestion before it becomes a position, so a wrong suggestion usually means no answer, not a wrong one. A smaller flying area also means far fewer tiles to choose between than 951.

## Measure it yourself

You need the [dataset](../../data/README.md), trained weights (not included) and PyTorch.

```bash
python tools/retrieval/evaluate_university1652.py --split test --output output/my_test.json
```

## Where it is in the code

| What | File |
|---|---|
| Network and training | [`research/training/train_classifier.py`](../../research/training/train_classifier.py) |
| Saving it for the Pi (ONNX) | [`tools/retrieval/export_encoders.py`](../../tools/retrieval/export_encoders.py) |
| Building the map index | [`tools/retrieval/build_local_index.py`](../../tools/retrieval/build_local_index.py) |
| Searching in flight | [`localnav/retrieval.py`](../../localnav/retrieval.py) |
| The full flight loop | [`localnav/runtime.py`](../../localnav/runtime.py) |

Dataset: Z. Zheng, Y. Wei and Y. Yang, [University-1652](https://github.com/layumi/University1652-Baseline) (2020).
