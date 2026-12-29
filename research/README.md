# Early research

The first months of the project: can a drone photo be matched to a satellite photo? These scripts are kept as a record. The working versions of these ideas are in `localnav/` and `tools/`.

Run them from the main project folder. They need images that are not included, see [data](../data/README.md).

## Training: `training/`

Both networks turn a drone photo and a satellite photo into 512 numbers each. Photos of the same place should give similar numbers.

| Script | What it tried |
|---|---|
| `train_triplet.py` | First version, ResNet-18. Pull matching pairs together, push others apart. Uses `triplet_dataset.py` and `pseudo_siamese.py` |
| `train_triplet_standalone.py` | The same idea in a single file |
| `train_classifier_frozen.py` | ResNet-50 learning to name 701 buildings, with most of the network fixed |
| `train_classifier.py` | The same, using every drone photo. **This approach gave the network used since** |
| `export_onnx.py` | Saves the drone half in a format the Pi can run |

## Measuring: `evaluation/`

Each script measures how often the right place comes first. Use the one that matches how the network was trained: `evaluate_triplet.py`, `evaluate_triplet_standalone.py` or `evaluate_classifier.py`. `verify_checkpoint.py` checks that a saved network loads and works.

## Lining images up: `registration/`

| Script | What it does |
|---|---|
| `sift_offset.py` | Finds how far the drone is from the centre of a satellite photo, using SIFT and RANSAC |
| `sift_scale.py` | Scales the drone photo to match the satellite photo first |
| `plot_ransac.py`, `plot_ground_scale.py` | Draw figures that explain RANSAC and ground scale |
| `make_guide_figures.py` | Draws the pictures in the [SIFT and RANSAC guide](../docs/guides/sift_and_ransac.md) |
| `synthetic_benchmark.py` | Measures SIFT matching on generated views with a known answer. Works without any dataset |

## Other folders

- `hong_kong/` tests the network on four places in Hong Kong.
- `amman/` collects and checks campus photos of Amman. They are ground photos, so they **don't measure drone accuracy**.
- `onboard_prototype.py` is the first sketch of the program for the drone. It never worked as a navigation system: its search index was empty. **Don't fly it.**
