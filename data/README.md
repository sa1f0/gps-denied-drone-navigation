# Data

Only this page is in the repository, apart from three ground photos used in the [SIFT and RANSAC guide](../docs/guides/sift_and_ransac.md) and [three openly licensed photos](../docs/images/steps/photos/README.md) used in the animations. The images belong to others or were not cleared for sharing, so each folder has to be filled on your own computer.

| Folder | What goes there | Where to get it |
|---|---|---|
| `university1652/` | `train/` and `test/` of University-1652, used to train the matching networks | Request it from [its authors](https://github.com/layumi/University1652-Baseline) |
| `hong_kong/` | `images/drone perspective/<place>/` and `images/satelite/<place>/`. The folder name is spelled that way in the code | Collect your own |
| `amman/` | Campus photos and satellite views | Run `python research/amman/build_dataset.py` |
| `grid_labels_20261120/` | Nine photos of floor markers, named by position: `00`, `04`, up to `88` | Our own recording |
| `faiss_index/` | Search index of map tiles | Made by `tools/retrieval/build_local_index.py` |

Networks go in `weights/`, with the exported pair in `weights/onnx/`. Train them with `research/training/train_classifier.py`, then run `tools/retrieval/export_encoders.py`.
