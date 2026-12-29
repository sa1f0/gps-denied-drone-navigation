# Experiments

`grid_20261105/` holds the labels for a video filmed over an 8 × 8 m floor grid on 5 November 2026, and the page used to make them.

- `labels.json`: which of nine floor markers each sampled frame shows
- `label_policy.json`: what the labels mean. Read this before scoring anything with them
- `project.json`: paths and settings for the tools in `tools/grid/`
- `labeler.html`: the labelling page, opened with `launchers/Open Grid Labeler.cmd`

The video and marker photos are not included. The labels name a place, not a measured camera position, so they **don't measure accuracy in metres**. See the [grid video guide](../docs/results/grid_video_verification.md).
