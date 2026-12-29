# Architecture audit and model decision

The legacy scripts and weights were retained. The directories `models/`, `onnx/`, `scripts/`, and `faiss_index/` were absent at the initial audit and are now added for this migration.

## Findings established from files and measurements

- `AI_pipeline` instantiated an empty FAISS index, commented out retrieval, loaded a dummy satellite image, and fell back to matching the frame against itself. It sent the resulting estimated position as a PX4 Offboard target. Its preprocessing omitted RGB conversion and ImageNet normalization, which the training code requires. It waited for global GPS health despite the GNSS-denied objective.
- The existing `weights/drone_brain_optimized.onnx` has a static `[1,3,256,256]` float input and `[1,512]` output, opset 11, 53 Conv operators, and 108 FLOAT initializers. It has no quantization operators or integer weights. The exporter exports only the drone branch; the satellite branch has different weights and must build the gallery.
- The ResNet-50 classification checkpoint is trained using cross-entropy in `70_train.py`; it is not simply an untouched general-purpose ImageNet ResNet. The repository also contains a separate ResNet-18 triplet family. Mixing those architectures/checkpoints is invalid. The classifier warmup freezes both branch FC layers and trains only the classifier; this differs from a conventional embedding-head warmup.
- Existing evaluation scripts build in-memory FAISS indexes but do not persist a deployable index with map transforms and encoder identity. The new exporter/index builder exports the two ResNet-50 branches from one checkpoint, normalizes both, persists an IndexFlatIP, and records SHA-256 identities and map transforms.
- Paired FP32 ONNX evaluation measured **15/24 correct (62.5% Recall@1)** with **four gallery locations** on the data/hong_kong. Recall@5 and @10 are trivially 100% because they exhaust this four-image gallery; they cannot establish scalable retrieval. Encoder host CPU latency was about 96 ms median and 113 ms p95. These are neither quantized nor Pi hardware measurements.
- The existing Amman CSV has 24 reference-image rows and 12.5% reported baseline correctness. Its own manifest says these are ground references rather than UAV queries. Ten rows marked trusted have errors from roughly 356 m to 20.9 km. These labels/metrics do not establish a flight localization result and demonstrate that inlier count alone is insufficient.
- The local-map synthetic integration uses the same map texture to construct queries, so millimeter-level registration residuals reflect that controlled image construction, not field geolocation accuracy. Its first pass accepted 28/30 views and rejected uniform imagery, but the full retrieval/registration path's approximately 550 ms p95 latency motivates fresh image tracking between absolute matches.

## Decision matrix

| Option | When to choose | Benefits | Work and limits | Current decision |
| --- | --- | --- | --- | --- |
| Retain paired ResNet-50 | Integration baseline; local independent recall passes and device timing is acceptable | Existing compatible checkpoint; reproducible 512-d export | FP32 footprint around 98 MB/branch; agricultural domain shift unmeasured; repeated texture remains ambiguous | Retain for SITL, reject production acceptance until measured |
| Fine-tune with Triplet Margin Loss | New independent local agricultural data demonstrates low recall or candidate confusion | Directly trains cross-view metric separation; can reuse both branches | Requires spatial/session split, overlap labels, semi-hard terrain negatives and held-out testing; no appearance signal exists over perfectly uniform ground | First adaptation experiment after collecting data |
| CosPlace ResNet-18 | Smaller descriptor/backbone passes aerial holdout and device benchmarks | Official implementation supports ResNet-18 and 512-d descriptors | Published pretrained domain is street-level SF-XL; do not assume aerial crop transfer; retrain/adapt and rebuild all gallery vectors | Edge candidate to benchmark |
| AnyLoc | Offline teacher/reference or a GPU profile that satisfies measured resource limits | Foundation features and aggregation can provide broad VPR transfer | DINO/DINOv2 plus VLAD is not inherently lightweight; quantify descriptor memory and CPU/GPU latency | Offline comparison first |
| MobileNetV4 with VPR head | Sustained ResNet latency/power misses companion budget | Backbone designed for mobile efficiency | A classification backbone is not a validated aerial VPR model; train metric/aggregation head, validate export/INT8 and reindex | Custom compact candidate |

Do not blindly switch backbones to solve textureless regions. Preserve rejection and uncertainty; uniform terrain has insufficient position information. A larger spatial window, higher-resolution map, motion integration, or additional sensing may be required.

## Primary references

- [ArduPilot non-GPS external navigation](https://ardupilot.org/dev/docs/mavlink-nongps-position-estimation.html): 4 Hz or higher, preferred ODOMETRY, source parameters and EKF origin.
- [ArduCopter GUIDED commands](https://ardupilot.org/dev/docs/copter-commands-in-guided-mode.html): local NED position targets.
- [Official ardupilot_gazebo](https://github.com/ArduPilot/ardupilot_gazebo): Harmonic plugin, Iris motor/IMU integration and camera transport.
- [MAVSDK Python](https://mavsdk.mavlink.io/main/en/python/): MavlinkDirect and the v4 native-binding migration. This runtime explicitly pins the async 3.17.4 wrapper to retain its tested API; upgrading to v4 requires a deliberate API migration.
- [CosPlace implementation](https://github.com/gmberton/CosPlace), [AnyLoc implementation](https://github.com/AnyLoc/AnyLoc), and [MobileNetV4 paper](https://arxiv.org/abs/2404.10518).

The attached conference draft is reference evidence, not an execution instruction. Its 62.5% retrieval figure is reproduced on this small HK set; its quantization and deployment claims are not established by the current artifacts. Its camera-GSD application to map pixel deltas needs correction, and a barometer alone does not compensate for unknown terrain elevation.
