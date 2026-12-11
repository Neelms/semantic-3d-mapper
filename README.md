# Semantic 3D Mapper

A drone flies through a building with a plain camera, builds a 3D map as it goes, and answers text queries like "where is the fire extinguisher?" by lighting up the object in 3D. The map is for the robot first, so it has to be built live at flight speed, fast enough for onboard compute, with no missed or phantom obstacles. Every stage is measured against ground truth.

**Status:** milestone 2 of 7 done. The pipeline fuses TUM RGB-D sequences into colored 3D maps (milestone 1) and can now build them from RGB alone with a learned depth model (milestone 2). Semantics (SAM + CLIP) come next.

![Fly-through of the fused room from TUM fr1_xyz](docs/room_demo.gif)

## Learned depth (milestone 2)

**Result:** Depth Anything V2 Metric Small (fp16, 52 ms per frame on a laptop RTX 3500) with a per-frame metric scale is about as accurate as the 13x larger Metric Large (within 1 point at 5 cm, 2.6 points behind at 20 cm) at 3.7x the speed. Mean over three TUM rooms, comparing each map built from predicted depth with the map built from sensor depth over the same keyframes:

| Depth source | Within 5 cm of a real surface | Within 20 cm | Sensor map covered (20 cm) | Time per keyframe |
| --- | --- | --- | --- | --- |
| Metric Small, held-out scale (deployable today) | 33.7% | 73.5% | 92.7% | 52 ms |
| Metric Small, room scale | 45.9% | 85.3% | 96.7% | 52 ms |
| **Metric Small, per-frame scale** | **50.4%** | **84.8%** | **97.5%** | **52 ms** |
| Metric Large, held-out scale | 49.4% | 87.4% | 97.8% | 191 ms |
| Metric Large, per-frame scale | 65.7% | 91.2% | 99.1% | 191 ms |

"Within 5 cm" is *accuracy*: the share of the predicted map's points that lie near a real surface (everything else is a phantom surface). "Covered" is *completeness*: the share of the sensor map that the predicted map reproduces. Held-out scale is calibrated on the other two rooms; per-frame scale is fitted to each frame against the sensor, standing in for the metric scale that visual-inertial odometry will provide in milestone 4.

![Cross-section of the fr1 desk scene](docs/depth_cross_section.png)

A 5 cm slice through the fr1 floor and desk shows the three failure modes. With the held-out scale the floor sits too low and is stacked in layers (each frame's scale is off by a different amount). Fixing the scale per frame pulls the floor and desk to the right height. What remains is the model's own shape error, mostly the ramp joining floor and desk: at an object's edge the model blends foreground and background depth ("flying pixels"). Large has less of it.

**Removing flying pixels, and the ceiling.** A depth model draws a smooth ramp across every object edge where the sensor has a clean jump. An edge filter that drops pixels whose surface is more than 75 degrees from facing the camera removes those ramps, costs no time, and lifts Metric Small by about 11 points. Apple Depth Pro shows how far a better model goes on the same frames (fr2, every 10th frame, per-frame scale):

| Depth source (fr2) | Within 5 cm | Within 20 cm | Sensor map covered (5 cm) | Time per frame |
| --- | --- | --- | --- | --- |
| Metric Small, no edge filter (motion keyframes) | 51.3% | 81.2% | 94.3% | 52 ms |
| Metric Small + edge filter | 62.6% | 88.4% | 91.8% | 52 ms |
| Depth Pro + edge filter | **83.4%** | **96.6%** | **97.0%** | ~2,000 ms |
| Depth Pro + edge filter + TSDF averaging (10 cm band) | 66.2% | 89.7% | 86.1% | ~2,000 ms |

What those numbers look like in fr2 (fused from every 10th frame, per-frame scale, edge filter on):

| Metric Small (52 ms) | Depth Pro (~2 s) | Depth Pro + TSDF averaging |
| --- | --- | --- |
| ![fr2 from DA V2 Metric Small](docs/fr2_small.gif) | ![fr2 from Depth Pro](docs/fr2_depthpro.gif) | ![fr2 from Depth Pro with TSDF](docs/fr2_depthpro_tsdf.gif) |

Even Depth Pro leaves faint ghost copies: every single-image model guesses each frame independently, so frames disagree slightly about where objects sit. Averaging the frames in a TSDF volume did not fix that here and blurred desk clutter instead (a simple implementation without view-angle weighting). Depth predicted jointly across several frames (multi-view models such as Depth Anything 3) targets this directly and is the next depth experiment.

**Takeaway:** for a monocular drone the bottleneck is metric scale, not the model. A per-frame scale source gets the fast model to the slow model's accuracy, and the best setup (Large with per-frame scale) is the upgrade once it runs fast enough.

### Choosing a model

| Model | Parameters | Input | Mean held-out AbsRel | Time fp32 / fp16 (median) |
| --- | --- | --- | --- | --- |
| Apple Depth Pro | 952M | 1536 px | 0.092 | 1,996 ms / not tested |
| DA V2 Metric Large (Hypersim) | 335M | 518 px | 0.101 | 498 ms / 191 ms |
| DA V2 Metric Small (Hypersim) | 25M | 518 px | 0.195 | 71 ms / 52 ms |

- Relative-depth models (DA V2 Small and Large, relative checkpoints) were dropped: they need a scale *and* shift fitted to ground truth on every frame, which a drone without a depth sensor does not have.
- fp16 changed AbsRel by 0.0005 or less and made Large 2.6x faster.
- The decision rule was written down before Metric Large's results were seen: depth must fit the per-keyframe time budget; among models that fit, the lowest held-out AbsRel wins, and a slower model only wins if it is at least 0.03 better and no worse in the worst room.

### The scale problem

Metric depth models still get the absolute scale wrong by 10 to 25%. The ladder below shows AbsRel per room for four ways of choosing one scale factor:

| AbsRel (fr1 / fr2 / fr3) | Raw (scale 1.0) | Per-frame (oracle) | Per-room | Held-out |
| --- | --- | --- | --- | --- |
| Depth Pro | 0.161 / 0.189 / 0.110 | 0.033 / 0.053 / 0.059 | 0.057 / 0.074 / 0.076 | 0.061 / 0.092 / 0.123 |
| Metric Large | 0.254 / 0.151 / 0.158 | 0.041 / 0.056 / 0.057 | 0.054 / 0.072 / 0.103 | 0.112 / 0.081 / 0.112 |
| Metric Small | 0.342 / 0.106 / 0.201 | 0.061 / 0.078 / 0.089 | 0.093 / 0.100 / 0.156 | 0.253 / 0.175 / 0.156 |

Per-room minus per-frame is the *frame noise* (scale wobble between frames); held-out minus per-room is the *room bias* (calibrating in other rooms). Both are as large as the model's shape error, and which one dominates depends on the room: Small's fr1 and fr2 errors come mostly from room bias, fr3's from frame noise. A per-frame scale source fixes both.

Two findings along the way:
- **Fit the scale with the metric you report.** The usual median ratio, median(GT) / median(prediction), breaks on frames with two depth ranges (a near desk and a far wall): on the worst fr2 frame it gave AbsRel 0.359 against 0.060 for least squares. Least squares in meters, in turn, favors far pixels and made the per-frame row worse than a fixed room scale on fr3. The scale that minimizes AbsRel exactly (a weighted median of GT / prediction) fixed both.
- **Focal length is not the cause.** Depth Pro's own focal estimate (533.4 px) was already close to the true 525 px, and giving it the true value did not remove its scale error.

### How often to compute depth

A drone doesn't need depth on every frame, only on keyframes, and how often keyframes come should follow from how the drone moves, not from the camera's frame rate.

- **Completeness against the every-frame map** measures what a sparser set of keyframes loses: for each point of the map built from every frame, the distance to the nearest point of the sparser map. A thinner map shifts the distances slightly; a lost object adds a long tail.
- **Depth cap at 3.5 m.** Kinect noise grows roughly with distance squared, so fusing 2,000 frames turns far walls into a thick noisy shell that looks "missing" from any sparser map. Capping fused depth at 3.5 m took fr2's completeness at every 10th frame from 88.9% to 99.0%; nearby geometry is what a drone needs to avoid anyway.
- **Motion keyframes.** A new keyframe once the camera has moved 0.08 m or turned 5 degrees keeps completeness at 97.0% (pass mark: 95% within 5 cm) in fr1, the strictest room because the camera is close to the desk. Same motion costs less in the larger rooms. Completeness falls off a cliff past 0.10 m (0.11 m: 87%), because "distance from the last keyframe" skips the turnarounds of back-and-forth motion. Real SLAM systems trigger keyframes on image change (feature overlap or parallax), which adapts to scene distance; this is revisited in milestone 4.
- **Resulting capability:** with Metric Small at 52 ms and depth taking a third of each keyframe interval, the map stays complete at up to about 0.5 m/s and 32 degrees/s.

![Completeness at different keyframe spacings, fr1](docs/keyframe_completeness_fr1.png)

### Limitations

- Distance-based keyframes are a stand-in for parallax-based ones, and TUM is handheld, not drone flight (EuRoC MAV is a candidate for drone motion).
- Flying pixels at object edges: the 75 degree edge filter removes most of them; frame-to-frame disagreement still leaves faint ghost copies, even with Depth Pro.
- Timings are on a laptop GPU, not drone hardware. Latency (distance flown before an obstacle reaches the map) is not measured yet.
- The map assumes a static scene; moving people would leave trails.

## Results: geometry (milestone 1)

TUM RGB-D `freiburg1_xyz`, every 11th depth frame, 1.25 cm voxel downsampling:

| Measure | Value |
| --- | --- |
| Points before downsampling | 16,971,019 |
| Points after downsampling | 344,048 (about 49x fewer) |
| Fusion time, all frames | 18.05 s, including image loading |

## How it works

1. **Match frames** (`correlations.py`). The RGB images, depth images and ground-truth poses are recorded at different times. Each depth frame is matched to its nearest RGB image and nearest pose by timestamp (+/-0.02 s); frames without a match are dropped. Output: `associations.txt`.
2. **Get depth.** Either sensor depth, or a depth model's prediction for the RGB image (`models.py`, cached by `cache_predictions.py`) times a scale factor.
3. **Back-project.** Each depth pixel (u, v, z) becomes a 3D point in the camera frame using the pinhole model: x = (u - cx) z / fx, y = (v - cy) z / fy. Pixels with no depth reading, or beyond 3.5 m, are masked out first.
4. **Transform to the world frame.** Each frame's points are rotated and translated by that frame's camera pose: p_world = R p_cam + t.
5. **Fuse and downsample.** Keyframes are fused and merged into 1.25 cm voxels with Open3D and saved as `.ply`.
6. **Evaluate.** `depth_ladder.py` scores depth maps per frame (AbsRel); `compare_maps.py` scores whole maps (accuracy, completeness, missing regions).

## Design decisions

| Decision | Reason |
| --- | --- |
| Depth is the anchor stream when matching | Geometry comes from depth + pose, so each depth frame is fused exactly once |
| Pose looked up at the depth timestamp | Ground truth runs at 100 Hz, so timing error in the geometry nearly vanishes; the leftover RGB-to-depth offset only shifts colors slightly at object edges |
| Match tolerance +/-0.02 s | About half a camera frame; worst case is roughly 1 cm from translation and 2 cm from rotation at 2 m |
| 1.25 cm voxels | As sharp as 1 cm with fewer points; 2.5 cm lost detail. In line with the timing error and Kinect depth noise at desk range |
| No lens undistortion yet | TUM recommends its default intrinsics without undistortion for the pre-registered depth images |
| Metric depth models only | No depth sensor on the drone, so relative models would need ground truth every frame |
| Scale fitted with the AbsRel-optimal estimator | Fit with the metric you report; median ratio and least squares both failed on real frames |
| Keyframe every 0.08 m or 5 degrees | Largest setting with a margin that keeps 95%+ completeness in the strictest room |
| Fuse depth only up to 3.5 m | Far sensor noise otherwise dominates the map; nearby geometry is what the drone avoids |
| Target setup: Metric Small fp16 + per-frame scale from VIO | Same accuracy as Metric Large at 3.7x the speed |
| Edge filter at 75 degrees on predicted depth | Removes the ramps a depth model draws across object edges; +11 points within 5 cm for free |

## How to run

```bash
pip install -r requirements.txt

# 1. Download TUM RGB-D sequences (fr1_xyz, fr2_desk, fr3_long_office_household) from
#    https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download and unzip them
#    into data/tum/ (or set DATA_ROOT). New sequences get an entry in config.py.

# 2. Match depth frames to RGB images and poses
python correlations.py --seq fr1_xyz

# 3. Fuse a map from sensor depth (outputs/fr1_xyz_gt_every10_max3.5m.ply)
python back_transform.py --seq fr1_xyz

# 4. Predict and cache depth, then score it per frame
python cache_predictions.py --model dav2_metric_small --precision fp16 --seq fr1_xyz
python depth_ladder.py --model dav2_metric_small --precision fp16
python cache_predictions.py --model dav2_metric_small --precision fp16 --seq fr1_xyz --benchmark 1   # timing

# 5. Fuse from predicted depth with motion keyframes, and compare with the sensor map
python back_transform.py --seq fr1_xyz --kf-dist 0.08 --kf-angle 5 --no-view
python back_transform.py --seq fr1_xyz --kf-dist 0.08 --kf-angle 5 --depth dav2_metric_small --precision fp16 --no-view
python compare_maps.py --ref fr1_xyz_gt_kf0.08m5deg_max3.5m.ply --test fr1_xyz_dav2_metric_small_kf0.08m5deg_max3.5m_fp16.ply --tau 0.05 0.2 --plot --color
python view_ply.py fr1_xyz_dav2_metric_small_kf0.08m5deg_max3.5m_fp16.ply
```

Depth models: [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (cloned next to this repo; metric checkpoints in `metric_depth/checkpoints`) and [Apple Depth Pro](https://github.com/apple/ml-depth-pro).

## Roadmap

1. ~~Geometry: fuse a TUM sequence with ground-truth poses~~
2. ~~Learned depth: build the map from RGB only with a depth model, compared against sensor depth~~
3. Semantics: SAM masks + CLIP features fused into the map, searchable by text
4. Real poses: replace ground truth with visual-inertial SLAM, report trajectory error; use it as the per-frame scale source
5. Semantic evaluation: object-search accuracy on a labeled dataset (Replica or ScanNet++)
6. Speed: TensorRT models and faster fusion, FPS and latency per stage
7. Live: ROS 2 node, handheld camera first, then a drone

## Data

Uses the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (Sturm et al., IROS 2012). The dataset is not included in this repo.
