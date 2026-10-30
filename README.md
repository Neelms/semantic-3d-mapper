# Semantic 3D Mapper

Turning RGB-D camera video into a 3D map you can search with text. Type "red chair" and the chair lights up in 3D.

**Status:** milestone 1 of 7 done. The geometry pipeline fuses a full TUM RGB-D sequence into one colored 3D map using ground-truth camera poses. Semantics (SAM + CLIP) come next.

![Fused room from TUM fr1_xyz](docs/room.png)

## Results so far

TUM RGB-D `freiburg1_xyz`, every 11th depth frame, 1.25 cm voxel downsampling:

| Measure | Value |
| --- | --- |
| Points before downsampling | 16,971,019 |
| Points after downsampling | 344,048 (about 49× fewer) |
| Fusion time, all frames | 18.05 s (TODO: say whether this includes image loading, and seconds per frame) |

## How it works

1. **Match frames** (`associate.py`). The RGB images, depth images and ground-truth poses are recorded at different times. Each depth frame is matched to its nearest RGB image and nearest pose by timestamp (±0.02 s); frames without a match are dropped. Output: `associations.txt`.
2. **Back-project.** Each depth pixel (u, v, z) becomes a 3D point in the camera frame using the pinhole model: x = (u − cx)·z/fx, y = (v − cy)·z/fy. Pixels with no depth reading are masked out first.
3. **Transform to the world frame.** Each frame's points are rotated and translated by that frame's camera pose: p_world = R·p_cam + t.
4. **Fuse and downsample.** All frames are concatenated (points and colors kept row-aligned), then merged into 1.25 cm voxels with Open3D and saved as `.ply`.

## Design decisions

| Decision | Reason |
| --- | --- |
| Depth is the anchor stream when matching | Geometry comes from depth + pose, so each depth frame is fused exactly once |
| Pose looked up at the depth timestamp | Ground truth runs at 100 Hz, so timing error in the geometry nearly vanishes; the leftover RGB-to-depth offset only shifts colors slightly at object edges |
| Match tolerance ±0.02 s | About half a camera frame; worst case is roughly 1 cm from translation and 2 cm from rotation at 2 m |
| Every 11th frame | No visible gaps in the room, with far fewer frames to process |
| 1.25 cm voxels | As sharp as 1 cm with fewer points; 2.5 cm lost detail. In line with the timing error and Kinect depth noise at desk range |
| No lens undistortion yet | TUM recommends its default intrinsics without undistortion for the pre-registered depth images |

## How to run

```bash
pip install -r requirements.txt

# 1. Download a TUM RGB-D sequence (e.g. freiburg1_xyz) from
#    https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download and unzip it.

# 2. Match depth frames to RGB images and poses
python associate.py path/to/rgbd_dataset_freiburg1_xyz

# 3. Fuse the frames into one point cloud
python fuse.py   # TODO: replace with your script name and arguments
```

## Roadmap

1. ~~Geometry: fuse a TUM sequence with ground-truth poses~~
2. Learned depth: build the map from RGB only with a depth model, compared against sensor depth
3. Semantics: SAM masks + CLIP features fused into the map, searchable by text
4. Real poses: replace ground truth with a SLAM system, report trajectory error
5. Semantic evaluation on a labeled dataset (Replica or ScanNet++)
6. Speed: TensorRT models and faster fusion, FPS per stage
7. Live: ROS 2 node with a real depth camera

## Data

Uses the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (Sturm et al., IROS 2012). The dataset is not included in this repo.
