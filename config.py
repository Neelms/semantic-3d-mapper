"""Paths and per-sequence settings. Add a new dataset here; no other code changes needed.

Layout:
    <repo>/data/tum/<TUM folder>/   rgb/, depth/, rgb.txt, depth.txt, groundtruth.txt, associations.txt
    <repo>/outputs/                 generated point clouds
Override the data location with the DATA_ROOT environment variable.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("DATA_ROOT", REPO_ROOT / "data" / "tum"))
OUTPUT_ROOT = REPO_ROOT / "outputs"
MODELS_ROOT = REPO_ROOT.parent          # folder holding Depth-Anything-V2 and ml-depth-pro

DEPTH_SCALE = 5000.0                    # TUM depth PNG units per meter

# Short name -> TUM folder name and pinhole intrinsics (pixels).
# fr1 keeps the ROS-default values used so far; fr2/fr3 are TUM's calibrated values.
SEQUENCES = {
    "fr1_xyz": dict(folder="rgbd_dataset_freiburg1_xyz",
                    fx=525.0, fy=525.0, cx=319.5, cy=239.5,
                    roomscale= 1.19, globalscale = 1.145),
    "fr2_desk": dict(folder="rgbd_dataset_freiburg2_desk",
                     fx=520.9, fy=521.0, cx=325.1, cy=249.7,
                     roomscale= 1.19, globalscale = 1.145),
    "fr3_long_office_household": dict(folder="rgbd_dataset_freiburg3_long_office_household",
                                      fx=535.4, fy=539.2, cx=320.1, cy=247.6,
                                      roomscale= 1.10, globalscale = 1.19),
}
DEFAULT_SEQ = "fr1_xyz"


def seq_dir(seq):
    """Folder of a sequence, by short name."""
    return DATA_ROOT / SEQUENCES[seq]["folder"]


def intrinsics(seq):
    s = SEQUENCES[seq]
    return s["fx"], s["fy"], s["cx"], s["cy"]

def scale_factors(seq):
    s = SEQUENCES[seq]
    return s["roomscale"], s["globalscale"]


# ---- where generated files live (all under OUTPUT_ROOT)
#   maps/<seq>/            fused maps (.ply) from back_transform.py
#   map_compare/<seq>/     colored maps and plots from compare_maps.py
#   map_compare/csv/       compare_maps.py result tables
#   <model>[_fp16]_cache/  cached depth predictions; depth_ladder/, timing/, depth_fit/ as before

def seq_of(name):
    """Which sequence a file name belongs to (by its prefix), or 'other'."""
    for seq in sorted(SEQUENCES, key=len, reverse=True):
        if Path(name).name.startswith(seq + "_"):
            return seq
    return "other"


def maps_dir(seq):
    return OUTPUT_ROOT / "maps" / seq


def compare_dir(seq):
    return OUTPUT_ROOT / "map_compare" / seq


def find_output(name):
    """Find a generated file by name: as given, then in maps/<seq>/ and map_compare/<seq>/ for the
    sequence its name starts with, then anywhere under maps/ and map_compare/."""
    p = Path(name)
    if p.is_absolute() or p.exists():
        if p.exists():
            return p
        raise SystemExit(f"Not found: {name}")
    seq = seq_of(p.name)
    for cand in [OUTPUT_ROOT / p, maps_dir(seq) / p, compare_dir(seq) / p]:
        if cand.exists():
            return cand
    for top in ["maps", "map_compare"]:
        hits = list((OUTPUT_ROOT / top).rglob(p.name))
        if hits:
            return hits[0]
    raise SystemExit(f"Not found: {name} (looked in outputs/maps/ and outputs/map_compare/)")

