"""Stanford Drone Dataset loader -> normalized store-grid trajectories.

SDD annotation format (annotations.txt per scene/video):
  track_id xmin ymin xmax ymax frame lost occluded generated label

We keep label == "Pedestrian", drop lost/occluded frames, downsample to ~1Hz
(SDD is 30fps), and map scene coordinates onto the unit square so positions
look like store-map coordinates to TrajectoryDataset.

Why this transfers (and what doesn't): SDD captures real human-human
avoidance/grouping/following dynamics — the social-interaction component the
transformer needs. It does NOT capture aisle constraints or shopping intent;
those come from the GPT-generated synthetic journeys (journey_gpt.py) and
real fine-tuning data.

Usage:
  trajs = load_sdd("ml/datasets/data/sdd")   # list[np.ndarray (T,2)]
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

FPS_DOWNSAMPLE = 30  # keep 1 frame per second


def _load_annotation_file(path: Path) -> list[np.ndarray]:
    tracks: dict[str, list] = defaultdict(list)
    max_x = max_y = 1.0
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) < 10 or f[9].strip('"') != "Pedestrian":
            continue
        tid, x1, y1, x2, y2, frame, lost, occl = (
            f[0], float(f[1]), float(f[2]), float(f[3]), float(f[4]),
            int(f[5]), f[6], f[7])
        if lost == "1" or occl == "1" or frame % FPS_DOWNSAMPLE:
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        max_x, max_y = max(max_x, cx), max(max_y, cy)
        tracks[tid].append((frame, cx, cy))

    out = []
    for pts in tracks.values():
        pts.sort()
        arr = np.array([[x / max_x, y / max_y] for _, x, y in pts],
                       dtype=np.float32)
        if len(arr) >= 20:
            out.append(np.clip(arr, 0, 1))
    return out


def load_sdd(root: str, max_scenes: int = 0) -> list[np.ndarray]:
    files = sorted(Path(root).rglob("annotations.txt"))
    if max_scenes:
        files = files[:max_scenes]
    if not files:
        raise FileNotFoundError(
            f"no annotations.txt under {root} — download SDD first "
            "(see ml/datasets/README.md)")
    trajs: list[np.ndarray] = []
    for f in files:
        trajs.extend(_load_annotation_file(f))
    print(f"SDD: {len(trajs)} pedestrian trajectories from {len(files)} scenes")
    return trajs
