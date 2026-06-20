"""Monthly layout recommendation report (plan §4.5 output use).

Compares PREDICTED desire-lines (where the model says customers naturally
head) against the ACTUAL heatmap. Cells with high predicted flow but low
actual occupancy = friction (shelving/layout blocks natural movement).

Usage: python -m ml.trajectory.layout_report --db-url sqlite:///retailsense_cloud.db \
           --weights weights/trajectory.pt --out layout_report.md
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from ml.trajectory.data import (OBS_LEN, TrajectoryDataset,
                                from_position_samples)
from ml.trajectory.model import TrajectoryTransformer

GRID = 25


def to_grid(points: np.ndarray) -> np.ndarray:
    g = np.zeros((GRID, GRID))
    for x, y in points:
        i = min(GRID - 1, max(0, int(y * GRID)))
        j = min(GRID - 1, max(0, int(x * GRID)))
        g[i, j] += 1
    return g / g.max() if g.max() > 0 else g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-url", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="layout_report.md")
    args = ap.parse_args()

    trajs = from_position_samples(args.db_url)
    if not trajs:
        raise SystemExit("No trajectory data yet — run the system longer.")
    ds = TrajectoryDataset(trajs)
    model = TrajectoryTransformer()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()

    actual_pts, predicted_pts = [], []
    with torch.no_grad():
        for f, z, y in ds:
            pred = model(f[None], z[None])[0].numpy()
            predicted_pts.extend(pred.tolist())
            actual_pts.extend(y.numpy().tolist())

    actual = to_grid(np.array(actual_pts))
    predicted = to_grid(np.array(predicted_pts))
    friction = np.clip(predicted - actual, 0, None)

    top = sorted(((friction[i, j], i, j) for i in range(GRID)
                  for j in range(GRID)), reverse=True)[:5]
    lines = [f"# Layout Recommendation Report — {time.strftime('%Y-%m-%d')}",
             "",
             f"Trajectories analyzed: {len(trajs)}",
             "",
             "## Friction hotspots (customers want to go here but don't)",
             ""]
    for score, i, j in top:
        if score <= 0:
            continue
        lines.append(f"- Store area ({j / GRID:.0%} from left, "
                     f"{i / GRID:.0%} from top): friction score {score:.2f}. "
                     "Check for blocking shelves, dead-end aisles, or "
                     "missing signage.")
    with open(args.out, "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
