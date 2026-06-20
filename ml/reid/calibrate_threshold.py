"""Sweep cosine matching threshold on the PRCC val split -> FAR/FRR curve.

The plan hardcodes 0.75; this gives you YOUR number with evidence
(DECISIONS #9).

Usage: python -m ml.reid.calibrate_threshold --data ml/datasets/data/prcc \
           --weights weights/reid_cmied.pt
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from edge.reid.model import DisentangledReID
from ml.reid.dataset import PRCCDataset
from ml.reid.evaluate import extract_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DisentangledReID().to(device).eval()
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location=device),
                              strict=False)

    val = PRCCDataset(args.data, "val")
    emb, pid, _ = extract_all(model, val, device)
    sims = emb @ emb.T
    same = pid[:, None] == pid[None, :]
    iu = np.triu_indices(len(pid), k=1)
    sims, same = sims[iu], same[iu]

    print(f"{'thr':>5} {'FAR%':>7} {'FRR%':>7}   (FAR=wrong merge, FRR=missed match)")
    best = None
    for thr in np.arange(0.50, 0.95, 0.025):
        far = float((sims[~same] >= thr).mean()) * 100
        frr = float((sims[same] < thr).mean()) * 100
        print(f"{thr:5.3f} {far:7.2f} {frr:7.2f}")
        cost = far * 2 + frr   # wrong merges are worse than misses in retail
        if best is None or cost < best[1]:
            best = (thr, cost)
    print(f"\nrecommended threshold (2:1 FAR penalty): {best[0]:.3f}")
    print("set this as reid_match_threshold in edge/config.py")


if __name__ == "__main__":
    main()
