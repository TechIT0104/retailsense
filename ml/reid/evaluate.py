"""PRCC cloth-changing evaluation: Rank-1 / Rank-5 / mAP.

Protocol: camera C images (different clothes) as QUERY, cameras A+B as
GALLERY. Also reports same-clothes protocol (B vs A) for the ablation gap
the plan asks for (§16).

IMPORTANT — two distinct numbers, never conflate them (DECISIONS #11):
  ZERO-SHOT / cross-domain: trained on MSMT17→DeepChange(+COCAS), PRCC fully
    held out. Scientifically cleaner; expect substantially LOWER Rank-1 than
    published PRCC results. Report as "cross-domain Rank-1".
  IN-DOMAIN: additionally fine-tuned on PRCC's train split. Comparable to
    papers' ~85% numbers and to the plan's >70% target.
Report BOTH; say which is which in interviews.

Usage: python -m ml.reid.evaluate --data ml/datasets/data/prcc \
           --weights weights/reid_cmied.pt
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from edge.reid.model import DisentangledReID
from ml.reid.dataset import PRCCDataset


@torch.no_grad()
def extract_all(model, dataset, device, batch_size=128):
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=4)
    embs, pids, cams = [], [], []
    for imgs, p, _, cam in loader:
        embs.append(model.extract(imgs.to(device)).cpu().numpy())
        pids.extend(p.tolist())
        cams.extend(cam)
    return np.concatenate(embs), np.array(pids), np.array(cams)


def evaluate(q_emb, q_pid, g_emb, g_pid):
    sims = q_emb @ g_emb.T
    ranks = np.zeros(len(q_pid))
    aps = []
    for i in range(len(q_pid)):
        order = np.argsort(-sims[i])
        matches = (g_pid[order] == q_pid[i]).astype(int)
        if matches.sum() == 0:
            continue
        first = np.argmax(matches)
        ranks[i] = first
        precision = np.cumsum(matches) / (np.arange(len(matches)) + 1)
        aps.append((precision * matches).sum() / matches.sum())
    return {"rank1": float((ranks == 0).mean()),
            "rank5": float((ranks < 5).mean()),
            "mAP": float(np.mean(aps))}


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

    test = PRCCDataset(args.data, "test")
    emb, pid, cam = extract_all(model, test, device)

    cc = evaluate(emb[cam == "C"], pid[cam == "C"],
                  emb[(cam == "A") | (cam == "B")],
                  pid[(cam == "A") | (cam == "B")])
    sc = evaluate(emb[cam == "B"], pid[cam == "B"],
                  emb[cam == "A"], pid[cam == "A"])
    print(f"CLOTH-CHANGING (C vs A+B): rank1={cc['rank1']:.3f} "
          f"rank5={cc['rank5']:.3f} mAP={cc['mAP']:.3f}")
    print(f"SAME-CLOTHES   (B vs A):   rank1={sc['rank1']:.3f} "
          f"rank5={sc['rank5']:.3f} mAP={sc['mAP']:.3f}")
    print("\nTarget (plan §16): cloth-changing rank1 > 0.70")


if __name__ == "__main__":
    main()
