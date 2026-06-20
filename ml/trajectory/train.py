"""Train the trajectory transformer — three-stage curriculum.

Stage A — social-dynamics pretraining on Stanford Drone Dataset:
  python -m ml.trajectory.train --source sdd --sdd-root ml/datasets/data/sdd \
      --epochs 20 --out weights/trajectory_sdd.pt
Stage B — layout-calibrated synthetic journeys (GPT-generated, 50k):
  python -m ml.trajectory.journey_gpt train && python -m ml.trajectory.journey_gpt generate ...
  python -m ml.trajectory.train --source gpt \
      --gpt-file ml/datasets/data/synthetic_journeys.npz \
      --init-from weights/trajectory_sdd.pt --out weights/trajectory_syn.pt
Stage C — real-data fine-tuning (after 3-4 weeks of live operation):
  python -m ml.trajectory.train --source db --db-url $DATABASE_URL \
      --init-from weights/trajectory_syn.pt --lr 2e-4 --out weights/trajectory.pt

Quick smoke run (no datasets): --source synthetic (random-waypoint heuristic).

Metrics: ADE (avg displacement error), FDE (final displacement error) —
the standard trajectory-prediction numbers to quote.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from ml.trajectory.data import TrajectoryDataset, from_position_samples
from ml.trajectory.model import TrajectoryTransformer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "sdd", "gpt", "db"],
                    default="synthetic")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--db-url", default="")
    ap.add_argument("--sdd-root", default="ml/datasets/data/sdd")
    ap.add_argument("--gpt-file", default="ml/datasets/data/synthetic_journeys.npz")
    ap.add_argument("--init-from", default="",
                    help="warm-start from a previous stage's weights")
    ap.add_argument("--out", default="weights/trajectory.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.source == "sdd":
        from ml.trajectory.sdd import load_sdd
        trajs = load_sdd(args.sdd_root)
    elif args.source == "gpt":
        import numpy as np
        data = np.load(args.gpt_file)
        trajs = [data[k] for k in data.files]
        print(f"loaded {len(trajs)} GPT-generated trajectories")
    elif args.source == "db":
        trajs = from_position_samples(args.db_url)
    else:
        trajs = None  # heuristic synthetic
    ds = TrajectoryDataset(trajs)
    print(f"{len(ds)} training windows (source={args.source})")
    n_val = max(1, len(ds) // 10)
    train_ds, val_ds = random_split(ds, [len(ds) - n_val, n_val])
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch)

    model = TrajectoryTransformer().to(device)
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location=device))
        print(f"warm-started from {args.init_from}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    mse = nn.MSELoss()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        tl = 0.0
        for f, z, y in train_dl:
            f, z, y = f.to(device), z.to(device), y.to(device)
            pred = model(f, z)
            loss = mse(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += float(loss)
        model.eval()
        ade = fde = n = 0.0
        with torch.no_grad():
            for f, z, y in val_dl:
                pred = model(f.to(device), z.to(device)).cpu()
                d = torch.hypot(pred[..., 0] - y[..., 0],
                                pred[..., 1] - y[..., 1])
                ade += float(d.mean()) * len(y)
                fde += float(d[:, -1].mean()) * len(y)
                n += len(y)
        print(f"epoch {epoch + 1}/{args.epochs} loss={tl / len(train_dl):.4f} "
              f"ADE={ade / n:.4f} FDE={fde / n:.4f} (store-units)")
    torch.save(model.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
