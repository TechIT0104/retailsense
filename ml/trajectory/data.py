"""Trajectory training data: from the live system's position_samples table,
or synthetic (random-waypoint shoppers) until real data accumulates."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.utils.data import Dataset

OBS_LEN = 8
HORIZON = 12
ZONES = ["aisle", "entrance", "dairy", "snacks", "household", "produce",
         "billing", "exit"]
ZONE_IDX = {z: i for i, z in enumerate(ZONES)}


def synthetic_trajectories(n_agents: int = 2000, seed: int = 0) -> list[np.ndarray]:
    """Random-waypoint walks between zone anchors on the unit square."""
    rng = np.random.default_rng(seed)
    anchors = np.array([[0.5, 0.5], [0.5, 0.95], [0.15, 0.3], [0.5, 0.3],
                        [0.85, 0.3], [0.15, 0.7], [0.8, 0.85], [0.5, 0.98]])
    trajs = []
    for _ in range(n_agents):
        n_way = rng.integers(3, 6)
        way = anchors[rng.choice(len(anchors), n_way, replace=False)]
        pts = [way[0] + rng.normal(0, 0.02, 2)]
        for w in way[1:]:
            steps = rng.integers(5, 12)
            for s in range(steps):
                target = w + rng.normal(0, 0.02, 2)
                pts.append(pts[-1] + (target - pts[-1]) / (steps - s)
                           + rng.normal(0, 0.008, 2))
        trajs.append(np.clip(np.array(pts), 0, 1))
    return trajs


def nearest_zone(p: np.ndarray) -> int:
    anchors = {"entrance": (0.5, 0.95), "dairy": (0.15, 0.3),
               "snacks": (0.5, 0.3), "household": (0.85, 0.3),
               "produce": (0.15, 0.7), "billing": (0.8, 0.85)}
    best, bd = "aisle", 0.15
    for z, (ax, ay) in anchors.items():
        d = math.hypot(p[0] - ax, p[1] - ay)
        if d < bd:
            best, bd = z, d
    return ZONE_IDX[best]


class TrajectoryDataset(Dataset):
    """Windows of (OBS_LEN obs -> HORIZON future) with 2-nearest-neighbor
    context sampled from co-occurring trajectories."""

    def __init__(self, trajs: list[np.ndarray] | None = None, seed: int = 0):
        trajs = trajs or synthetic_trajectories()
        rng = np.random.default_rng(seed)
        self.samples = []
        for ti, tr in enumerate(trajs):
            if len(tr) < OBS_LEN + HORIZON:
                continue
            others = [trajs[j] for j in
                      rng.choice(len(trajs), min(4, len(trajs)), replace=False)
                      if j != ti]
            for start in range(0, len(tr) - OBS_LEN - HORIZON, 4):
                obs = tr[start:start + OBS_LEN]
                fut = tr[start + OBS_LEN:start + OBS_LEN + HORIZON]
                feats = np.zeros((OBS_LEN, 8), dtype=np.float32)
                zone_ids = np.zeros(OBS_LEN, dtype=np.int64)
                for t in range(OBS_LEN):
                    p = obs[t]
                    nbrs = sorted(
                        (o[min(start + t, len(o) - 1)] for o in others),
                        key=lambda q: np.hypot(*(q - p)))[:2]
                    while len(nbrs) < 2:
                        nbrs.append(p)
                    tod = (start + t) / 1000.0
                    feats[t] = [p[0], p[1],
                                nbrs[0][0] - p[0], nbrs[0][1] - p[1],
                                nbrs[1][0] - p[0], nbrs[1][1] - p[1],
                                math.sin(2 * math.pi * tod),
                                math.cos(2 * math.pi * tod)]
                    zone_ids[t] = nearest_zone(p)
                self.samples.append((feats, zone_ids,
                                     fut.astype(np.float32)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        f, z, y = self.samples[i]
        return torch.from_numpy(f), torch.from_numpy(z), torch.from_numpy(y)


def from_position_samples(db_url: str) -> list[np.ndarray]:
    """Build trajectories from the cloud position_samples table (real data)."""
    import sqlalchemy as sa
    eng = sa.create_engine(db_url)
    with eng.connect() as conn:
        rows = conn.execute(sa.text(
            "SELECT global_id, x, y, ts FROM position_samples ORDER BY global_id, ts"
        )).fetchall()
    trajs, cur, cur_gid, last_ts = [], [], None, 0
    for gid, x, y, ts in rows:
        if gid != cur_gid or ts - last_ts > 120:
            if len(cur) >= OBS_LEN + HORIZON:
                trajs.append(np.array(cur))
            cur, cur_gid = [], gid
        cur.append([x, y])
        last_ts = ts
    if len(cur) >= OBS_LEN + HORIZON:
        trajs.append(np.array(cur))
    return trajs
