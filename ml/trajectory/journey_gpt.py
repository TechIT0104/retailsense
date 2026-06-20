"""GPT-architecture synthetic customer journey generator.

Implements the approach of "Generating In-store Customer Journeys from
Scratch with GPT Architectures" (2024, arXiv:2407.11081): a small
decoder-only transformer trained autoregressively on tokenized shopping
journeys, then sampled to produce unlimited layout-calibrated synthetic
journeys.

Tokenization (per the paper's discrete-event framing):
  journey := BOS, (zone_token, dwell_bucket_token)*, EOS
  zone vocabulary comes from YOUR store layout (edge/zones config or the
  default 6-zone demo layout), dwell times bucketed into 8 bins.

Training data: real journeys from the live system's visit_sessions table —
or, before launch, bootstrap journeys from edge/simulation. The point of the
GPT is to LEARN the joint distribution (zone order x dwell) and generalize
beyond the bootstrap heuristics, and to be re-trained on real data later
with zero code changes.

Pipeline:
  python -m ml.trajectory.journey_gpt train --epochs 30 --out weights/journey_gpt.pt
  python -m ml.trajectory.journey_gpt generate --weights weights/journey_gpt.pt \
      --n 50000 --out ml/datasets/data/synthetic_journeys.npz
Then train the trajectory transformer on it:
  python -m ml.trajectory.train --source gpt --gpt-file ml/datasets/data/synthetic_journeys.npz
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- tokenizer
DWELL_BUCKETS = [15, 30, 60, 120, 240, 480, 960]  # seconds; 8th bucket = >960


class JourneyTokenizer:
    def __init__(self, zones: list[str]):
        self.zones = list(zones)
        self.BOS, self.EOS, self.PAD = 0, 1, 2
        self._zone_base = 3
        self._dwell_base = 3 + len(self.zones)
        self.vocab_size = self._dwell_base + len(DWELL_BUCKETS) + 1

    def dwell_bucket(self, secs: float) -> int:
        for i, b in enumerate(DWELL_BUCKETS):
            if secs <= b:
                return i
        return len(DWELL_BUCKETS)

    def bucket_to_secs(self, bucket: int, rng) -> float:
        lo = 0 if bucket == 0 else DWELL_BUCKETS[bucket - 1]
        hi = DWELL_BUCKETS[bucket] if bucket < len(DWELL_BUCKETS) else 1500
        return float(rng.uniform(lo, hi))

    def encode(self, journey: list[tuple[str, float]]) -> list[int]:
        toks = [self.BOS]
        for zone, dwell in journey:
            if zone not in self.zones:
                continue
            toks.append(self._zone_base + self.zones.index(zone))
            toks.append(self._dwell_base + self.dwell_bucket(dwell))
        toks.append(self.EOS)
        return toks

    def decode(self, toks: list[int], rng) -> list[tuple[str, float]]:
        out, i = [], 0
        toks = [t for t in toks if t not in (self.BOS, self.EOS, self.PAD)]
        while i + 1 < len(toks):
            z, d = toks[i], toks[i + 1]
            if (self._zone_base <= z < self._dwell_base
                    and d >= self._dwell_base):
                out.append((self.zones[z - self._zone_base],
                            self.bucket_to_secs(d - self._dwell_base, rng)))
                i += 2
            else:
                i += 1
        return out


# ------------------------------------------------------------------- model
def build_model(vocab_size: int, d_model: int = 128, nhead: int = 4,
                num_layers: int = 4, max_len: int = 64):
    import torch
    import torch.nn as nn

    class JourneyGPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(vocab_size, d_model)
            self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d_model, nhead, dim_feedforward=4 * d_model,
                batch_first=True, dropout=0.1)
            self.blocks = nn.TransformerEncoder(layer, num_layers)
            self.head = nn.Linear(d_model, vocab_size)
            self.max_len = max_len

        def forward(self, x):  # x: (B, T) token ids
            T = x.size(1)
            mask = torch.triu(torch.full((T, T), float("-inf"),
                                         device=x.device), diagonal=1)
            h = self.tok(x) + self.pos[:, :T]
            h = self.blocks(h, mask=mask)
            return self.head(h)

        @torch.no_grad()
        def sample(self, bos: int, eos: int, temperature: float = 1.0,
                   device="cpu"):
            x = torch.tensor([[bos]], device=device)
            for _ in range(self.max_len - 1):
                logits = self.forward(x)[0, -1] / temperature
                nxt = torch.multinomial(torch.softmax(logits, -1), 1)
                x = torch.cat([x, nxt[None]], dim=1)
                if int(nxt) == eos:
                    break
            return x[0].tolist()

    return JourneyGPT()


# ---------------------------------------------------------- journey sources
def bootstrap_journeys(n_days: int = 60) -> tuple[list, list[str]]:
    """Bootstrap training journeys from the store simulator (pre-launch)."""
    from edge.simulation import StoreSimulator
    sim = StoreSimulator()
    journeys, t0 = [], 0.0
    for day in range(n_days):
        sightings, _ = sim.simulate_day(day, t0 + day * 86400)
        per_person: dict[str, list] = {}
        for s in sightings:
            per_person.setdefault(s.sim_id, []).append((s.zone, 60.0))
        journeys.extend(per_person.values())
    from edge.simulation.store_sim import ZONES
    return journeys, ZONES


def journeys_from_db(db_url: str) -> tuple[list, list[str]]:
    """Real journeys from cloud visit_sessions (zones_visited JSON)."""
    import json

    import sqlalchemy as sa
    eng = sa.create_engine(db_url)
    journeys, zones = [], set()
    with eng.connect() as conn:
        for (zv,) in conn.execute(sa.text(
                "SELECT zones_visited FROM visit_sessions")):
            seq = json.loads(zv or "[]")
            j = [(z if isinstance(z, str) else z.get("zone", "aisle"), 60.0)
                 for z in seq]
            if len(j) >= 2:
                journeys.append(j)
                zones.update(z for z, _ in j)
    return journeys, sorted(zones)


# ------------------------------------------------- journey -> (x,y) coords
def journeys_to_trajectories(journeys: list[list[tuple[str, float]]],
                             zone_anchors: dict[str, tuple],
                             step_secs: float = 5.0,
                             seed: int = 0) -> list[np.ndarray]:
    """Interpolate zone-dwell journeys into coordinate paths for the
    trajectory transformer (waypoints + noise, dwell = lingering)."""
    rng = np.random.default_rng(seed)
    trajs = []
    for j in journeys:
        pts = []
        prev = None
        for zone, dwell in j:
            anchor = np.array(zone_anchors.get(zone, (0.5, 0.5)))
            target = anchor + rng.normal(0, 0.03, 2)
            if prev is not None:
                n_walk = max(2, int(np.hypot(*(target - prev)) / 0.04))
                for s in range(n_walk):
                    pts.append(prev + (target - prev) * (s + 1) / n_walk
                               + rng.normal(0, 0.008, 2))
            n_dwell = max(1, int(dwell / step_secs / 4))
            for _ in range(n_dwell):
                pts.append(target + rng.normal(0, 0.012, 2))
            prev = target
        if len(pts) >= 20:
            trajs.append(np.clip(np.array(pts, dtype=np.float32), 0, 1))
    return trajs


# --------------------------------------------------------------------- cli
def cmd_train(args):
    import torch
    import torch.nn as nn

    if args.db_url:
        journeys, zones = journeys_from_db(args.db_url)
    else:
        journeys, zones = bootstrap_journeys()
    print(f"{len(journeys)} journeys, zones={zones}")
    tok = JourneyTokenizer(zones)
    encoded = [tok.encode(j) for j in journeys]
    max_len = min(64, max(len(e) for e in encoded))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(tok.vocab_size, max_len=max_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    ce = nn.CrossEntropyLoss(ignore_index=tok.PAD)

    def batches(bs=64):
        idx = np.random.permutation(len(encoded))
        for i in range(0, len(idx), bs):
            chunk = [encoded[k][:max_len] for k in idx[i:i + bs]]
            T = max(len(c) for c in chunk)
            x = np.full((len(chunk), T), tok.PAD, dtype=np.int64)
            for r, c in enumerate(chunk):
                x[r, :len(c)] = c
            yield torch.from_numpy(x).to(device)

    for epoch in range(args.epochs):
        total = n = 0
        for x in batches():
            logits = model(x[:, :-1])
            loss = ce(logits.reshape(-1, tok.vocab_size), x[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
            n += 1
        print(f"epoch {epoch + 1}/{args.epochs} ppl={math.exp(total / n):.2f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "zones": zones,
                "max_len": max_len}, args.out)
    print(f"saved {args.out}")


def cmd_generate(args):
    import torch

    ckpt = torch.load(args.weights, map_location="cpu")
    tok = JourneyTokenizer(ckpt["zones"])
    model = build_model(tok.vocab_size, max_len=ckpt["max_len"])
    model.load_state_dict(ckpt["state"])
    model.eval()

    rng = np.random.default_rng(0)
    journeys = []
    for i in range(args.n):
        toks = model.sample(tok.BOS, tok.EOS, temperature=args.temperature)
        j = tok.decode(toks, rng)
        if len(j) >= 2:
            journeys.append(j)
        if (i + 1) % 5000 == 0:
            print(f"{i + 1}/{args.n} sampled ({len(journeys)} valid)")

    from edge.simulation.store_sim import ZONE_POS
    trajs = journeys_to_trajectories(journeys, ZONE_POS)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out,
                        **{f"t{i}": t for i, t in enumerate(trajs)})
    print(f"wrote {len(trajs)} coordinate trajectories -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--db-url", default="",
                   help="train on REAL journeys from cloud DB (preferred "
                        "once available); default: simulator bootstrap")
    t.add_argument("--out", default="weights/journey_gpt.pt")
    g = sub.add_parser("generate")
    g.add_argument("--weights", required=True)
    g.add_argument("--n", type=int, default=50000)
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--out", default="ml/datasets/data/synthetic_journeys.npz")
    args = ap.parse_args()
    {"train": cmd_train, "generate": cmd_generate}[args.cmd](args)


if __name__ == "__main__":
    main()
