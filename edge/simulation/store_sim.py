"""Synthetic store simulator (not in original plan — see DECISIONS #2).

Generates "shoppers" with PERSISTENT latent identities. Each shopper has a
fixed identity vector (body shape proxy) plus a per-visit clothing vector.
The simulated "embedding extractor" returns identity + small clothing noise —
so the re-ID gallery, identity graph, alerts, analytics, POS linking and SLM
layers can all be exercised end-to-end without cameras or a GPU.

Time is accelerated: 1 sim-day passes in `secs_per_day` wall seconds (or runs
instantly in batch mode for tests).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import numpy as np

ZONES = ["entrance", "dairy", "snacks", "household", "produce", "billing"]

# simple zone centroids on a unit store map
ZONE_POS = {
    "entrance": (0.5, 0.95), "dairy": (0.15, 0.3), "snacks": (0.5, 0.3),
    "household": (0.85, 0.3), "produce": (0.15, 0.7), "billing": (0.8, 0.85),
}


@dataclass
class SimShopper:
    name: str
    phone: str
    identity_vec: np.ndarray          # latent body-shape vector
    visit_prob: float                 # probability of visiting on a given day
    preferred_zones: list
    purchase_prob: float = 0.8
    global_id: str | None = None      # filled by the pipeline
    sim_id: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass
class SimSighting:
    sim_id: str
    embedding: np.ndarray
    zone: str
    x: float
    y: float
    ts: float
    camera_id: str = "cam0"


@dataclass
class SimTransaction:
    ts: float
    name: str
    phone: str
    amount: float
    category: str


class StoreSimulator:
    def __init__(self, n_regulars: int = 8, n_casuals: int = 30,
                 embedding_dim: int = 256, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.dim = embedding_dim
        self.shoppers: list[SimShopper] = []
        names = ["Subhas Sharma", "Meena Gupta", "Ravi Verma", "Anita Singh",
                 "Karan Mehta", "Pooja Iyer", "Amit Patel", "Sunita Rao",
                 "Vikas Yadav", "Neha Joshi"]
        for i in range(n_regulars):
            self.shoppers.append(self._make_shopper(
                name=names[i % len(names)],
                phone=f"98{self.rng.integers(10**7, 10**8)}",
                visit_prob=0.8))
        for i in range(n_casuals):
            self.shoppers.append(self._make_shopper(
                name="", phone="", visit_prob=0.08))

    def _make_shopper(self, name: str, phone: str,
                      visit_prob: float) -> SimShopper:
        v = self.rng.standard_normal(self.dim).astype(np.float32)
        v /= np.linalg.norm(v)
        prefs = list(self.rng.choice(
            ["dairy", "snacks", "household", "produce"], size=2, replace=False))
        return SimShopper(name=name, phone=phone, identity_vec=v,
                          visit_prob=visit_prob, preferred_zones=prefs)

    def observed_embedding(self, shopper: SimShopper, day: int) -> np.ndarray:
        """Identity vector + per-day clothing noise + per-sighting jitter.

        Clothing noise is shared within a day (same outfit) and changes across
        days — mirrors the cloth-changing scenario the re-ID model targets.
        """
        day_rng = np.random.default_rng(hash((shopper.sim_id, day)) % 2**32)
        clothing = day_rng.standard_normal(self.dim).astype(np.float32)
        clothing *= 0.45 / np.linalg.norm(clothing)   # outfit: 45% of identity norm
        jitter = self.rng.standard_normal(self.dim).astype(np.float32)
        jitter *= 0.15 / np.linalg.norm(jitter)       # pose/blur: 15%
        e = shopper.identity_vec + clothing + jitter
        return e / np.linalg.norm(e)

    def simulate_day(self, day: int, day_start_ts: float,
                     skip: set | None = None
                     ) -> tuple[list[SimSighting], list[SimTransaction]]:
        """Generate one day of sightings + POS transactions."""
        sightings: list[SimSighting] = []
        txns: list[SimTransaction] = []
        skip = skip or set()
        for s in self.shoppers:
            if s.sim_id in skip or self.rng.random() > s.visit_prob:
                continue
            t = day_start_ts + float(self.rng.uniform(0, 8 * 3600))
            path = (["entrance"] + s.preferred_zones
                    + (["billing"] if self.rng.random() < s.purchase_prob else []))
            for zone in path:
                x, y = ZONE_POS[zone]
                x += float(self.rng.normal(0, 0.03))
                y += float(self.rng.normal(0, 0.03))
                dwell = float(self.rng.uniform(20, 120))
                sightings.append(SimSighting(
                    sim_id=s.sim_id, zone=zone, x=x, y=y, ts=t,
                    embedding=self.observed_embedding(s, day)))
                if zone == "billing" and s.name:
                    txns.append(SimTransaction(
                        ts=t + dwell * 0.8, name=s.name, phone=s.phone,
                        amount=float(self.rng.uniform(50, 900)),
                        category=s.preferred_zones[0]))
                t += dwell
        sightings.sort(key=lambda x: x.ts)
        return sightings, txns
