"""Cross-camera identity gallery.

Design notes (see docs/DECISIONS.md #5):
- Each global identity keeps a BOUNDED EXEMPLAR SET (default K=10), not a
  running average. Matching = max cosine similarity over exemplars. This
  prevents embedding drift, which a running average suffers from.
- New exemplar replaces the most REDUNDANT existing exemplar (highest mean
  similarity to the others), keeping the set diverse (different poses,
  clothing days).
- A deny-list supports de-identification: crops matching a denied embedding
  are not enrolled as new identities during the cooling period (DECISIONS #3).
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

import numpy as np


def cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,D), b: (M,D), both L2-normalized -> (N,M)"""
    return a @ b.T


@dataclass
class GalleryEntry:
    global_id: str
    exemplars: list = field(default_factory=list)   # list[np.ndarray]
    last_seen: float = field(default_factory=time.time)
    anonymized: bool = False


class EmbeddingGallery:
    def __init__(self, match_threshold: float = 0.75, max_exemplars: int = 10,
                 prune_hours: float = 24.0, denylist_cooldown_days: float = 30.0):
        self.match_threshold = match_threshold
        self.max_exemplars = max_exemplars
        self.prune_seconds = prune_hours * 3600
        self.denylist_cooldown = denylist_cooldown_days * 86400
        self.entries: dict[str, GalleryEntry] = {}
        self.denylist: list[tuple[np.ndarray, float]] = []  # (embedding, expiry_ts)

    # ------------------------------------------------------------------ match
    def match_or_enroll(self, embedding: np.ndarray,
                        ts: float | None = None) -> tuple[str, float, bool]:
        """Returns (global_id, similarity, is_new).

        - Matches against all exemplars of all active entries.
        - If best similarity >= threshold -> existing identity (+ exemplar update)
        - Else, if embedding matches the deny-list -> returns sentinel id
          "denied" and is NOT enrolled (de-identified person re-entering).
        - Else -> enrolled as new identity.
        """
        ts = time.time() if ts is None else ts  # NOT `ts or ...`: 0 is valid
        best_id, best_sim = None, -1.0
        for gid, entry in self.entries.items():
            if entry.anonymized or not entry.exemplars:
                continue
            sims = cosine_sim_matrix(embedding[None, :], np.stack(entry.exemplars))
            s = float(sims.max())
            if s > best_sim:
                best_id, best_sim = gid, s

        if best_id is not None and best_sim >= self.match_threshold:
            self._update_exemplars(self.entries[best_id], embedding)
            self.entries[best_id].last_seen = ts
            return best_id, best_sim, False

        if self._is_denied(embedding, ts):
            return "denied", 0.0, False

        gid = str(uuid.uuid4())
        self.entries[gid] = GalleryEntry(global_id=gid, exemplars=[embedding],
                                         last_seen=ts)
        return gid, 0.0, True

    # ------------------------------------------------------ exemplar handling
    def _update_exemplars(self, entry: GalleryEntry, embedding: np.ndarray):
        if entry.anonymized:
            return  # frozen — de-identified entries never update
        if len(entry.exemplars) < self.max_exemplars:
            entry.exemplars.append(embedding)
            return
        # Replace the most redundant exemplar to preserve diversity
        stack = np.stack(entry.exemplars)
        sims = cosine_sim_matrix(stack, stack)
        np.fill_diagonal(sims, 0.0)
        redundancy = sims.mean(axis=1)
        entry.exemplars[int(np.argmax(redundancy))] = embedding

    def probe(self, embedding: np.ndarray) -> tuple[str | None, float]:
        """Match WITHOUT enrolling or updating — for compliance checks."""
        best_id, best_sim = None, -1.0
        for gid, entry in self.entries.items():
            if entry.anonymized or not entry.exemplars:
                continue
            s = float(cosine_sim_matrix(embedding[None, :],
                                        np.stack(entry.exemplars)).max())
            if s > best_sim:
                best_id, best_sim = gid, s
        if best_id is not None and best_sim >= self.match_threshold:
            return best_id, best_sim
        return None, best_sim

    # --------------------------------------------------------------- de-ID
    def deidentify(self, global_id: str, perturbation_strength: float = 0.5,
                   rng: np.random.Generator | None = None) -> bool:
        """Make this identity unmatchable. See docs/DECISIONS.md #3.

        1. Original exemplars -> deny-list (block re-enrollment)
        2. Entry's exemplars replaced by a single orthogonally-shifted vector
        3. Entry frozen (anonymized=True)
        """
        entry = self.entries.get(global_id)
        if entry is None or not entry.exemplars:
            return False
        rng = rng or np.random.default_rng()
        expiry = time.time() + self.denylist_cooldown
        for e in entry.exemplars:
            self.denylist.append((e.copy(), expiry))

        original = entry.exemplars[0]
        d = rng.standard_normal(original.shape).astype(original.dtype)
        d -= np.dot(d, original) * original          # orthogonalize
        d /= np.linalg.norm(d)
        shifted = (1 - perturbation_strength) * original + perturbation_strength * d
        # push further: ensure similarity to original is below threshold
        while float(np.dot(shifted / np.linalg.norm(shifted), original)) \
                >= self.match_threshold - 0.05:
            shifted = shifted + 0.2 * d
        shifted /= np.linalg.norm(shifted)

        entry.exemplars = [shifted]
        entry.anonymized = True
        return True

    def _is_denied(self, embedding: np.ndarray, ts: float) -> bool:
        self.denylist = [(e, exp) for e, exp in self.denylist if exp > ts]
        if not self.denylist:
            return False
        stack = np.stack([e for e, _ in self.denylist])
        return float(cosine_sim_matrix(embedding[None, :], stack).max()) \
            >= self.match_threshold

    # --------------------------------------------------------------- pruning
    def prune(self, now: float | None = None) -> int:
        """Drop entries unseen for prune_seconds (left the store). Anonymized
        entries are kept until cooldown ends (their deny-list does the work)."""
        now = time.time() if now is None else now
        stale = [g for g, e in self.entries.items()
                 if now - e.last_seen > self.prune_seconds]
        for g in stale:
            del self.entries[g]
        return len(stale)

    def __len__(self) -> int:
        return len(self.entries)
