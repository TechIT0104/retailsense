"""POS adapter layer + billing-time identity linking.

Plan §5 with a fix (DECISIONS #4): the plan only linked identity when exactly
one person stood in the billing zone. Real stores have queues. We score every
candidate and accumulate co-occurrence evidence across visits; links below
the confidence floor stay 'pending' instead of being made wrongly.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


@dataclass
class Transaction:
    timestamp: float
    customer_name: str = ""
    phone: str = ""
    amount: float = 0.0
    items_category: str = ""

    @property
    def phone_hash(self) -> str:
        return hashlib.sha256(self.phone.encode()).hexdigest() if self.phone else ""


class POSAdapter:
    """Abstract adapter — subclass per POS system (Vyapar, Marg, CSV...)."""

    def poll_transactions(self) -> list[Transaction]:
        raise NotImplementedError


@dataclass
class BillingObservation:
    """A person seen in the billing zone around some time."""
    global_id: str
    ts: float
    dwell_secs: float = 0.0
    dist_to_counter: float = 0.5   # normalized 0..1


class IdentityLinker:
    def __init__(self, identity_store, window_secs: int = 30,
                 min_confidence: float = 0.8):
        self.store = identity_store
        self.window = window_secs
        self.min_confidence = min_confidence
        self._recent_billing: list[BillingObservation] = []

    def observe_billing(self, obs: BillingObservation) -> None:
        self._recent_billing.append(obs)
        cutoff = obs.ts - 10 * self.window
        self._recent_billing = [o for o in self._recent_billing if o.ts > cutoff]

    def process_transaction(self, txn: Transaction) -> tuple[str | None, float]:
        """Returns (linked_global_id or None, confidence)."""
        if not txn.phone and not txn.customer_name:
            return None, 0.0
        candidates = [o for o in self._recent_billing
                      if abs(o.ts - txn.timestamp) <= self.window]
        if not candidates:
            return None, 0.0

        scored = sorted(((self._score(o, txn), i) for i, o in enumerate(candidates)))
        best_score, best_i = scored[-1]
        best = candidates[best_i]
        if len(candidates) == 1:
            # single candidate at billing -> high confidence (plan's happy path)
            best_score = max(best_score, 0.9)
        else:
            # multiple people queuing: never link on one observation alone;
            # confidence must accumulate across visits (DECISIONS #4)
            best_score = min(best_score, 0.7)

        phash = txn.phone_hash
        self.store.add_pending_link(best.global_id, phash,
                                    txn.customer_name, best_score)
        conf = self.store.accumulated_link_confidence(best.global_id, phash)
        if conf >= self.min_confidence:
            self.store.link_identity(best.global_id, txn.customer_name, phash)
            return best.global_id, conf
        return None, conf

    def _score(self, o: BillingObservation, txn: Transaction) -> float:
        time_score = max(0.0, 1 - abs(o.ts - txn.timestamp) / self.window)
        dwell_score = min(1.0, o.dwell_secs / 30.0)
        proximity = 1.0 - min(1.0, o.dist_to_counter)
        return 0.5 * time_score + 0.25 * dwell_score + 0.25 * proximity
