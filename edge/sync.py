"""Hourly edge -> cloud sync of the identity graph (DECISIONS #6).

Real-time events stream via MQTT (edge/transport). This module handles the
SLOW path: full customer-table reconciliation, so the cloud recovers even if
events were lost. Idempotent: UPSERT on UUID keys.

Run: python -m edge.sync --once   (or wire into a scheduler / systemd timer)
"""

from __future__ import annotations

import argparse
import json
import time

from edge.config import load_config
from edge.identity import IdentityStore


def sync_customers(store: IdentityStore, publisher) -> int:
    """Publish a snapshot of every customer row as a 'customer_sync' event.
    The cloud consumer treats these as UPSERTs."""
    from edge.events import BaseEvent
    from dataclasses import dataclass, field

    @dataclass
    class CustomerSyncEvent(BaseEvent):
        event_type: str = "customer_sync"
        customer: dict = field(default_factory=dict)

    rows = store.db.execute("SELECT * FROM customers").fetchall()
    cols = [d[0] for d in store.db.execute(
        "SELECT * FROM customers LIMIT 0").description]
    n = 0
    for r in rows:
        publisher.publish(CustomerSyncEvent(customer=dict(zip(cols, r))))
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval-secs", type=int, default=3600)
    args = ap.parse_args()

    cfg = load_config()
    from edge.transport import build_publisher
    store = IdentityStore(cfg.sqlite_path)
    publisher = build_publisher(cfg)
    while True:
        n = sync_customers(store, publisher)
        print(f"synced {n} customers")
        if args.once:
            break
        time.sleep(args.interval_secs)


if __name__ == "__main__":
    main()
