"""Seed users + demo data so the dashboard isn't empty on first run.

Usage: python -m api.seed [--demo-days 14]
Creates: admin/admin123, owner/owner123, worker1/worker123 (CHANGE IN PROD).
With --demo-days N, also runs the store simulator and ingests its events.
"""

from __future__ import annotations

import argparse

from api.auth import hash_password
from api.db import Base, SessionLocal, engine
from api.models import Worker


def seed_users():
    db = SessionLocal()
    try:
        for wid, name, role, pw in [
                ("admin", "Admin", "admin", "admin123"),
                ("owner", "Store Owner", "owner", "owner123"),
                ("worker1", "Floor Worker 1", "worker", "worker123")]:
            if db.get(Worker, wid) is None:
                db.add(Worker(id=wid, name=name, role=role,
                              password_hash=hash_password(pw)))
        db.commit()
        print("users: admin/admin123, owner/owner123, worker1/worker123")
    finally:
        db.close()


def seed_demo(days: int):
    """Run the edge simulation and pipe its events into the cloud handler —
    exactly the path real MQTT events take."""
    import json

    from api.services.consumer import handle_event
    from edge.pipeline import run_simulation

    pipe, _alerts = run_simulation(days=days, verbose=False)
    n = 0
    for ev in pipe.publisher.events:
        handle_event(json.loads(ev.to_json()))
        n += 1
    print(f"ingested {n} simulated events into cloud DB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-days", type=int, default=0)
    args = ap.parse_args()
    Base.metadata.create_all(engine)
    seed_users()
    if args.demo_days:
        seed_demo(args.demo_days)


if __name__ == "__main__":
    main()
