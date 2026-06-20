"""Main edge orchestrator.

Two modes:
  python -m edge.pipeline --simulate [--days 14]   # synthetic store, no deps
  python -m edge.pipeline --video path.mp4         # real CV pipeline
  python -m edge.pipeline                          # live cameras from config

Data flow per frame/sighting:
  detect -> track -> extract identity embedding -> gallery match/enroll
        -> zone assignment -> identity graph update -> alert checks
        -> analytics (heatmap, zone stats) -> publish derived events
"""

from __future__ import annotations

import argparse
import logging
import time

from edge.alerts import AlertEngine
from edge.analytics import HeatmapGrid, ZoneStats
from edge.config import load_config
from edge.events import IdentityLinkEvent, PositionEvent, SessionEvent, ZoneEvent
from edge.identity import IdentityStore
from edge.pos_adapter.base import BillingObservation, IdentityLinker, Transaction
from edge.reid.gallery import EmbeddingGallery
from edge.transport import build_publisher

log = logging.getLogger("edge.pipeline")

SESSION_GAP_SECS = 30 * 60  # sightings of same person > 30 min apart = new visit


class EdgePipeline:
    """Camera-agnostic core: feed it (embedding, zone, position, ts) tuples."""

    def __init__(self, cfg=None, publisher=None):
        self.cfg = cfg or load_config()
        self.publisher = publisher or build_publisher(self.cfg)
        self.gallery = EmbeddingGallery(
            match_threshold=self.cfg.reid_match_threshold,
            max_exemplars=self.cfg.gallery_max_exemplars,
            prune_hours=self.cfg.gallery_prune_hours,
            denylist_cooldown_days=self.cfg.denylist_cooldown_days)
        self.store = IdentityStore(
            self.cfg.sqlite_path,
            regular_min_visits=self.cfg.regular_min_visits,
            regular_min_recent=self.cfg.regular_min_recent_visits,
            recent_window_days=self.cfg.regular_recent_window_days)
        self.alerts = AlertEngine(self.store, self.publisher,
                                  churn_absent_days=self.cfg.churn_absent_days)
        self.linker = IdentityLinker(self.store,
                                     window_secs=self.cfg.pos_link_window_secs,
                                     min_confidence=self.cfg.pos_link_min_confidence)
        self.heatmap = HeatmapGrid(self.cfg.heatmap_grid,
                                   self.cfg.heatmap_decay_alpha)
        self.zone_stats = ZoneStats()
        # global_id -> {"session_id", "start", "last_ts", "zones", "billing"}
        self._sessions: dict[str, dict] = {}

    # ------------------------------------------------------------- sighting
    def process_sighting(self, embedding, zone: str, x: float, y: float,
                         ts: float, camera_id: str = "cam0") -> str:
        gid, sim, is_new = self.gallery.match_or_enroll(embedding, ts)
        if gid == "denied":
            return gid  # de-identified person: do not track

        prev = self.store.get_customer(gid)
        prev_last_seen = prev["last_seen"] if prev else None
        self.store.touch_customer(gid, ts)

        sess = self._sessions.get(gid)
        if sess is None or ts - sess["last_ts"] > SESSION_GAP_SECS:
            if sess is not None:
                self._close_session(gid, sess)
            sid = self.store.start_session(gid, ts)
            self._sessions[gid] = sess = {"session_id": sid, "start": ts,
                                          "last_ts": ts, "zones": [],
                                          "billing": False}
            self.publisher.publish(SessionEvent(global_id=gid, action="entry",
                                                session_id=sid, ts=ts))
            self.alerts.on_entry(gid, prev_last_seen, now=ts)

        sess["last_ts"] = ts
        if not sess["zones"] or sess["zones"][-1] != zone:
            sess["zones"].append(zone)
            self.publisher.publish(ZoneEvent(global_id=gid, zone=zone,
                                             action="enter", ts=ts,
                                             camera_id=camera_id))
        if zone == self.cfg.billing_zone:
            sess["billing"] = True
            self.linker.observe_billing(BillingObservation(
                global_id=gid, ts=ts, dwell_secs=30, dist_to_counter=0.2))

        self.zone_stats.record_dwell(zone, gid, 30, ts)
        self.heatmap.record(x, y)
        self.publisher.publish(PositionEvent(global_id=gid, x=x, y=y,
                                             zone=zone, ts=ts))
        self.alerts.on_session_tick(gid, sess["start"], sess["billing"], now=ts)
        return gid

    def process_transaction(self, txn: Transaction) -> None:
        linked_gid, conf = self.linker.process_transaction(txn)
        if linked_gid:
            self.publisher.publish(IdentityLinkEvent(
                global_id=linked_gid, customer_name=txn.customer_name,
                phone_hash=txn.phone_hash, confidence=conf, ts=txn.timestamp))

    # ------------------------------------------------------------- sessions
    def _close_session(self, gid: str, sess: dict) -> None:
        self.store.end_session(sess["session_id"], sess["zones"],
                               sess["billing"], ts=sess["last_ts"])
        self.publisher.publish(SessionEvent(global_id=gid, action="exit",
                                            session_id=sess["session_id"],
                                            ts=sess["last_ts"]))

    def flush_sessions(self) -> None:
        for gid, sess in list(self._sessions.items()):
            self._close_session(gid, sess)
        self._sessions.clear()

    def end_of_day(self, now: float) -> None:
        self.flush_sessions()
        self.heatmap.daily_decay()
        self.gallery.prune(now)
        self.alerts.daily_churn_scan(now)


# ---------------------------------------------------------------- simulate
def run_simulation(days: int = 14, verbose: bool = True):
    from edge.simulation import StoreSimulator

    cfg = load_config()
    cfg.transport = "noop"
    cfg.sqlite_path = ":memory:"
    pipe = EdgePipeline(cfg)
    sim = StoreSimulator()
    day0 = time.time() - days * 86400
    alerts_seen = []
    pipe.alerts.local_subscribers.append(lambda a: alerts_seen.append(a))

    # make one regular disappear after day 8 to trigger churn detection
    vanisher = sim.shoppers[0]

    for day in range(days):
        ts0 = day0 + day * 86400
        skip = {vanisher.sim_id} if day >= 9 else set()
        sightings, txns = sim.simulate_day(day, ts0, skip=skip)
        ti = 0
        for s in sightings:
            while ti < len(txns) and txns[ti].ts <= s.ts:
                t = txns[ti]
                pipe.process_transaction(Transaction(
                    timestamp=t.ts, customer_name=t.name, phone=t.phone,
                    amount=t.amount, items_category=t.category))
                ti += 1
            pipe.process_sighting(s.embedding, s.zone, s.x, s.y, s.ts)
        for t in txns[ti:]:
            pipe.process_transaction(Transaction(
                timestamp=t.ts, customer_name=t.name, phone=t.phone,
                amount=t.amount, items_category=t.category))
        pipe.end_of_day(ts0 + 86400 - 1)
        if verbose:
            print(f"day {day + 1:>2}: gallery={len(pipe.gallery):>3} "
                  f"identities, alerts so far={len(alerts_seen)}")

    if verbose:
        n_named = pipe.store.db.execute(
            "SELECT COUNT(*) FROM customers WHERE name IS NOT NULL").fetchone()[0]
        n_regular = pipe.store.db.execute(
            "SELECT COUNT(*) FROM customers WHERE is_regular=1").fetchone()[0]
        print(f"\n=== simulation summary ({days} days) ===")
        print(f"unique identities: {len(pipe.gallery)}")
        print(f"regulars detected: {n_regular}")
        print(f"identities linked to POS names: {n_named}")
        print(f"alerts fired: {len(alerts_seen)}")
        for a in alerts_seen[-5:]:
            print(f"  [{a.priority}] {a.alert_type}: {a.message}")
    return pipe, alerts_seen


# -------------------------------------------------------------------- live
def run_live(cfg, video: str | None = None):
    import cv2

    from edge.detection import PersonDetector
    from edge.reid.extractor import EmbeddingExtractor
    from edge.tracking import CameraTracker
    from edge.zones import ZoneMap

    pipe = EdgePipeline(cfg)
    detector = PersonDetector(cfg.yolo_model, cfg.det_confidence, cfg.det_iou)
    extractor = EmbeddingExtractor(cfg.reid_weights, cfg.reid_embedding_dim)
    zones = ZoneMap.from_file(cfg.zones_file)
    sources = [video] if video else cfg.cameras
    caps = {f"cam{i}": cv2.VideoCapture(s) for i, s in enumerate(sources)}
    trackers = {cid: CameraTracker(cid, cfg.track_max_age, cfg.track_n_init,
                                   cfg.track_nn_budget) for cid in caps}
    log.info("live pipeline started: %d cameras", len(caps))
    frame_i = 0
    try:
        while True:
            now = time.time()
            alive = False
            for cid, cap in caps.items():
                ok, frame = cap.read()
                if not ok:
                    continue
                alive = True
                dets = detector.detect(frame)
                tracks = trackers[cid].update(dets, frame, now)
                crops = [t.crop for t in tracks if t.crop is not None]
                embs = extractor.extract(crops)
                ei = 0
                h, w = frame.shape[:2]
                for t in tracks:
                    if t.crop is None:
                        continue
                    fx, fy = t.foot_point
                    zone = zones.get_zone(cid, (fx, fy))
                    pipe.process_sighting(embs[ei], zone, fx / w, fy / h,
                                          now, camera_id=cid)
                    ei += 1
            frame_i += 1
            if not alive:
                break
    finally:
        pipe.flush_sessions()
        for cap in caps.values():
            cap.release()


def main():
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser(description="RetailSense edge pipeline")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--video", default=None)
    args = ap.parse_args()
    if args.simulate:
        run_simulation(days=args.days)
    else:
        run_live(load_config(), video=args.video)


if __name__ == "__main__":
    main()
