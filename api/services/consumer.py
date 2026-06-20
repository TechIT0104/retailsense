"""MQTT consumer: ingests edge events into the cloud DB.

Runs as a background thread inside the API process (single-store scale);
split into its own service when multi-store (the handler is process-agnostic).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time

from api.db import SessionLocal
from api.models import (AlertLog, AuditLog, Customer, PositionSample,
                        VisitSession)

log = logging.getLogger(__name__)


def handle_event(payload: dict) -> None:
    et = payload.get("event_type")
    db = SessionLocal()
    try:
        if et == "session":
            _handle_session(db, payload)
        elif et == "position":
            db.add(PositionSample(global_id=payload["global_id"],
                                  x=payload["x"], y=payload["y"],
                                  zone=payload.get("zone", ""),
                                  ts=payload["ts"]))
        elif et == "identity_link":
            c = _get_or_create_customer(db, payload["global_id"], payload["ts"])
            c.name = payload["customer_name"]
            c.phone_hash = payload["phone_hash"]
        elif et == "alert":
            db.add(AlertLog(alert_type=payload["alert_type"],
                            message=payload["message"],
                            priority=payload["priority"],
                            customer_global_id=payload.get("customer_global_id"),
                            suggested_action=payload.get("suggested_action", ""),
                            ts=payload["ts"]))
        elif et == "audit":
            db.add(AuditLog(action=payload["action"],
                            subject_id=payload["subject_global_id"],
                            detail=payload.get("detail", ""), ts=payload["ts"]))
        db.commit()
    except Exception:
        db.rollback()
        log.exception("failed to ingest event %s", et)
    finally:
        db.close()


def _get_or_create_customer(db, gid: str, ts: float) -> Customer:
    c = db.get(Customer, gid)
    if c is None:
        c = Customer(global_id=gid, first_seen=ts, last_seen=ts)
        db.add(c)
    return c


def _handle_session(db, p: dict) -> None:
    c = _get_or_create_customer(db, p["global_id"], p["ts"])
    c.last_seen = max(c.last_seen or 0, p["ts"])
    if p["action"] == "entry":
        c.visit_count = (c.visit_count or 0) + 1
        db.add(VisitSession(session_id=p["session_id"],
                            global_id=p["global_id"], entry_time=p["ts"]))
        # mirror the edge's regular-customer rule (plan §5)
        if not c.is_regular and c.visit_count >= 5:
            recent = db.query(VisitSession).filter(
                VisitSession.global_id == p["global_id"],
                VisitSession.entry_time >= p["ts"] - 14 * 86400).count()
            if recent >= 4:
                c.is_regular = True
                times = [s.entry_time for s in db.query(VisitSession)
                         .filter(VisitSession.global_id == p["global_id"])
                         .order_by(VisitSession.entry_time).all()]
                gaps = [(b - a) / 86400 for a, b in zip(times, times[1:])]
                if gaps:
                    c.avg_visit_gap_days = sum(gaps) / len(gaps)
    else:
        s = db.get(VisitSession, p["session_id"])
        if s is not None:
            s.exit_time = p["ts"]


def start_mqtt_consumer() -> threading.Thread | None:
    host = os.environ.get("MQTT_HOST", "")
    if not host:
        log.info("MQTT_HOST not set — consumer disabled")
        return None
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        log.warning("paho-mqtt not installed — consumer disabled")
        return None

    def on_message(client, userdata, msg):
        try:
            handle_event(json.loads(msg.payload))
        except json.JSONDecodeError:
            log.warning("bad payload on %s", msg.topic)

    def run():
        client = mqtt.Client(client_id="retailsense-cloud-consumer")
        client.on_message = on_message
        while True:
            try:
                client.connect(host, int(os.environ.get("MQTT_PORT", 1883)))
                client.subscribe("retailsense/#", qos=1)
                client.loop_forever()
            except Exception as e:
                log.warning("MQTT consumer reconnect in 10s: %s", e)
                time.sleep(10)

    t = threading.Thread(target=run, daemon=True, name="mqtt-consumer")
    t.start()
    return t
