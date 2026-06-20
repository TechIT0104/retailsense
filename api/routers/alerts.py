"""Alert endpoints + WebSocket real-time stream (plan §11)."""

from __future__ import annotations

import asyncio
import time

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session

from api.auth import decode_token, require_role
from api.db import SessionLocal, get_db
from api.models import AlertLog

router = APIRouter(tags=["alerts"])


class AlertHub:
    """In-process pub/sub: MQTT consumer / API writes -> WebSocket clients."""

    def __init__(self):
        self.connections: dict[str, list[WebSocket]] = {}

    async def connect(self, worker_id: str, ws: WebSocket):
        await ws.accept()
        self.connections.setdefault(worker_id, []).append(ws)

    def disconnect(self, worker_id: str, ws: WebSocket):
        conns = self.connections.get(worker_id, [])
        if ws in conns:
            conns.remove(ws)

    async def broadcast(self, alert: dict):
        for conns in self.connections.values():
            for ws in list(conns):
                try:
                    await ws.send_json(alert)
                except Exception:
                    pass


hub = AlertHub()


@router.get("/api/alerts/active")
def active_alerts(minutes: int = 60, db: Session = Depends(get_db),
                  user=Depends(require_role("worker"))):
    cutoff = time.time() - minutes * 60
    rows = (db.query(AlertLog).filter(AlertLog.ts >= cutoff,
                                      AlertLog.acknowledged_by.is_(None))
            .order_by(AlertLog.ts.desc()).all())
    return [{"id": a.id, "alert_type": a.alert_type, "message": a.message,
             "priority": a.priority, "suggested_action": a.suggested_action,
             "customer_global_id": a.customer_global_id, "ts": a.ts}
            for a in rows]


@router.post("/api/alerts/{alert_id}/ack")
def acknowledge(alert_id: int, db: Session = Depends(get_db),
                user=Depends(require_role("worker"))):
    a = db.get(AlertLog, alert_id)
    if a is not None:
        a.acknowledged_by = user["sub"]
        db.commit()
    return {"ok": True}


@router.websocket("/ws/alerts/{worker_id}")
async def alerts_ws(ws: WebSocket, worker_id: str, token: str = ""):
    # token passed as query param: /ws/alerts/w1?token=...
    try:
        decode_token(token)
    except Exception:
        await ws.close(code=4401)
        return
    await hub.connect(worker_id, ws)
    last_seen_id = _max_alert_id()
    try:
        while True:
            # poll DB for new alerts (MQTT consumer writes them); also keeps
            # the connection alive. 1s poll keeps end-to-end latency < 3s.
            await asyncio.sleep(1.0)
            new_alerts, last_seen_id = _alerts_after(last_seen_id)
            for a in new_alerts:
                await ws.send_json(a)
    except WebSocketDisconnect:
        hub.disconnect(worker_id, ws)


def _max_alert_id() -> int:
    db = SessionLocal()
    try:
        row = db.query(AlertLog.id).order_by(AlertLog.id.desc()).first()
        return row[0] if row else 0
    finally:
        db.close()


def _alerts_after(last_id: int):
    db = SessionLocal()
    try:
        rows = (db.query(AlertLog).filter(AlertLog.id > last_id)
                .order_by(AlertLog.id).all())
        out = [{"id": a.id, "alert_type": a.alert_type, "message": a.message,
                "priority": a.priority,
                "suggested_action": a.suggested_action, "ts": a.ts}
               for a in rows]
        return out, (rows[-1].id if rows else last_id)
    finally:
        db.close()
