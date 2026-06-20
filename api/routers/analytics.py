"""Analytics endpoints (plan §11)."""

from __future__ import annotations

import json
import time

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from api.auth import require_role
from api.db import get_db
from api.models import PositionSample, VisitSession, ZoneAnalytics

router = APIRouter(prefix="/api/analytics", tags=["analytics"])

DAY = 86400


def _day_bounds(date: str | None) -> tuple[float, float]:
    if date in (None, "", "today"):
        start = time.time() // DAY * DAY
    else:
        from datetime import datetime
        start = datetime.fromisoformat(date).timestamp()
    return start, start + DAY


@router.get("/summary")
def summary(date: str = "today", db: Session = Depends(get_db),
            user=Depends(require_role("worker"))):
    start, end = _day_bounds(date)
    q = db.query(VisitSession).filter(VisitSession.entry_time >= start,
                                      VisitSession.entry_time < end)
    sessions = q.all()
    prev = db.query(VisitSession).filter(
        VisitSession.entry_time >= start - DAY,
        VisitSession.entry_time < start).count()
    billed = sum(1 for s in sessions if s.reached_billing)
    return {
        "date": date,
        "visitors": len(sessions),
        "visitors_yesterday": prev,
        "reached_billing": billed,
        "conversion_pct": round(100 * billed / len(sessions), 1) if sessions else 0,
    }


@router.get("/zones")
def zones(from_ts: float = 0, to_ts: float = 0, db: Session = Depends(get_db),
          user=Depends(require_role("worker"))):
    to_ts = to_ts or time.time()
    from_ts = from_ts or to_ts - 7 * DAY
    rows = (db.query(ZoneAnalytics.zone_name,
                     func.sum(ZoneAnalytics.visitor_count),
                     func.sum(ZoneAnalytics.unique_visitors),
                     func.avg(ZoneAnalytics.avg_dwell_secs))
            .filter(ZoneAnalytics.bucket_start.between(from_ts, to_ts))
            .group_by(ZoneAnalytics.zone_name).all())
    if rows:
        return [{"zone": r[0], "visits": int(r[1] or 0),
                 "unique_visitors": int(r[2] or 0),
                 "avg_dwell_secs": round(float(r[3] or 0), 1)} for r in rows]
    # fall back to position samples if zone_analytics not synced yet
    rows = (db.query(PositionSample.zone,
                     func.count(PositionSample.id),
                     func.count(func.distinct(PositionSample.global_id)))
            .filter(PositionSample.ts.between(from_ts, to_ts))
            .group_by(PositionSample.zone).all())
    return [{"zone": r[0] or "aisle", "visits": int(r[1]),
             "unique_visitors": int(r[2]), "avg_dwell_secs": None}
            for r in rows]


@router.get("/heatmap")
def heatmap(date: str = "today", grid: int = 50,
            db: Session = Depends(get_db),
            user=Depends(require_role("worker"))):
    start, end = _day_bounds(date)
    cells = [[0.0] * grid for _ in range(grid)]
    for p in db.query(PositionSample).filter(
            PositionSample.ts >= start, PositionSample.ts < end):
        i = min(grid - 1, max(0, int(p.y * grid)))
        j = min(grid - 1, max(0, int(p.x * grid)))
        cells[i][j] += 1
    m = max((v for row in cells for v in row), default=0)
    if m > 0:
        cells = [[round(v / m, 4) for v in row] for row in cells]
    return {"grid": grid, "cells": cells}


@router.get("/conversion")
def conversion(from_ts: float = 0, to_ts: float = 0,
               db: Session = Depends(get_db),
               user=Depends(require_role("owner"))):
    to_ts = to_ts or time.time()
    from_ts = from_ts or to_ts - 7 * DAY
    out = []
    day = from_ts // DAY * DAY
    while day < to_ts:
        sessions = db.query(VisitSession).filter(
            VisitSession.entry_time >= day,
            VisitSession.entry_time < day + DAY).all()
        billed = sum(1 for s in sessions if s.reached_billing)
        out.append({"day": day, "visitors": len(sessions), "billed": billed,
                    "conversion_pct": round(100 * billed / len(sessions), 1)
                    if sessions else 0})
        day += DAY
    return out


@router.get("/journeys/{global_id}")
def journeys(global_id: str, db: Session = Depends(get_db),
             user=Depends(require_role("worker"))):
    sessions = (db.query(VisitSession)
                .filter(VisitSession.global_id == global_id)
                .order_by(VisitSession.entry_time.desc()).limit(50).all())
    return [{"session_id": s.session_id, "entry": s.entry_time,
             "exit": s.exit_time, "zones": json.loads(s.zones_visited or "[]"),
             "reached_billing": s.reached_billing} for s in sessions]
