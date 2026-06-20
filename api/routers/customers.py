"""Customer endpoints incl. DPDP erasure (plan §11)."""

from __future__ import annotations

import json
import time

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from api.auth import require_role
from api.db import get_db
from api.models import AuditLog, Customer, CustomerNote, VisitSession

router = APIRouter(prefix="/api", tags=["customers"])
DAY = 86400


def _customer_dict(c: Customer) -> dict:
    return {"global_id": c.global_id, "name": c.name,
            "first_seen": c.first_seen, "last_seen": c.last_seen,
            "visit_count": c.visit_count,
            "avg_visit_gap_days": c.avg_visit_gap_days,
            "preferred_zones": json.loads(c.preferred_zones or "{}"),
            "is_regular": c.is_regular, "anonymized": c.anonymized}


@router.get("/customers/regulars")
def regulars(db: Session = Depends(get_db),
             user=Depends(require_role("worker"))):
    rows = (db.query(Customer)
            .filter(Customer.is_regular.is_(True),
                    Customer.anonymized.is_(False))
            .order_by(Customer.last_seen.desc()).all())
    return [_customer_dict(c) for c in rows]


@router.get("/customers/churned")
def churned(days: int = 3, db: Session = Depends(get_db),
            user=Depends(require_role("worker"))):
    cutoff = time.time() - days * DAY
    rows = (db.query(Customer)
            .filter(Customer.is_regular.is_(True),
                    Customer.anonymized.is_(False),
                    Customer.last_seen < cutoff).all())
    out = []
    for c in rows:
        d = _customer_dict(c)
        d["days_absent"] = round((time.time() - c.last_seen) / DAY, 1)
        # churn risk: how far past their usual gap they are
        gap = c.avg_visit_gap_days or 2.0
        d["churn_risk"] = min(1.0, round(d["days_absent"] / (3 * gap), 2))
        out.append(d)
    return sorted(out, key=lambda x: -x["churn_risk"])


@router.get("/customers/{global_id}/journey")
def journey(global_id: str, db: Session = Depends(get_db),
            user=Depends(require_role("worker"))):
    c = db.get(Customer, global_id)
    if c is None:
        raise HTTPException(404, "Unknown customer")
    sessions = (db.query(VisitSession)
                .filter(VisitSession.global_id == global_id)
                .order_by(VisitSession.entry_time.desc()).limit(100).all())
    return {"customer": _customer_dict(c),
            "sessions": [{"entry": s.entry_time, "exit": s.exit_time,
                          "zones": json.loads(s.zones_visited or "[]"),
                          "reached_billing": s.reached_billing}
                         for s in sessions]}


class NoteIn(BaseModel):
    note_text: str = Field(..., max_length=500)
    note_type: str = Field("general",
                           pattern="^(general|absence_reason|complaint|positive|product_gap)$")


@router.post("/customers/{global_id}/notes")
def add_note(global_id: str, note: NoteIn, db: Session = Depends(get_db),
             user=Depends(require_role("worker"))):
    c = db.get(Customer, global_id)
    if c is None:
        raise HTTPException(404, "Unknown customer")
    if c.anonymized:
        raise HTTPException(410, "Customer has been de-identified")
    row = CustomerNote(global_id=global_id, worker_id=user["sub"],
                       note_text=note.note_text, note_type=note.note_type)
    db.add(row)
    db.commit()
    return {"id": row.id, "created_at": row.created_at}


@router.get("/notes")
def notes_feed(days: int = 7, note_type: str = "", db: Session = Depends(get_db),
               user=Depends(require_role("worker"))):
    q = db.query(CustomerNote).filter(
        CustomerNote.created_at >= time.time() - days * DAY)
    if note_type:
        q = q.filter(CustomerNote.note_type == note_type)
    return [{"id": n.id, "global_id": n.global_id, "worker_id": n.worker_id,
             "note_text": n.note_text, "note_type": n.note_type,
             "created_at": n.created_at}
            for n in q.order_by(CustomerNote.created_at.desc()).limit(200)]


@router.post("/admin/customers/{global_id}/forget")
def forget(global_id: str, db: Session = Depends(get_db),
           user=Depends(require_role("admin"))):
    """DPDP Act right-to-erasure. Cloud-side PII purge + audit; the edge
    device picks up the de-ID command on next sync and runs the gallery
    de-identification (edge/reid/deidentify.py)."""
    c = db.get(Customer, global_id)
    if c is None:
        raise HTTPException(404, "Unknown customer")
    c.name = None
    c.phone_hash = None
    c.anonymized = True
    c.is_regular = False
    db.query(CustomerNote).filter(
        CustomerNote.global_id == global_id).delete()
    db.query(VisitSession).filter(
        VisitSession.global_id == global_id).update(
        {VisitSession.session_value: None})
    db.add(AuditLog(action="DEIDENTIFY", subject_id=global_id,
                    detail=f"operator={user['sub']} via API"))
    db.commit()
    return {"status": "forgotten", "global_id": global_id,
            "note": "Edge gallery de-identification queued for next sync."}


@router.get("/admin/audit")
def audit(db: Session = Depends(get_db), user=Depends(require_role("admin"))):
    return [{"id": a.id, "action": a.action, "subject_id": a.subject_id,
             "detail": a.detail, "ts": a.ts}
            for a in db.query(AuditLog).order_by(AuditLog.ts.desc()).limit(200)]
