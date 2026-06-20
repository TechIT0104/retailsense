"""Worker auth + performance endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from api.auth import (create_token, hash_password, require_role,
                      verify_password)
from api.db import get_db
from api.models import AlertLog, CustomerNote, Worker

router = APIRouter(prefix="/api", tags=["workers"])


class LoginIn(BaseModel):
    worker_id: str
    password: str


@router.post("/auth/login")
def login(body: LoginIn, db: Session = Depends(get_db)):
    w = db.get(Worker, body.worker_id)
    if w is None or not verify_password(body.password, w.password_hash):
        raise HTTPException(401, "Bad credentials")
    return {"token": create_token(w.id, w.role), "role": w.role, "name": w.name}


class RegisterIn(BaseModel):
    worker_id: str
    name: str
    password: str
    role: str = "worker"


@router.post("/workers/register")
def register(body: RegisterIn, db: Session = Depends(get_db),
             user=Depends(require_role("admin"))):
    if db.get(Worker, body.worker_id) is not None:
        raise HTTPException(409, "Worker exists")
    db.add(Worker(id=body.worker_id, name=body.name, role=body.role,
                  password_hash=hash_password(body.password)))
    db.commit()
    return {"ok": True}


@router.get("/workers/{worker_id}/performance")
def performance(worker_id: str, db: Session = Depends(get_db),
                user=Depends(require_role("owner"))):
    acks = db.query(AlertLog).filter(
        AlertLog.acknowledged_by == worker_id).count()
    notes = db.query(CustomerNote).filter(
        CustomerNote.worker_id == worker_id).count()
    return {"worker_id": worker_id, "alerts_acknowledged": acks,
            "notes_logged": notes}
