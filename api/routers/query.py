"""SLM query endpoint (plan §11).

Resolution order:
  1. EDGE_SLM_URL set + reachable  -> proxy to the edge SLM box.
  2. Otherwise                     -> cloud query engine (Ollama if available,
                                       else rich per-intent rule-based answers).
Both paths give bilingual (Hindi/Hinglish/English) answers grounded in store data.
"""

from __future__ import annotations

import os

import requests as rq
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from api.auth import require_role
from api.db import get_db
from api.services.query_engine import answer_query

router = APIRouter(prefix="/api", tags=["query"])

EDGE_SLM_URL = os.environ.get("EDGE_SLM_URL", "")  # e.g. http://edge-box:8800


class QueryIn(BaseModel):
    question: str


@router.post("/query")
def query(q: QueryIn, db: Session = Depends(get_db),
          user=Depends(require_role("owner"))):
    if EDGE_SLM_URL:
        try:
            r = rq.post(f"{EDGE_SLM_URL}/query",
                        json={"question": q.question}, timeout=30)
            if r.ok:
                return r.json() | {"source": "edge-slm"}
        except rq.RequestException:
            pass
    return answer_query(db, q.question)
