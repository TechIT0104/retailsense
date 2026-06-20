"""Cloud-side natural-language query engine for /api/query.

The rich edge pipeline (edge/slm/query_pipeline.py) only runs when a separate
edge box is reachable via EDGE_SLM_URL. For the common case — someone running
just the cloud API — this engine gives the same quality answers straight from
the cloud database: bilingual (Hindi/Hinglish/English) intent detection, real
context from SQLAlchemy, an Ollama-generated answer when available, and a rich
rule-based answer (per intent) when it is not.

Mirrors the edge pipeline's intents so behaviour is consistent across both.
"""

from __future__ import annotations

import json
import time

from sqlalchemy import func
from sqlalchemy.orm import Session

from api.models import Customer, CustomerNote, VisitSession, ZoneAnalytics
from edge.slm.client import SLMClient
from edge.slm.prompts import QUERY_TEMPLATE

DAY = 86400

# Bilingual keywords — kept in sync with edge/slm/query_pipeline.py
INTENT_KEYWORDS = {
    "footfall": ["kitne log", "how many", "aaye", "visitors", "footfall",
                 "kharida", "conversion", "bought", "sale", "billing"],
    "zones": ["section", "zone", "ignore", "dwell", "area", "konsa", "aisle",
              "shelf", "popular"],
    "regulars": ["regular", "nahi aaye", "absent", "churn", "missing",
                 "stopped coming", "loyal", "wapas"],
    "notes": ["notes", "complaint", "workers", "feedback", "shikayat", "staff"],
}


def classify_intent(query: str) -> str:
    q = query.lower()
    scores = {intent: sum(1 for kw in kws if kw in q)
              for intent, kws in INTENT_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "footfall"


def fetch_context(db: Session, intent: str) -> dict:
    now = time.time()
    day_start = now // DAY * DAY
    ctx: dict = {}

    if intent in ("footfall", "zones"):
        today = db.query(VisitSession).filter(
            VisitSession.entry_time >= day_start).all()
        yest = db.query(VisitSession).filter(
            VisitSession.entry_time >= day_start - DAY,
            VisitSession.entry_time < day_start).all()
        billed = sum(1 for s in today if s.reached_billing)
        ctx["visitors_today"] = len(today)
        ctx["visitors_yesterday"] = len(yest)
        ctx["billing_visitors_today"] = billed
        ctx["conversion_pct"] = round(100 * billed / len(today), 1) if today else 0

    if intent == "zones":
        rows = (db.query(ZoneAnalytics.zone_name,
                         func.sum(ZoneAnalytics.unique_visitors),
                         func.avg(ZoneAnalytics.avg_dwell_secs))
                .filter(ZoneAnalytics.bucket_start >= now - 7 * DAY)
                .group_by(ZoneAnalytics.zone_name)
                .order_by(func.sum(ZoneAnalytics.unique_visitors).desc()).all())
        zones = [{"zone": r[0], "unique_visitors": int(r[1] or 0),
                  "avg_dwell_secs": round(float(r[2] or 0), 1)} for r in rows]
        ctx["zones_last7d"] = zones
        if zones:
            ctx["most_visited_zone"] = zones[0]["zone"]
            ctx["least_visited_zone"] = zones[-1]["zone"]

    if intent == "regulars":
        churned = (db.query(Customer)
                   .filter(Customer.is_regular.is_(True),
                           Customer.anonymized.is_(False),
                           Customer.last_seen < now - 3 * DAY).all())
        noted = []
        for c in churned:
            notes = (db.query(CustomerNote)
                     .filter(CustomerNote.global_id == c.global_id,
                             CustomerNote.created_at >= now - 14 * DAY).all())
            noted.append({
                "name": c.name or f"#{c.global_id[-4:]}",
                "days_absent": round((now - c.last_seen) / DAY, 1),
                "notes": [n.note_text for n in notes],
            })
        noted.sort(key=lambda x: -x["days_absent"])
        ctx["churned_regulars"] = noted
        ctx["total_regulars"] = db.query(Customer).filter(
            Customer.is_regular.is_(True)).count()

    if intent == "notes":
        rows = (db.query(CustomerNote)
                .filter(CustomerNote.created_at >= now - 7 * DAY)
                .order_by(CustomerNote.created_at.desc()).limit(50).all())
        ctx["notes_this_week"] = [
            {"type": n.note_type, "text": n.note_text} for n in rows]

    return ctx


def rule_based_answer(intent: str, ctx: dict) -> str:
    if intent == "regulars":
        churned = ctx.get("churned_regulars", [])
        total = ctx.get("total_regulars", 0)
        if not churned:
            return f"All {total} regulars are up to date — none overdue right now."
        lines = [f"{len(churned)} of {total} regulars are absent 3+ days:"]
        for c in churned[:8]:
            reason = f" (note: {c['notes'][0]})" if c["notes"] else ""
            lines.append(f"- {c['name']}: {c['days_absent']} days{reason}")
        lines.append("Tip: a quick call or WhatsApp offer often wins them back.")
        return "\n".join(lines)

    if intent == "notes":
        notes = ctx.get("notes_this_week", [])
        if not notes:
            return "No worker notes in the last 7 days."
        by_type: dict[str, int] = {}
        for n in notes:
            by_type[n["type"]] = by_type.get(n["type"], 0) + 1
        breakdown = ", ".join(f"{v} {k}" for k, v in by_type.items())
        recent = "; ".join(n["text"] for n in notes[:3])
        return f"{len(notes)} notes this week ({breakdown}). Recent: {recent}."

    if intent == "zones":
        zones = ctx.get("zones_last7d", [])
        if not zones:
            return "No zone activity recorded yet."
        top = ctx.get("most_visited_zone", "?")
        low = ctx.get("least_visited_zone", "?")
        busiest = max(zones, key=lambda z: z["avg_dwell_secs"])
        return (f"Most visited section: {top}; least visited: {low}. "
                f"Longest dwell is in '{busiest['zone']}' "
                f"(~{busiest['avg_dwell_secs']:.0f}s avg). "
                f"Consider moving promotions toward the {low} section.")

    # footfall (default)
    v = ctx.get("visitors_today", 0)
    y = ctx.get("visitors_yesterday", 0)
    b = ctx.get("billing_visitors_today", 0)
    conv = ctx.get("conversion_pct", 0)
    trend = ""
    if y:
        diff = round(100 * (v - y) / y)
        trend = f" ({'+' if diff >= 0 else ''}{diff}% vs yesterday's {y})"
    return (f"Today: {v} visitors{trend}, {b} reached billing "
            f"({conv}% conversion).")


def answer_query(db: Session, question: str, slm: SLMClient | None = None) -> dict:
    """Classify -> fetch cloud context -> SLM answer (if available) or rule-based."""
    intent = classify_intent(question)
    ctx = fetch_context(db, intent)
    slm = slm or SLMClient()

    text, source = None, "rule-based"
    if slm.available():
        text = slm.generate(QUERY_TEMPLATE.format(
            context=json.dumps(ctx, indent=1, default=str), query=question))
        if text:
            source = "slm"
    if not text:
        text = rule_based_answer(intent, ctx)
    return {"answer": text, "intent": intent, "source": source, "context": ctx}
