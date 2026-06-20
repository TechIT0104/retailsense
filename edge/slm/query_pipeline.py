"""Owner NL query pipeline (plan §8).

Flow: classify intent -> fetch relevant analytics as JSON -> SLM answers
grounded in that context. If the SLM is unavailable, a rule-based formatter
answers the common intents directly (English only) so the feature degrades
instead of dying.
"""

from __future__ import annotations

import json
import time

from .client import SLMClient
from .prompts import DAILY_INSIGHT_TEMPLATE, QUERY_TEMPLATE, WEEKLY_NOTES_TEMPLATE

INTENT_KEYWORDS = {
    "footfall": ["kitne log", "how many", "aaye", "visitors", "footfall",
                 "kharida", "conversion", "bought"],
    "zones": ["section", "zone", "ignore", "dwell", "area", "konsa"],
    "regulars": ["regular", "nahi aaye", "absent", "churn", "missing",
                 "stopped coming"],
    "notes": ["notes", "complaint", "workers", "feedback", "shikayat"],
}


class QueryPipeline:
    def __init__(self, identity_store, zone_stats, slm: SLMClient | None = None):
        self.store = identity_store
        self.zone_stats = zone_stats
        self.slm = slm or SLMClient()

    # ----------------------------------------------------------- public API
    def answer(self, query: str) -> dict:
        intent = self._classify(query)
        context = self._fetch_context(intent)
        ctx_json = json.dumps(context, indent=1, default=str)

        text = self.slm.generate(QUERY_TEMPLATE.format(context=ctx_json,
                                                       query=query))
        if text is None:
            text = self._rule_based_answer(intent, context)
            source = "fallback"
        else:
            source = "slm"
        return {"answer": text, "intent": intent, "source": source,
                "context": context}

    def weekly_notes_summary(self) -> str:
        notes = self.store.notes_since(days=7)
        if not notes:
            return "No worker notes this week."
        listing = "\n".join(f"- [{n['note_type']}] {n['note_text']}"
                            for n in notes)
        text = self.slm.generate(WEEKLY_NOTES_TEMPLATE.format(
            n=len(notes), notes=listing))
        if text is None:
            by_type: dict[str, int] = {}
            for n in notes:
                by_type[n["note_type"]] = by_type.get(n["note_type"], 0) + 1
            text = (f"{len(notes)} notes this week: "
                    + ", ".join(f"{v} {k}" for k, v in by_type.items())
                    + ". (SLM offline — install Ollama for full summary.)")
        return text

    def daily_insight(self) -> str:
        context = self._fetch_context("footfall") | self._fetch_context("zones")
        text = self.slm.generate(DAILY_INSIGHT_TEMPLATE.format(
            context=json.dumps(context, default=str)))
        return text or self._rule_based_answer("footfall", context)

    # ------------------------------------------------------------ internals
    def _classify(self, query: str) -> str:
        q = query.lower()
        scores = {intent: sum(1 for kw in kws if kw in q)
                  for intent, kws in INTENT_KEYWORDS.items()}
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else "footfall"

    def _fetch_context(self, intent: str) -> dict:
        now = time.time()
        day_start = now - 24 * 3600
        ctx: dict = {}
        if intent in ("footfall", "zones"):
            rows = self.zone_stats.summary(since_ts=day_start)
            ctx["zones_today"] = rows
            entrances = {r["zone_name"]: r for r in rows}
            ctx["visitors_today"] = sum(
                r["unique_visitors"] for r in rows
                if r["zone_name"] == "entrance") or \
                max((r["unique_visitors"] for r in rows), default=0)
            ctx["billing_visitors_today"] = sum(
                r["unique_visitors"] for r in rows
                if r["zone_name"] == "billing")
            _ = entrances
        if intent == "regulars":
            churned = self.store.churned_regulars(absent_days=3, now=now)
            noted = []
            for c in churned:
                notes = [n for n in self.store.notes_since(days=14)
                         if n["global_id"] == c["global_id"]]
                noted.append({
                    "name": c["name"] or f"#{c['global_id'][-4:]}",
                    "days_absent": round((now - c["last_seen"]) / 86400, 1),
                    "notes": [n["note_text"] for n in notes],
                })
            ctx["churned_regulars"] = noted
            ctx["total_regulars"] = self.store.db.execute(
                "SELECT COUNT(*) FROM customers WHERE is_regular=1"
            ).fetchone()[0]
        if intent == "notes":
            ctx["notes_this_week"] = self.store.notes_since(days=7)
        return ctx

    def _rule_based_answer(self, intent: str, ctx: dict) -> str:
        if intent == "regulars":
            churned = ctx.get("churned_regulars", [])
            if not churned:
                return "No regular customers are overdue right now."
            lines = [f"{len(churned)} regulars absent 3+ days:"]
            for c in churned:
                reason = f" (note: {c['notes'][0]})" if c["notes"] else ""
                lines.append(f"- {c['name']}: {c['days_absent']} days{reason}")
            return "\n".join(lines)
        if intent == "notes":
            notes = ctx.get("notes_this_week", [])
            return f"{len(notes)} worker notes in the last 7 days."
        v = ctx.get("visitors_today", 0)
        b = ctx.get("billing_visitors_today", 0)
        conv = f" — {100 * b / v:.0f}% conversion" if v else ""
        return f"Today: {v} visitors, {b} reached billing{conv}."
