"""Real-time worker alert engine (plan §6).

Conditions implemented:
  1. REGULAR_CUSTOMER_RETURN — regular enters after >= N days absent
  2. BROWSE_NO_PURCHASE     — regular browsing > 15 min, not reached billing

Alerts are deduplicated per customer per session and published both to the
cloud transport (for logging) and to the local WebSocket hub for <3s delivery.
"""

from __future__ import annotations

import time

from edge.events import AlertEvent


class AlertEngine:
    def __init__(self, identity_store, publisher=None,
                 churn_absent_days: float = 2.0,
                 browse_minutes_threshold: float = 15.0):
        self.store = identity_store
        self.publisher = publisher
        self.churn_absent_days = churn_absent_days
        self.browse_threshold = browse_minutes_threshold
        self._alerted_this_session: set[tuple] = set()
        self.local_subscribers: list = []   # callables(alert_dict)

    # ------------------------------------------------------------- triggers
    def on_entry(self, global_id: str, previous_last_seen: float | None,
                 now: float | None = None) -> AlertEvent | None:
        """Call when a session starts. previous_last_seen = last_seen BEFORE
        this entry was recorded."""
        now = now or time.time()
        key = ("return", global_id, int(now // 3600))
        if key in self._alerted_this_session:
            return None
        c = self.store.get_customer(global_id)
        if not c or not c["is_regular"] or previous_last_seen is None:
            return None
        days_absent = (now - previous_last_seen) / 86400
        if days_absent < self.churn_absent_days:
            return None

        name = c["name"] or f"Regular Customer #{global_id[-4:]}"
        zones = self.store.top_zones(global_id)
        alert = AlertEvent(
            alert_type="REGULAR_CUSTOMER_RETURN",
            message=(f"{name} entering — regular customer, absent "
                     f"{days_absent:.0f} days."
                     + (f" Usually visits: {', '.join(zones)}." if zones else "")),
            priority="HIGH" if days_absent > 5 else "MEDIUM",
            customer_global_id=global_id,
            suggested_action="Greet personally, ask if everything is okay.",
        )
        self._emit(alert, key)
        return alert

    def on_session_tick(self, global_id: str, session_start: float,
                        reached_billing: bool,
                        now: float | None = None) -> AlertEvent | None:
        now = now or time.time()
        minutes = (now - session_start) / 60
        key = ("browse", global_id, int(session_start))
        if key in self._alerted_this_session or reached_billing:
            return None
        c = self.store.get_customer(global_id)
        if not c or not c["is_regular"] or minutes <= self.browse_threshold:
            return None
        name = c["name"] or "Regular customer"
        zones = self.store.top_zones(global_id, k=1)
        alert = AlertEvent(
            alert_type="BROWSE_NO_PURCHASE",
            message=(f"{name} browsing {minutes:.0f} min without heading to "
                     f"billing."
                     + (f" Usually buys from {zones[0]}." if zones else "")),
            priority="MEDIUM",
            customer_global_id=global_id,
            suggested_action="Check if they need help finding something.",
        )
        self._emit(alert, key)
        return alert

    def daily_churn_scan(self, now: float | None = None) -> list[AlertEvent]:
        """Run once daily: regulars absent too long -> churn-risk alerts."""
        alerts = []
        for c in self.store.churned_regulars(self.churn_absent_days, now):
            if c["churn_alert_sent"]:
                continue
            name = c["name"] or f"Regular Customer #{c['global_id'][-4:]}"
            days = ((now or time.time()) - c["last_seen"]) / 86400
            alert = AlertEvent(
                alert_type="CHURN_RISK",
                message=f"{name} has not visited for {days:.0f} days "
                        f"(usual gap: {c['avg_visit_gap_days'] or '?'} days).",
                priority="MEDIUM",
                customer_global_id=c["global_id"],
                suggested_action="Ask workers if anyone knows a reason; "
                                 "consider a courtesy call if phone known.",
            )
            self.store.db.execute(
                "UPDATE customers SET churn_alert_sent=1 WHERE global_id=?",
                (c["global_id"],))
            self.store.db.commit()
            self._emit(alert, ("churn", c["global_id"]))
            alerts.append(alert)
        return alerts

    # ---------------------------------------------------------------- emit
    def _emit(self, alert: AlertEvent, dedup_key: tuple) -> None:
        self._alerted_this_session.add(dedup_key)
        if self.publisher is not None:
            self.publisher.publish(alert)
        for cb in self.local_subscribers:
            try:
                cb(alert)
            except Exception:
                pass
