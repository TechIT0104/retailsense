"""Customer identity graph — edge-local SQLite store (WAL mode).

Holds: customers, visit sessions, worker notes, audit log.
Synced to cloud hourly by edge/sync.py (idempotent UPSERTs on UUID keys).
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from datetime import datetime, timedelta

from edge.events import AuditEvent

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    global_id           TEXT PRIMARY KEY,
    name                TEXT,
    phone_hash          TEXT,
    first_seen          REAL,
    last_seen           REAL,
    visit_count         INTEGER DEFAULT 0,
    avg_visit_gap_days  REAL,
    preferred_zones     TEXT DEFAULT '{}',
    is_regular          INTEGER DEFAULT 0,
    churn_alert_sent    INTEGER DEFAULT 0,
    anonymized          INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS visit_sessions (
    session_id      TEXT PRIMARY KEY,
    global_id       TEXT,
    entry_time      REAL,
    exit_time       REAL,
    zones_visited   TEXT DEFAULT '[]',
    reached_billing INTEGER DEFAULT 0,
    session_value   REAL
);
CREATE TABLE IF NOT EXISTS customer_notes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    global_id   TEXT,
    worker_id   TEXT,
    note_text   TEXT,
    note_type   TEXT DEFAULT 'general',
    created_at  REAL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    action      TEXT,
    subject_id  TEXT,
    detail      TEXT,
    ts          REAL
);
CREATE TABLE IF NOT EXISTS pending_links (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    global_id   TEXT,
    phone_hash  TEXT,
    name        TEXT,
    confidence  REAL,
    ts          REAL
);
CREATE INDEX IF NOT EXISTS idx_sessions_gid ON visit_sessions(global_id);
CREATE INDEX IF NOT EXISTS idx_notes_gid ON customer_notes(global_id);
"""


class IdentityStore:
    def __init__(self, db_path: str = "./retailsense_edge.db",
                 regular_min_visits: int = 5, regular_min_recent: int = 4,
                 recent_window_days: int = 14):
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.regular_min_visits = regular_min_visits
        self.regular_min_recent = regular_min_recent
        self.recent_window_days = recent_window_days

    # ------------------------------------------------------------- customers
    def touch_customer(self, global_id: str, ts: float | None = None) -> None:
        """Record a sighting; creates the customer row if new."""
        ts = ts or time.time()
        self.db.execute(
            """INSERT INTO customers (global_id, first_seen, last_seen, visit_count)
               VALUES (?, ?, ?, 0)
               ON CONFLICT(global_id) DO UPDATE SET last_seen=excluded.last_seen""",
            (global_id, ts, ts))
        self.db.commit()

    def start_session(self, global_id: str, ts: float | None = None) -> str:
        ts = ts or time.time()
        sid = str(uuid.uuid4())
        self.db.execute(
            "INSERT INTO visit_sessions (session_id, global_id, entry_time) VALUES (?,?,?)",
            (sid, global_id, ts))
        self.db.execute(
            "UPDATE customers SET visit_count = visit_count + 1 WHERE global_id=?",
            (global_id,))
        self.db.commit()
        self._update_regular_status(global_id, ts)
        return sid

    def end_session(self, session_id: str, zones_visited: list,
                    reached_billing: bool, ts: float | None = None) -> None:
        self.db.execute(
            """UPDATE visit_sessions SET exit_time=?, zones_visited=?,
               reached_billing=? WHERE session_id=?""",
            (ts or time.time(), json.dumps(zones_visited),
             int(reached_billing), session_id))
        self.db.commit()

    def get_customer(self, global_id: str) -> dict | None:
        row = self.db.execute(
            "SELECT * FROM customers WHERE global_id=?", (global_id,)).fetchone()
        if row is None:
            return None
        cols = [d[0] for d in self.db.execute(
            "SELECT * FROM customers LIMIT 0").description]
        return dict(zip(cols, row))

    def link_identity(self, global_id: str, name: str, phone_hash: str) -> None:
        self.db.execute(
            "UPDATE customers SET name=?, phone_hash=? WHERE global_id=?",
            (name, phone_hash, global_id))
        self.db.commit()

    # ------------------------------------------------------ regular / churn
    def _update_regular_status(self, global_id: str, now: float) -> None:
        c = self.get_customer(global_id)
        if c is None or c["visit_count"] < self.regular_min_visits:
            return
        window_start = now - self.recent_window_days * 86400
        recent = self.db.execute(
            """SELECT entry_time FROM visit_sessions
               WHERE global_id=? AND entry_time>=? ORDER BY entry_time""",
            (global_id, window_start)).fetchall()
        if len(recent) >= self.regular_min_recent:
            times = [r[0] for r in recent]
            gaps = [(b - a) / 86400 for a, b in zip(times, times[1:])]
            avg_gap = sum(gaps) / len(gaps) if gaps else None
            self.db.execute(
                "UPDATE customers SET is_regular=1, avg_visit_gap_days=? WHERE global_id=?",
                (avg_gap, global_id))
            self.db.commit()

    def churned_regulars(self, absent_days: float = 3,
                         now: float | None = None) -> list[dict]:
        now = now or time.time()
        cutoff = now - absent_days * 86400
        rows = self.db.execute(
            """SELECT global_id FROM customers
               WHERE is_regular=1 AND anonymized=0 AND last_seen < ?""",
            (cutoff,)).fetchall()
        return [self.get_customer(r[0]) for r in rows]

    def top_zones(self, global_id: str, k: int = 3) -> list[str]:
        rows = self.db.execute(
            "SELECT zones_visited FROM visit_sessions WHERE global_id=?",
            (global_id,)).fetchall()
        counts: dict[str, int] = {}
        for (zv,) in rows:
            for z in json.loads(zv or "[]"):
                name = z["zone"] if isinstance(z, dict) else z
                counts[name] = counts.get(name, 0) + 1
        return sorted(counts, key=counts.get, reverse=True)[:k]

    # ----------------------------------------------------------------- notes
    def add_note(self, global_id: str, worker_id: str, text: str,
                 note_type: str = "general") -> int:
        cur = self.db.execute(
            """INSERT INTO customer_notes (global_id, worker_id, note_text,
               note_type, created_at) VALUES (?,?,?,?,?)""",
            (global_id, worker_id, text, note_type, time.time()))
        self.db.commit()
        return cur.lastrowid

    def notes_since(self, days: float = 7) -> list[dict]:
        cutoff = time.time() - days * 86400
        rows = self.db.execute(
            """SELECT global_id, worker_id, note_text, note_type, created_at
               FROM customer_notes WHERE created_at>=? ORDER BY created_at""",
            (cutoff,)).fetchall()
        return [dict(zip(["global_id", "worker_id", "note_text",
                          "note_type", "created_at"], r)) for r in rows]

    # ------------------------------------------------------- privacy / audit
    def purge_pii(self, global_id: str) -> bool:
        c = self.get_customer(global_id)
        if c is None:
            return False
        self.db.execute(
            """UPDATE customers SET name=NULL, phone_hash=NULL, anonymized=1,
               is_regular=0 WHERE global_id=?""", (global_id,))
        self.db.execute("DELETE FROM customer_notes WHERE global_id=?",
                        (global_id,))
        self.db.execute(
            "UPDATE visit_sessions SET session_value=NULL WHERE global_id=?",
            (global_id,))
        self.db.commit()
        return True

    def log_audit(self, event: AuditEvent) -> None:
        self.db.execute(
            "INSERT INTO audit_log (action, subject_id, detail, ts) VALUES (?,?,?,?)",
            (event.action, event.subject_global_id, event.detail, event.ts))
        self.db.commit()

    # -------------------------------------------------------- pending links
    def add_pending_link(self, global_id: str, phone_hash: str, name: str,
                         confidence: float) -> None:
        self.db.execute(
            """INSERT INTO pending_links (global_id, phone_hash, name,
               confidence, ts) VALUES (?,?,?,?,?)""",
            (global_id, phone_hash, name, confidence, time.time()))
        self.db.commit()

    def accumulated_link_confidence(self, global_id: str,
                                    phone_hash: str) -> float:
        """Co-occurrence evidence across distinct days (DECISIONS #4)."""
        rows = self.db.execute(
            """SELECT confidence, ts FROM pending_links
               WHERE global_id=? AND phone_hash=?""",
            (global_id, phone_hash)).fetchall()
        days = {datetime.fromtimestamp(ts).date() for _, ts in rows}
        if not rows:
            return 0.0
        base = max(c for c, _ in rows)
        return min(1.0, base + 0.15 * (len(days) - 1))
