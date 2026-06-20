"""CSV folder-watch POS adapter — the universal fallback.

Marg ERP, Busy, TallyPrime and Vyapar can all export sales as CSV/Excel.
Point this at the export folder; new rows since last poll become transactions.

Expected CSV columns (configurable): timestamp,name,phone,amount,category
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

from .base import POSAdapter, Transaction


class CSVWatcherAdapter(POSAdapter):
    def __init__(self, watch_dir: str = "./pos_export",
                 columns: dict | None = None):
        self.dir = Path(watch_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.columns = columns or {"timestamp": "timestamp", "name": "name",
                                   "phone": "phone", "amount": "amount",
                                   "category": "category"}
        self._seen: set[tuple] = set()

    def poll_transactions(self) -> list[Transaction]:
        out = []
        for csv_file in sorted(self.dir.glob("*.csv")):
            try:
                with open(csv_file, newline="", encoding="utf-8-sig") as f:
                    for row in csv.DictReader(f):
                        key = (csv_file.name, row.get(self.columns["timestamp"], ""),
                               row.get(self.columns["phone"], ""),
                               row.get(self.columns["amount"], ""))
                        if key in self._seen:
                            continue
                        self._seen.add(key)
                        out.append(self._to_txn(row))
            except (OSError, csv.Error):
                continue
        return [t for t in out if t is not None]

    def _to_txn(self, row: dict) -> Transaction | None:
        try:
            raw_ts = row.get(self.columns["timestamp"], "")
            try:
                ts = float(raw_ts)
            except ValueError:
                from datetime import datetime
                ts = datetime.fromisoformat(raw_ts).timestamp()
            return Transaction(
                timestamp=ts,
                customer_name=row.get(self.columns["name"], "").strip(),
                phone=row.get(self.columns["phone"], "").strip(),
                amount=float(row.get(self.columns["amount"], 0) or 0),
                items_category=row.get(self.columns["category"], "").strip(),
            )
        except (ValueError, KeyError):
            return None


class VyaparAdapter(POSAdapter):
    """Placeholder for Vyapar API integration.

    Vyapar's sync API is not publicly documented; most deployments will use
    CSVWatcherAdapter pointed at Vyapar's report-export folder. Kept as a
    named class so swapping in a real API client is a one-file change.
    """

    def __init__(self, api_key: str = ""):
        self.api_key = api_key

    def poll_transactions(self) -> list[Transaction]:
        raise NotImplementedError(
            "Vyapar API access required — use CSVWatcherAdapter meanwhile")
