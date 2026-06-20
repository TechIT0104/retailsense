"""Per-zone analytics in 15-minute buckets (plan §9)."""

from __future__ import annotations

import time
from collections import defaultdict

BUCKET_SECS = 15 * 60


class ZoneStats:
    def __init__(self):
        # bucket_start -> zone -> {"visitors": set, "dwell": [secs...]}
        self._buckets: dict[int, dict] = defaultdict(
            lambda: defaultdict(lambda: {"visitors": set(), "dwell": []}))

    @staticmethod
    def bucket_of(ts: float) -> int:
        return int(ts // BUCKET_SECS) * BUCKET_SECS

    def record_dwell(self, zone: str, global_id: str, dwell_secs: float,
                     ts: float | None = None) -> None:
        b = self.bucket_of(ts or time.time())
        cell = self._buckets[b][zone]
        cell["visitors"].add(global_id)
        cell["dwell"].append(dwell_secs)

    def summary(self, since_ts: float = 0) -> list[dict]:
        out = []
        for bucket, zones in sorted(self._buckets.items()):
            if bucket < since_ts:
                continue
            for zone, cell in zones.items():
                dwell = cell["dwell"]
                out.append({
                    "bucket_start": bucket,
                    "zone_name": zone,
                    "unique_visitors": len(cell["visitors"]),
                    "visitor_count": len(dwell),
                    "avg_dwell_secs": sum(dwell) / len(dwell) if dwell else 0.0,
                })
        return out
