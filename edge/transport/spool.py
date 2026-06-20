"""Disk spool: durable buffer for events when the broker is unreachable.

Append-only JSONL file; drain() reads + truncates atomically enough for a
single-process edge device. Power-cut safe (fsync on append).
"""

from __future__ import annotations

import json
import os
from pathlib import Path


class DiskSpool:
    def __init__(self, directory: str = "./spool"):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file = self.dir / "events.jsonl"

    def append(self, topic: str, payload: str) -> None:
        with open(self.file, "a") as f:
            f.write(json.dumps({"topic": topic, "payload": payload}) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def drain(self) -> list[tuple[str, str]]:
        if not self.file.exists():
            return []
        out = []
        with open(self.file) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rec = json.loads(line)
                        out.append((rec["topic"], rec["payload"]))
                    except json.JSONDecodeError:
                        continue
        self.file.unlink()
        return out

    def __len__(self) -> int:
        if not self.file.exists():
            return 0
        return sum(1 for _ in open(self.file))
