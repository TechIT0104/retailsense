"""Event schemas shared between edge and cloud.

Only DERIVED data — never raw frames, never embeddings — crosses to the cloud.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field


def _now() -> float:
    return time.time()


@dataclass
class BaseEvent:
    event_type: str = ""
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    store_id: str = "store-001"
    ts: float = field(default_factory=_now)

    def to_json(self) -> str:
        return json.dumps(asdict(self))


@dataclass
class ZoneEvent(BaseEvent):
    """Customer entered/left a zone."""
    event_type: str = "zone"
    global_id: str = ""
    zone: str = ""
    action: str = "enter"        # enter | exit
    dwell_secs: float = 0.0
    camera_id: str = ""


@dataclass
class SessionEvent(BaseEvent):
    """Customer entered or exited the store."""
    event_type: str = "session"
    global_id: str = ""
    action: str = "entry"        # entry | exit
    session_id: str = ""


@dataclass
class PositionEvent(BaseEvent):
    """Down-sampled position (1 Hz) for heatmaps / trajectory training."""
    event_type: str = "position"
    global_id: str = ""
    x: float = 0.0               # store-map coordinates, 0..1 normalized
    y: float = 0.0
    zone: str = ""


@dataclass
class IdentityLinkEvent(BaseEvent):
    """Visual identity linked to POS customer record."""
    event_type: str = "identity_link"
    global_id: str = ""
    customer_name: str = ""
    phone_hash: str = ""
    confidence: float = 0.0


@dataclass
class AlertEvent(BaseEvent):
    event_type: str = "alert"
    alert_type: str = ""
    message: str = ""
    priority: str = "MEDIUM"
    customer_global_id: str = ""
    suggested_action: str = ""


@dataclass
class AuditEvent(BaseEvent):
    """Compliance audit trail (de-identification etc.)."""
    event_type: str = "audit"
    action: str = ""
    subject_global_id: str = ""
    detail: str = ""
