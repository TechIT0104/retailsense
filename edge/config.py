"""Central configuration for the edge pipeline.

Everything is overridable via environment variables or a YAML file
(``edge/config.yaml`` if present). Defaults are sane for laptop development.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

CONFIG_PATH = Path(__file__).parent / "config.yaml"


@dataclass
class EdgeConfig:
    # Detection
    yolo_model: str = "yolov8n.pt"
    det_confidence: float = 0.5
    det_iou: float = 0.45

    # Tracking
    track_max_age: int = 30
    track_n_init: int = 3
    track_nn_budget: int = 100

    # Re-ID
    reid_weights: str = ""           # path to fine-tuned CMIED weights; empty = ImageNet backbone
    reid_embedding_dim: int = 256
    reid_match_threshold: float = 0.75
    gallery_max_exemplars: int = 10
    # NOTE: plan §4.3 said prune after 24h ("they've left the store") — that is
    # a bug: it would erase every customer's visual identity overnight and make
    # multi-day regular/churn detection impossible. See DECISIONS #10.
    gallery_prune_hours: int = 24 * 30
    denylist_cooldown_days: int = 30  # de-ID: block re-enrollment window

    # Zones
    zones_file: str = str(Path(__file__).parent / "zones" / "zones.json")

    # Identity linking
    billing_zone: str = "billing"
    pos_link_window_secs: int = 30
    pos_link_min_confidence: float = 0.8
    pos_poll_interval_secs: int = 30
    pos_csv_dir: str = "./pos_export"

    # Regular customer rules
    regular_min_visits: int = 5
    regular_min_recent_visits: int = 4
    regular_recent_window_days: int = 14
    churn_absent_days: int = 2

    # Transport
    transport: str = "mqtt"          # "mqtt" | "kafka" | "noop"
    mqtt_host: str = os.environ.get("MQTT_HOST", "localhost")
    mqtt_port: int = 1883
    mqtt_topic_prefix: str = "retailsense"
    spool_dir: str = "./spool"

    # Storage
    sqlite_path: str = "./retailsense_edge.db"

    # SLM
    ollama_url: str = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    slm_model: str = "phi3:mini"
    slm_max_tokens: int = 200
    slm_temperature: float = 0.3

    # Heatmap
    heatmap_grid: int = 50
    heatmap_decay_alpha: float = 0.1

    cameras: list = field(default_factory=lambda: [0])  # camera indices or video paths


def load_config() -> EdgeConfig:
    cfg = EdgeConfig()
    if yaml is not None and CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            overrides = yaml.safe_load(f) or {}
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    return cfg
