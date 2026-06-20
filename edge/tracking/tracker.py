"""Single-camera multi-object tracking via DeepSORT.

Each camera gets its own ``CameraTracker``. Track IDs are LOCAL to a camera;
cross-camera identity is resolved by the re-ID gallery, not here.

Why DeepSORT over ByteTrack: retail shelves cause frequent full occlusion;
DeepSORT's appearance feature re-association recovers identity better after
occlusion at the cost of some speed (see plan §4.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Track:
    track_id: str                # e.g. "cam1-17"
    camera_id: str
    ltwh: tuple                  # (left, top, w, h)
    ts: float
    crop: np.ndarray | None = None
    global_id: str | None = None  # filled by re-ID stage
    zone: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def foot_point(self) -> tuple:
        l, t, w, h = self.ltwh
        return (l + w / 2.0, t + h)


class CameraTracker:
    def __init__(self, camera_id: str, max_age: int = 30,
                 n_init: int = 3, nn_budget: int = 100):
        self.camera_id = camera_id
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort
            self._tracker = DeepSort(max_age=max_age, n_init=n_init,
                                     nn_budget=nn_budget)
        except ImportError:
            self._tracker = None

    def update(self, detections, frame: np.ndarray, ts: float) -> list[Track]:
        """detections: list[edge.detection.Detection]"""
        if self._tracker is None:
            raise RuntimeError("deep-sort-realtime not installed — use --simulate")

        ds_input = [(list(d.ltwh), d.confidence, "person") for d in detections]
        ds_tracks = self._tracker.update_tracks(ds_input, frame=frame)

        out: list[Track] = []
        h_frame, w_frame = frame.shape[:2]
        for t in ds_tracks:
            if not t.is_confirmed():
                continue
            l, t_, w, h = t.to_ltwh()
            # clamp and crop for re-ID
            x1, y1 = max(0, int(l)), max(0, int(t_))
            x2, y2 = min(w_frame, int(l + w)), min(h_frame, int(t_ + h))
            crop = frame[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else None
            out.append(Track(
                track_id=f"{self.camera_id}-{t.track_id}",
                camera_id=self.camera_id,
                ltwh=(l, t_, w, h), ts=ts, crop=crop,
            ))
        return out
