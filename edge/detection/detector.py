"""YOLOv8 person detection wrapper.

Edge deployment path: export to TensorRT on Jetson
(``model.export(format='engine', device=0)``) — see scripts/export_tensorrt.py.
On a dev laptop the plain PyTorch model is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PERSON_CLASS = 0  # COCO class id for "person"


@dataclass
class Detection:
    xyxy: tuple          # (x1, y1, x2, y2) in pixels
    confidence: float

    @property
    def ltwh(self) -> tuple:
        x1, y1, x2, y2 = self.xyxy
        return (x1, y1, x2 - x1, y2 - y1)

    @property
    def foot_point(self) -> tuple:
        """Bottom-center of bbox — the person's ground position."""
        x1, _, x2, y2 = self.xyxy
        return ((x1 + x2) / 2.0, y2)


class PersonDetector:
    def __init__(self, model_path: str = "yolov8n.pt",
                 confidence: float = 0.5, iou: float = 0.45):
        self.confidence = confidence
        self.iou = iou
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
        except ImportError:
            self.model = None  # simulation mode / tests without ultralytics

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self.model is None:
            raise RuntimeError(
                "ultralytics not installed — use --simulate or "
                "pip install -r requirements-edge.txt"
            )
        results = self.model.predict(
            frame, conf=self.confidence, iou=self.iou,
            classes=[PERSON_CLASS], verbose=False,
        )
        out: list[Detection] = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                out.append(Detection(xyxy=(x1, y1, x2, y2),
                                     confidence=float(box.conf[0])))
        return out
