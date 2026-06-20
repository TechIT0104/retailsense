"""Zone assignment: map a person's foot point to a named store zone.

Zones are per-camera polygons in image coordinates, defined in zones.json:

{
  "cam0": {
    "dairy":   [[100,200],[300,200],[300,400],[100,400]],
    "billing": [[600,300],[800,300],[800,500],[600,500]]
  }
}

Use edge/zones/zone_config_tool.py to draw polygons over a camera frame.
Pure-python point-in-polygon (ray casting) — no cv2 dependency, testable in CI.
"""

from __future__ import annotations

import json
from pathlib import Path


def point_in_polygon(point: tuple, polygon: list) -> bool:
    x, y = point
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y) and \
                x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


class ZoneMap:
    DEFAULT_ZONE = "aisle"

    def __init__(self, zones_by_camera: dict | None = None):
        self.zones_by_camera = zones_by_camera or {}

    @classmethod
    def from_file(cls, path: str) -> "ZoneMap":
        p = Path(path)
        if not p.exists():
            return cls({})
        with open(p) as f:
            return cls(json.load(f))

    def get_zone(self, camera_id: str, foot_point: tuple) -> str:
        for zone_name, polygon in self.zones_by_camera.get(camera_id, {}).items():
            if point_in_polygon(foot_point, polygon):
                return zone_name
        return self.DEFAULT_ZONE

    def zone_names(self) -> set:
        names = {self.DEFAULT_ZONE}
        for cam in self.zones_by_camera.values():
            names.update(cam.keys())
        return names
