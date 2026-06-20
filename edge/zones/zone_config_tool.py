"""Interactive zone drawing tool.

Usage:  python -m edge.zones.zone_config_tool --camera 0 --camera-id cam0

Click to add polygon vertices. Keys:
  n  - name + save current polygon, start a new one
  u  - undo last point
  s  - save zones.json and exit
  q  - quit without saving
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

ZONES_FILE = Path(__file__).parent / "zones.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="0", help="camera index or video path")
    ap.add_argument("--camera-id", default="cam0")
    args = ap.parse_args()

    src = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(src)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Cannot read from camera {args.camera}")

    zones = {}
    if ZONES_FILE.exists():
        zones = json.loads(ZONES_FILE.read_text())
    cam_zones = zones.setdefault(args.camera_id, {})
    current: list = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append([x, y])

    cv2.namedWindow("zones")
    cv2.setMouseCallback("zones", on_mouse)

    while True:
        vis = frame.copy()
        for name, poly in cam_zones.items():
            pts = [tuple(p) for p in poly]
            for a, b in zip(pts, pts[1:] + pts[:1]):
                cv2.line(vis, a, b, (0, 255, 0), 2)
            cv2.putText(vis, name, pts[0], cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)
        for i, p in enumerate(current):
            cv2.circle(vis, tuple(p), 4, (0, 0, 255), -1)
            if i:
                cv2.line(vis, tuple(current[i - 1]), tuple(p), (0, 0, 255), 1)
        cv2.imshow("zones", vis)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("n") and len(current) >= 3:
            name = input("Zone name: ").strip()
            if name:
                cam_zones[name] = current.copy()
            current.clear()
        elif key == ord("u") and current:
            current.pop()
        elif key == ord("s"):
            ZONES_FILE.write_text(json.dumps(zones, indent=2))
            print(f"Saved {ZONES_FILE}")
            break
        elif key == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
