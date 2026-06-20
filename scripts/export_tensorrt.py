"""Export models for Jetson edge deployment.

Run ON the Jetson (TensorRT engines are device-specific):
  python scripts/export_tensorrt.py --yolo yolov8n.pt
  python scripts/export_tensorrt.py --reid weights/reid_cmied.pt
"""

from __future__ import annotations

import argparse


def export_yolo(model_path: str):
    from ultralytics import YOLO
    model = YOLO(model_path)
    model.export(format="engine", device=0, half=True)  # TensorRT FP16
    print("YOLO TensorRT engine exported")


def export_reid(weights: str):
    import torch
    from edge.reid.model import DisentangledReID
    model = DisentangledReID()
    model.load_state_dict(torch.load(weights, map_location="cpu"), strict=False)
    model.eval()
    dummy = torch.randn(1, 3, 128, 64)
    out = weights.replace(".pt", ".onnx")
    torch.onnx.export(model, dummy, out, input_names=["crop"],
                      output_names=["identity"], opset_version=17,
                      dynamic_axes={"crop": {0: "batch"}})
    print(f"re-ID exported to {out} — build engine with:")
    print(f"  trtexec --onnx={out} --fp16 --saveEngine={out.replace('.onnx', '.engine')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", default="")
    ap.add_argument("--reid", default="")
    args = ap.parse_args()
    if args.yolo:
        export_yolo(args.yolo)
    if args.reid:
        export_reid(args.reid)
