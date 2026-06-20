"""Local GPU training launcher for RetailSense re-ID pipeline.

Run this from the retailsense/ folder:
    python train_local.py

What it does:
    Stage 1: MSMT17 pretraining  (40 epochs, ~2-3 days on GTX 1650)
    Stage 2: PRCC fine-tuning    (60 epochs, ~18-24h on GTX 1650)

Weights are saved every 10 epochs to weights/ folder.
Safe to pause (Ctrl+C) and resume — re-run and it picks up from last checkpoint.
"""

import os
import sys
import subprocess
from pathlib import Path

# ── Config ──────────────────────────────────────────────────────────────────
MSMT17_PATH  = r"C:\Users\Dhruv\OneDrive\Desktop\New Projeecct\MSMT17_V1"
PRCC_PATH    = r"ml\datasets\data\prcc"

WEIGHTS_DIR  = Path("weights")

MSMT17_OUT   = WEIGHTS_DIR / "reid_msmt17_pretrain.pt"
PRCC_OUT     = WEIGHTS_DIR / "reid_prcc_final.pt"

# GTX 1650 = 4GB VRAM → P=8, K=4 (batch=32) is safe
P = 8    # identities per batch
K = 4    # images per identity

# Training epochs — increase these for better accuracy
MSMT17_EPOCHS = 80   # first run was 40, extending to 80 for better pretraining
PRCC_EPOCHS   = 100  # first run was 60, more fine-tuning helps cloth-changing accuracy

# ── Helpers ─────────────────────────────────────────────────────────────────
def run(cmd: list[str], label: str):
    print(f"\n{'='*65}")
    print(f"  {label}")
    print(f"{'='*65}")
    print("Command:", " ".join(str(c) for c in cmd))
    print()
    # stdout/stderr go directly to terminal — live output, no buffering
    proc = subprocess.Popen(
        cmd,
        cwd=str(Path(__file__).parent),
        env={**os.environ,
             "PYTHONPATH": str(Path(__file__).parent),
             "PYTHONIOENCODING": "utf-8",
             "PYTHONUTF8": "1"},
    )
    proc.wait()
    print(f"\nExit code: {proc.returncode}")
    return proc.returncode


def check_gpu():
    import torch
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.")
        print("Make sure you installed the CUDA version of PyTorch:")
        print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
        sys.exit(1)
    name = torch.cuda.get_device_name(0)
    mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {name}  ({mem:.1f} GB VRAM)")
    return name, mem


def find_latest_checkpoint(weights_dir: Path, prefix: str) -> Path | None:
    """Find the most recently modified checkpoint matching prefix."""
    ckpts = sorted(weights_dir.glob(f"{prefix}*.pt"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    return ckpts[0] if ckpts else None


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    print("RetailSense Local GPU Training")
    print("=" * 65)

    name, mem = check_gpu()
    WEIGHTS_DIR.mkdir(exist_ok=True)

    # ── Stage 1: MSMT17 Pretraining ─────────────────────────────────────────
    if MSMT17_OUT.exists():
        size_mb = MSMT17_OUT.stat().st_size / 1e6
        print(f"\nStage 1 already complete: {MSMT17_OUT} ({size_mb:.0f} MB)")
        print("Skipping to Stage 2.")
    else:
        if not Path(MSMT17_PATH).exists():
            print(f"\nERROR: MSMT17 not found at {MSMT17_PATH}")
            sys.exit(1)

        print(f"\nStage 1: MSMT17 Pretraining")
        print(f"  Dataset : {MSMT17_PATH}")
        print(f"  Batch   : {P}P x {K}K = {P*K} images")
        print(f"  Epochs  : {MSMT17_EPOCHS}")
        print(f"  Output  : {MSMT17_OUT}")

        rc = run([
            sys.executable, "-m", "ml.reid.train",
            "--stage", "pretrain",
            "--msmt17", MSMT17_PATH,
            "--epochs", str(MSMT17_EPOCHS),
            "--p", str(P),
            "--k", str(K),
            "--out", str(MSMT17_OUT),
        ], f"Stage 1: MSMT17 Pretraining ({MSMT17_EPOCHS} epochs)")

        if rc != 0:
            print("\nStage 1 failed. Check error above.")
            sys.exit(rc)

    # ── Stage 2: PRCC Fine-tuning (Protocol A) ──────────────────────────────
    if PRCC_OUT.exists():
        size_mb = PRCC_OUT.stat().st_size / 1e6
        print(f"\nStage 2 already complete: {PRCC_OUT} ({size_mb:.0f} MB)")
        print("Both stages done! Run evaluation:")
        print(f"  python -m ml.reid.evaluate_protocols --protocol a \\")
        print(f"      --prcc {PRCC_PATH} --weights {PRCC_OUT}")
        return

    if not Path(PRCC_PATH).exists():
        print(f"\nERROR: PRCC not found at {PRCC_PATH}")
        sys.exit(1)

    print(f"\nStage 2: PRCC Fine-tuning (Protocol A)")
    print(f"  Dataset : {PRCC_PATH}")
    print(f"  Init    : {MSMT17_OUT}")
    print(f"  Batch   : {P}P x {K}K = {P*K} images")
    print(f"  Epochs  : {PRCC_EPOCHS}")
    print(f"  Output  : {PRCC_OUT}")

    rc = run([
        sys.executable, "-m", "ml.reid.train_prcc_only",
        "--init-from", str(MSMT17_OUT),
        "--data", PRCC_PATH,
        "--epochs", str(PRCC_EPOCHS),
        "--p", str(P),
        "--k", str(K),
        "--out", str(PRCC_OUT),
    ], f"Stage 2: PRCC Fine-tuning ({PRCC_EPOCHS} epochs)")

    if rc != 0:
        print("\nStage 2 failed. Check error above.")
        sys.exit(rc)

    # ── Done ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("All training complete!")
    print(f"  Stage 1 weights : {MSMT17_OUT}")
    print(f"  Stage 2 weights : {PRCC_OUT}")
    print()
    print("Run evaluation:")
    print(f"  python -m ml.reid.evaluate_protocols --protocol a \\")
    print(f"      --prcc {PRCC_PATH} --weights {PRCC_OUT}")
    print("=" * 65)


if __name__ == "__main__":
    main()
