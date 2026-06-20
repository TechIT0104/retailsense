"""Download public Stage-2 fine-tuning datasets (DeepChange replacements).

Usage:
    python scripts/download_finetune_datasets.py --ltcc
    python scripts/download_finetune_datasets.py --celeb-reid
    python scripts/download_finetune_datasets.py --market1501
    python scripts/download_finetune_datasets.py --ltcc --celeb-reid   # both at once

Downloads to ml/datasets/data/<dataset>/

After downloading, use in training:
    # Protocol B with LTCC + Celeb-reID
    python -m ml.reid.train --stage finetune \\
        --init-from weights/reid_msmt17_pretrain.pt \\
        --ltcc ml/datasets/data/ltcc \\
        --celeb-reid ml/datasets/data/celeb_reid \\
        --epochs 60 --out weights/reid_ltcc_final.pt

    # Or with Market-1501 for diversity
    python -m ml.reid.train --stage finetune \\
        --init-from weights/reid_msmt17_pretrain.pt \\
        --ltcc ml/datasets/data/ltcc \\
        --market1501 ml/datasets/data/market1501 \\
        --epochs 60 --out weights/reid_ltcc_final.pt
"""

import argparse
import os
import sys
import zipfile
from pathlib import Path

DATA_DIR = Path("ml/datasets/data")

# ── Dataset metadata ────────────────────────────────────────────────────────
DATASETS = {
    "ltcc": {
        "name": "LTCC (Long-Term Cloth-Changing Person Re-ID)",
        "ids": 77,
        "images": "9,576",
        "out_dir": DATA_DIR / "ltcc",
        "instructions": (
            "LTCC requires a manual download (Google Drive link in the paper repo):\n"
            "  1. Go to: https://naiq.github.io/LTCC_Perosn_ReID.html\n"
            "  2. Fill the request form OR use the direct Google Drive link from the README\n"
            "  3. Download and extract to: ml/datasets/data/ltcc/\n"
            "  4. Expected structure:\n"
            "       ltcc/train/<pid>/  (77 identities)\n"
            "       ltcc/query/<pid>/\n"
            "       ltcc/test/<pid>/\n"
            "\n"
            "  GitHub: https://github.com/naiq/LTCC_ReID"
        ),
        "hf_repo": None,  # No HF upload available
    },
    "celeb_reid": {
        "name": "Celeb-reID",
        "ids": 1052,
        "images": "34,186",
        "out_dir": DATA_DIR / "celeb_reid",
        "instructions": (
            "Celeb-reID is available via Google Drive from the GitHub repo:\n"
            "  1. Go to: https://github.com/Huang-3/Celeb-reID\n"
            "  2. Click the Google Drive download link in the README\n"
            "  3. Download and extract to: ml/datasets/data/celeb_reid/\n"
            "  4. Expected structure:\n"
            "       celeb_reid/train/<pid>/  (632 identities)\n"
            "       celeb_reid/query/<pid>/\n"
            "       celeb_reid/gallery/<pid>/\n"
            "\n"
            "  GitHub: https://github.com/Huang-3/Celeb-reID"
        ),
        "hf_repo": None,
    },
    "market1501": {
        "name": "Market-1501",
        "ids": 1501,
        "images": "32,668",
        "out_dir": DATA_DIR / "market1501",
        "instructions": (
            "Market-1501 is available on Kaggle (no login required via API):\n"
            "\n"
            "  Option 1 — Kaggle CLI (easiest):\n"
            "    pip install kaggle\n"
            "    # Put kaggle.json in ~/.kaggle/ (download from kaggle.com/account)\n"
            "    kaggle datasets download whurobin/market1501 -p ml/datasets/data/\n"
            "    cd ml/datasets/data && unzip market1501.zip -d market1501/\n"
            "\n"
            "  Option 2 — Manual:\n"
            "    Go to: https://www.kaggle.com/datasets/whurobin/market1501\n"
            "    Download and extract to: ml/datasets/data/market1501/\n"
            "\n"
            "  Expected structure:\n"
            "    market1501/bounding_box_train/  (flat folder, ~12,936 images)\n"
            "    market1501/query/\n"
            "    market1501/bounding_box_test/"
        ),
        "hf_repo": None,
    },
}


def print_instructions(key: str):
    d = DATASETS[key]
    print(f"\n{'=' * 65}")
    print(f"  {d['name']}")
    print(f"  {d['ids']} identities · {d['images']} images")
    print(f"  Output: {d['out_dir']}")
    print(f"{'=' * 65}")
    print(d["instructions"])
    print()


def check_existing(key: str) -> bool:
    out = DATASETS[key]["out_dir"]
    if out.exists() and any(out.iterdir()):
        print(f"  {key}: already exists at {out}")
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ltcc", action="store_true",
                    help="Show LTCC download instructions")
    ap.add_argument("--celeb-reid", action="store_true",
                    help="Show Celeb-reID download instructions")
    ap.add_argument("--market1501", action="store_true",
                    help="Show Market-1501 download instructions (Kaggle CLI)")
    ap.add_argument("--all", action="store_true",
                    help="Show instructions for all three datasets")
    args = ap.parse_args()

    if not any([args.ltcc, args.celeb_reid, args.market1501, args.all]):
        ap.print_help()
        print("\nExample: python scripts/download_finetune_datasets.py --ltcc --celeb-reid")
        sys.exit(0)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    requested = []
    if args.all or args.ltcc:
        requested.append("ltcc")
    if args.all or args.celeb_reid:
        requested.append("celeb_reid")
    if args.all or args.market1501:
        requested.append("market1501")

    for key in requested:
        if check_existing(key):
            continue
        print_instructions(key)

    print("\n" + "=" * 65)
    print("After downloading, train with:")
    print()
    if "ltcc" in requested or "celeb_reid" in requested:
        ltcc_arg = "--ltcc ml/datasets/data/ltcc" if "ltcc" in requested else ""
        cr_arg = "--celeb-reid ml/datasets/data/celeb_reid" if "celeb_reid" in requested else ""
        m1_arg = "--market1501 ml/datasets/data/market1501" if "market1501" in requested else ""
        extra = " ".join(x for x in [ltcc_arg, cr_arg, m1_arg] if x)
        print(f"  python -m ml.reid.train --stage finetune \\")
        print(f"      --init-from weights/reid_msmt17_pretrain.pt \\")
        print(f"      {extra} \\")
        print(f"      --epochs 60 --out weights/reid_ltcc_final.pt")
    print()
    print("For Protocol A (PRCC fine-tune — no new data needed):")
    print("  python -m ml.reid.train_prcc_only \\")
    print("      --init-from weights/reid_msmt17_pretrain.pt \\")
    print("      --epochs 60 --out weights/reid_prcc_final.pt")
    print("=" * 65)


if __name__ == "__main__":
    main()
