"""Upload MSMT17 dataset to Hugging Face Hub (resumable).

Usage:
    python scripts/upload_msmt17_hf.py --path D:\\MSMT17_V1

What this does:
- Creates / reuses repo ThanosNagda/msmt17-reid-dataset
- Uses upload_large_folder which handles large uploads in chunks
- Fully resumable: if it stops, just re-run the same command
- Only uploads files that are missing or changed (delta upload)

Expected upload time: 1-3 hours depending on internet speed (~32 GB)
"""

import argparse
import os
import sys
from pathlib import Path

# Token is read from the environment, never hardcoded.
#   PowerShell:  $env:HF_TOKEN = "hf_xxx"
#   bash:        export HF_TOKEN=hf_xxx
# Or run `huggingface-cli login` once and omit it entirely.
HF_TOKEN  = os.environ.get("HF_TOKEN")
HF_REPO   = "ThanosNagda/msmt17-reid-dataset"

# ── Auto-detect common paths ────────────────────────────────────────────────
CANDIDATE_PATHS = [
    r"D:\MSMT17_V1",
    r"D:\MSMT17",
    r"D:\datasets\MSMT17_V1",
    r"D:\datasets\MSMT17",
    r"C:\Users\Dhruv\Downloads\MSMT17_V1",
    r"C:\Users\Dhruv\Downloads\MSMT17",
    r"C:\Users\Dhruv\Desktop\MSMT17_V1",
    r"C:\Users\Dhruv\Desktop\MSMT17",
    r"C:\Users\Dhruv\OneDrive\Desktop\MSMT17_V1",
    r"C:\Users\Dhruv\OneDrive\Desktop\MSMT17",
]


def detect_path() -> str | None:
    for p in CANDIDATE_PATHS:
        pp = Path(p)
        if pp.exists() and (pp / "list_train.txt").exists():
            return str(pp)
        if pp.exists() and (pp / "train").exists():
            return str(pp)
    return None


def count_images(root: Path) -> int:
    return sum(1 for _ in root.rglob("*.jpg"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="",
                    help="Local MSMT17 root folder (auto-detected if omitted)")
    ap.add_argument("--private", action="store_true",
                    help="Make the HF repo private")
    args = ap.parse_args()

    # ── Resolve dataset path ────────────────────────────────────────────────
    if args.path:
        dataset_path = Path(args.path)
    else:
        detected = detect_path()
        if detected:
            dataset_path = Path(detected)
            print(f"Auto-detected MSMT17 at: {dataset_path}")
        else:
            print("ERROR: MSMT17 not found in common locations.")
            print("Pass the path explicitly:")
            print("  python scripts/upload_msmt17_hf.py --path D:\\MSMT17_V1")
            sys.exit(1)

    if not dataset_path.exists():
        print(f"ERROR: Path does not exist: {dataset_path}")
        sys.exit(1)

    # ── Sanity check ────────────────────────────────────────────────────────
    has_list = (dataset_path / "list_train.txt").exists()
    has_train = (dataset_path / "train").exists()
    has_mask = (dataset_path / "mask_train_v2").exists()

    if not (has_list or has_train or has_mask):
        print(f"WARNING: No list_train.txt, train/, or mask_train_v2/ found in:")
        print(f"  {dataset_path}")
        print("Make sure this is the MSMT17 root folder.")
        ans = input("Continue anyway? (y/N): ").strip().lower()
        if ans != "y":
            sys.exit(1)

    print(f"\nMSMT17 path : {dataset_path}")
    print(f"HF repo     : {HF_REPO}")
    print(f"Resumable   : yes — re-run if interrupted")
    print()

    # ── Count images ────────────────────────────────────────────────────────
    print("Counting images (may take a moment)...", end=" ", flush=True)
    n = count_images(dataset_path)
    print(f"{n:,}")
    if n < 50_000:
        print(f"WARNING: Expected ~126,441 images, found {n:,}. "
              "Dataset may be incomplete.")

    # ── Upload ──────────────────────────────────────────────────────────────
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("ERROR: huggingface_hub not installed.")
        print("Run: pip install huggingface_hub")
        sys.exit(1)

    api = HfApi(token=HF_TOKEN)

    print(f"\nEnsuring repo exists: {HF_REPO}")
    api.create_repo(
        repo_id=HF_REPO,
        repo_type="dataset",
        private=args.private,
        exist_ok=True,
    )
    print("Repo ready.\n")

    print("Starting upload...")
    print("This uses upload_large_folder — it uploads in batches and auto-resumes.")
    print("="*60)

    api.upload_large_folder(
        repo_id=HF_REPO,
        folder_path=str(dataset_path),
        repo_type="dataset",
    )

    print("="*60)
    print("Upload complete!")
    print(f"Dataset URL: https://huggingface.co/datasets/{HF_REPO}")


if __name__ == "__main__":
    main()
