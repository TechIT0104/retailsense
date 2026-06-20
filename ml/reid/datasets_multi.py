"""Multi-dataset loaders for the two-stage re-ID training pipeline.

Stage 1 (pretrain):  MSMT17       — 4,101 ids / 126,441 imgs / 15 cams
Stage 2 (finetune):  DeepChange   — 1,121 ids / 178,407 boxes / 17 cams / 12 months (needs author request)
                  OR LTCC         — 77 ids  /   9,576 imgs / 17 cams (public replacement)
                   + COCAS        — 5,266 ids / 62,382 imgs  (needs author request)
                  OR Celeb-reID   — 1,052 ids / 34,186 imgs  (public replacement)
                  OR Market-1501  — 1,501 ids / 32,668 imgs  (on Kaggle, no cloth-change)
Held-out benchmark:  PRCC         — NEVER trained on for Protocol B; Protocol A fine-tunes on it.

All loaders emit the same tuple: (img, pid, clothes_id, cam)
so PKSampler / train.py work unchanged.
"""

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image
from torch.utils.data import ConcatDataset, Dataset

from ml.reid.dataset import EVAL_TFMS, TRAIN_TFMS


class _ReIDFolderDataset(Dataset):
    """Shared base: subclasses fill self.samples = [(path, pid_raw, clothes_raw, cam)]."""

    def __init__(self, split: str = "train", tfms=None):
        self.tfms = tfms or (TRAIN_TFMS if split == "train" else EVAL_TFMS)
        self.samples: list[tuple] = []

    def finalize(self):
        """Relabel pids/clothes to contiguous 0..N-1."""
        pids = sorted({s[1] for s in self.samples})
        clothes = sorted({(s[1], s[2]) for s in self.samples})
        self.pid_map = {p: i for i, p in enumerate(pids)}
        self.clothes_map = {c: i for i, c in enumerate(clothes)}
        return self

    @property
    def num_ids(self):
        return len(self.pid_map)

    @property
    def num_clothes(self):
        return len(self.clothes_map)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, pid_raw, clothes_raw, cam = self.samples[i]
        img = self.tfms(Image.open(path).convert("RGB"))
        return (img, self.pid_map[pid_raw],
                self.clothes_map[(pid_raw, clothes_raw)], cam)


class MSMT17Dataset(_ReIDFolderDataset):
    """MSMT17 V1/V2 layout:
        MSMT17/train/<pid>/<pid>_<idx>_<cam>_....jpg  (or list_train.txt files)
    Clothes labels don't exist -> clothes_id := pid (one outfit per id assumed;
    fine for Stage-1 pretraining where clothing losses get weight ~0).
    """

    def __init__(self, root: str, split: str = "train", tfms=None):
        super().__init__(split, tfms)
        base = Path(root)
        list_file = base / f"list_{split}.txt"
        if list_file.exists():  # official V2 list files: "path pid"
            img_dir = base / ("mask_train_v2" if split == "train" else "mask_test_v2")
            if not img_dir.exists():
                img_dir = base / split
            for line in list_file.read_text().splitlines():
                rel, pid = line.strip().rsplit(" ", 1)
                cam = rel.split("_")[2] if rel.count("_") >= 2 else "0"
                self.samples.append((img_dir / rel, int(pid), 0, cam))
        else:  # folder-per-identity layout
            for pid_dir in sorted((base / split).iterdir()):
                if not pid_dir.is_dir():
                    continue
                for img in pid_dir.glob("*.jp*g"):
                    parts = img.stem.split("_")
                    cam = parts[2] if len(parts) > 2 else "0"
                    self.samples.append((img, int(pid_dir.name), 0, cam))
        self.finalize()


class DeepChangeDataset(_ReIDFolderDataset):
    """DeepChange OFFICIAL splits (train/val/test directories).
    Filename pattern: P<pid>_C<cam>_T<tracklet>_F<frame>.jpg (variants exist).
    Clothing changes are implicit over time; tracklet id serves as outfit
    proxy (same tracklet = same outfit, different days = likely different).
    """

    _pat = re.compile(r"P?(\d+)[_-]C?(\d+)[_-]?T?(\d*)")

    def __init__(self, root: str, split: str = "train", tfms=None):
        super().__init__(split, tfms)
        split_dir = Path(root) / split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"{split_dir} missing — use the OFFICIAL DeepChange splits "
                "(do not re-split; see docs/DECISIONS.md #12)")
        for img in sorted(split_dir.rglob("*.jp*g")):
            m = self._pat.match(img.stem)
            if not m:
                continue
            pid, cam, tracklet = m.group(1), m.group(2), m.group(3) or "0"
            self.samples.append((img, int(pid), tracklet, cam))
        self.finalize()


class COCASDataset(_ReIDFolderDataset):
    """COCAS — optional Stage-2 auxiliary set for identity diversity.
    Layout: COCAS/<split>/<pid>/<clothes_id>_<idx>.jpg (adjust _parse if your
    copy differs). NOTE: COCAS's native protocol is clothes-template
    retrieval; we use it only as extra (img, id, outfit) triples.
    """

    def __init__(self, root: str, split: str = "train", tfms=None):
        super().__init__(split, tfms)
        for pid_dir in sorted((Path(root) / split).iterdir()):
            if not pid_dir.is_dir():
                continue
            for img in pid_dir.glob("*.jp*g"):
                clothes = img.stem.split("_")[0]
                self.samples.append((img, int(pid_dir.name), clothes, "0"))
        self.finalize()


class LTCCDataset(_ReIDFolderDataset):
    """LTCC (Long-Term Cloth-Changing) — public replacement for DeepChange.
    Download: https://github.com/naiq/LTCC_ReID (Google Drive link in README)

    Layout: ltcc/<split>/<pid>/  where split = train | query | test
    Filename: <pid>_<cam>_<seq>_<cloth>.jpg  (last segment = clothing ID)
    Example:  044_02_000_01.jpg  → pid=44, cam=02, seq=000, cloth=01
    If filename doesn't match 4-part pattern, cloth defaults to seq (or 0).
    """

    _pat = re.compile(r"(\d+)_(\d+)_(\d+)_(\d+)")

    def __init__(self, root: str, split: str = "train", tfms=None):
        super().__init__(split, tfms)
        split_dir = Path(root) / split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"{split_dir} not found — download LTCC from "
                "https://github.com/naiq/LTCC_ReID")
        for pid_dir in sorted(split_dir.iterdir()):
            if not pid_dir.is_dir():
                continue
            try:
                pid = int(pid_dir.name)
            except ValueError:
                continue
            for img in sorted(pid_dir.glob("*.jp*g")):
                m = self._pat.match(img.stem)
                if m:
                    cam, cloth = m.group(2), m.group(4)
                else:
                    cam, cloth = "0", "0"
                self.samples.append((img, pid, cloth, cam))
        self.finalize()


class CelebReIDDataset(_ReIDFolderDataset):
    """Celeb-reID — cloth-changing celebrity re-ID dataset.
    Download: https://github.com/Huang-3/Celeb-reID

    Layout: celeb_reid/<split>/<pid>_<idx>_<z>.jpg  (flat folder, all images together)
    Filename: x_y_z.jpg  where x=pid, y=image index, z=meaningless (per readme).
    632 train identities / 20,208 images — multiple photos per person, different outfits.
    cloth_id = 0 for all (no clothing labels in this dataset; used for identity diversity).
    """

    _pat = re.compile(r"^(\d+)_")

    def __init__(self, root: str, split: str = "train", tfms=None):
        super().__init__(split, tfms)
        split_dir = Path(root) / split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"{split_dir} not found — download Celeb-reID from "
                "https://github.com/Huang-3/Celeb-reID")
        for img in sorted(split_dir.glob("*.jp*g")):
            m = self._pat.match(img.name)
            if not m:
                continue
            pid = int(m.group(1))
            self.samples.append((img, pid, 0, "0"))
        self.finalize()


class Market1501Dataset(_ReIDFolderDataset):
    """Market-1501 — large public re-ID dataset for identity diversity.
    Download: https://www.kaggle.com/datasets/whurobin/market1501

    Layout: Market-1501/bounding_box_train/ (flat, all images in one folder)
    Filename: <pid>_c<cam>s<seq>_<frame>_<det>.jpg
    Example:  0001_c1s1_001051_00.jpg
    No cloth changes — same outfit label per identity.
    Use for identity diversity only (equivalent to COCAS role).
    """

    _pat = re.compile(r"(\d{4})_c(\d+)s(\d+)_")

    def __init__(self, root: str, split: str = "train", tfms=None):
        super().__init__(split, tfms)
        # Market-1501 uses bounding_box_train for the training split
        train_dir = Path(root) / "bounding_box_train"
        if not train_dir.exists():
            # Some downloads unzip into a nested folder
            candidates = list(Path(root).rglob("bounding_box_train"))
            if candidates:
                train_dir = candidates[0]
            else:
                raise FileNotFoundError(
                    f"bounding_box_train/ not found under {root} — "
                    "download Market-1501 from Kaggle: whurobin/market1501")
        for img in sorted(train_dir.glob("*.jp*g")):
            m = self._pat.match(img.name)
            if not m:
                continue
            pid, cam = int(m.group(1)), m.group(2)
            if pid == -1 or pid == 0:  # junk / background
                continue
            self.samples.append((img, pid, "0", cam))
        self.finalize()


class PRCCFolderDataset(_ReIDFolderDataset):
    """PRCC wrapped as a _ReIDFolderDataset so it combines cleanly with LTCC/Celeb-reID.

    Train layout: prcc/rgb/train/<pid>/A_*.jpg  B_*.jpg  C_*.jpg
    Camera/outfit extracted from filename first character (A/B=outfit 0, C=outfit 1).
    """

    def __init__(self, root: str, split: str = "train", tfms=None):
        super().__init__(split, tfms)
        split_dir = Path(root) / "rgb" / split
        if not split_dir.exists():
            raise FileNotFoundError(f"{split_dir} not found")
        for pid_dir in sorted(split_dir.iterdir()):
            if not pid_dir.is_dir():
                continue
            try:
                pid = int(pid_dir.name)
            except ValueError:
                continue
            for img in sorted(pid_dir.glob("*.jp*g")):
                cam = img.name[0].upper()
                outfit = 0 if cam in ("A", "B") else 1
                self.samples.append((img, pid, outfit, cam))
        self.finalize()


class UnifiedReIDDataset(Dataset):
    """Concatenate datasets into one label space (pid/clothes offsets applied)."""

    def __init__(self, datasets: list[_ReIDFolderDataset]):
        self.datasets = datasets
        self.pid_offsets, self.clothes_offsets = [], []
        pid_acc = clothes_acc = 0
        for d in datasets:
            self.pid_offsets.append(pid_acc)
            self.clothes_offsets.append(clothes_acc)
            pid_acc += d.num_ids
            clothes_acc += d.num_clothes
        self.num_ids, self.num_clothes = pid_acc, clothes_acc
        self._concat = ConcatDataset(datasets)
        # expose .samples for PKSampler: (anything, unified_pid, ...)
        self.samples = []
        for di, d in enumerate(datasets):
            for (path, pid_raw, clothes_raw, cam) in d.samples:
                self.samples.append(
                    (path, d.pid_map[pid_raw] + self.pid_offsets[di],
                     d.clothes_map[(pid_raw, clothes_raw)]
                     + self.clothes_offsets[di], cam))
        self._index = []
        for di, d in enumerate(datasets):
            self._index.extend((di, i) for i in range(len(d)))

    def __len__(self):
        return len(self._index)

    def __getitem__(self, i):
        di, li = self._index[i]
        img, pid, clothes, cam = self.datasets[di][li]
        return (img, pid + self.pid_offsets[di],
                clothes + self.clothes_offsets[di], cam)


def build_training_set(stage: str, msmt17: str = "", deepchange: str = "",
                       cocas: str = "", ltcc: str = "",
                       celeb_reid: str = "", market1501: str = ""):
    """Build the training dataset for stage 1 or 2.

    Stage 1 (pretrain):
        --msmt17 <path>          required

    Stage 2 (finetune) — pick one primary cloth-change source:
        DeepChange (if you have it):
            --deepchange <path>  [--cocas <path>]
        Public alternative (recommended):
            --ltcc <path>        [--celeb-reid <path> | --market1501 <path>]

    Protocol A path (fine-tune on PRCC train split) is handled separately
    by train_prcc_only.py — it is NOT routed through this function.
    """
    if stage == "pretrain":
        if not msmt17:
            raise SystemExit("--msmt17 path required for pretrain stage")
        return UnifiedReIDDataset([MSMT17Dataset(msmt17, "train")])

    parts: list[_ReIDFolderDataset] = []

    # Primary cloth-change source (pick one)
    if deepchange:
        parts.append(DeepChangeDataset(deepchange, "train"))
    if ltcc:
        parts.append(LTCCDataset(ltcc, "train"))

    # Identity-diversity auxiliary (pick one)
    if cocas:
        parts.append(COCASDataset(cocas, "train"))
    if celeb_reid:
        parts.append(CelebReIDDataset(celeb_reid, "train"))
    if market1501:
        parts.append(Market1501Dataset(market1501, "train"))

    if not parts:
        raise SystemExit(
            "finetune stage needs at least one dataset.\n"
            "Options:\n"
            "  --ltcc <path>          (public, recommended)\n"
            "  --deepchange <path>    (if you have it)\n"
            "Add for identity diversity:\n"
            "  --celeb-reid <path>    (public, Kaggle)\n"
            "  --market1501 <path>    (public, Kaggle)\n"
            "Or use train_prcc_only.py for Protocol A (PRCC train split)."
        )
    return UnifiedReIDDataset(parts)
