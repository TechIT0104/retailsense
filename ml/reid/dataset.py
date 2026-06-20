"""PRCC dataset loader with PK sampling (P identities x K images)."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms

# 256x128 — captures body shape/contour, the key signal under clothing change.
# RandomGrayscale forces the network toward shape over color/texture, which is
# exactly the appearance cue that flips between same-clothes and cross-clothes
# cameras. This shape-bias is one of the cheapest wins for cloth-changing re-ID.
TRAIN_TFMS = transforms.Compose([
    transforms.Resize((256, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomGrayscale(p=0.15),
    transforms.Pad(10),
    transforms.RandomCrop((256, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.5),
])

EVAL_TFMS = transforms.Compose([
    transforms.Resize((256, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class PRCCDataset(Dataset):
    """PRCC rgb split. Camera A/B = same clothes, C = different clothes.
    clothes_label: 0 for A/B outfit, 1 for C outfit (per identity)."""

    def __init__(self, root: str, split: str = "train", tfms=None):
        self.root = Path(root) / "rgb" / split
        self.tfms = tfms or (TRAIN_TFMS if split == "train" else EVAL_TFMS)
        self.samples: list[tuple[Path, int, int, str]] = []
        pids = sorted(p.name for p in self.root.iterdir() if p.is_dir())
        self.pid2label = {pid: i for i, pid in enumerate(pids)}
        for pid in pids:
            for img in sorted((self.root / pid).glob("*.jp*g")):
                cam = img.name[0].upper()          # A | B | C
                clothes = 0 if cam in ("A", "B") else 1
                self.samples.append((img, self.pid2label[pid], clothes, cam))

    @property
    def num_ids(self) -> int:
        return len(self.pid2label)

    @property
    def num_clothes(self) -> int:
        return 2 * self.num_ids  # outfit id = pid * 2 + clothes_flag

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, pid, clothes, cam = self.samples[i]
        img = self.tfms(Image.open(path).convert("RGB"))
        return img, pid, pid * 2 + clothes, cam


class PKSampler(Sampler):
    """Yields batches of P identities x K instances — required for triplet loss."""

    def __init__(self, dataset: PRCCDataset, p: int = 16, k: int = 4):
        self.p, self.k = p, k
        self.index_by_pid = defaultdict(list)
        for idx, (_, pid, _, _) in enumerate(dataset.samples):
            self.index_by_pid[pid].append(idx)
        self.pids = list(self.index_by_pid)

    def __iter__(self):
        pids = self.pids.copy()
        random.shuffle(pids)
        batch = []
        for pid in pids:
            idxs = self.index_by_pid[pid]
            chosen = random.choices(idxs, k=self.k) if len(idxs) < self.k \
                else random.sample(idxs, self.k)
            batch.extend(chosen)
            if len(batch) >= self.p * self.k:
                yield from batch
                batch = []

    def __len__(self):
        return len(self.pids) * self.k


def batch_hard_triplet_loss(embeddings: torch.Tensor, labels: torch.Tensor,
                            margin: float = 0.3) -> torch.Tensor:
    """Batch-hard triplet loss (Hermans et al.) on L2-normalized embeddings."""
    dist = torch.cdist(embeddings, embeddings)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    hardest_pos = (dist * same.float()).max(1).values
    inf = torch.full_like(dist, float("inf"))
    hardest_neg = torch.where(same | eye, inf, dist).min(1).values
    return torch.relu(hardest_pos - hardest_neg + margin).mean()
