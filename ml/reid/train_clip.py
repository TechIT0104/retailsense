"""CLIP-backbone fine-tuning for cloth-changing re-ID (Protocol A).

Most of CLIP is frozen (see edge/reid/clip_model.py) so this is light on the
GPU — designed to run while the laptop is used for other things.

  python -m ml.reid.train_clip \
      --data ml/datasets/data/prcc \
      --celeb-reid <path> \
      --epochs 40 --p 6 --k 4 --batch-delay 0.6 \
      --out weights/reid_clip_v1.pt

Then evaluate:
  python -m ml.reid.evaluate_protocols --protocol a --arch clip \
      --prcc ml/datasets/data/prcc --weights weights/reid_clip_v1.pt
"""

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import BatchSampler, DataLoader
from torchvision import transforms
import tqdm

from edge.reid.clip_model import CLIPReID
from ml.reid.dataset import PRCCDataset, PKSampler, batch_hard_triplet_loss
from ml.reid.datasets_multi import CelebReIDDataset, PRCCFolderDataset, UnifiedReIDDataset

# CLIP preprocessing — 224x224 with CLIP's own normalization (NOT ImageNet's).
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# 256x128 (re-ID standard, 2:1 aspect) — model interpolates CLIP pos embeddings
# to a 16x8 grid for this. Squashing to square 224x224 destroys body proportions.
CLIP_TRAIN_TFMS = transforms.Compose([
    transforms.Resize((256, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomGrayscale(p=0.15),
    transforms.Pad(10),
    transforms.RandomCrop((256, 128)),
    transforms.ToTensor(),
    transforms.Normalize(_CLIP_MEAN, _CLIP_STD),
    transforms.RandomErasing(p=0.5),
])
CLIP_EVAL_TFMS = transforms.Compose([
    transforms.Resize((256, 128)),
    transforms.ToTensor(),
    transforms.Normalize(_CLIP_MEAN, _CLIP_STD),
])


def make_scheduler(optimizer, warmup_epochs, total_epochs):
    def fn(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        t = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * t))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def main():
    ap = argparse.ArgumentParser(description="CLIP fine-tune on PRCC (Protocol A)")
    ap.add_argument("--data", default="ml/datasets/data/prcc")
    ap.add_argument("--celeb-reid", default="")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4,
                    help="LR for the BNNeck head")
    ap.add_argument("--lr-clip", type=float, default=3e-5,
                    help="Smaller LR for the unfrozen CLIP block (avoid wrecking "
                         "pretrained features)")
    ap.add_argument("--p", type=int, default=6)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--unfreeze-blocks", type=int, default=3,
                    help="How many trailing CLIP transformer blocks to fine-tune")
    ap.add_argument("--w-triplet", type=float, default=1.0)
    ap.add_argument("--batch-delay", type=float, default=0.6,
                    help="Sleep between batches to keep GPU cool / free for other use")
    ap.add_argument("--out", default="weights/reid_clip_v1.pt")
    args = ap.parse_args()

    print("=" * 70)
    print("CLIP-BACKBONE FINE-TUNING (Protocol A)")
    print("=" * 70)
    print(f"Epochs {args.epochs} | batch {args.p}P x {args.k}K = {args.p*args.k}"
          f" | unfreeze {args.unfreeze_blocks} block(s) | batch-delay {args.batch_delay}s")

    # ── data (reuse PRCC + optional Celeb-reID, CLIP transforms) ──────────────
    extras = []
    if args.celeb_reid:
        extras.append(("Celeb-reID",
                       CelebReIDDataset(args.celeb_reid, "train", tfms=CLIP_TRAIN_TFMS)))
    if not extras:
        train_set = PRCCDataset(args.data, split="train", tfms=CLIP_TRAIN_TFMS)
        print(f"PRCC only: {len(train_set)} imgs, {train_set.num_ids} ids")
    else:
        prcc = PRCCFolderDataset(args.data, split="train", tfms=CLIP_TRAIN_TFMS)
        train_set = UnifiedReIDDataset([prcc] + [d for _, d in extras])
        print(f"Combined: {len(train_set)} imgs, {train_set.num_ids} ids")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPReID(num_identities=train_set.num_ids,
                     unfreeze_blocks=args.unfreeze_blocks).to(device)
    n_train = sum(p.numel() for p in model.trainable_parameters()) / 1e6
    n_total = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Device {device} | trainable {n_train:.1f}M / {n_total:.1f}M params")

    # two LR groups: tiny LR for CLIP internals, normal LR for the new head
    clip_ids = {id(p) for p in model.visual.parameters()}
    clip_params = [p for p in model.parameters() if p.requires_grad and id(p) in clip_ids]
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in clip_ids]
    optimizer = Adam([
        {"params": head_params, "lr": args.lr},
        {"params": clip_params, "lr": args.lr_clip},
    ], weight_decay=5e-4)
    scheduler = make_scheduler(optimizer, warmup_epochs=5, total_epochs=args.epochs)

    sampler = BatchSampler(PKSampler(train_set, args.p, args.k),
                           batch_size=args.p * args.k, drop_last=True)
    loader = DataLoader(train_set, batch_sampler=sampler, num_workers=0)
    print(f"DataLoader ready: {len(loader)} batches/epoch\n")

    best_loss, best_epoch = float("inf"), 0
    for epoch in range(args.epochs):
        model.train()
        epoch_loss, n = 0.0, 0
        pbar = tqdm.tqdm(loader, desc=f"Epoch {epoch+1:3d}/{args.epochs}", unit="batch")
        for img, pid, clothes_id, cam in pbar:
            img, pid = img.to(device), pid.to(device)
            out = model(img)
            id_loss = nn.functional.cross_entropy(out["id_logits"], pid,
                                                  label_smoothing=0.1)
            tri_loss = batch_hard_triplet_loss(out["triplet"], pid)
            loss = id_loss + args.w_triplet * tri_loss
            if not torch.isfinite(loss):
                continue
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if args.batch_delay > 0:
                time.sleep(args.batch_delay)
            epoch_loss += loss.item(); n += 1
            pbar.set_postfix({"loss": f"{loss.item():.3f}",
                              "lr": f"{optimizer.param_groups[0]['lr']:.1e}"})
        avg = epoch_loss / max(1, n)
        scheduler.step()
        if avg < best_loss:
            best_loss, best_epoch = avg, epoch
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.out)
            print(f"  saved {args.out} (loss={avg:.4f})")
    print("=" * 70)
    print(f"Done. Best epoch {best_epoch+1}, loss {best_loss:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
