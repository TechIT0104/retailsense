"""Protocol A fine-tuning: MSMT17-pretrained backbone -> PRCC train -> PRCC test.

Usage:

  # Protocol A (proper — after MSMT17 pretraining, target >70% Rank-1):
  python -m ml.reid.train_prcc_only \\
      --init-from weights/reid_msmt17_pretrain.pt \\
      --epochs 60 --out weights/reid_prcc_final.pt

  # Quick test / from scratch (~50-60% Rank-1, no pretrain):
  python -m ml.reid.train_prcc_only --epochs 30 --out weights/reid_prcc_scratch.pt

After training, evaluate:
  python -m ml.reid.evaluate_protocols --protocol a \\
      --prcc ml/datasets/data/prcc --weights weights/reid_prcc_final.pt
"""

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import BatchSampler, DataLoader
import tqdm

from edge.reid.model import DisentangledReID, ArcFaceLoss, CALModule, decorrelation_loss
from ml.reid.dataset import PRCCDataset, PKSampler, batch_hard_triplet_loss, TRAIN_TFMS, EVAL_TFMS
from ml.reid.datasets_multi import (
    LTCCDataset, CelebReIDDataset, PRCCFolderDataset, UnifiedReIDDataset,
)


def load_pretrained(model: DisentangledReID, path: str):
    """Load MSMT17 Stage-1 weights, skipping classifier heads (label spaces differ)."""
    state = torch.load(path, map_location="cpu")
    own = model.state_dict()
    kept = {k: v for k, v in state.items()
            if k in own and own[k].shape == v.shape
            and not k.startswith(("id_classifier", "clothes_classifier",
                                  "adv_id_classifier"))}
    model.load_state_dict(kept, strict=False)
    print(f"  Loaded {len(kept)}/{len(own)} tensors from {path}")
    print(f"  Skipped classifier heads (label spaces differ — expected)")


def make_scheduler(optimizer, warmup_epochs: int, total_epochs: int):
    """Linear warmup + cosine decay."""
    def fn(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        t = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * t))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def main():
    ap = argparse.ArgumentParser(description="Fine-tune on PRCC train split only")
    ap.add_argument("--data", default="ml/datasets/data/prcc",
                    help="Path to PRCC dataset root")
    ap.add_argument("--epochs", type=int, default=30,
                    help="Number of epochs (quick test, default 30)")
    ap.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    ap.add_argument("--p", type=int, default=16,
                    help="P identities per batch (PK sampling)")
    ap.add_argument("--k", type=int, default=4,
                    help="K images per identity (PK sampling)")
    ap.add_argument("--out", default="weights/reid_prcc_only.pt",
                    help="Output weights file")
    ap.add_argument("--w-triplet", type=float, default=1.0,
                    help="Triplet loss weight")
    ap.add_argument("--w-clothes", type=float, default=0.5,
                    help="Clothing loss weight")
    ap.add_argument("--w-adv", type=float, default=0.5,
                    help="Adversarial loss weight")
    ap.add_argument("--w-decor", type=float, default=10.0,
                    help="Decorrelation loss weight")
    ap.add_argument("--ltcc", default="",
                    help="Path to LTCC dataset root (optional)")
    ap.add_argument("--celeb-reid", default="",
                    help="Path to Celeb-reID root (optional — 632 IDs, cloth-changing celebrities)")
    ap.add_argument("--arcface", action="store_true",
                    help="Use ArcFace loss instead of plain CE (recommended for Stage 2)")
    ap.add_argument("--cal", action="store_true",
                    help="Clothes-based Adversarial Loss (CVPR'22) — forces the "
                         "retrieval embedding to be outfit-invariant")
    ap.add_argument("--cal-start", type=int, default=15,
                    help="Epoch to enable the adversarial part of CAL "
                         "(classifier trains from epoch 0)")
    ap.add_argument("--w-cal", type=float, default=1.0,
                    help="Weight of the CAL adversarial loss")
    ap.add_argument("--batch-delay", type=float, default=0.0,
                    help="Sleep seconds between batches to reduce GPU heat (e.g. 0.4)")
    ap.add_argument("--init-from", default="",
                    help="Path to MSMT17 pretrained weights (Stage-1 output). "
                         "Required for Protocol A — omit only for quick scratch test.")
    args = ap.parse_args()

    protocol = "A (MSMT17 pretrain + PRCC fine-tune)" if args.init_from else "scratch (no pretrain)"
    print("=" * 70)
    print(f"PRCC FINE-TUNING — {protocol}")
    print("=" * 70)
    print(f"Dataset   : {args.data}")
    print(f"Epochs    : {args.epochs}")
    print(f"Batch     : {args.p}P x {args.k}K = {args.p * args.k}")
    print(f"LR        : {args.lr}")
    print(f"Init from : {args.init_from or 'random (scratch)'}")
    if not args.init_from:
        print()
        print("NOTE: No --init-from given. Training from scratch.")
        print("For Protocol A (>70% Rank-1) pass --init-from weights/reid_msmt17_pretrain.pt")
    print("=" * 70)
    print()

    # Load dataset — PRCC + any optional extras combined into one label space.
    # Use PRCCFolderDataset (inherits _ReIDFolderDataset) when combining so
    # UnifiedReIDDataset can merge label spaces uniformly via pid_map/clothes_map.
    extra_datasets = []
    if args.ltcc:
        extra_datasets.append(("LTCC", LTCCDataset(args.ltcc, split="train", tfms=TRAIN_TFMS)))
    celeb_path = getattr(args, "celeb_reid", "")
    if celeb_path:
        extra_datasets.append(("Celeb-reID", CelebReIDDataset(celeb_path, split="train", tfms=TRAIN_TFMS)))

    if not extra_datasets:
        # PRCC-only: use the original PRCCDataset (faster path, no offset bookkeeping)
        train_set = PRCCDataset(args.data, split="train", tfms=TRAIN_TFMS)
        print(f"OK PRCC only: {len(train_set)} images, {train_set.num_ids} identities")
    else:
        prcc_folder = PRCCFolderDataset(args.data, split="train", tfms=TRAIN_TFMS)
        parts = [prcc_folder] + [ds for _, ds in extra_datasets]
        train_set = UnifiedReIDDataset(parts)
        print(f"OK Combined dataset: {len(train_set)} images, {train_set.num_ids} identities")
        for name, ds in [("PRCC", prcc_folder)] + extra_datasets:
            print(f"  {name:10s}: {len(ds):6d} images  {ds.num_ids:4d} identities")
    print()

    # Model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    model = DisentangledReID(
        num_identities=train_set.num_ids,
        num_clothes=train_set.num_clothes,
    ).to(device)
    print(f"Model initialized on {device}")
    print(f"  ID classifier    : {train_set.num_ids} classes")
    print(f"  Cloth classifier : {train_set.num_clothes} classes")
    if args.init_from:
        print(f"Loading pretrained weights from {args.init_from} ...")
        load_pretrained(model, args.init_from)
    print()

    # CAL — clothes classifier on the retrieval embedding + adversarial loss
    cal = None
    id2clothes_mask = None
    if args.cal:
        cal = CALModule(512, train_set.num_clothes).to(device)
        # identity -> set of outfit classes, computed the same way __getitem__
        # labels them (PRCCDataset encodes outfit as pid*2+flag; Unified uses
        # already-offset labels stored in .samples)
        id2clothes_mask = torch.zeros(
            train_set.num_ids, train_set.num_clothes, dtype=torch.bool)
        is_prcc_only = not isinstance(train_set, UnifiedReIDDataset)
        for s in train_set.samples:
            _, s_pid, s_clothes = s[0], s[1], s[2]
            if is_prcc_only:
                s_clothes = s_pid * 2 + s_clothes
            id2clothes_mask[s_pid, s_clothes] = True
        id2clothes_mask = id2clothes_mask.to(device)
        multi = (id2clothes_mask.sum(1) > 1).sum().item()
        print(f"OK CAL enabled: {train_set.num_clothes} outfit classes, "
              f"{multi}/{train_set.num_ids} identities have >1 outfit "
              f"(adversarial from epoch {args.cal_start + 1})")

    # ArcFace module (if requested) — separate from model, own parameters
    arcface = None
    if args.arcface:
        arcface = ArcFaceLoss(512, train_set.num_ids, s=30.0, m=0.5).to(device)
        print(f"OK ArcFace loss: s=30, m=0.5, {train_set.num_ids} classes")
    else:
        print("OK Plain CE loss (use --arcface for better generalization)")
    print()

    # Optimizer + scheduler. The CAL classifier gets its OWN optimizer —
    # alternating optimization, its gradients must never mix with the backbone's.
    params = list(model.parameters())
    if arcface is not None:
        params += list(arcface.parameters())
    optimizer = Adam(params, lr=args.lr, weight_decay=5e-4)
    cal_optimizer = Adam(cal.parameters(), lr=args.lr) if cal is not None else None
    scheduler = make_scheduler(optimizer, warmup_epochs=5, total_epochs=args.epochs)

    # Float32 training — 256x128 still only uses ~1-2 GB on GTX 1650.
    # AMP was tried but BatchNorm in float16 produces NaN with this architecture.
    use_amp = False
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # Sampler: P identities x K images per batch
    sampler = BatchSampler(
        PKSampler(train_set, args.p, args.k),
        batch_size=args.p * args.k,
        drop_last=True
    )
    loader = DataLoader(train_set, batch_sampler=sampler, num_workers=0)

    print(f"OK DataLoader ready: {len(loader)} batches per epoch  (AMP={use_amp})")
    print()

    # Training loop
    best_loss = float('inf')
    best_epoch = 0
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm.tqdm(loader, desc=f"Epoch {epoch+1:3d}/{args.epochs}",
                        unit="batch")

        for batch_idx, (img, pid, clothes_id, cam) in enumerate(pbar):
            img = img.to(device)
            pid = pid.to(device)
            clothes_id = clothes_id.to(device)

            with torch.cuda.amp.autocast(enabled=use_amp):
                output = model(img)
                id_logits = output["id_logits"]
                triplet_feat = output["triplet"]    # PRE-BN feature (BNNeck)
                identity_feat = output["identity"]  # POST-BN feature

                # Identity branch: ArcFace (or CE) + triplet on pre-BN feature
                if arcface is not None:
                    id_loss = arcface(identity_feat, pid)
                else:
                    id_loss = nn.functional.cross_entropy(id_logits, pid,
                                                          label_smoothing=0.1)
                triplet_loss = batch_hard_triplet_loss(triplet_feat, pid)
                loss_id = id_loss + args.w_triplet * triplet_loss

                # Clothing-disentanglement branch (only if weighted in)
                loss_clothes = torch.zeros((), device=device)
                loss_decor = torch.zeros((), device=device)
                if args.w_clothes > 0 or args.w_adv > 0:
                    clothes_loss = nn.functional.cross_entropy(
                        output["clothes_logits"], clothes_id)
                    adv_loss = nn.functional.cross_entropy(
                        output["adv_id_logits"], pid)
                    loss_clothes = clothes_loss + args.w_adv * adv_loss
                if args.w_decor > 0:
                    loss_decor = decorrelation_loss(identity_feat, output["clothing"])

                # CAL adversarial term (backbone side, classifier frozen)
                loss_cal = torch.zeros((), device=device)
                if cal is not None and epoch >= args.cal_start:
                    loss_cal = cal.adversarial_loss(
                        identity_feat, id2clothes_mask[pid])

                total_loss = (loss_id +
                             args.w_clothes * loss_clothes +
                             args.w_decor * loss_decor +
                             args.w_cal * loss_cal)

            if not torch.isfinite(total_loss):
                continue

            optimizer.zero_grad()
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # CAL classifier step (feature detached — backbone untouched)
            if cal is not None:
                cal_optimizer.zero_grad()
                cal_cls_loss = cal.classifier_loss(identity_feat, clothes_id)
                cal_cls_loss.backward()
                cal_optimizer.step()

            if args.batch_delay > 0:
                import time; time.sleep(args.batch_delay)

            epoch_loss += total_loss.item()
            lr = optimizer.param_groups[0]['lr']
            pbar.set_postfix({
                'loss': f'{total_loss.item():.4f}',
                'lr': f'{lr:.2e}'
            })

        # Epoch summary
        avg_loss = epoch_loss / len(loader)
        scheduler.step()

        # When CAL's adversarial term joins the total loss its scale jumps —
        # reset best tracking so "best" is judged within the CAL regime,
        # otherwise the pre-CAL minimum wins and the CAL model is never saved.
        if cal is not None and epoch == args.cal_start:
            best_loss = float("inf")

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_epoch = epoch
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.out)
            print(f"  OK Best model saved: {args.out} (loss={avg_loss:.4f})")
        print()

    print("=" * 70)
    print(f"Training complete!")
    print(f"  Best epoch: {best_epoch + 1}")
    print(f"  Best loss: {best_loss:.4f}")
    print(f"  Weights: {args.out}")
    print()
    print("NEXT STEPS:")
    print("1. Run evaluation to see Rank-1 accuracy on PRCC test set:")
    print(f"   python -m ml.reid.evaluate --data {args.data} --weights {args.out}")
    print()
    print("2. For proper Protocol A (>70% Rank-1):")
    print("   a) Download MSMT17 (Stage 1 pretraining)")
    print("   b) Run: python -m ml.reid.train --stage pretrain --msmt17 <path>")
    print("   c) Then fine-tune on PRCC with pretrained weights")
    print()
    print("3. For Protocol B (cross-domain, 45-55% Rank-1):")
    print("   a) Download DeepChange + COCAS")
    print("   b) Fine-tune on those datasets instead")
    print("   c) Evaluate zero-shot on PRCC")
    print("=" * 70)


if __name__ == "__main__":
    main()
