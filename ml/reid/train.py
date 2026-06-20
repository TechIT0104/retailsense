"""Two-stage re-ID training (see ml/datasets/README.md for the full recipe).

STAGE 1 — backbone pretraining on MSMT17 (clothing losses ~off):
  python -m ml.reid.train --stage pretrain --msmt17 ml/datasets/data/msmt17 \
      --epochs 40 --out weights/reid_msmt17_pretrain.pt

STAGE 2 — cloth-changing fine-tune on DeepChange (+ COCAS if you have it):
  python -m ml.reid.train --stage finetune \
      --deepchange ml/datasets/data/deepchange \
      [--cocas ml/datasets/data/cocas] \
      --init-from weights/reid_msmt17_pretrain.pt \
      --epochs 60 --out weights/reid_cmied.pt

Then evaluate zero-shot on the held-out PRCC benchmark:
  python -m ml.reid.evaluate --data ml/datasets/data/prcc --weights weights/reid_cmied.pt

Do NOT skip Stage 1 — fine-tuning a raw ImageNet backbone directly on
cloth-changing data underperforms significantly.

Losses: ID cross-entropy + batch-hard triplet (identity branch)
      + clothing cross-entropy + adversarial ID via gradient reversal
        (clothing branch) + branch decorrelation.
Optimizer: Adam lr=3e-4, 10-epoch linear warmup, cosine decay.

Compute: A100 (Colab Pro+) — Stage 1 ~5-7h, Stage 2 ~4-6h.
         Kaggle T4 works but expect ~3-4x those times; reduce --epochs.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import BatchSampler, DataLoader

from edge.reid.model import DisentangledReID, decorrelation_loss
from ml.reid.dataset import PKSampler, batch_hard_triplet_loss


def make_scheduler(optimizer, warmup_epochs: int, total_epochs: int):
    def fn(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        t = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * t))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def load_pretrained(model: DisentangledReID, path: str):
    """Load Stage-1 weights, skipping classifier heads (label spaces differ)."""
    state = torch.load(path, map_location="cpu")
    own = model.state_dict()
    kept = {k: v for k, v in state.items()
            if k in own and own[k].shape == v.shape
            and not k.startswith(("id_classifier", "clothes_classifier",
                                  "adv_id_classifier"))}
    model.load_state_dict(kept, strict=False)
    print(f"loaded {len(kept)}/{len(own)} tensors from {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pretrain", "finetune"],
                    default="finetune")
    ap.add_argument("--msmt17", default="")
    ap.add_argument("--deepchange", default="")
    ap.add_argument("--cocas", default="")
    ap.add_argument("--ltcc", default="",
                    help="LTCC root (public DeepChange replacement)")
    ap.add_argument("--celeb-reid", default="",
                    help="Celeb-reID root (public COCAS replacement)")
    ap.add_argument("--market1501", default="",
                    help="Market-1501 root (identity diversity, on Kaggle)")
    ap.add_argument("--init-from", default="",
                    help="Stage-1 weights to start finetune from")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--p", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="weights/reid_cmied.pt")
    ap.add_argument("--w-triplet", type=float, default=1.0)
    ap.add_argument("--w-clothes", type=float, default=None,
                    help="default: 0.0 for pretrain, 0.5 for finetune")
    ap.add_argument("--w-adv", type=float, default=None)
    ap.add_argument("--w-decor", type=float, default=None)
    ap.add_argument("--batch-delay", type=float, default=0.0,
                    help="Sleep seconds between batches to reduce GPU heat (e.g. 0.4)")
    args = ap.parse_args()

    # stage-dependent loss weights: clothing disentanglement only matters
    # in Stage 2 (MSMT17 has no clothing labels)
    is_pre = args.stage == "pretrain"
    w_clothes = args.w_clothes if args.w_clothes is not None else (0.0 if is_pre else 0.5)
    w_adv = args.w_adv if args.w_adv is not None else (0.0 if is_pre else 0.5)
    w_decor = args.w_decor if args.w_decor is not None else (0.0 if is_pre else 10.0)

    from ml.reid.datasets_multi import build_training_set
    train_set = build_training_set(
        args.stage, args.msmt17,
        deepchange=args.deepchange, cocas=args.cocas,
        ltcc=args.ltcc,
        celeb_reid=getattr(args, "celeb_reid", ""),
        market1501=args.market1501,
    )
    print(f"stage={args.stage}: {len(train_set)} images, "
          f"{train_set.num_ids} identities, {train_set.num_clothes} outfits")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sampler = BatchSampler(PKSampler(train_set, args.p, args.k),
                           batch_size=args.p * args.k, drop_last=True)
    # num_workers=0 on Windows to avoid multiprocessing hang
    num_workers = 0 if hasattr(__import__('sys'), 'platform') and 'win' in __import__('sys').platform else 4
    loader = DataLoader(train_set, batch_sampler=sampler, num_workers=num_workers)
    print(f"DataLoader ready: {len(sampler)} batches per epoch", flush=True)

    model = DisentangledReID(num_identities=train_set.num_ids,
                             num_clothes=train_set.num_clothes).to(device)
    print(f"Model initialized on {device}", flush=True)
    if args.init_from:
        load_pretrained(model, args.init_from)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)
    sched = make_scheduler(opt, warmup_epochs=10, total_epochs=args.epochs)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    use_amp = False  # BatchNorm in float16 causes NaN; 256x128 fits in float32
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    print(f"Training starting ({args.epochs} epochs, AMP={use_amp}, loss weights: w_clothes={w_clothes}, w_adv={w_adv}, w_decor={w_decor})", flush=True)
    for epoch in range(args.epochs):
        model.train()
        totals = {"id": 0.0, "tri": 0.0, "cl": 0.0, "adv": 0.0, "dec": 0.0}
        n = 0
        for imgs, pids, clothes_ids, _ in loader:
            imgs, pids = imgs.to(device), pids.to(device)
            clothes_ids = clothes_ids.to(device)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(imgs)
                l_id = ce(out["id_logits"], pids)
                l_tri = batch_hard_triplet_loss(out["triplet"], pids)  # PRE-BN (BNNeck)
                l_cl = ce(out["clothes_logits"], clothes_ids) if w_clothes else torch.zeros((), device=device)
                l_adv = ce(out["adv_id_logits"], pids) if w_adv else torch.zeros((), device=device)
                l_dec = decorrelation_loss(out["identity"], out["clothing"]) if w_decor else torch.zeros((), device=device)
                loss = (l_id + args.w_triplet * l_tri + w_clothes * l_cl
                        + w_adv * l_adv + w_decor * l_dec)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if args.batch_delay > 0:
                import time; time.sleep(args.batch_delay)
            for k_, v in zip(totals, (l_id, l_tri, l_cl, l_adv, l_dec)):
                totals[k_] += float(v)
            n += 1
        sched.step()
        print(f"epoch {epoch + 1}/{args.epochs} "
              + " ".join(f"{k_}={v / max(1, n):.3f}" for k_, v in totals.items()), flush=True)
        if (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            torch.save(model.state_dict(), args.out)
            print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
