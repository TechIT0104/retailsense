# Protocol A vs Protocol B — Quick Reference

## Side-by-Side Comparison

| Aspect | **Protocol A (Standard)** | **Protocol B (Cross-Domain)** |
|---|---|---|
| **Name** | Standard (Comparable to Published) | Cross-Domain Generalization |
| **Purpose** | Replicate published re-ID numbers | Measure real-world generalization |
| **Interview Use** | "I match SOTA benchmarks" | "I understand domain gap realistically" |
| **Difficulty** | Easy (train on test data) | Hard (zero-shot to new domain) |
| **Compute Time** | 10-13 hours total | 10-13 hours total |
| **Files Needed** | MSMT17 + PRCC | MSMT17 + DeepChange + COCAS |

---

## Stage 1: Pretraining (Identical for both)

```
MSMT17 (4,101 identities, 126K images, 15 cameras)
            ↓ 40 epochs, ResNet-50 backbone
    weights/reid_msmt17_pretrain.pt
```

**Same for both protocols.** Time: 5-7 hours (A100)

```bash
# Run this ONCE
python -m ml.reid.train --stage pretrain \
    --msmt17 ml/datasets/data/MSMT17_V2 \
    --epochs 40 \
    --out ml/weights/reid_msmt17_pretrain.pt
```

---

## Stage 2: Fine-tuning (DIFFERENT between protocols)

### Protocol A Fine-tuning

```
weights/reid_msmt17_pretrain.pt
       +
  PRCC TRAIN SPLIT (official, identity-disjoint)
  221 identities, using OFFICIAL train/test split
       ↓ 60 epochs
weights/reid_prcc_finetuned.pt
```

**Key point:** Using PRCC's OFFICIAL identity-disjoint train split (provided with dataset).

```bash
python -m ml.reid.train --stage finetune \
    --prcc ml/datasets/data/prcc \
    --init-from ml/weights/reid_msmt17_pretrain.pt \
    --epochs 60 \
    --out ml/weights/reid_prcc_finetuned.pt
```

Time: 4-6 hours (A100)

### Protocol B Fine-tuning

```
weights/reid_msmt17_pretrain.pt
       +
  DeepChange (1,121 identities, 178K images)
  +
  COCAS (5,266 identities, 62K images)
       ↓ 60 epochs
weights/reid_deepchange_cocas.pt
```

**Key point:** Training on DIFFERENT datasets (not PRCC). This is the "no cheating" version.

```bash
python -m ml.reid.train --stage finetune \
    --deepchange ml/datasets/data/deepchange \
    --cocas ml/datasets/data/cocas \
    --init-from ml/weights/reid_msmt17_pretrain.pt \
    --epochs 60 \
    --out ml/weights/reid_deepchange_cocas.pt
```

Time: 4-6 hours (A100)

---

## Stage 3: Evaluation (Different test conditions)

### Protocol A Evaluation

```
Test on: PRCC TEST SPLIT (identity-disjoint from training)
Model trained on: PRCC TRAIN SPLIT
Gallery: Cameras A + B (from test split)
Query:   Camera C (from test split) ← different clothes
         ↓
    Rank-1: >70%  (Expected)
    mAP:    >0.65 (Expected)
```

**Why high accuracy:** Model has seen PRCC identities during training. Camera C is a different view of the same people the model already knows.

```bash
python -m ml.reid.evaluate_protocols --protocol a \
    --prcc ml/datasets/data/prcc \
    --weights ml/weights/reid_prcc_finetuned.pt
```

### Protocol B Evaluation

```
Test on: PRCC TEST SPLIT (never seen before)
Model trained on: DeepChange + COCAS (completely different people)
Gallery: Cameras A + B (from test split)
Query:   Camera C (from test split) ← different clothes
         ↓
    Rank-1: 45-55%  (Expected — harder!)
    mAP:    0.35-0.45 (Expected — domain gap)
```

**Why lower accuracy:** Model has NEVER seen PRCC identities. Must generalize to a completely new domain. This is what your RetailSense will face in production.

```bash
python -m ml.reid.evaluate_protocols --protocol b \
    --prcc ml/datasets/data/prcc \
    --weights ml/weights/reid_deepchange_cocas.pt
```

---

## Example Results

### Protocol A Results (In-Domain)

```
Rank-1 Accuracy:  72.45%  ← ✓ High (expected, trained on PRCC)
Rank-5 Accuracy:  91.23%
mAP:              0.6534
Gallery size:     442
Query size:       221
```

### Protocol B Results (Cross-Domain)

```
Rank-1 Accuracy:  48.76%  ← ⚠️ Lower (expected, zero-shot)
Rank-5 Accuracy:  72.34%
mAP:              0.4128
Gallery size:     442
Query size:       221
```

### Domain Gap Analysis

```
Protocol A (in-domain):    72.45%
Protocol B (cross-domain): 48.76%
                           ------
Domain gap:                23.69% drop

This is NORMAL for re-ID. Published papers show 20-30% drops.
Your RetailSense will likely see similar drops when deployed to new stores.
```

---

## What to Report in Interviews

### Version 1 (Only Protocol A)

> "I achieved >70% Rank-1 accuracy on PRCC cloth-changing re-ID dataset, matching published CMIED-Net benchmarks."

**Problem:** This sounds like you just copied a published baseline.

### Version 2 (Both Protocols — BETTER)

> "I implemented two evaluation protocols. Protocol A (72% Rank-1) matches published CMIED-Net numbers using the standard in-domain evaluation. Protocol B (48% Rank-1) measures cross-domain generalization by training on DeepChange+COCAS and testing zero-shot on PRCC. The 24% domain gap is realistic — it's what my system will face in production stores with different clothing, poses, and lighting. Understanding both numbers is more important than optimizing for one benchmark."

**Why this is better:**
- Shows evaluation rigor
- Demonstrates you understand domain adaptation
- Shows realistic thinking about deployment
- Makes you stand out as someone who understands ML deeply

---

## Common Mistakes to Avoid

❌ **Mistake 1:** Using random 80/20 split instead of official identity-disjoint split
- Result: Leaked identities across train/test, inflated numbers
- Fix: ALWAYS use `train_id_disjoint.txt` from DeepChange and PRCC

❌ **Mistake 2:** Training and testing on PRCC for Protocol B
- Result: No cross-domain test, meaningless Protocol B
- Fix: For Protocol B, train on DeepChange+COCAS, test on PRCC

❌ **Mistake 3:** Only reporting Protocol A numbers
- Result: Looks like you're just benchmarking, not understanding
- Fix: Report BOTH and explain the gap

❌ **Mistake 4:** Confusing which weights correspond to which protocol
- Result: Evaluating wrong model with wrong weights
- Fix: Use clear naming:
  - `reid_prcc_finetuned.pt` → Protocol A
  - `reid_deepchange_cocas.pt` → Protocol B

---

## Debug Checklist

If your numbers don't match expected ranges:

### Protocol A Not >70%?

- [ ] Verify using OFFICIAL PRCC train/test split (not random 80/20)
  ```bash
  # Check for presence of official split file
  ls ml/datasets/data/prcc/annotation/train_test_split.txt
  ```
- [ ] Verify MSMT17 pretraining converged (loss should be < 2.5)
- [ ] Check batch size (should be 256 for pretrain, 128 for finetune)
- [ ] Verify learning rate schedule (warmup + cosine decay)

### Protocol B Not 45-55%?

- [ ] Verify using DeepChange + COCAS (not PRCC)
  ```bash
  # Check ONLY these directories used
  ls ml/datasets/data/deepchange/
  ls ml/datasets/data/cocas/
  # Should NOT appear: ml/datasets/data/prcc/
  ```
- [ ] Verify official DeepChange splits are used
- [ ] If >70%: You might be accidentally using PRCC training data
- [ ] If <40%: Your model might not be training properly (check loss curves)

---

## File Organization Reminder

After training, you should have:

```
ml/
├── weights/
│   ├── reid_msmt17_pretrain.pt              ← Used by both
│   ├── reid_msmt17_pretrain_pb.pt           ← (optional: separate seed)
│   ├── reid_prcc_finetuned.pt               ← Protocol A
│   └── reid_deepchange_cocas.pt             ← Protocol B
├── eval_results/
│   ├── protocol_a.json                      ← ~72% Rank-1
│   └── protocol_b.json                      ← ~48% Rank-1
└── [other directories...]
```

---

**Remember:** Protocol B (45-55% Rank-1) is actually MORE impressive than Protocol A (72% Rank-1) because it's harder and more honest. In interviews, explaining why the gap exists and what it means for real deployment will make you stand out.

Good luck! 🎯
