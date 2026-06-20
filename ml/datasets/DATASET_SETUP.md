# RetailSense Re-ID Dataset Setup Guide

## Overview

This guide walks through downloading and organizing datasets for cloth-invariant re-ID model training.

**Total Storage Required:** ~100GB
**Training Hardware:** Google Colab Pro+ (A100) or Kaggle (T4)
**Timeline:** 2-3 weeks to collect all datasets + 10-12 hours compute time

---

## Dataset Breakdown

### 1. MSMT17 (Pretraining — Stage 1)
**Size:** 32GB  
**Identities:** 4,101 | **Images:** 126,441 | **Cameras:** 15  
**Purpose:** General backbone feature learning (indoor + outdoor scenes)

**Download:**
1. Paper: https://arxiv.org/abs/1711.08565
2. Search for dataset:
   - Try: GitHub search "MSMT17 person re-id" + sort by stars
   - Try: Kaggle https://kaggle.com/datasets?search=msmt17
   - Try: Zenodo https://zenodo.org (search "MSMT17")
   - Try: Author's university/research page
   - Try: Contact paper authors (email in paper)
3. Download: `MSMT17_V2.zip` (~32GB)
   - If prompted for request form, fill it (takes 1-2 days)

**Installation:**
```bash
unzip MSMT17_V2.zip -d ml/datasets/data/
# Should create: ml/datasets/data/MSMT17_V2/
```

**Verification:**
```bash
ls ml/datasets/data/MSMT17_V2/
# Should contain: bounding_box_train/, bounding_box_test/, query/
```

---

### 2. DeepChange (Fine-tuning — Primary)
**Size:** 45GB  
**Identities:** 1,121 | **Images:** 178,407 | **Cameras:** 17 | **Timespan:** 12 months  
**Purpose:** Cloth-changing training (PRIMARY dataset — use official train/test splits)

**Download:**
1. Paper: https://arxiv.org/abs/2105.14685
2. Search for dataset:
   - Try: GitHub search "DeepChange" + person re-id
   - Try: Zenodo https://zenodo.org (search "DeepChange")
   - Try: Author's university/research page
   - Try: Contact paper authors (email in paper)
3. Download: `DeepChange_release.zip` or similar (~45GB)

**Installation:**
```bash
unzip DeepChange_release.zip -d ml/datasets/data/
# Should create: ml/datasets/data/deepchange/
```

**CRITICAL:** Use official identity-disjoint splits included in the dataset, NOT random 80/20 split.
```bash
# Official splits should have:
# ml/datasets/data/deepchange/train_id_disjoint.txt
# ml/datasets/data/deepchange/test_id_disjoint.txt
```

---

### 3. COCAS (Fine-tuning — Secondary/Diversity)
**Size:** 12GB  
**Identities:** 5,266 | **Images:** 62,382 | **Cameras:** 8  
**Purpose:** Additional identity diversity during fine-tuning

**Download:**
1. Paper: https://arxiv.org/pdf/2005.07862
2. Search for dataset:
   - Try: GitHub search "COCAS" + "re-id" or author name
   - Try: Zenodo https://zenodo.org (search "COCAS")
   - Try: Author's university/research page
   - Try: Contact paper authors (email in paper) — many share upon request
3. Download: `COCAS.zip` (~12GB)

**Installation:**
```bash
unzip COCAS.zip -d ml/datasets/data/
# Should create: ml/datasets/data/cocas/
```

---

### 4. PRCC (Evaluation ONLY — Held-out Benchmark)
**Size:** 11GB  
**Identities:** 221 | **Images:** 33,698 | **Cameras:** 3 (A, B=same clothes | C=different clothes)  
**Purpose:** Held-out evaluation benchmark (DO NOT USE FOR TRAINING)

**Download:**
1. Paper: https://arxiv.org/abs/2005.14654
2. Search for dataset:
   - Try: GitHub search "PRCC" + "person re-id" + "clothing"
   - Try: Zenodo https://zenodo.org (search "PRCC")
   - Try: Author's university/research page (check paper author affiliations)
   - Try: Contact paper authors (email in paper) — usually very responsive for PRCC
3. Download: `PRCC.zip` (~11GB)

**Installation:**
```bash
unzip PRCC.zip -d ml/datasets/data/
# Should create: ml/datasets/data/prcc/
```

**Naming Convention:**
```
prcc/rgb/
├── train/
│   └── P00001/
│       ├── 00001_cA_1.jpg   # Camera A (same clothes as B)
│       ├── 00001_cB_1.jpg   # Camera B
│       └── 00001_cC_1.jpg   # Camera C (DIFFERENT clothes)
├── val/...
└── test/...
```

---

## Directory Structure After Download

```
ml/datasets/data/
├── MSMT17_V2/                          # 32GB — Pretraining
│   ├── bounding_box_train/
│   ├── bounding_box_test/
│   └── query/
├── deepchange/                         # 45GB — Stage 2 fine-tuning
│   ├── image/
│   ├── train_id_disjoint.txt           # OFFICIAL SPLIT (use this!)
│   └── test_id_disjoint.txt
├── cocas/                              # 12GB — Additional diversity
│   ├── image/
│   ├── train_split.txt
│   └── test_split.txt
└── prcc/                               # 11GB — Evaluation ONLY
    ├── rgb/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── annotation/
        ├── train_test_split.txt        # Use official splits
```

---

## Download Script

Run this to automate folder creation (but you must manually download files):

```bash
# Create directory structure
mkdir -p ml/datasets/data/{MSMT17_V2,deepchange,cocas,prcc}

# Verify storage available
df -h ml/datasets/data/
# Should show ~120GB free
```

---

## Training Pipeline

After all datasets are in place:

### Protocol A — Standard (Comparable to Published)
```bash
# Stage 1: MSMT17 pretraining
python -m ml.reid.train --stage pretrain \
    --msmt17 ml/datasets/data/MSMT17_V2 \
    --epochs 40 \
    --out ml/weights/reid_msmt17_pretrain.pt

# Stage 2: PRCC train split fine-tuning (using official splits)
python -m ml.reid.train --stage finetune \
    --prcc-train ml/datasets/data/prcc \
    --init-from ml/weights/reid_msmt17_pretrain.pt \
    --epochs 60 \
    --out ml/weights/reid_prcc_finetuned.pt

# Evaluate on PRCC test split
python -m ml.reid.evaluate --protocol a \
    --data ml/datasets/data/prcc \
    --weights ml/weights/reid_prcc_finetuned.pt
# Expected: >70% Rank-1 (comparable to published)
```

### Protocol B — Cross-Domain (Generalization Test)
```bash
# Stage 1: MSMT17 pretraining (same as Protocol A)
python -m ml.reid.train --stage pretrain \
    --msmt17 ml/datasets/data/MSMT17_V2 \
    --epochs 40 \
    --out ml/weights/reid_msmt17_pretrain.pt

# Stage 2: DeepChange + COCAS fine-tuning (official splits)
python -m ml.reid.train --stage finetune \
    --deepchange ml/datasets/data/deepchange \
    --cocas ml/datasets/data/cocas \
    --init-from ml/weights/reid_msmt17_pretrain.pt \
    --epochs 60 \
    --out ml/weights/reid_deepchange_cocas.pt

# Evaluate zero-shot on PRCC (cross-domain)
python -m ml.reid.evaluate --protocol b \
    --data ml/datasets/data/prcc \
    --weights ml/weights/reid_deepchange_cocas.pt
# Expected: 45-55% Rank-1 (harder, more realistic)
```

---

## Compute Recommendations

| Environment | MSMT17 Pretrain | DeepChange Fine-tune | Total Time |
|---|---|---|---|
| Google Colab Pro+ (A100) | 5-7h | 4-6h | **10-13h** |
| Kaggle (T4 GPU) | 16-20h | 15-18h | **31-38h** (over 2-3 days) |
| RTX 4090 (local) | 3-4h | 2-3h | **5-7h** |

**Recommendation:** Use Google Colab Pro+ ($10/month) for fastest training. Split into 2 sessions if needed.

---

## Next Steps

1. ✅ Request PRCC and MSMT17 access (takes 1-2 days)
2. ✅ Download all 4 datasets in parallel using multiple machines/browser tabs
3. ✅ Organize into `ml/datasets/data/` structure
4. ✅ Run Protocol A first (should get >70% Rank-1)
5. ✅ Run Protocol B for cross-domain generalization test
6. ✅ Report both numbers in interviews + explain the domain gap

---

## Troubleshooting

**"Permission denied" on dataset folder?**
```bash
chmod -R 755 ml/datasets/data/
```

**"Out of storage" during unzip?**
```bash
# Use external SSD or cloud storage (Google Drive, AWS S3)
# Mount to: ml/datasets/data/
```

**Datasets corrupted after download?**
```bash
# Verify checksums (if provided)
sha256sum MSMT17_V2.zip
# Compare with official website
```

---

## References

- MSMT17: https://arxiv.org/abs/1711.08565
- DeepChange: https://arxiv.org/abs/2105.14685
- COCAS: https://arxiv.org/pdf/2005.07862
- PRCC: https://arxiv.org/abs/2005.14654
- Training methodology: CMIED-Net (2025), https://www.researchgate.net/publication/395146276
