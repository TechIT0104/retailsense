RetailSense Dataset Training Setup — Complete Implementation Guide
=====================================================================

## What You've Just Received

Four comprehensive guides to train cloth-invariant re-ID and trajectory models using corrected protocols:

📖 **ml/TRAINING_GUIDE.md**
   - Complete step-by-step training guide for both Protocol A & B
   - Compute cost estimates
   - Interview talking points

📖 **ml/DATASET_SETUP.md**
   - How to download each dataset (MSMT17, DeepChange, COCAS, PRCC)
   - Directory structure after download
   - Verification checklist

📖 **ml/PROTOCOL_COMPARISON.md**
   - Side-by-side comparison of Protocol A vs B
   - Expected results for each protocol
   - Common mistakes to avoid
   - Debug checklist

📋 **ml/TRAINING_CHECKLIST.md**
   - Tick-by-tick checklist for entire training pipeline
   - Timeline breakdown (10-14 days total)
   - Support troubleshooting

📊 **ml/reid/evaluate_protocols.py**
   - Python script to run both Protocol A and B evaluation
   - Handles in-domain and cross-domain testing automatically

🔧 **ml/trajectory/synthetic_generator.py**
   - Generate 50,000 synthetic retail trajectories for pre-training
   - Behaviorally realistic (zone dwell times, customer flows)

🛠️ **ml/datasets/setup_datasets.sh**
   - Automated directory creation and download instructions
   - Run: bash ml/datasets/setup_datasets.sh

---

## Quick Start (Right Now)

### 1. Create directory structure
```bash
cd retailsense
bash ml/datasets/setup_datasets.sh
```

### 2. Read the dataset download instructions
```bash
cat ml/datasets/DOWNLOAD_INSTRUCTIONS.txt
```

### 3. Begin requesting access (takes 1-3 days)
- MSMT17: https://arxiv.org/abs/1711.08565 (search GitHub/Kaggle/Zenodo)
- DeepChange: https://arxiv.org/abs/2105.14685 (search GitHub/Zenodo)
- COCAS: https://arxiv.org/pdf/2005.07862 (search GitHub/Zenodo)
- PRCC: https://arxiv.org/abs/2005.14654 (search GitHub/Zenodo)

---

## Dataset Overview

| Dataset | Size | Purpose | Access Time |
|---------|------|---------|------------|
| MSMT17 | 32GB | Backbone pretraining (4K identities) | 1-2 days |
| DeepChange | 45GB | Fine-tune Protocol B (cloth-changing) | Immediate |
| COCAS | 12GB | Add identity diversity | 1-3 days |
| PRCC | 11GB | Evaluation benchmark ONLY | 2-3 days |
| **Total** | **100GB** | **Both protocols** | **2-3 weeks** |

---

## Training Timeline

```
Days 1-3:   Request access to MSMT17 + PRCC
Days 4-6:   Download all datasets (~100GB)
Day 7:      Environment setup
Day 8:      Protocol A training (pretrain + finetune + eval) — 10-13h compute
Day 9:      Protocol B training (pretrain + finetune + eval) — 10-13h compute
Day 10:     Trajectory synthesis + training
Day 10+:    Documentation & interview prep

Total: 2-3 weeks (mostly waiting for access & downloads)
```

---

## What "Corrected Protocols" Means

### Protocol A (Standard)
- Train: MSMT17 → PRCC (using official train split)
- Test: PRCC test split
- Expected: **>70% Rank-1**
- Use case: Replicate published benchmarks

### Protocol B (Corrected - More Honest)
- Train: MSMT17 → DeepChange + COCAS (NOT PRCC)
- Test: PRCC test split (zero-shot, domain-shifted)
- Expected: **45-55% Rank-1**
- Use case: Real-world generalization testing

**Key insight:** The 20-25% drop between Protocol A and B is real and important to understand. It's the difference between "I match published numbers" and "I understand realistic deployment constraints."

---

## Files Added/Modified

```
ml/
├── TRAINING_GUIDE.md                       ✨ NEW (detailed training guide)
├── PROTOCOL_COMPARISON.md                  ✨ NEW (A vs B comparison)
├── TRAINING_CHECKLIST.md                   ✨ NEW (tick-by-tick checklist)
├── reid/
│   ├── train.py                            (existing, now used with both protocols)
│   └── evaluate_protocols.py                ✨ NEW (Protocol A & B evaluation)
├── trajectory/
│   └── synthetic_generator.py               ✨ NEW (50K synthetic trajectories)
├── datasets/
│   ├── DATASET_SETUP.md                    ✨ NEW (detailed download guide)
│   ├── setup_datasets.sh                   ✨ NEW (automated setup)
│   └── DOWNLOAD_INSTRUCTIONS.txt           ✨ NEW (dataset access instructions)
└── eval_results/                           ✨ NEW (directory for evaluation results)
    ├── protocol_a.json                     (will be created after training)
    └── protocol_b.json                     (will be created after training)
```

---

## Critical Implementation Details (From Corrections)

### 1. Official Splits Required
- **DeepChange:** Must use `train_id_disjoint.txt` (NOT random 80/20)
- **PRCC:** Must use `train_test_split.txt` (identity-disjoint)
- **Why:** Random splits leak identities across train/test, inflating reported accuracy

### 2. No Dataset Contamination
- Protocol A uses: MSMT17 (pretrain) + PRCC train (finetune)
- Protocol B uses: MSMT17 (pretrain) + DeepChange+COCAS (finetune)
- These must be completely separate training runs

### 3. Both Protocols Matter for Interviews
- **Only Protocol A (72%):** Looks like you're just benchmarking
- **Both A (72%) + B (48%):** Shows you understand domain gap and deployment reality
- Explaining the gap is MORE impressive than hiding it

---

## Next Actions (Checklist)

- [ ] Run `bash ml/datasets/setup_datasets.sh`
- [ ] Read `ml/datasets/DOWNLOAD_INSTRUCTIONS.txt`
- [ ] Request access to MSMT17 (http://www.isee-ai.cn/~yangqize/msmt17.html)
- [ ] Request access to PRCC (https://www.isee-ai.cn/~yangqize/clothing.html)
- [ ] Start downloading DeepChange + COCAS while waiting for MSMT17/PRCC approval
- [ ] After 2-3 days, download all 4 datasets in parallel to external SSD
- [ ] Run `bash ml/datasets/verify_datasets.sh` to verify structure
- [ ] Follow steps in `ml/TRAINING_GUIDE.md` for training
- [ ] Report BOTH Protocol A and B results in interviews

---

## Storage & Compute Recommendations

**Storage:**
- 100GB needed
- Use external SSD if laptop is tight
- Or Google Drive / AWS S3

**Compute (for fastest training):**
- Google Colab Pro+ (A100, $10/month) — 10-13 hours total
- Kaggle free (T4) — 30-40 hours spread over week
- Local RTX 4090 — 5-7 hours (if you have one)

---

## References

- MSMT17: https://arxiv.org/abs/1711.08565
- DeepChange: https://arxiv.org/abs/2105.14685
- COCAS: https://arxiv.org/pdf/2005.07862
- PRCC: https://arxiv.org/abs/2005.14654
- CMIED-Net: https://www.researchgate.net/publication/395146276
- Synthetic Trajectories: https://arxiv.org/pdf/2407.11081

---

## Contact & Support

If stuck:
1. Check `ml/TRAINING_GUIDE.md` troubleshooting section
2. Check `ml/PROTOCOL_COMPARISON.md` debug checklist
3. Review `ml/TRAINING_CHECKLIST.md` for phase-by-phase breakdown
4. Check directory structure: `bash ml/datasets/verify_datasets.sh`

---

**Status: Ready for dataset download phase ✅**

Last updated: 2026-06-11
Next milestone: Complete Protocol A training (est. Day 8)
