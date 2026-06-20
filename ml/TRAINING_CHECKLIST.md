# RetailSense Training Checklist

Complete this checklist to ensure your training pipeline is set up correctly.

---

## Phase 1: Request Access (Days 1-3)

- [ ] **MSMT17**: Paper https://arxiv.org/abs/1711.08565
  - Search: GitHub "MSMT17 person re-id" or Kaggle or Zenodo
  - May require request form (takes 1-2 days)
  - Status: _________________
  - Date received: __________

- [ ] **DeepChange**: Paper https://arxiv.org/abs/2105.14685
  - Search: GitHub "DeepChange" + "re-id" or Zenodo
  - Usually available as release or direct download
  - Status: _________________
  - Date received: __________

- [ ] **COCAS**: Paper https://arxiv.org/pdf/2005.07862
  - Search: GitHub "COCAS" + "re-id" or Zenodo or contact authors
  - May require email request
  - Status: _________________
  - Date received: __________

- [ ] **PRCC**: Paper https://arxiv.org/abs/2005.14654
  - Search: GitHub "PRCC" + "clothing" or Zenodo or contact authors
  - May require request form (takes 2-3 days)
  - Status: _________________
  - Date received: __________

---

## Phase 2: Download & Organize (Days 4-6)

- [ ] **MSMT17_V2.zip** (~32GB)
  - Location: `ml/datasets/data/MSMT17_V2/`
  - Verify: `ls ml/datasets/data/MSMT17_V2/bounding_box_train/` shows image folders
  - ✓ Done: ____

- [ ] **DeepChange** (~45GB)
  - Location: `ml/datasets/data/deepchange/`
  - Verify: File contains `train_id_disjoint.txt` (NOT custom 80/20)
  - ✓ Done: ____

- [ ] **COCAS** (~12GB)
  - Location: `ml/datasets/data/cocas/`
  - Verify: File contains `train_split.txt` and `test_split.txt`
  - ✓ Done: ____

- [ ] **PRCC** (~11GB)
  - Location: `ml/datasets/data/prcc/`
  - Verify: `ls ml/datasets/data/prcc/rgb/train/*/` shows P00001, P00002, etc.
  - Verify: P00001 contains files like `00001_cA_1.jpg`, `00001_cB_1.jpg`, `00001_cC_1.jpg`
  - ✓ Done: ____

- [ ] Check total storage used:
  ```bash
  du -sh ml/datasets/data/
  # Should show ~100GB
  ```
  - Size: __________ GB
  - ✓ Done: ____

---

## Phase 3: Environment Setup (Day 7)

- [ ] Install PyTorch with CUDA support
  ```bash
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
  ```
  - ✓ Done: ____

- [ ] Install training dependencies
  ```bash
  pip install -r ml/requirements-ml.txt
  ```
  - ✓ Done: ____

- [ ] Create weights directory
  ```bash
  mkdir -p ml/weights ml/eval_results
  ```
  - ✓ Done: ____

- [ ] Verify code structure
  ```bash
  ls ml/reid/
  # Should contain: train.py, evaluate_protocols.py, model.py, dataset.py, gallery.py
  ```
  - ✓ Done: ____

---

## Phase 4: Protocol A Training (Days 8-10)

### Pretrain on MSMT17

```bash
python -m ml.reid.train --stage pretrain \
    --msmt17 ml/datasets/data/MSMT17_V2 \
    --epochs 40 \
    --batch-size 256 \
    --out ml/weights/reid_msmt17_pretrain.pt
```

- [ ] Training started: ____________
- [ ] Estimated time: 5-7 hours (A100) / 16-20 hours (T4)
- [ ] Check GPU memory usage: `nvidia-smi` during training
- [ ] Training completed: ____________
- [ ] Output file size: `ls -lh ml/weights/reid_msmt17_pretrain.pt`
  - Size: __________ MB
  - ✓ Done: ____

### Fine-tune on PRCC

```bash
python -m ml.reid.train --stage finetune \
    --prcc ml/datasets/data/prcc \
    --init-from ml/weights/reid_msmt17_pretrain.pt \
    --epochs 60 \
    --batch-size 128 \
    --out ml/weights/reid_prcc_finetuned.pt
```

- [ ] Training started: ____________
- [ ] Estimated time: 4-6 hours (A100) / 15-18 hours (T4)
- [ ] Training completed: ____________
- [ ] Output file size: `ls -lh ml/weights/reid_prcc_finetuned.pt`
  - Size: __________ MB
  - ✓ Done: ____

### Evaluate Protocol A

```bash
python -m ml.reid.evaluate_protocols --protocol a \
    --prcc ml/datasets/data/prcc \
    --weights ml/weights/reid_prcc_finetuned.pt
```

- [ ] Evaluation started: ____________
- [ ] Evaluation completed: ____________
- [ ] **Rank-1 Accuracy**: __________ %
- [ ] **mAP**: __________
- [ ] Results saved to: `ml/eval_results/protocol_a.json`
- [ ] ✓ Target achieved (>70% Rank-1): ____________

---

## Phase 5: Protocol B Training (Days 11-13)

### Pretrain on MSMT17 (again, but fresh seed)

```bash
python -m ml.reid.train --stage pretrain \
    --msmt17 ml/datasets/data/MSMT17_V2 \
    --epochs 40 \
    --seed 123 \
    --out ml/weights/reid_msmt17_pretrain_pb.pt
```

- [ ] Training completed: ____________
- [ ] ✓ Done: ____

### Fine-tune on DeepChange + COCAS

```bash
python -m ml.reid.train --stage finetune \
    --deepchange ml/datasets/data/deepchange \
    --cocas ml/datasets/data/cocas \
    --init-from ml/weights/reid_msmt17_pretrain_pb.pt \
    --epochs 60 \
    --batch-size 128 \
    --out ml/weights/reid_deepchange_cocas.pt
```

- [ ] Training started: ____________
- [ ] Training completed: ____________
- [ ] Output file: `ml/weights/reid_deepchange_cocas.pt` exists
- [ ] ✓ Done: ____

### Evaluate Protocol B (Zero-Shot on PRCC)

```bash
python -m ml.reid.evaluate_protocols --protocol b \
    --prcc ml/datasets/data/prcc \
    --weights ml/weights/reid_deepchange_cocas.pt
```

- [ ] Evaluation started: ____________
- [ ] Evaluation completed: ____________
- [ ] **Rank-1 Accuracy**: __________ %
- [ ] **mAP**: __________
- [ ] Results saved to: `ml/eval_results/protocol_b.json`
- [ ] ✓ Target achieved (45-55% Rank-1): ____________

---

## Phase 6: Trajectory Model Training (Day 14)

### Generate Synthetic Trajectories

```bash
python -m ml.trajectory.synthetic_generator \
    --output ml/datasets/data/synthetic_trajectories \
    --num-trajectories 50000
```

- [ ] Generation started: ____________
- [ ] Generation completed: ____________
- [ ] Output file: `ml/datasets/data/synthetic_trajectories/synthetic_trajectories.jsonl`
- [ ] File size: __________ MB
- [ ] ✓ Done: ____

### Train Trajectory Transformer (Optional but recommended)

```bash
python -m ml.trajectory.train \
    --synthetic ml/datasets/data/synthetic_trajectories \
    --epochs 30 \
    --out ml/weights/trajectory_pretrained.pt
```

- [ ] Training started: ____________
- [ ] Training completed: ____________
- [ ] Output file: `ml/weights/trajectory_pretrained.pt` exists
- [ ] ✓ Done: ____

---

## Phase 7: Documentation & Interview Prep

- [ ] Copy both protocol evaluation results:
  ```bash
  cp ml/eval_results/protocol_*.json docs/
  ```
  - ✓ Done: ____

- [ ] Create summary document:
  ```
  docs/EVALUATION_SUMMARY.md
  - Protocol A Results: ____%
  - Protocol B Results: ____%
  - Domain Gap: ____%
  ```
  - ✓ Done: ____

- [ ] Prepare talking points from `ml/TRAINING_GUIDE.md` section "Interview Talking Points"
  - Key point 1: _________________________________
  - Key point 2: _________________________________
  - Key point 3: _________________________________
  - ✓ Done: ____

- [ ] Create visual comparison chart:
  ```
  Protocol A (In-Domain):        Protocol B (Cross-Domain):
  Rank-1: __% ████████          Rank-1: __% ████
  mAP:    __.___                 mAP:    __.___
  Gallery Size: 442              Gallery Size: 442
  Query Size:   221              Query Size:   221
  ```
  - ✓ Done: ____

---

## Final Verification

Before going into an interview, verify:

- [ ] All datasets in `ml/datasets/data/` directories
- [ ] All model weights in `ml/weights/` directory
- [ ] Both evaluation results exist:
  - `ml/eval_results/protocol_a.json`
  - `ml/eval_results/protocol_b.json`
- [ ] `ml/TRAINING_GUIDE.md` explains both protocols clearly
- [ ] Synthetic trajectories generated (50K+)
- [ ] Can reproduce Protocol A results in <30 minutes (inference only)

---

## Timeline Summary

| Phase | Task | Duration | Cumulative |
|---|---|---|---|
| 1 | Request access | 3 days | Day 3 |
| 2 | Download & organize | 3 days | Day 6 |
| 3 | Environment setup | 1 day | Day 7 |
| 4A | Protocol A pretrain | 6-8 hours | Day 8 |
| 4B | Protocol A finetune | 5-6 hours | Day 8 |
| 4C | Protocol A evaluate | 10 min | Day 8 |
| 5A | Protocol B pretrain | 6-8 hours | Day 9 |
| 5B | Protocol B finetune | 5-6 hours | Day 9 |
| 5C | Protocol B evaluate | 10 min | Day 9 |
| 6 | Trajectory synthesis + train | 4-5 hours | Day 10 |
| 7 | Documentation | 1-2 hours | Day 10 |

**Total Timeline: 10-14 days** (mostly waiting for downloads and compute)

---

## Support

If you get stuck:

1. Check `ml/TRAINING_GUIDE.md` for detailed explanations
2. Check `ml/datasets/DATASET_SETUP.md` for dataset issues
3. Verify directory structure matches expected layout
4. Check GPU memory with `nvidia-smi` during training
5. Look for error logs in `ml/logs/` directory

---

**Last updated:** 2026-06-11  
**Status:** Ready for dataset download phase ✓
