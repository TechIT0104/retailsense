#!/bin/bash
# setup_datasets.sh — Automated dataset structure creation and download instructions

# This script DOES NOT download the datasets (they require manual access/requests)
# Instead, it creates the directory structure and provides instructions for each dataset

set -e

echo "================================"
echo "RetailSense Dataset Setup Helper"
echo "================================"
echo ""
echo "This script creates directories and provides download links."
echo "Datasets must be downloaded manually and placed in correct locations."
echo ""

# Create directory structure
mkdir -p ml/datasets/data/{MSMT17_V2,deepchange,cocas,prcc}
mkdir -p ml/weights
mkdir -p ml/eval_results

echo "✓ Directories created"
echo ""

# Check storage space
AVAILABLE=$(df ml/datasets/data | tail -1 | awk '{print $4}')
AVAILABLE_GB=$((AVAILABLE / 1024 / 1024))

echo "Available storage: ${AVAILABLE_GB} GB"
if [ $AVAILABLE_GB -lt 120 ]; then
    echo "⚠️  WARNING: Need at least 120GB free. You have ${AVAILABLE_GB}GB."
    echo "   Use external SSD or cloud storage (Google Drive, S3)."
fi
echo ""

# Create download instructions document
cat > ml/datasets/DOWNLOAD_INSTRUCTIONS.txt << 'EOF'
=============================================================================
RETAILSENSE DATASETS — MANUAL DOWNLOAD INSTRUCTIONS
=============================================================================

Total: ~100GB storage needed

=============================================================================
DATASET 1: MSMT17 (32GB)
=============================================================================

Purpose: Pretraining backbone on 4,101 identities
Website: http://www.isee-ai.cn/~yangqize/msmt17.html

Steps:
  1. Visit: http://www.isee-ai.cn/~yangqize/msmt17.html
  2. Fill the request form (takes 1-2 days for approval)
  3. Download: MSMT17_V2.zip (~32GB)
  4. Extract to: ml/datasets/data/MSMT17_V2/
  5. Verify:
     ls ml/datasets/data/MSMT17_V2/bounding_box_train/
     # Should show numbered folders like: 0000, 0001, 0002, ...

Paper: https://arxiv.org/abs/1711.08565
Size: 32GB
Identities: 4,101
Images: 126,441
Cameras: 15

=============================================================================
DATASET 2: DeepChange (45GB) — PRIMARY CLOTH-CHANGING DATASET
=============================================================================

Purpose: Fine-tuning for cloth-changing re-ID (12-month span)
GitHub: https://github.com/guxinqian/DeepChange

Steps:
  1. Visit: https://github.com/guxinqian/DeepChange
  2. Download release: DeepChange_release.zip (~45GB)
  3. Extract to: ml/datasets/data/deepchange/
  4. Verify:
     ls ml/datasets/data/deepchange/train_id_disjoint.txt
     ls ml/datasets/data/deepchange/test_id_disjoint.txt
     # MUST have official identity-disjoint splits (do NOT create custom 80/20)

Paper: https://arxiv.org/abs/2105.14685
Size: 45GB
Identities: 1,121 (train), 221 (test)
Images: 178,407 total
Cameras: 17
Key feature: 12-month span = real seasonal clothing changes

=============================================================================
DATASET 3: COCAS (12GB) — ADDITIONAL IDENTITY DIVERSITY
=============================================================================

Purpose: Add 5K more identities for diversity during fine-tuning
Website/GitHub: https://github.com/chaofengc/ReIDDatasets or paper contact

Steps:
  1. Visit: https://arxiv.org/pdf/2005.07862 (contact authors or GitHub)
  2. Download: COCAS.zip (~12GB)
  3. Extract to: ml/datasets/data/cocas/
  4. Verify:
     ls ml/datasets/data/cocas/image/
     # Should show image folders

Paper: https://arxiv.org/pdf/2005.07862
Size: 12GB
Identities: 5,266
Images: 62,382
Cameras: 8

=============================================================================
DATASET 4: PRCC (11GB) — EVALUATION BENCHMARK (DO NOT USE FOR TRAINING!)
=============================================================================

Purpose: Held-out test set for evaluating both protocols
Website: https://www.isee-ai.cn/~yangqize/clothing.html

Steps:
  1. Visit: https://www.isee-ai.cn/~yangqize/clothing.html (OFFICIAL FORM)
  2. Fill request form (takes 2-3 days)
  3. Download: PRCC.zip (~11GB)
  4. Extract to: ml/datasets/data/prcc/
  5. Verify:
     ls ml/datasets/data/prcc/rgb/train/P*/
     # Should show: P00001, P00002, ..., P00221
     ls ml/datasets/data/prcc/rgb/train/P00001/
     # Should show: 00001_cA_1.jpg, 00001_cB_1.jpg, 00001_cC_1.jpg

Paper: https://arxiv.org/abs/2005.14654
Size: 11GB
Identities: 221
Images: 33,698
Cameras: 3 (A, B = same clothes | C = different clothes)
Naming: P<id>_c<camera>_<seq>.jpg

CRITICAL: Use official train_test_split.txt, NOT random split.
          Official splits are identity-disjoint.

=============================================================================
ALTERNATIVE: Stanford Drone Dataset (Optional, for trajectory pre-training)
=============================================================================

Purpose: Pedestrian social dynamics for trajectory model pretraining
Website: https://cvgl.stanford.edu/projects/uav_data/

Size: 3.5GB
Identities: 5,624 (pedestrians in aerial footage)

This is OPTIONAL. You can also generate synthetic trajectories instead.
See: ml/trajectory/synthetic_generator.py

=============================================================================
DOWNLOAD CHECKLIST
=============================================================================

After downloading all datasets, verify directory structure:

mkdir -p ml/datasets/data/{MSMT17_V2,deepchange,cocas,prcc}

# Verify each dataset
[ -d "ml/datasets/data/MSMT17_V2/bounding_box_train" ] && echo "✓ MSMT17 OK" || echo "✗ MSMT17 MISSING"
[ -f "ml/datasets/data/deepchange/train_id_disjoint.txt" ] && echo "✓ DeepChange OK" || echo "✗ DeepChange MISSING"
[ -d "ml/datasets/data/cocas/image" ] && echo "✓ COCAS OK" || echo "✗ COCAS MISSING"
[ -d "ml/datasets/data/prcc/rgb/train" ] && echo "✓ PRCC OK" || echo "✗ PRCC MISSING"

# Check total size
du -sh ml/datasets/data/
# Should show ~100GB

=============================================================================
TROUBLESHOOTING
=============================================================================

Q: "Permission denied" on extracted files?
A: chmod -R 755 ml/datasets/data/

Q: Files corrupted after download?
A: Verify checksums if provided with dataset. Re-download if needed.

Q: Out of disk space?
A: Download to external SSD, then mount to ml/datasets/data/
   Or use cloud storage (Google Drive, AWS S3) and download selectively

Q: Download speed too slow?
A: Use multiple connections:
   - Download from different machines simultaneously
   - Use IDM (Internet Download Manager) for parallel downloads
   - Download to multiple disks if available

=============================================================================
NEXT STEPS
=============================================================================

After all datasets are organized:

1. Verify structure:
   bash scripts/verify_datasets.sh

2. Start training:
   python -m ml.reid.train --stage pretrain --msmt17 ml/datasets/data/MSMT17_V2 ...

3. See ml/TRAINING_GUIDE.md for full training commands

=============================================================================
TIMELINE ESTIMATE
=============================================================================

Requesting Access:     1-3 days (MSMT17, PRCC need email approval)
Downloading:           1-2 days (depends on internet speed, parallelization)
Organizing:            30 mins
Setting up code:       30 mins
Training Protocol A:   10-13 hours (compute)
Training Protocol B:   10-13 hours (compute)
Evaluation + Docs:     2-3 hours
---
TOTAL:                 2-3 weeks (mostly waiting for access + downloads)

=============================================================================
REFERENCES
=============================================================================

MSMT17:       https://arxiv.org/abs/1711.08565
DeepChange:   https://arxiv.org/abs/2105.14685
COCAS:        https://arxiv.org/pdf/2005.07862
PRCC:         https://arxiv.org/abs/2005.14654
CMIED-Net:    https://www.researchgate.net/publication/395146276

=============================================================================
QUESTIONS?
=============================================================================

See ml/DATASET_SETUP.md for detailed dataset structure and usage.
See ml/TRAINING_GUIDE.md for complete training pipeline.
See ml/PROTOCOL_COMPARISON.md for Protocol A vs B explanation.

Good luck! 🚀

=============================================================================
EOF

echo "✓ Download instructions created: ml/datasets/DOWNLOAD_INSTRUCTIONS.txt"
echo ""

# Create verification script
cat > ml/datasets/verify_datasets.sh << 'EOF'
#!/bin/bash
# Verify that all datasets are properly organized

echo "Verifying dataset structure..."
echo ""

# MSMT17
if [ -d "ml/datasets/data/MSMT17_V2/bounding_box_train" ]; then
    count=$(ls -d ml/datasets/data/MSMT17_V2/bounding_box_train/*/ 2>/dev/null | wc -l)
    echo "✓ MSMT17 — $count identity folders found"
else
    echo "✗ MSMT17 — Not found or incorrectly organized"
fi

# DeepChange
if [ -f "ml/datasets/data/deepchange/train_id_disjoint.txt" ]; then
    lines=$(wc -l < ml/datasets/data/deepchange/train_id_disjoint.txt)
    echo "✓ DeepChange — $lines training images"
else
    echo "✗ DeepChange — Missing train_id_disjoint.txt (use OFFICIAL split!)"
fi

# COCAS
if [ -d "ml/datasets/data/cocas/image" ]; then
    count=$(ls -R ml/datasets/data/cocas/image | grep -E "\.(jpg|png)" | wc -l)
    echo "✓ COCAS — $count images found"
else
    echo "✗ COCAS — Not found or incorrectly organized"
fi

# PRCC
if [ -d "ml/datasets/data/prcc/rgb/train" ]; then
    count=$(ls -d ml/datasets/data/prcc/rgb/train/P*/ 2>/dev/null | wc -l)
    echo "✓ PRCC — $count identities found"
else
    echo "✗ PRCC — Not found or incorrectly organized"
fi

echo ""
echo "Total storage:"
du -sh ml/datasets/data/
echo ""
EOF

chmod +x ml/datasets/verify_datasets.sh
echo "✓ Verification script created: ml/datasets/verify_datasets.sh"
echo ""

# Create summary
cat > ml/datasets/SETUP_SUMMARY.txt << 'EOF'
RETAILSENSE DATASET SETUP SUMMARY
==================================

STEP 1: REQUEST ACCESS
  [ ] MSMT17:    http://www.isee-ai.cn/~yangqize/msmt17.html          (1-2 days)
  [ ] DeepChange: https://github.com/guxinqian/DeepChange             (immediate)
  [ ] COCAS:     Contact authors or GitHub                            (1-3 days)
  [ ] PRCC:      https://www.isee-ai.cn/~yangqize/clothing.html       (2-3 days)

STEP 2: DOWNLOAD
  [ ] Extract MSMT17_V2.zip       → ml/datasets/data/MSMT17_V2/
  [ ] Extract DeepChange_*.zip    → ml/datasets/data/deepchange/
  [ ] Extract COCAS.zip           → ml/datasets/data/cocas/
  [ ] Extract PRCC.zip            → ml/datasets/data/prcc/

STEP 3: VERIFY
  bash ml/datasets/verify_datasets.sh

STEP 4: TRAIN
  See ml/TRAINING_GUIDE.md

Total Space: ~100GB
Total Time: 2-3 weeks (mostly waiting for access + downloads)

See ml/datasets/DOWNLOAD_INSTRUCTIONS.txt for detailed instructions.
EOF

echo "✓ Setup summary created: ml/datasets/SETUP_SUMMARY.txt"
echo ""
echo "================================"
echo "Setup Complete!"
echo "================================"
echo ""
echo "📖 Read these files next:"
echo "   1. ml/datasets/DOWNLOAD_INSTRUCTIONS.txt   — How to download each dataset"
echo "   2. ml/datasets/SETUP_SUMMARY.txt           — Quick checklist"
echo "   3. ml/DATASET_SETUP.md                     — Detailed setup guide"
echo ""
echo "🚀 Next:"
echo "   1. Request access to MSMT17 and PRCC (takes 1-3 days)"
echo "   2. Download all datasets in parallel (1-2 days)"
echo "   3. Run: bash ml/datasets/verify_datasets.sh"
echo "   4. Follow: ml/TRAINING_GUIDE.md"
echo ""
