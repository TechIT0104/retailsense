## 🚀 Option 2: Upload MSMT17 to HF Hub + Train in Colab

### **Complete Setup Guide (15-20 minutes setup, then 18-hour training)**

---

## **STEP 1️⃣: Create Hugging Face Account & Token** (5 min)

### 1. Sign up (if needed):
- Go to: https://huggingface.co/
- Click "Sign Up"
- Use email/Google/GitHub

### 2. Create API token:
- Go to: https://huggingface.co/settings/tokens
- Click "New token"
- Name: `msmt17-upload`
- Role: **Write** (for uploading)
- Click "Create token"
- **Copy the token** (save it somewhere safe)

---

## **STEP 2️⃣: Login Locally & Install Package** (5 min)

Run in your Windows PowerShell:

```powershell
# Install HF Hub package
pip install huggingface-hub

# Login with your token
huggingface-cli login
```

When prompted:
```
Enter your token: [PASTE YOUR TOKEN HERE]
```

Verify login:
```powershell
huggingface-cli whoami
```

Should show your username ✓

---

## **STEP 3️⃣: Upload MSMT17 Dataset** (60-90 minutes)

Run this in PowerShell:

```powershell
cd C:\Users\Dhruv\OneDrive\Desktop\New Projeecct\retailsense
python upload_to_huggingface.py
```

**What will happen:**
1. Script checks HF login ✓
2. Shows dataset info (1041 IDs, 30GB)
3. Asks confirmation to upload
4. Uploads all files (~1-2 hours on your internet)
5. Shows your dataset URL

**Example output:**
```
✓ Logged in as: dhruv123
📊 Dataset info:
   Train IDs: 1041
   Test IDs: 3060
   Total size: ~30GB
📤 Will upload to: https://huggingface.co/datasets/dhruv123/msmt17-reid-dataset

⚠️  Upload will take 1-2 hours. Continue? (y/n): y
⏳ Uploading...
✅ Upload complete!
📍 Dataset URL: https://huggingface.co/datasets/dhruv123/msmt17-reid-dataset
```

**⏳ This will run in background. You can close the window and come back later.**

---

## **STEP 4️⃣: Copy Your Repo ID** (1 min)

From the output above, **copy the repo ID**:
```
dhruv123/msmt17-reid-dataset
```

(Your username will be different)

---

## **STEP 5️⃣: Setup Google Drive with RetailSense Code** (5 min)

Upload your code to Google Drive:

1. Go to: https://drive.google.com/
2. Create folder: `My Drive/retailsense`
3. Upload `retailsense/` folder contents (all files and folders)

**Minimum files needed:**
```
My Drive/retailsense/
├── ml/
│   └── reid/
│       ├── model.py
│       ├── dataset.py
│       ├── datasets_multi.py
│       ├── train.py
│       └── ...
├── requirements-api.txt
└── ...
```

---

## **STEP 6️⃣: Open Colab Notebook** (2 min)

1. Go to: https://colab.research.google.com/
2. Click "File" → "Open notebook"
3. Choose "Upload"
4. Upload: `RetailSense_MSMT17_Colab_Training.ipynb`

**OR** upload to Google Drive and open from there

---

## **STEP 7️⃣: Edit Notebook with Your Repo ID** (2 min)

In Colab, find this cell:

```python
repo_id = "your-username/msmt17-reid-dataset"  # CHANGE THIS!
```

Replace with your actual repo ID:

```python
repo_id = "dhruv123/msmt17-reid-dataset"  # Your repo ID
```

---

## **STEP 8️⃣: Run Notebook** (18 hours training + 5 min setup)

**Run cells in order:**

1. ✓ **Step 1:** Check GPU
   - Should show: `GPU name: Tesla T4`
   
2. ✓ **Step 2:** Install dependencies
   - Takes ~2 minutes
   
3. ✓ **Step 3:** Download MSMT17
   - Takes ~5-15 minutes
   - Shows: `✓ Dataset ready at: ...`
   
4. ✓ **Step 4:** Download RetailSense code
   - Alternative: Mount Google Drive
   - Takes ~1 minute
   
5. ✓ **Step 5:** Verify dataset
   - Should show: `✓ Train IDs: 1041`
   
6. ⏳ **Step 6:** START TRAINING
   - Takes ~18 hours
   - Shows epoch progress: `epoch 1/40 id=X tri=Y ...`
   
7. ✓ **Step 7:** Download weights
   - After training completes
   - Downloads `reid_msmt17_pretrain.pt` (~1.2GB)

---

## **Monitoring Training** ⏱️

**Expected progress:**
```
epoch 1/40 id=8.123 tri=2.456 cl=0.000 adv=0.000 dec=0.000
epoch 2/40 id=7.891 tri=2.234 ...
...
epoch 40/40 id=4.123 tri=1.456 ...
saved weights/reid_msmt17_pretrain.pt
```

**Timeline on free Colab T4:**
- 65 batches/epoch × 40 epochs = 2,600 batches
- ~20-30 sec per batch on T4
- **Total: 15-18 hours** (can run overnight)

---

## **After Training** ✅

1. **Download weights** from Step 7
2. **Copy** `reid_msmt17_pretrain.pt` to your local:
   ```
   C:\Users\Dhruv\OneDrive\Desktop\New Projeecct\retailsense\weights\
   ```

3. **Run Stage 2 fine-tuning locally** (or in Colab):
   ```bash
   python -m ml.reid.train --stage finetune \
     --init-from weights/reid_msmt17_pretrain.pt \
     --epochs 60 --out weights/reid_prcc_final.pt
   ```

4. **Evaluate**:
   ```bash
   python -m ml.reid.evaluate_protocols --protocol a \
     --prcc ml/datasets/data/prcc \
     --weights weights/reid_prcc_final.pt
   ```

---

## **Timeline Summary** ⏰

| Step | Time | Notes |
|------|------|-------|
| Setup (Steps 1-5) | 20 min | One-time |
| Upload MSMT17 (Step 3) | 60-90 min | Runs in background, can cancel after |
| Colab setup (Steps 6-7) | 10 min | Do while uploading |
| Training (Step 8) | 18 hours | Run overnight |
| **Total** | **~20 hours** | Spread over 2 days |

---

## **Troubleshooting** 🔧

### ❌ "Token not found"
```powershell
huggingface-cli login
# Paste your token from https://huggingface.co/settings/tokens
```

### ❌ "Connection timeout during upload"
- Don't worry! Upload resumes automatically
- Run script again if it stops

### ❌ "Colab session timeout"
- Free Colab has 12-hour limit
- Solution: Use Colab Pro ($10/month) for continuous runs
- OR: Split into 2 Colab sessions (pretrain Stage 1 + Stage 2 in separate runs)

### ❌ "Weights too large to download"
- File is ~1.2GB, Colab download limit is 10GB per session
- Alternatively: Save to Google Drive instead of downloading locally

---

## **Next Steps After Training** 🎯

Once you have `reid_msmt17_pretrain.pt`:

**Option A: Local Fine-tuning** (8-10 hours on free Colab T4)
```bash
python -m ml.reid.train --stage finetune \
  --init-from weights/reid_msmt17_pretrain.pt \
  --epochs 60 --out weights/reid_prcc_final.pt
```

**Option B: Protocol B Cross-Domain Training** (if you have DeepChange dataset)
```bash
python -m ml.reid.train --stage finetune \
  --init-from weights/reid_msmt17_pretrain.pt \
  --deepchange /path/to/DeepChange \
  --cocas /path/to/COCAS \
  --epochs 60 --out weights/reid_deepchange_final.pt
```

---

## **Questions?** 💬

- HF Hub docs: https://huggingface.co/docs/hub/upload
- Colab docs: https://colab.research.google.com/
- RetailSense training docs: `ml/TRAINING_GUIDE.md`

Good luck! 🚀
