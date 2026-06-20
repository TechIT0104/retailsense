# How to Find RetailSense Datasets (Fixed URLs)

The direct URLs for some datasets have changed or moved. Use this **search-based strategy** instead.

---

## Quick Search Strategy

For each dataset, try these sources **in order**:

1. **GitHub** (most reliable for recent research)
2. **Kaggle** (often has mirrors)
3. **Zenodo** (research data archive)
4. **Author pages** (university websites, ResearchGate)
5. **Direct email** (contact paper authors)

---

## Dataset 1: MSMT17 (32GB)

**Paper:** https://arxiv.org/abs/1711.08565  
**Search pattern:** `"MSMT17" person re-id`

**Try these searches:**
- GitHub: Search "MSMT17 person re-id" → sort by **Stars**
- Kaggle: https://kaggle.com/datasets?search=msmt17
- Zenodo: https://zenodo.org/search?q=MSMT17
- Google Scholar: Citation count usually links to dataset

**What you're looking for:**
```
MSMT17_V2.zip (32GB)
├── bounding_box_train/
├── bounding_box_test/
└── query/
```

**If no direct download:** Contact paper authors (email in PDF). Most respond within 1-2 days for dataset requests.

---

## Dataset 2: DeepChange (45GB)

**Paper:** https://arxiv.org/abs/2105.14685  
**Search pattern:** `"DeepChange" OR "deepchange" clothing person`

**Try these searches:**
- GitHub: Search for author name (check paper) + "deepchange"
- Zenodo: https://zenodo.org/search?q=deepchange
- Google: `"DeepChange" dataset filetype:zip`
- GitHub Releases: Check author's profile for release files

**What you're looking for:**
```
DeepChange_release.zip (45GB) OR similar name
├── train_id_disjoint.txt  ← CRITICAL: must have this
├── test_id_disjoint.txt   ← CRITICAL: must have this
└── images/
```

**If no direct download:** Check GitHub releases tab or contact authors.

---

## Dataset 3: COCAS (12GB)

**Paper:** https://arxiv.org/pdf/2005.07862  
**Search pattern:** `"COCAS" person re-id`

**Try these searches:**
- GitHub: Search author name + "COCAS"
- Zenodo: https://zenodo.org/search?q=COCAS
- Google: `"COCAS" dataset download`
- ResearchGate: Paper page often has dataset link

**What you're looking for:**
```
COCAS.zip (12GB)
├── image/
├── train_split.txt
└── test_split.txt
```

**If no direct download:** Email paper authors (very responsive for dataset requests).

---

## Dataset 4: PRCC (11GB) — MOST IMPORTANT

**Paper:** https://arxiv.org/abs/2005.14654  
**Search pattern:** `"PRCC" person clothing re-id`

**Try these searches:**
- GitHub: Search "PRCC" + "clothing" + "person"
- Zenodo: https://zenodo.org/search?q=PRCC
- Google Scholar: Cite paper, look for dataset downloads
- Author pages: Check university affiliation in paper

**What you're looking for:**
```
PRCC.zip (11GB)
├── rgb/train/P00001/ ... P00221/
│   ├── 00001_cA_1.jpg   ← Camera A (same clothes)
│   ├── 00001_cB_1.jpg   ← Camera B (same clothes)
│   └── 00001_cC_1.jpg   ← Camera C (different clothes)
├── train_test_split.txt
└── (val/ and test/ folders)
```

**If no direct download:** Contact paper authors at their institution email. PRCC is heavily requested and authors usually respond quickly.

---

## Step-by-Step Search Process

### For GitHub:

1. Go to https://github.com/search
2. Search: `MSMT17 person re-id`
3. Sort results by **Stars** (most stable repos first)
4. Look for `releases` tab → downloads
5. Download `.zip` files (not branches)

### For Kaggle:

1. Go to https://kaggle.com/datasets
2. Search: `MSMT17`
3. Click dataset → look for download button
4. May require free Kaggle account

### For Zenodo:

1. Go to https://zenodo.org
2. Search: `MSMT17`
3. Look for green **Download** button
4. Usually direct `.zip` download

### For Author Contact:

1. Open paper PDF (e.g., https://arxiv.org/abs/1711.08565)
2. Look for author names and institutions
3. Find author's university email
4. Email template:
   ```
   Subject: Request for MSMT17 Dataset Access
   
   Dear [Author],
   
   I am a student/researcher working on person re-identification. 
   I would like to request access to the MSMT17 dataset for my research 
   on [your project].
   
   Would you be able to share a download link?
   
   Thank you,
   [Your name]
   ```
5. Usually gets response within 1-2 days

---

## Verification Checklist

After downloading each dataset, verify:

### MSMT17:
```bash
# Should see 4000+ numbered folders
ls ml/datasets/data/MSMT17_V2/bounding_box_train/ | wc -l
# Output should be > 4000

# Should have about 126K images
find ml/datasets/data/MSMT17_V2/ -name "*.jpg" | wc -l
# Output should be ~126,000
```

### DeepChange:
```bash
# MUST have official splits (do NOT use random 80/20)
[ -f ml/datasets/data/deepchange/train_id_disjoint.txt ] && echo "✓ GOOD" || echo "✗ WRONG STRUCTURE"

# Should have ~178K images
find ml/datasets/data/deepchange/ -name "*.jpg" | wc -l
# Output should be ~178,000
```

### COCAS:
```bash
# Should have ~62K images
find ml/datasets/data/cocas/ -name "*.jpg" | wc -l
# Output should be ~62,000
```

### PRCC:
```bash
# Should have 221 person folders (P00001 to P00221)
ls ml/datasets/data/prcc/rgb/train/P* | wc -l
# Output should be 221

# Each should have images from 3 cameras (A, B, C)
ls ml/datasets/data/prcc/rgb/train/P00001/ | grep "cA\|cB\|cC" | wc -l
# Output should be 3+

# Should have ~33K images total
find ml/datasets/data/prcc/ -name "*.jpg" | wc -l
# Output should be ~33,000
```

---

## If You Still Can't Find Them

**Last resort options:**

1. **Search academic repositories:**
   - OpenReview: https://openreview.net
   - CVPR papers: https://openaccess.thecvf.com
   - ICCV/ECCV papers: Similar structure

2. **Contact ResearchGate:**
   - Visit ResearchGate.net
   - Search paper authors
   - Send "Request" for dataset access
   - Usually answered within days

3. **Twitter/LinkedIn:**
   - Find paper authors
   - DM politely requesting dataset
   - Many researchers happy to share

4. **Alternative datasets (not ideal, but possible):**
   - Market-1501: Alternative general re-ID dataset
   - DukeMTMC: Alternative general re-ID dataset
   - BUT: Won't match published Protocol A/B expectations

---

## Timeline Estimate

| Activity | Duration |
|---|---|
| Searching datasets | 1-2 hours |
| Requesting access (email) | 1-3 days |
| Waiting for approval | 1-2 days |
| Downloading 100GB | 4-24 hours (depends on internet speed) |
| **Total** | **2-3 weeks** |

---

## Pro Tips

1. **Parallel downloads:** Start downloading DeepChange (public) while waiting for MSMT17/PRCC (gated) approvals
2. **Multiple devices:** If you have 2 computers, download datasets in parallel
3. **External SSD:** If laptop storage is limited, download to USB external SSD
4. **Cloud storage:** Download to Google Drive / OneDrive, then transfer locally
5. **Resume downloads:** If connection drops, use download manager with resume capability (IDM, aria2c, wget with -c flag)

---

## Questions?

- **"I found a dataset but different size"** → Verify folder structure matches above. Wrong dataset if structure different.
- **"I can't download, getting 404"** → Dataset may have moved. Try alternative search method.
- **"Request form says 'out of service'"** → Contact authors directly via email instead.
- **"My download keeps timing out"** → Use download manager or split across multiple days.

---

## Success Path

1. ✅ Search and download DeepChange (public, immediate)
2. ✅ Request MSMT17 + PRCC (email-gated, start immediately)
3. ✅ While waiting, setup Python environment
4. ✅ Download COCAS + COCAS
5. ✅ Verify all 4 datasets present using checklist above
6. ✅ Run Protocol A training
7. ✅ Run Protocol B training
8. ✅ Report results in interviews

You've got this! 🚀
