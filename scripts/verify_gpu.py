"""Quick GPU and import verification before starting training."""
import sys
sys.path.insert(0, '.')

import torch

print("=" * 50)
print("GPU Check")
print("=" * 50)
print(f"PyTorch : {torch.__version__}")
print(f"CUDA    : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU     : {torch.cuda.get_device_name(0)}")
    mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"VRAM    : {mem:.1f} GB")

print()
print("Import Check")
print("=" * 50)
from edge.reid.model import DisentangledReID, decorrelation_loss
print("OK  edge.reid.model")
from ml.reid.dataset import PRCCDataset, PKSampler, batch_hard_triplet_loss
print("OK  ml.reid.dataset")
from ml.reid.datasets_multi import build_training_set, MSMT17Dataset
print("OK  ml.reid.datasets_multi")
from ml.reid.train import load_pretrained
print("OK  ml.reid.train")

print()
print("Model Forward Pass")
print("=" * 50)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = DisentangledReID(num_identities=100, num_clothes=200).to(device)
dummy = torch.randn(32, 3, 128, 64).to(device)
out = model(dummy)
print(f"OK  batch=32, identity shape: {out['identity'].shape}")
print(f"OK  VRAM used: {torch.cuda.memory_allocated()/1e9:.2f} GB")

print()
print("PRCC Dataset Check")
print("=" * 50)
ds = PRCCDataset("ml/datasets/data/prcc", split="train")
print(f"OK  {len(ds)} train images, {ds.num_ids} identities")

print()
print("MSMT17 Dataset Check")
print("=" * 50)
import os
msmt17_path = r"C:\Users\Dhruv\OneDrive\Desktop\New Projeecct\MSMT17_V1"
if os.path.exists(msmt17_path):
    ds2 = MSMT17Dataset(msmt17_path, "train")
    print(f"OK  {len(ds2)} train images, {ds2.num_ids} identities")
else:
    print(f"SKIP  MSMT17 not found at {msmt17_path}")

print()
print("=" * 50)
print("All checks passed! Ready to train.")
print("Run: python train_local.py")
print("=" * 50)
