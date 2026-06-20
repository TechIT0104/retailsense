"""Verify float32 training loop at 256x128 — no NaN, check VRAM."""
import sys
sys.path.insert(0, '.')
import torch
from edge.reid.model import DisentangledReID
from ml.reid.dataset import batch_hard_triplet_loss

dev = 'cuda'
torch.cuda.reset_peak_memory_stats()
m = DisentangledReID(num_identities=150, num_clothes=300).to(dev).train()
x = torch.randn(32, 3, 256, 128, device=dev)
pid = torch.randint(0, 150, (32,), device=dev)
opt = torch.optim.Adam(m.parameters(), lr=3e-4)

for i in range(5):
    o = m(x)
    loss = torch.nn.functional.cross_entropy(o['id_logits'], pid)
    loss = loss + batch_hard_triplet_loss(o['triplet'], pid)
    opt.zero_grad()
    loss.backward()
    opt.step()
    print(f"step {i+1}: loss={loss.item():.4f}  finite={torch.isfinite(loss).item()}")

vram = torch.cuda.max_memory_allocated() / 1e9
print(f"\nVRAM peak (float32, batch=32, 256x128): {vram:.2f} GB")
print("OK - ready to train" if vram < 3.5 else "WARNING: high VRAM usage")
