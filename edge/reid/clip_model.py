"""CLIP-backbone cloth-changing re-ID model.

Why CLIP (vs ResNet-50): ResNet conv features latch onto low-level clothing
texture/colour, so on PRCC they plateau at ~39% cloth-changing while scoring
~98% same-clothes — the model is really doing clothes matching. CLIP's image
encoder is trained with language supervision on web-scale data, so its features
are semantic ("a person with this build / hair / posture") and far more robust
when clothing changes. The 2024-25 PRCC leaders (CCAF, FIRe2, TransRL) all build
on CLIP/transformer backbones for exactly this reason.

Efficiency (this runs on a 4 GB GTX 1650 shared with the user's other work):
most of CLIP is FROZEN. Only the last transformer block + final LayerNorm +
projection are fine-tuned, plus a small BNNeck head. This cuts backward compute,
VRAM and heat dramatically while keeping nearly all of the accuracy of full
fine-tuning (last-block tuning is the standard efficient CLIP-ReID recipe).

Interface matches DisentangledReID so training/eval code is reused:
    forward(x) -> {"triplet": pre-BN L2 feat, "identity": post-BN L2 feat,
                   "id_logits": classifier logits (train only)}
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import open_clip
except ImportError as e:  # pragma: no cover
    raise ImportError("open_clip_torch required: pip install open_clip_torch") from e


def _interpolate_pos_embed(visual, grid_hw):
    """Resize CLIP's (square) patch position embeddings to a re-ID aspect grid.

    CLIP is pretrained at 224x224 → a square patch grid (e.g. 14x14 for B/16).
    Person crops are 2:1 tall, so we run the model at 256x128 → a 16x8 grid and
    bicubically interpolate the position embeddings to match. Without this the
    image must be squashed to square, which wrecks body-shape cues — the main
    cloth-invariant signal.
    """
    pe = visual.positional_embedding                      # (1 + N, width)
    cls_pe, patch_pe = pe[:1], pe[1:]
    n, width = patch_pe.shape
    old = int(round(math.sqrt(n)))
    gh, gw = grid_hw
    if (old, old) == (gh, gw):
        return
    patch_pe = patch_pe.reshape(1, old, old, width).permute(0, 3, 1, 2)
    patch_pe = F.interpolate(patch_pe, size=(gh, gw), mode="bicubic",
                             align_corners=False)
    patch_pe = patch_pe.permute(0, 2, 3, 1).reshape(gh * gw, width)
    visual.positional_embedding = nn.Parameter(torch.cat([cls_pe, patch_pe], 0))
    if hasattr(visual, "grid_size"):
        visual.grid_size = (gh, gw)


def weights_init_kaiming(m):
    cls = m.__class__.__name__
    if cls.find("Linear") != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode="fan_out")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif cls.find("BatchNorm") != -1 and m.affine:
        nn.init.constant_(m.weight, 1.0)
        nn.init.constant_(m.bias, 0.0)


class CLIPReID(nn.Module):
    def __init__(self, num_identities: int = 0, embedding_dim: int = 512,
                 clip_arch: str = "ViT-B-16-quickgelu", clip_pretrained: str = "openai",
                 unfreeze_blocks: int = 3, input_hw=(256, 128)):
        # NOTE: OpenAI CLIP was trained with QuickGELU; the "-quickgelu" arch name
        # matches it. Using plain "ViT-B-16" with the openai tag silently swaps the
        # activation and degrades features (open_clip emits a warning).
        # ViT-B/16 (16px patches) gives a 16x8 grid at 256x128 — fine enough to
        # encode body shape, unlike B/32's coarse 7x7.
        super().__init__()
        model, _, _ = open_clip.create_model_and_transforms(
            clip_arch, pretrained=clip_pretrained)
        self.visual = model.visual
        self.clip_dim = self.visual.output_dim  # 512 for ViT-B/16

        # patch size from the conv stem → re-ID grid for the given input size
        patch = self.visual.conv1.kernel_size[0]
        grid_hw = (input_hw[0] // patch, input_hw[1] // patch)
        _interpolate_pos_embed(self.visual, grid_hw)
        if hasattr(self.visual, "image_size"):
            self.visual.image_size = input_hw

        # ── freeze everything, then re-enable only the last N transformer blocks
        for p in self.visual.parameters():
            p.requires_grad_(False)
        blocks = self.visual.transformer.resblocks
        for blk in blocks[len(blocks) - unfreeze_blocks:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        # final LayerNorm + projection always trainable (cheap, high value)
        if hasattr(self.visual, "ln_post"):
            for p in self.visual.ln_post.parameters():
                p.requires_grad_(True)
        if getattr(self.visual, "proj", None) is not None:
            self.visual.proj.requires_grad_(True)

        # ── BNNeck head on top of the CLIP embedding ─────────────────────────
        self.id_reduce = nn.Linear(self.clip_dim, embedding_dim)
        self.id_bn = nn.BatchNorm1d(embedding_dim)
        self.id_bn.bias.requires_grad_(False)
        self.id_reduce.apply(weights_init_kaiming)
        self.id_bn.apply(weights_init_kaiming)
        self.id_classifier = (nn.Linear(embedding_dim, num_identities, bias=False)
                              if num_identities else None)

    def forward(self, x: torch.Tensor) -> dict:
        feat = self.visual(x)                         # (B, clip_dim)
        f_tri = self.id_reduce(feat)                  # PRE-BN
        f_bn = self.id_bn(f_tri)                      # POST-BN
        out = {
            "triplet": nn.functional.normalize(f_tri, dim=1),
            "identity": nn.functional.normalize(f_bn, dim=1),
        }
        if self.training and self.id_classifier is not None:
            out["id_logits"] = self.id_classifier(f_bn)
        return out

    @torch.no_grad()
    def extract(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.forward(x)["identity"]

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
