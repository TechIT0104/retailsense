"""CMIED-style disentangled cloth-changing re-ID model (BNNeck rebuild).

Architecture (plan §4.3, upgraded with Bag-of-Tricks recipe):

    Person crop (256x128 RGB)
        -> ResNet-50 backbone (ImageNet pretrained, last-stride-1)
        -> global average pool -> 2048-d
        -> identity branch:
             id_reduce  : 2048 -> D   (PRE-BN feature, used for TRIPLET loss)
             id_bn      : BatchNorm1d  (POST-BN feature, used for ID classify
                                        AND for retrieval at inference)
        -> clothing branch (TRAINING ONLY): D-d clothing embedding for
           disentanglement losses.

Why BNNeck (Luo et al. 2019): triplet loss wants features spread on a
hypersphere (good for ranking) while softmax/ID-classification wants them
clustered for separability. Running both on the *same* vector makes the two
gradients fight. Splitting them across a BatchNorm layer — triplet on the
pre-BN feature, cross-entropy on the post-BN feature — lets each loss shape the
geometry it needs. This alone is worth several points of Rank-1.

At inference ONLY the post-BN identity embedding is used for matching.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision


class GradientReversal(torch.autograd.Function):
    """Reverses gradient sign — used to scrub identity info from clothing branch."""

    @staticmethod
    def forward(ctx, x, lambd: float = 1.0):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


def grad_reverse(x, lambd: float = 1.0):
    return GradientReversal.apply(x, lambd)


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode="fan_out")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find("BatchNorm") != -1 and m.affine:
        nn.init.constant_(m.weight, 1.0)
        nn.init.constant_(m.bias, 0.0)


class DisentangledReID(nn.Module):
    def __init__(self, num_identities: int = 0, num_clothes: int = 0,
                 embedding_dim: int = 512):
        super().__init__()
        backbone = torchvision.models.resnet50(
            weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2
        )
        # last stride 1 — standard re-ID trick, keeps spatial resolution
        backbone.layer4[0].conv2.stride = (1, 1)
        backbone.layer4[0].downsample[0].stride = (1, 1)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])  # -> (B,2048,H,W)
        self.pool = nn.AdaptiveAvgPool2d(1)

        # ── Identity branch with BNNeck ──────────────────────────────────────
        # id_reduce  -> PRE-BN feature  (triplet loss operates here)
        # id_bn      -> POST-BN feature (classification + retrieval operate here)
        self.id_reduce = nn.Linear(2048, embedding_dim)
        self.id_bn = nn.BatchNorm1d(embedding_dim)
        self.id_bn.bias.requires_grad_(False)  # BNNeck: freeze the bias shift
        self.id_reduce.apply(weights_init_kaiming)
        self.id_bn.apply(weights_init_kaiming)

        self.id_classifier = (nn.Linear(embedding_dim, num_identities, bias=False)
                              if num_identities else None)

        # ── Clothing branch (training-only disentanglement) ──────────────────
        self.clothing_head = nn.Sequential(
            nn.Linear(2048, embedding_dim), nn.BatchNorm1d(embedding_dim))
        self.clothes_classifier = (nn.Linear(embedding_dim, num_clothes)
                                   if num_clothes else None)
        # adversarial: tries to predict ID from clothing features; gradient
        # reversal makes the clothing branch *fail* at this.
        self.adv_id_classifier = (nn.Linear(embedding_dim, num_identities)
                                  if num_identities else None)

    def forward(self, x: torch.Tensor) -> dict:
        feat = self.pool(self.backbone(x)).flatten(1)          # (B, 2048)
        f_tri = self.id_reduce(feat)                           # PRE-BN  (B, D)
        f_bn = self.id_bn(f_tri)                               # POST-BN (B, D)

        f_tri_norm = nn.functional.normalize(f_tri, dim=1)    # stable for float16/triplet
        out = {
            "triplet": f_tri_norm,                             # L2-normalized pre-BN
            "identity": nn.functional.normalize(f_bn, dim=1),  # retrieval feature
        }

        if self.training and self.id_classifier is not None:
            out["id_logits"] = self.id_classifier(f_bn)
            f_cloth = self.clothing_head(feat)
            out["clothing"] = nn.functional.normalize(f_cloth, dim=1)
            if self.clothes_classifier is not None:
                out["clothes_logits"] = self.clothes_classifier(f_cloth)
            if self.adv_id_classifier is not None:
                out["adv_id_logits"] = self.adv_id_classifier(grad_reverse(f_cloth))
        return out

    @torch.no_grad()
    def extract(self, x: torch.Tensor) -> torch.Tensor:
        """Inference: post-BN identity embedding only. (B, D), L2-normalized."""
        self.eval()
        return self.forward(x)["identity"]


class CALModule(nn.Module):
    """Clothes-based Adversarial Loss — Gu et al., CVPR 2022
    ("Clothes-Changing Person Re-identification with RGB Modality Only").

    A cosine clothes-classifier runs on the SAME embedding used for retrieval.
    Alternating optimization:
      - classifier_loss: trains the classifier to predict the outfit
        (feature detached — backbone receives no gradient).
      - adversarial_loss: trains the backbone so the embedding predicts a
        UNIFORM distribution over all outfits of that identity
        (classifier weights detached). The embedding keeps identity but
        loses outfit information — exactly the cloth-changing requirement.

    Only applied to samples whose identity has >1 outfit class (PRCC: 2/ID;
    single-outfit datasets like Celeb-reID are skipped automatically).
    """

    def __init__(self, embedding_dim: int, num_clothes: int, scale: float = 16.0):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(num_clothes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale

    def _logits(self, feat: torch.Tensor, detach_weight: bool) -> torch.Tensor:
        w = self.weight.detach() if detach_weight else self.weight
        return self.scale * nn.functional.linear(
            nn.functional.normalize(feat), nn.functional.normalize(w))

    def classifier_loss(self, feat: torch.Tensor, clothes_id: torch.Tensor) -> torch.Tensor:
        return nn.functional.cross_entropy(
            self._logits(feat.detach(), detach_weight=False), clothes_id)

    def adversarial_loss(self, feat: torch.Tensor,
                         pos_mask: torch.Tensor) -> torch.Tensor:
        """pos_mask: (B, num_clothes) bool — True at every outfit class
        belonging to the sample's identity. Rows with <2 positives are skipped."""
        valid = pos_mask.sum(1) > 1
        if not valid.any():
            return feat.new_zeros(())
        log_p = nn.functional.log_softmax(
            self._logits(feat[valid], detach_weight=True), dim=1)
        q = pos_mask[valid].float()
        q = q / q.sum(1, keepdim=True)            # uniform over own outfits
        return -(q * log_p).sum(1).mean()


class ArcFaceLoss(nn.Module):
    """ArcFace (Additive Angular Margin Softmax) — Deng et al. CVPR 2019.
    Better angular margins between classes → improved generalization to unseen IDs.
    Standard re-ID settings: s=30, m=0.5.
    """

    def __init__(self, in_features: int, num_classes: int, s: float = 30.0, m: float = 0.5):
        super().__init__()
        import math
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.s = s
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cosine = nn.functional.linear(
            nn.functional.normalize(features),
            nn.functional.normalize(self.weight),
        )
        sine = (1.0 - cosine.pow(2).clamp(0, 1)).sqrt()
        phi = cosine * self.cos_m - sine * self.sin_m      # cos(θ + m)
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = torch.zeros_like(cosine).scatter_(1, labels.view(-1, 1), 1)
        logits = self.s * (one_hot * phi + (1 - one_hot) * cosine)
        return nn.functional.cross_entropy(logits, labels, label_smoothing=0.1)


def decorrelation_loss(f_id: torch.Tensor, f_cloth: torch.Tensor) -> torch.Tensor:
    """Penalize cross-covariance between identity and clothing embeddings."""
    f_id = f_id - f_id.mean(0)
    f_cloth = f_cloth - f_cloth.mean(0)
    cov = (f_id.T @ f_cloth) / max(1, f_id.size(0) - 1)
    return (cov ** 2).mean()
