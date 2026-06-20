"""Embedding extraction from person crops.

Wraps DisentangledReID for inference. If torch isn't installed (simulation /
CI), a deterministic stub keeps the rest of the pipeline testable.
"""

from __future__ import annotations

import hashlib

import numpy as np

CROP_SIZE = (128, 64)  # (H, W) — standard re-ID input


class EmbeddingExtractor:
    def __init__(self, weights_path: str = "", embedding_dim: int = 256,
                 device: str = "cpu"):
        self.embedding_dim = embedding_dim
        self.device = device
        self._model = None
        try:
            import torch
            from .model import DisentangledReID
            self._torch = torch
            self._model = DisentangledReID(embedding_dim=embedding_dim)
            if weights_path:
                state = torch.load(weights_path, map_location=device)
                self._model.load_state_dict(state, strict=False)
            self._model.to(device).eval()
        except ImportError:
            self._torch = None

    def _preprocess(self, crops: list[np.ndarray]):
        import cv2
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        batch = []
        for c in crops:
            img = cv2.resize(c, (CROP_SIZE[1], CROP_SIZE[0]))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            img = (img - mean) / std
            batch.append(img.transpose(2, 0, 1))
        return self._torch.from_numpy(np.stack(batch)).to(self.device)

    def extract(self, crops: list[np.ndarray]) -> np.ndarray:
        """Returns (N, D) L2-normalized identity embeddings."""
        if not crops:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        if self._model is not None:
            with self._torch.no_grad():
                emb = self._model.extract(self._preprocess(crops))
            return emb.cpu().numpy()
        # Stub for simulation: deterministic pseudo-embedding from crop bytes
        return np.stack([self._stub_embedding(c) for c in crops])

    def _stub_embedding(self, crop: np.ndarray) -> np.ndarray:
        h = hashlib.sha256(crop.tobytes()).digest()
        rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
        v = rng.standard_normal(self.embedding_dim).astype(np.float32)
        return v / np.linalg.norm(v)
