"""Interaction-aware trajectory transformer (plan §4.5, 2025 paper).

Input per timestep (10 features):
  own (x, y), 2 nearest neighbors' (x, y) relative offsets,
  zone one-hot folded into 2 dims via embedding, time-of-day (sin, cos).
Output: next 12 (x, y) positions.
"""

from __future__ import annotations

import torch
import torch.nn as nn

N_FEATURES = 10
HORIZON = 12


class TrajectoryTransformer(nn.Module):
    def __init__(self, d_model: int = 128, nhead: int = 4,
                 num_layers: int = 3, horizon: int = HORIZON,
                 n_zones: int = 8):
        super().__init__()
        self.horizon = horizon
        self.zone_embed = nn.Embedding(n_zones, 2)
        self.input_proj = nn.Linear(N_FEATURES, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=256,
                                           batch_first=True, dropout=0.1)
        self.transformer = nn.TransformerEncoder(layer, num_layers)
        self.output_proj = nn.Linear(d_model, 2 * horizon)

    def forward(self, feats: torch.Tensor, zone_ids: torch.Tensor
                ) -> torch.Tensor:
        """feats: (B, T, 8) numeric features; zone_ids: (B, T) ints.
        Returns (B, horizon, 2) predicted positions."""
        z = self.zone_embed(zone_ids)                  # (B, T, 2)
        x = torch.cat([feats, z], dim=-1)              # (B, T, 10)
        x = self.input_proj(x) + self.pos_embed[:, :x.size(1)]
        x = self.transformer(x)
        return self.output_proj(x[:, -1]).view(-1, self.horizon, 2)
