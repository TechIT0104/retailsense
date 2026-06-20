"""Store floor heatmap (plan §9): 50x50 occupancy grid with EMA decay."""

from __future__ import annotations

import numpy as np


class HeatmapGrid:
    def __init__(self, size: int = 50, decay_alpha: float = 0.1):
        self.size = size
        self.alpha = decay_alpha
        self.grid = np.zeros((size, size), dtype=np.float64)

    def record(self, x: float, y: float) -> None:
        """x, y in normalized store-map coords [0, 1)."""
        i = min(self.size - 1, max(0, int(y * self.size)))
        j = min(self.size - 1, max(0, int(x * self.size)))
        self.grid[i, j] += 1.0

    def daily_decay(self) -> None:
        """Call once per day: old activity fades, recent dominates."""
        self.grid *= (1.0 - self.alpha)

    def normalized(self) -> np.ndarray:
        m = self.grid.max()
        return self.grid / m if m > 0 else self.grid

    def to_list(self) -> list:
        return self.normalized().round(4).tolist()
