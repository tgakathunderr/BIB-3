"""Curiosity: a drive towards what the brain cannot yet predict.

When the world says nothing, a brain with no other motive just wanders. Novelty
gives it a reason to go somewhere new. A small network with fixed random wiring
turns each moment into a pattern, and a second network learns to guess that
pattern with a local delta rule (Burda et al. 2018). Familiar moments are
guessed well, so a large miss means the moment is unusual.

The miss is reported as a z-score against its own recent history, so novelty
has a common size in every world.
"""
from __future__ import annotations

import numpy as np

WIDTH = 256
PATTERN = 32
RATE = 0.1
MEMORY = 1000  # ticks of history that define "usual"
WARM_UP = 50
LIMIT = 3.0
SEED_OFFSET = 991  # own stream, so curiosity never disturbs the brain's choices


class Novelty:
    def __init__(self, size: int, seed: int) -> None:
        rng = np.random.default_rng(seed + SEED_OFFSET)
        self.pattern = rng.normal(0.0, 1.0 / np.sqrt(size), (PATTERN, size))
        self.features = rng.normal(0.0, 1.0 / np.sqrt(size), (WIDTH, size))
        self.bias = rng.normal(0.0, 1.0, WIDTH)
        self.readout = np.zeros((PATTERN, WIDTH))
        self.mean = 0.0
        self.var = 1.0
        self.n = 0

    def __call__(self, x: np.ndarray) -> float:
        """Learn from this moment and say how unusual it was."""
        target = np.tanh(self.pattern @ x)
        hidden = np.maximum(self.features @ x + self.bias, 0.0)
        miss = target - self.readout @ hidden
        self.readout = self.readout + RATE * np.outer(miss, hidden) / (hidden @ hidden + 1.0)
        return self._surprise(float(np.mean(miss ** 2)))

    def _surprise(self, error: float) -> float:
        self.n += 1
        weight = max(1.0 / self.n, 1.0 / MEMORY)
        self.mean += weight * (error - self.mean)
        self.var += weight * ((error - self.mean) ** 2 - self.var)
        if self.n <= WARM_UP:
            return 0.0
        return float(np.clip((error - self.mean) / (np.sqrt(self.var) + 1e-8), -LIMIT, LIMIT))


class BlindNovelty:
    """Control: the same size of signal, with no information in it."""

    def __init__(self, size: int, seed: int) -> None:
        self.rng = np.random.default_rng(seed + SEED_OFFSET)

    def __call__(self, x: np.ndarray) -> float:
        return float(np.clip(self.rng.normal(), -LIMIT, LIMIT))
