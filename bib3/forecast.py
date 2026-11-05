"""Forecast: guessing what the senses will report next.

Prediction is what a predictive cortex is for, so this pathway needs no reward:
the next input is its own teacher, and the error of each guess is the only
signal. A short window of recent inputs, like signals still travelling along
nerves of different lengths, lets the guess depend on what came before. Only
categorical nerves have a forecast so far.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from bib3.basal_ganglia import Plasticity, policy
from bib3.cortex.pc import Activity, PredictiveCortex

SEED_OFFSET = 1303  # own stream, so the forecast never disturbs the brain's choices


@dataclass(frozen=True)
class ForecastConfig:
    hidden: Tuple[int, ...] = (256,)
    caution: float = 0.1  # larger = smaller bounded steps
    settling: float = 100_000.0


class Forecast:
    def __init__(self, size: int, memory: int, seed: int, cfg: ForecastConfig) -> None:
        self.size = size
        rng = np.random.default_rng(seed + SEED_OFFSET)
        self.cortex = PredictiveCortex(size * memory, cfg.hidden, size, rng)
        self.plastic = Plasticity(self.cortex, 0.0, 1.0, cfg.caution, False, cfg.settling)
        self.window = np.zeros(size * memory)
        self.guess: Optional[Activity] = None

    def sense(self, x: np.ndarray, learn: bool) -> None:
        """Learn from how the last guess turned out, then guess again."""
        if learn and self.guess is not None:
            self.plastic.apply(self.guess, x - policy(self.guess.output), 1.0)
            self.plastic.reset()
        self.window = np.concatenate([x, self.window[:-self.size]])
        self.guess = self.cortex.sweep(self.window)

    def expected(self) -> np.ndarray:
        return policy(self.guess.output)

    def rest(self) -> None:
        self.window = np.zeros_like(self.window)
        self.guess = None
