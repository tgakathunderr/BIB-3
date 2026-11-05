"""Forecast: guessing what the senses will report next.

Prediction is what a predictive cortex is for, so this pathway needs no reward:
the next input is its own teacher, and the error of each guess is the only
signal. A short window of recent inputs, like signals still travelling along
nerves of different lengths, lets the guess depend on what came before. Only
categorical nerves have a forecast so far.

Steps here shrink with age and are not bounded the way dopamine steps are. That
bound keeps each update about the same size however small the error, which
protects against noisy reward but stops a predictor from ever settling.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from bib3.basal_ganglia import policy
from bib3.cortex.pc import Activity, PredictiveCortex

SEED_OFFSET = 1303  # own stream, so the forecast never disturbs the brain's choices


@dataclass(frozen=True)
class ForecastConfig:
    hidden: Tuple[int, ...] = (512,)
    rate: float = 0.003  # step size at birth
    settling: float = 50_000.0  # age at which the step has halved


class Forecast:
    def __init__(self, size: int, memory: int, seed: int, cfg: ForecastConfig) -> None:
        self.size = size
        self.cfg = cfg
        rng = np.random.default_rng(seed + SEED_OFFSET)
        self.cortex = PredictiveCortex(size * memory, cfg.hidden, size, rng)
        self.ticks = 0  # the forecast's age; an episode ending does not reset it
        self.window = np.zeros(size * memory)
        self.guess: Optional[Activity] = None

    def step_size(self) -> float:
        return self.cfg.rate / (1.0 + self.ticks / self.cfg.settling)

    def _learn(self, x: np.ndarray) -> None:
        tags = self.cortex.tags(self.guess, x - policy(self.guess.output))
        self.ticks += 1
        step = self.step_size()
        self.cortex.weights = [w + step * t for w, t in zip(self.cortex.weights, tags.weights)]
        self.cortex.biases = [b + step * t for b, t in zip(self.cortex.biases, tags.biases)]

    def sense(self, x: np.ndarray, learn: bool) -> None:
        """Learn from how the last guess turned out, then guess again."""
        if learn and self.guess is not None:
            self._learn(x)
        self.window = np.concatenate([x, self.window[:-self.size]])
        self.guess = self.cortex.sweep(self.window)

    def expected(self) -> np.ndarray:
        return policy(self.guess.output)

    def rest(self) -> None:
        self.window = np.zeros_like(self.window)
        self.guess = None
