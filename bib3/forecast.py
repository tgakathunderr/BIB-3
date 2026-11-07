"""Forecast: guessing what the senses will report next.

Prediction is what a predictive cortex is for, so this pathway needs no reward:
the next input is its own teacher, and the error of each guess is the only
signal. A short window of recent inputs, like signals still travelling along
nerves of different lengths, lets the guess depend on what came before, and
working memory reaches further back. Categorical senses are guessed as a
probability for each symbol, and real senses as values.

Steps here shrink with age and are not bounded the way dopamine steps are. That
bound keeps each update about the same size however small the error, which
protects against noisy reward but stops a predictor from ever settling.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from bib3.basal_ganglia import FORGETTING, policy
from bib3.cortex.pc import Activity, Core, PredictiveCortex
from bib3.hippocampus import Hippocampus, HippocampusConfig

SEED_OFFSET = 1303  # own stream, so the forecast never disturbs the brain's choices


@dataclass(frozen=True)
class ForecastConfig:
    hidden: Tuple[int, ...] = (512, 512)
    rate: float = 0.003  # step size at birth
    settling: float = 50_000.0  # age at which the step has halved
    episodes: HippocampusConfig = field(default_factory=HippocampusConfig)


class Forecast:
    def __init__(self, size: int, memory: int, seed: int, cfg: ForecastConfig,
                 categorical: bool = True, held: int = 0, core: Optional[Core] = None) -> None:
        self.size = size
        self.categorical = categorical
        self.read = policy if categorical else (lambda output: output)
        self.cfg = cfg
        rng = np.random.default_rng(seed + SEED_OFFSET)
        recalled = 2 * (size + 1)  # each span of memory: what it recalls and how familiar
        self.cortex = PredictiveCortex(size * memory + held + recalled, cfg.hidden, size, rng,
                                       core=core)
        self.episodes = Hippocampus(size * memory, size, seed, cfg.episodes)
        self.ticks = 0  # the forecast's age; an episode ending does not reset it
        self.window = np.zeros(size * memory)
        self.guess: Optional[Activity] = None

    def step_size(self) -> float:
        return self.cfg.rate / (1.0 + self.ticks / self.cfg.settling)

    def _learn(self, x: np.ndarray) -> None:
        tags = self.cortex.tags(self.guess, x - self.read(self.guess.output))
        self.ticks += 1
        step = self.step_size()
        self.cortex.adjust([step * t for t in tags.weights], [step * t for t in tags.biases],
                           [FORGETTING * step] * len(tags.weights))

    def miss(self, x: np.ndarray) -> float:
        """How wrong the last guess was about this input."""
        if self.guess is None:
            return 0.0
        guess = self.read(self.guess.output)
        if self.categorical:
            return -float(np.log(max(float(guess @ x), 1e-12)))
        return float(np.mean((x - guess) ** 2))

    def sense(self, x: np.ndarray, learn: bool, held: np.ndarray = np.zeros(0)) -> None:
        """Learn from how the last guess turned out, then guess again."""
        if self.guess is not None:
            self.episodes.store(self.window, x, lasting=learn)
            if learn:
                self._learn(x)
        self.window = np.concatenate([x, self.window[:-self.size]])
        remembered = self.episodes.recall(self.window)
        self.guess = self.cortex.sweep(np.concatenate([self.window, held, remembered]))

    def expected(self) -> np.ndarray:
        return self.read(self.guess.output)

    def rest(self) -> None:
        self.window = np.zeros_like(self.window)
        self.guess = None
        self.episodes.rest()
