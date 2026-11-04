"""W1: noisy two-spiral classification seen through raw coordinates.

Each episode is one decision: a point on one of two interleaved spirals plus
two pure-noise distractor channels. Reward is +1 for the right class and -1
otherwise. Train and eval points are drawn independently, so a lookup table
of seen points cannot score well on eval.
"""
from __future__ import annotations

import numpy as np

from arena.protocol import Action, MotorSpec, NerveSpec
from arena.worlds.base import StepResult, World

TURNS = 1.75
NOISE = 0.04
DISTRACTORS = 2


class SpiralWorld(World):
    name = "spirals"
    kind = "control"
    nerves = NerveSpec(size=2 + DISTRACTORS)
    motor = MotorSpec(size=2)

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self._label = 0

    def _sample(self) -> np.ndarray:
        self._label = int(self.rng.integers(2))
        t = np.sqrt(self.rng.uniform(0.02, 1.0))
        angle = t * TURNS * 2.0 * np.pi + self._label * np.pi
        point = t * np.array([np.cos(angle), np.sin(angle)])
        point = point + self.rng.normal(0.0, NOISE, size=2)
        noise = self.rng.uniform(-1.0, 1.0, size=DISTRACTORS)
        return np.concatenate([point, noise]).astype(np.float32)

    def reset(self) -> np.ndarray:
        return self._sample()

    def step(self, action: Action) -> StepResult:
        reward = 1.0 if int(action) == self._label else -1.0
        return np.zeros(self.nerves.size, np.float32), reward, True, False
