"""W4: a contextual bandit whose rules silently change.

Each episode shows a noisy context drawn from one of four hidden prototypes
and asks for one of four arms. The best arm per prototype pays with p=0.8,
the others with p=0.2. Every ``SWITCH_EVERY`` episodes the mapping is
reshuffled without warning, so the agent must keep adapting. The eval split
continues from the train split's current regime (it is a fresh noise stream
over the same live rules).
"""
from __future__ import annotations

import numpy as np

from arena.protocol import Action, MotorSpec, NerveSpec
from arena.worlds.base import StepResult, World

N_PROTO = 4
N_ARMS = 4
DIM = 6
SWITCH_EVERY = 1500
CONTEXT_NOISE = 0.35


class ShiftingBanditWorld(World):
    name = "bandit"
    kind = "control"
    nerves = NerveSpec(size=DIM)
    motor = MotorSpec(size=N_ARMS)

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        rules = np.random.default_rng(seed + 31)  # shared by both splits
        self.prototypes = rules.normal(0.0, 1.0, size=(N_PROTO, DIM))
        self.rule_rng = rules
        self.mapping = rules.permutation(N_ARMS)
        self.episodes = 0
        self._proto = 0

    def sync_from(self, other: World) -> None:
        """Make an eval world follow the train world's current rules."""
        self.mapping = getattr(other, "inner", other).mapping.copy()

    def reset(self) -> np.ndarray:
        if self.split == "train" and self.episodes and self.episodes % SWITCH_EVERY == 0:
            self.mapping = self.rule_rng.permutation(N_ARMS)
        self.episodes += 1
        self._proto = int(self.rng.integers(N_PROTO))
        ctx = self.prototypes[self._proto] + self.rng.normal(0.0, CONTEXT_NOISE, DIM)
        return ctx.astype(np.float32)

    def step(self, action: Action) -> StepResult:
        best = int(self.mapping[self._proto])
        p = 0.8 if int(action) == best else 0.2
        reward = float(self.rng.random() < p)
        return np.zeros(DIM, np.float32), reward, True, False
