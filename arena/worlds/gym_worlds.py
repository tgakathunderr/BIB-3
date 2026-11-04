"""Standard control benchmarks from Gymnasium behind the same socket."""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from arena.protocol import Action, MotorSpec, NerveSpec
from arena.worlds.base import StepResult, World


class GymWorld(World):
    env_id: str = ""

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.env = gym.make(self.env_id)
        self._seed = int(self.rng.integers(2**31 - 1))
        self._first = True

    def reset(self) -> np.ndarray:
        obs, _ = self.env.reset(seed=self._seed if self._first else None)
        self._first = False
        return np.asarray(obs, dtype=np.float32)

    def step(self, action: Action) -> StepResult:
        obs, reward, terminal, truncated, _ = self.env.step(int(action))
        return np.asarray(obs, dtype=np.float32), float(reward), bool(terminal), bool(truncated)


class CartPoleWorld(GymWorld):
    name = "cartpole"
    env_id = "CartPole-v1"
    nerves = NerveSpec(size=4)
    motor = MotorSpec(size=2)


class AcrobotWorld(GymWorld):
    name = "acrobot"
    env_id = "Acrobot-v1"
    nerves = NerveSpec(size=6)
    motor = MotorSpec(size=3)
