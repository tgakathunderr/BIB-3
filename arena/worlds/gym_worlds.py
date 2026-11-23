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

    def command(self, action: Action) -> object:
        return int(action)

    def step(self, action: Action) -> StepResult:
        obs, reward, terminal, truncated, _ = self.env.step(self.command(action))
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


class PendulumWorld(GymWorld):
    """Continuous control: swing a pendulum up and hold it there with one torque.
    A movement of 1 is the motor's full strength; anything beyond is held to it."""

    name = "pendulum"
    env_id = "Pendulum-v1"
    nerves = NerveSpec(size=3)
    motor = MotorSpec(size=1, kind="continuous")
    STRENGTH = 2.0

    def command(self, action: Action) -> object:
        movement = np.clip(np.asarray(action, dtype=np.float32).reshape(1), -1.0, 1.0)
        return self.STRENGTH * movement
