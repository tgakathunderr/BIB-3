"""World interface and the scrambled-wire wrapper.

A world is either a *control* world (score = return per episode) or a
*prediction* world (score = bits per symbol of the agent's prediction of the
next categorical observation). Every world has separate ``train`` and
``eval`` splits so scores are always measured on held-out experience.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np

from arena.protocol import Action, MotorSpec, NerveSpec

StepResult = Tuple[np.ndarray, float, bool, bool]  # obs, reward, terminal, truncated


class World(ABC):
    name: str = "world"
    kind: str = "control"  # "control" or "prediction"
    nerves: NerveSpec
    motor: MotorSpec

    def __init__(self, seed: int, split: str) -> None:
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        self.split = split
        self.rng = np.random.default_rng(seed + (0 if split == "train" else 10_007))

    @abstractmethod
    def reset(self) -> np.ndarray:
        """Start a new episode and return the first observation."""

    @abstractmethod
    def step(self, action: Action) -> StepResult:
        """Apply an action and return (obs, reward, terminal, truncated)."""

    def target(self) -> int:
        """Prediction worlds only: index of the symbol the agent must predict."""
        raise NotImplementedError

    def episode_score(self) -> Optional[float]:
        """Score of the episode just finished; None means 'use the return'."""
        return None

    def sync_from(self, other: "World") -> None:
        """Let an eval world copy live state (e.g. current rules) from the
        train world before evaluation. Default: nothing to copy."""


class ScrambledWorld(World):
    """Wraps a world and permutes / sign-flips its wires at random.

    Any knowledge of the original layout (``obs[0]`` is the ball, action 2 is
    "up") becomes useless, so an agent can only succeed by learning.
    Interoceptive channels stay at the end so the brain can still find its
    body state, but they are permuted among themselves.
    """

    def __init__(self, inner: World, seed: int) -> None:
        self.inner = inner
        self.name = inner.name
        self.kind = inner.kind
        self.nerves = inner.nerves
        self.motor = inner.motor
        self.split = inner.split
        rng = np.random.default_rng(seed + 777)
        n, k = inner.nerves.size, inner.nerves.intero
        ext = rng.permutation(n - k)
        intero = (n - k) + rng.permutation(k)
        self.obs_perm = np.concatenate([ext, intero]).astype(int)
        real = inner.nerves.kind == "real"
        self.obs_sign = rng.choice([-1.0, 1.0], size=n) if real else np.ones(n)
        if k:
            self.obs_sign[n - k:] = 1.0  # body state keeps its sign
        self.act_perm = rng.permutation(inner.motor.size) if inner.motor.kind == "discrete" else None

    def _obs(self, obs: np.ndarray) -> np.ndarray:
        return (obs[self.obs_perm] * self.obs_sign).astype(np.float32)

    def _act(self, action: Action) -> Action:
        if self.act_perm is None:
            return action
        return int(self.act_perm[int(action)])

    def reset(self) -> np.ndarray:
        return self._obs(self.inner.reset())

    def step(self, action: Action) -> StepResult:
        obs, reward, terminal, truncated = self.inner.step(self._act(action))
        return self._obs(obs), reward, terminal, truncated

    def target(self) -> int:
        """Target symbol expressed in the scrambled index space."""
        return int(np.flatnonzero(self.obs_perm == self.inner.target())[0])

    def prediction_error(self, prediction: np.ndarray) -> float:
        """Score a real-valued prediction made in the scrambled wiring."""
        unscrambled = np.empty(self.nerves.size)
        unscrambled[self.obs_perm] = np.asarray(prediction) * self.obs_sign
        return self.inner.prediction_error(unscrambled)

    def episode_score(self) -> Optional[float]:
        return self.inner.episode_score()

    def sync_from(self, other: World) -> None:
        self.inner.sync_from(getattr(other, "inner", other))
