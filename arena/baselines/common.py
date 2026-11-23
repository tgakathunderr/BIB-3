"""Shared helpers for baseline agents."""
from __future__ import annotations

from typing import Optional

import numpy as np

from arena.protocol import Action, MotorSpec, NerveSpec


class RunningNorm:
    """Welford running mean/variance; always normalises (no raw pass-through)."""

    def __init__(self, size: int) -> None:
        self.n = 0
        self.mean = np.zeros(size)
        self.m2 = np.zeros(size)

    def update(self, x: np.ndarray) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.n < 2:
            return np.zeros_like(x, dtype=np.float32)
        std = np.sqrt(self.m2 / (self.n - 1)) + 1e-6
        return ((x - self.mean) / std).astype(np.float32)


class BaseSocket:
    """Default socket: subclasses implement ``_policy`` and ``_learn``.

    Keeps the previous (obs, action) so that each reward is credited to the
    action that earned it, and tells the learner whether an episode ended by
    a true terminal state or by running out of time (bootstrap allowed).
    """

    def __init__(self, nerves: NerveSpec, motor: MotorSpec, seed: int) -> None:
        self.nerves = nerves
        self.motor = motor
        self.rng = np.random.default_rng(seed)
        self.prev_obs: Optional[np.ndarray] = None
        self.prev_action: Optional[Action] = None

    def act(self, obs: np.ndarray, reward: float, learn: bool) -> Action:
        obs = np.asarray(obs, dtype=np.float32)
        if learn and self.prev_obs is not None:
            self._learn(self.prev_obs, self.prev_action, reward, obs, False, False)
        action = self._policy(obs, learn)
        self.prev_obs, self.prev_action = obs, action
        return action

    def end(self, obs: Optional[np.ndarray], reward: float, terminal: bool, learn: bool) -> None:
        if learn and self.prev_obs is not None:
            nxt = self.prev_obs if obs is None else np.asarray(obs, dtype=np.float32)
            self._learn(self.prev_obs, self.prev_action, reward, nxt, terminal, True)
        self.prev_obs, self.prev_action = None, None
        self._episode_end(learn)

    def predict(self) -> np.ndarray:
        return np.full(self.nerves.size, 1.0 / self.nerves.size)

    # --- hooks -----------------------------------------------------------
    def _policy(self, obs: np.ndarray, learn: bool) -> Action:
        raise NotImplementedError

    def _learn(self, obs: np.ndarray, action: Action, reward: float,
               next_obs: np.ndarray, terminal: bool, episode_over: bool) -> None:
        """One transition. ``terminal`` = no bootstrap; ``episode_over`` =
        last transition of the episode (terminal or time-out)."""

    def _episode_end(self, learn: bool) -> None:
        """Called after the final transition of every episode."""


class RandomSocket(BaseSocket):
    def _policy(self, obs: np.ndarray, learn: bool) -> Action:
        if self.motor.kind == "continuous":
            return self.rng.uniform(-1.0, 1.0, self.motor.size)
        return int(self.rng.integers(self.motor.size))


class RandomAgent:
    name = "random"

    def plug(self, nerves: NerveSpec, motor: MotorSpec, seed: int) -> RandomSocket:
        return RandomSocket(nerves, motor, seed)
