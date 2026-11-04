"""Memorisation baselines: a lookup table and k-nearest-neighbour episodic
control (MFEC-style, Blundell et al. 2016). These set the floor: a brain
that cannot beat them on held-out experience has learned nothing general."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from arena.baselines.common import BaseSocket, RunningNorm
from arena.protocol import Action, MotorSpec, NerveSpec

GAMMA = 0.99
EPSILON = 0.1
ALPHA = 0.1


class _EpisodicSocket(BaseSocket):
    """Collects (obs, action, reward) for the episode and learns from the
    discounted Monte-Carlo return at the end."""

    def __init__(self, nerves: NerveSpec, motor: MotorSpec, seed: int) -> None:
        super().__init__(nerves, motor, seed)
        self.norm = RunningNorm(nerves.size)
        self.trace: List[Tuple[np.ndarray, int, float]] = []
        self._last_key = np.zeros(nerves.size, np.float32)

    def _greedy(self, q: np.ndarray) -> int:
        best = np.flatnonzero(q >= q.max() - 1e-12)
        return int(self.rng.choice(best))

    def _policy(self, obs: np.ndarray, learn: bool) -> Action:
        if learn:
            self.norm.update(obs)
        # Store the key exactly as it looked when the action was chosen.
        self._last_key = self.norm(obs)
        if learn and self.rng.random() < EPSILON:
            return int(self.rng.integers(self.motor.size))
        return self._greedy(self._values(self._last_key))

    def _learn(self, obs, action, reward, next_obs, terminal, episode_over) -> None:
        self.trace.append((self._last_key, int(action), float(reward)))

    def _episode_end(self, learn: bool) -> None:
        if learn:
            ret = 0.0
            for key_obs, action, reward in reversed(self.trace):
                ret = reward + GAMMA * ret
                self._store(key_obs, action, ret)
        self.trace = []

    def _values(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _store(self, x: np.ndarray, action: int, ret: float) -> None:
        raise NotImplementedError


class LookupSocket(_EpisodicSocket):
    """Tabular values over observations rounded to half-standard-deviation
    buckets. For categorical streams it becomes an order-3 n-gram model with
    recursive Dirichlet interpolation over every shorter context."""

    ORDER = 3
    PRIOR = 2.0  # strength of the lower-order distribution in each blend

    def __init__(self, nerves: NerveSpec, motor: MotorSpec, seed: int) -> None:
        super().__init__(nerves, motor, seed)
        self.table: Dict[tuple, np.ndarray] = {}
        self.counts: Dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(nerves.size))
        self.context: List[int] = []

    def _key(self, x: np.ndarray) -> tuple:
        return tuple(np.round(x * 2.0).astype(int))

    def _values(self, x: np.ndarray) -> np.ndarray:
        return self.table.get(self._key(x), np.zeros(self.motor.size))

    def _store(self, x: np.ndarray, action: int, ret: float) -> None:
        q = self.table.setdefault(self._key(x), np.zeros(self.motor.size))
        q[action] += ALPHA * (ret - q[action])

    # categorical streams: n-gram prediction ---------------------------------
    def act(self, obs: np.ndarray, reward: float, learn: bool) -> Action:
        if self.nerves.kind != "categorical":
            return super().act(obs, reward, learn)
        symbol = int(np.argmax(obs))
        if learn:
            for k in range(len(self.context) + 1):  # every suffix, incl. empty
                self.counts[tuple(self.context[len(self.context) - k:])][symbol] += 1.0
        self.context = (self.context + [symbol])[-self.ORDER:]
        return 0

    def end(self, obs, reward, terminal, learn) -> None:
        if self.nerves.kind != "categorical":
            return super().end(obs, reward, terminal, learn)
        self.context = []

    def predict(self) -> np.ndarray:
        # Start uniform; each longer context refines the shorter one's estimate.
        probs = super().predict()
        for k in range(len(self.context) + 1):
            counts = self.counts.get(tuple(self.context[len(self.context) - k:]))
            if counts is not None and counts.sum() > 0:
                probs = (counts + self.PRIOR * probs) / (counts.sum() + self.PRIOR)
        return probs


class KNNSocket(_EpisodicSocket):
    """Per-action episodic memory; value = mean return of the k nearest
    stored states in a fixed random projection of the normalised input."""

    K = 11
    CAPACITY = 10_000
    PROJ_DIM = 32

    def __init__(self, nerves: NerveSpec, motor: MotorSpec, seed: int) -> None:
        super().__init__(nerves, motor, seed)
        dim = min(nerves.size, self.PROJ_DIM)
        self.proj = (np.eye(nerves.size) if dim == nerves.size else
                     self.rng.normal(0, 1 / np.sqrt(dim), (nerves.size, dim)))
        self.keys = np.zeros((motor.size, self.CAPACITY, dim), np.float32)
        self.vals = np.zeros((motor.size, self.CAPACITY), np.float32)
        self.count = np.zeros(motor.size, int)

    def _values(self, x: np.ndarray) -> np.ndarray:
        z = x @ self.proj
        q = np.zeros(self.motor.size)
        for a in range(self.motor.size):
            n = min(self.count[a], self.CAPACITY)
            if n == 0:
                continue
            d = np.sum((self.keys[a, :n] - z) ** 2, axis=1)
            k = min(self.K, n)
            q[a] = self.vals[a, :n][np.argpartition(d, k - 1)[:k]].mean()
        return q

    def _store(self, x: np.ndarray, action: int, ret: float) -> None:
        slot = self.count[action] % self.CAPACITY
        self.keys[action, slot] = x @ self.proj
        self.vals[action, slot] = ret
        self.count[action] += 1


class LookupAgent:
    name = "lookup"

    def plug(self, nerves: NerveSpec, motor: MotorSpec, seed: int) -> LookupSocket:
        return LookupSocket(nerves, motor, seed)


class KNNAgent:
    name = "knn_episodic"

    def plug(self, nerves: NerveSpec, motor: MotorSpec, seed: int) -> KNNSocket:
        return KNNSocket(nerves, motor, seed)
