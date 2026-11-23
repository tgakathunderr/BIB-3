"""A market stream: trade one asset while watching it and three others.

Returns are synthetic (no data is downloaded) and measured in units of one
typical day's move. The traded asset follows one of the others a day late,
drifts with a hidden regime that changes now and then, and is otherwise noise;
the remaining two assets are pure distraction. Each day the agent holds the
asset short, flat or long, earns its position times the next move, and pays a
cost for every change of position. The market's make-up depends only on the
seed, so the eval split is a new stretch of the same market.
"""
from __future__ import annotations

import numpy as np

from arena.protocol import Action, MotorSpec, NerveSpec
from arena.worlds.base import StepResult, World

ASSETS = 4  # the traded asset first, then its leader, then two distractions
LAGS = 4  # days of returns the agent sees for each asset
DAYS = 250  # trading days in an episode
REGIME_LIFE = 200.0  # mean days a drift regime lasts


class MarketWorld(World):
    name = "market"
    nerves = NerveSpec(size=ASSETS * LAGS + 1)  # plus the position held
    motor = MotorSpec(size=3)  # short, flat, long
    COST = 0.05  # paid per unit of position changed

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        make_up = np.random.default_rng(seed + 31_337)  # the same market on both splits
        self.follow = make_up.uniform(0.3, 0.5)
        self.drift = make_up.uniform(0.05, 0.15)
        self.noise = np.sqrt(1.0 - self.follow ** 2)
        self.history = np.zeros((LAGS, ASSETS))
        self.regime = 1.0
        self.position = 0
        self.day = 0
        self.last_return = 0.0

    def _obs(self) -> np.ndarray:
        return np.concatenate([self.history.reshape(-1), [float(self.position)]]).astype(np.float32)

    def leader_signal(self) -> float:
        """What the leader did today, which the traded asset tends to follow tomorrow."""
        return float(self.history[-1, 1])

    def _tomorrow(self) -> np.ndarray:
        if self.rng.random() < 1.0 / REGIME_LIFE:
            self.regime = -self.regime
        moves = self.rng.normal(size=ASSETS)
        moves[0] = self.follow * self.history[-1, 1] + self.drift * self.regime + self.noise * moves[0]
        return moves

    def reset(self) -> np.ndarray:
        self.regime = float(self.rng.choice([-1.0, 1.0]))
        self.position, self.day = 0, 0
        for _ in range(LAGS):
            self.history = np.vstack([self.history[1:], self._tomorrow()])
        return self._obs()

    def step(self, action: Action) -> StepResult:
        position = int(action) - 1
        moves = self._tomorrow()
        self.last_return = float(moves[0])
        reward = position * self.last_return - self.COST * abs(position - self.position)
        self.position = position
        self.history = np.vstack([self.history[1:], moves])
        self.day += 1
        return self._obs(), reward, False, self.day >= DAYS
