"""W3: a survival gridworld with no external reward at all.

The body has energy, hydration and integrity. Energy and hydration drain
every step; food restores energy, water restores hydration, a hazard costs
integrity. The world always pays reward 0: an agent survives only if its own
drives turn body state into motivation. Score = steps survived.

Sensors: a 5x5 egocentric view with three channels (food, water, hazard),
followed by three interoceptive channels (energy, hydration, integrity).
"""
from __future__ import annotations

import numpy as np

from arena.protocol import Action, MotorSpec, NerveSpec
from arena.worlds.base import StepResult, World

SIZE = 9
VIEW = 2  # view radius -> 5x5
DRAIN = 0.012
MAX_STEPS = 400
MOVES = ((0, -1), (0, 1), (-1, 0), (1, 0), (0, 0))  # 4 moves + stay
N_FOOD, N_WATER, N_HAZARD = 2, 2, 3


class SurvivalWorld(World):
    name = "survival"
    kind = "control"
    nerves = NerveSpec(size=(2 * VIEW + 1) ** 2 * 3 + 3, intero=3)
    motor = MotorSpec(size=len(MOVES))

    def reset(self) -> np.ndarray:
        self.t = 0
        self.grid = np.zeros((3, SIZE, SIZE), dtype=np.float32)
        cells = self.rng.permutation(SIZE * SIZE)[: N_FOOD + N_WATER + N_HAZARD + 1]
        coords = [divmod(int(c), SIZE) for c in cells]
        for i, (x, y) in enumerate(coords[:-1]):
            channel = 0 if i < N_FOOD else (1 if i < N_FOOD + N_WATER else 2)
            self.grid[channel, x, y] = 1.0
        self.pos = coords[-1]
        self.vitals = np.array([0.6, 0.6, 1.0], dtype=np.float32)
        return self._obs()

    def _obs(self) -> np.ndarray:
        padded = np.pad(self.grid, ((0, 0), (VIEW, VIEW), (VIEW, VIEW)))
        x, y = self.pos
        view = padded[:, x: x + 2 * VIEW + 1, y: y + 2 * VIEW + 1]
        return np.concatenate([view.ravel(), self.vitals]).astype(np.float32)

    def step(self, action: Action) -> StepResult:
        self.t += 1
        dx, dy = MOVES[int(action)]
        self.pos = (int(np.clip(self.pos[0] + dx, 0, SIZE - 1)),
                    int(np.clip(self.pos[1] + dy, 0, SIZE - 1)))
        self.vitals[:2] -= DRAIN
        x, y = self.pos
        if self.grid[0, x, y]:
            self.vitals[0] = min(1.0, self.vitals[0] + 0.35)
        if self.grid[1, x, y]:
            self.vitals[1] = min(1.0, self.vitals[1] + 0.35)
        if self.grid[2, x, y]:
            self.vitals[2] -= 0.25
        terminal = bool(np.any(self.vitals <= 0.0))
        self.vitals = np.clip(self.vitals, 0.0, 1.0)
        truncated = not terminal and self.t >= MAX_STEPS
        return self._obs(), 0.0, terminal, truncated

    def episode_score(self) -> float:
        return float(self.t)
