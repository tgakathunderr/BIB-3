"""Sealed worlds: a held-back test. Builders of the brain must not read this file.

These six were opened once, at the Stage 4 checkpoint, and are no longer blind; a fresh set,
written by someone who does not build the brain, should replace them for the next checkpoint.

Same contract as generated.py: every world draws sizes and rules from its seed,
knows the score of random and of best play, and shares its rule across splits.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple, Type

import numpy as np

from arena.protocol import Action, MotorSpec, NerveSpec
from arena.worlds.base import ScrambledWorld, StepResult, World
from arena.worlds.generated import Family, Stream


def _turn(rng: np.random.Generator, size: int) -> np.ndarray:
    """A random orthogonal matrix."""
    return np.linalg.qr(rng.normal(size=(size, size)))[0]


class Lagged(Family):
    """Hold an unstable, cross-coupled plant still when each push lands late.

    Nothing shows the pushes still on their way, so they must be remembered.
    Without the walls the best play is minimum-variance control, which is exact:
    it cancels the expected state at the first moment a push can reach it.
    """

    name = "lagged"
    LENGTH = 96
    NOISE = 0.04
    START = 0.2
    SENSE = 3.0

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        size = int(self.rule.integers(2, 5))
        self.lag = int(self.rule.integers(1, 5))
        self.nerves = NerveSpec(size=size)
        self.motor = MotorSpec(size=size, kind="continuous")
        self.grow = _turn(self.rule, size) * self.rule.uniform(1.03, 1.08)
        self.push = _turn(self.rule, size) * self.rule.uniform(0.5, 0.8)
        self.view = _turn(self.rule, size) * self.SENSE
        self.undo = -np.linalg.inv(self.push) @ self.grow

    def _see(self) -> np.ndarray:
        return self.view @ self.x

    def reset(self) -> np.ndarray:
        size = self.motor.size
        self.x = self.rng.uniform(-self.START, self.START, size)
        self.queue: List[np.ndarray] = [np.zeros(size) for _ in range(self.lag)]
        self.t = 0
        return self._see()

    def step(self, action: Action) -> StepResult:
        if np.ndim(action) != 1 or len(action) != self.motor.size:
            raise TypeError("this body needs a continuous motor vector")
        self.queue.append(np.clip(action, -1.0, 1.0))
        moved = self.grow @ self.x + self.push @ self.queue.pop(0)
        self.x = np.clip(moved + self.rng.normal(0, self.NOISE, self.motor.size), -1.0, 1.0)
        self.t += 1
        return self._see(), -float(np.mean(self.x ** 2)), False, self.t >= self.LENGTH

    def _best(self, _: np.ndarray) -> np.ndarray:
        ahead = self.x
        for waiting in self.queue:
            ahead = self.grow @ ahead + self.push @ waiting
        return np.clip(self.undo @ ahead, -1.0, 1.0)

    def reference(self) -> Tuple[float, float]:
        size = self.motor.size
        return self._roll(lambda _: self.rng.uniform(-1, 1, size)), self._roll(self._best)


class Switchboard(Family):
    """Clear every lamp, when each switch toggles a hidden set of them.

    Order does not matter but the choice of switches does: lamps are undone and
    redone along the way, so a clean board takes a worked-out set of presses.
    Reward comes only on a clean board, and sooner is better.
    """

    name = "switchboard"

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        size = int(self.rule.integers(7, 13))
        self.nerves, self.motor = NerveSpec(size=size), MotorSpec(size=size)
        self.limit = 3 * size
        wires = self.rule.random((size, size)) < 0.3
        wires[np.arange(size), np.arange(size)] = True
        self.bits = 1 << np.arange(size)
        self.masks = wires.astype(np.int64) @ self.bits
        self.distance = self._distances()

    def _distances(self) -> np.ndarray:
        """Fewest presses from every board to clean; -1 if it cannot be cleaned."""
        distance = np.full(1 << self.motor.size, -1)
        distance[0], frontier, depth = 0, np.array([0]), 0
        while len(frontier):
            depth += 1
            reached = np.unique(frontier[:, None] ^ self.masks[None, :])
            frontier = reached[distance[reached] < 0]
            distance[frontier] = depth
        return distance

    def _see(self) -> np.ndarray:
        return ((self.board & self.bits) > 0).astype(float)

    def reset(self) -> np.ndarray:
        self.board, self.t = 0, 0
        while self.board == 0:  # any subset of presses: uniform over solvable boards
            chosen = self.rng.random(self.motor.size) < 0.5
            self.board = int(np.bitwise_xor.reduce(self.masks[chosen])) if chosen.any() else 0
        return self._see()

    def step(self, action: Action) -> StepResult:
        self.board ^= int(self.masks[int(action)])
        self.t += 1
        clean = self.board == 0
        reward = 1.0 - self.t / self.limit if clean else 0.0
        return self._see(), reward, clean, self.t >= self.limit

    def reference(self) -> Tuple[float, float]:
        solvable = self.distance[self.distance > 0]
        return self._roll(self._any), float(np.mean(1.0 - solvable / self.limit))


class Regulate(Family):
    """No reward: a body whose vitals drift, with a comfort zone nothing points to.

    Vitals are sensed but the zone is not; only health says how things are going.
    Each substance moves all vitals along a hidden direction. Best play lives to
    the limit, which is the highest score there is.
    """

    name = "regulate"
    LIMIT = 200
    DOSE = 0.1
    ZONE = 2.5 * DOSE
    NOISE = 0.05 * DOSE
    RECOVER = 0.01
    LOSS = 0.03

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.vitals = int(self.rule.integers(2, 5))
        self.nerves = NerveSpec(size=self.vitals + 1, intero=1)
        self.motor = MotorSpec(size=2 * self.vitals + 1)
        axes = _turn(self.rule, self.vitals)
        self.doses = self.DOSE * np.vstack([axes.T, -axes.T, np.zeros(self.vitals)])
        share = self.rule.dirichlet(np.ones(self.vitals))
        signs = self.rule.choice([-1.0, 1.0], self.vitals)
        self.drift = axes @ (0.5 * self.DOSE * share * signs)
        self.comfort = self.rule.uniform(-1, 1, self.vitals)

    def _see(self) -> np.ndarray:
        return np.concatenate([self.body, [self.health]])

    def reset(self) -> np.ndarray:
        self.body = self.comfort + self.rng.uniform(-self.DOSE, self.DOSE, self.vitals)
        self.health, self.t = 1.0, 0
        return self._see()

    def step(self, action: Action) -> StepResult:
        shaken = self.rng.normal(0, self.NOISE, self.vitals)
        self.body = self.body + self.doses[int(action)] + self.drift + shaken
        miss = float(np.linalg.norm(self.body - self.comfort))
        change = self.RECOVER if miss < self.ZONE else -self.LOSS * miss / self.ZONE
        self.health = min(1.0, self.health + change)
        self.t += 1
        return self._see(), 0.0, self.health <= 0.0, self.t >= self.LIMIT

    def episode_score(self) -> Optional[float]:
        return float(self.t)

    def _best(self, _: np.ndarray) -> int:
        landing = self.body + self.drift + self.doses - self.comfort
        return int((landing ** 2).sum(1).argmin())

    def reference(self) -> Tuple[float, float]:
        return self._roll(self._any), self._roll(self._best)


class Lattice(Family):
    """Predict the next row of a noisy ring of cells that follow one local rule.

    Scrambling hides which cells are neighbours, so the ring must be found too.
    Each cell flips away from its rule with a known small chance, which sets the
    exact floor on squared error; the uninformed guess is the long-run mean.
    """

    name = "lattice"
    kind = "prediction"
    LENGTH = 256
    MAX_BIAS = 0.5
    BURN = 64

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        width, reach = int(self.rule.integers(8, 21)), int(self.rule.integers(1, 3))
        self.nerves, self.motor = NerveSpec(size=width), MotorSpec(size=1)
        self.flip = float(self.rule.uniform(0.02, 0.08))
        offsets = np.arange(-reach, reach + 1)
        self.around = (np.arange(width)[:, None] + offsets) % width
        self.powers = 1 << np.arange(2 * reach + 1)
        self.table, self.bias = self._draw_table()

    def _draw_table(self) -> Tuple[np.ndarray, float]:
        """A balanced rule that uses several inputs and does not die out."""
        size = int(self.powers[-1]) * 2
        while True:
            table = self.rule.permutation(np.repeat([-1.0, 1.0], size // 2))
            index = np.arange(size)
            used = sum(bool((table != table[index ^ int(p)]).any()) for p in self.powers)
            if used < 2:
                continue
            bias = self._long_run_mean(table)
            if abs(bias) < self.MAX_BIAS:
                return table, bias

    def _long_run_mean(self, table: np.ndarray) -> float:
        rows = self.rule.choice([-1.0, 1.0], (64, self.nerves.size))
        total = 0.0
        for t in range(2 * self.BURN):
            rows = self._advance(rows, table, self.rule)
            total += float(rows.mean()) if t >= self.BURN else 0.0
        return total / self.BURN

    def _advance(self, rows: np.ndarray, table: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:
        clean = table[(rows[..., self.around] > 0).astype(np.int64) @ self.powers]
        return np.where(rng.random(rows.shape) < self.flip, -clean, clean)

    def reset(self) -> np.ndarray:
        self.t = 0
        row = self.rng.choice([-1.0, 1.0], self.nerves.size)
        self.coming = self._advance(row, self.table, self.rng)
        return row

    def step(self, action: Action) -> StepResult:
        now = self.coming
        self.coming = self._advance(now, self.table, self.rng)
        self.t += 1
        return now, 0.0, False, self.t >= self.LENGTH

    def prediction_error(self, prediction: np.ndarray) -> float:
        return float(np.mean((np.asarray(prediction) - self.coming) ** 2))

    def reference(self) -> Tuple[float, float]:
        return 1.0 - self.bias ** 2, 4.0 * self.flip * (1.0 - self.flip)


class Ledger(Stream):
    """Random entries, and every so often the running balance of the whole episode.

    Each symbol counts for a hidden value and the balance wraps around. It never
    resets, so no window of recent symbols can tell what the next balance will be.
    """

    name = "ledger"
    BLOCKS = 48

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.size, self.entries = int(self.rule.integers(3, 8)), int(self.rule.integers(2, 6))
        self.nerves = NerveSpec(size=self.size, kind="categorical")
        self.motor = MotorSpec(size=1)
        self.worth = self.rule.permutation(self.size)

    def _tokens(self) -> np.ndarray:
        data = self.rng.integers(self.size, size=(self.BLOCKS, self.entries))
        balance = np.cumsum(self.worth[data].sum(1)) % self.size
        return np.concatenate([data, balance[:, None]], axis=1).ravel()

    def reference(self) -> Tuple[float, float]:
        scored = self.BLOCKS * (self.entries + 1) - 1  # the first symbol is never predicted
        unknown = self.BLOCKS * self.entries - 1  # every balance can be known for certain
        chance = float(np.log2(self.size))
        return chance, chance * unknown / scored


class Duel(Family):
    """A repeated game against a hidden machine that reacts to what you play.

    The rival's next state depends on your move, so the best move now may lose a
    round to set up better ones. You see only what it played. It always starts in
    the same state and is deterministic, so its state can be tracked exactly, and
    planning over it gives the exact value of both best and random play.
    """

    name = "duel"
    LENGTH = 48

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.options, states = int(self.rule.integers(3, 6)), int(self.rule.integers(3, 9))
        self.nerves = NerveSpec(size=self.options + 1, kind="categorical")
        self.motor = MotorSpec(size=self.options)
        self.payoff = self.rule.uniform(-1, 1, (self.options, self.options))
        self.plays = self.rule.integers(self.options, size=states)
        self.moves = self.rule.integers(states, size=(states, self.options))

    def _see(self, symbol: int) -> np.ndarray:
        return np.eye(self.nerves.size)[symbol]

    def reset(self) -> np.ndarray:
        self.state, self.t = 0, 0
        return self._see(self.options)

    def step(self, action: Action) -> StepResult:
        played = int(self.plays[self.state])
        reward = float(self.payoff[int(action), played])
        self.state = int(self.moves[self.state, int(action)])
        self.t += 1
        return self._see(played), reward, False, self.t >= self.LENGTH

    def _value(self, pick: Callable[..., np.ndarray]) -> float:
        value = np.zeros(len(self.plays))
        for _ in range(self.LENGTH):
            value = pick(self.payoff[:, self.plays].T + value[self.moves], axis=1)
        return float(value[0])

    def reference(self) -> Tuple[float, float]:
        return self._value(np.mean), self._value(np.max)


SEALED: Dict[str, Type[Family]] = {
    cls.name: cls for cls in (Lagged, Switchboard, Regulate, Lattice, Ledger, Duel)
}


def make_sealed(name: str, seed: int, split: str, scrambled: bool = True) -> World:
    world = SEALED[name](seed, split)
    return ScrambledWorld(world, seed) if scrambled else world
