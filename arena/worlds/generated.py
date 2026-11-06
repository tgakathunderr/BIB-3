"""Generated worlds: families of new worlds, each drawing fresh sizes and rules from a seed.

Each family is one kind of challenge. Every world knows the score of random
play and of the best possible play, so progress is measured as the share of
that distance covered, with no rival needed. Train and eval splits share a rule.
"""
from __future__ import annotations

from collections import deque
from typing import Callable, Dict, Optional, Tuple, Type

import numpy as np

from arena.protocol import Action, MotorSpec, NerveSpec
from arena.worlds.base import ScrambledWorld, StepResult, World

RULE_SEED = 40_503
CHECK_EPISODES = 300


class Family(World):
    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.seed = seed
        self.rule = np.random.default_rng(seed + RULE_SEED)

    def reference(self) -> Tuple[float, float]:
        """(score of random play, score of the best possible play)."""
        raise NotImplementedError

    def _roll(self, choose: Callable[[np.ndarray], Action]) -> float:
        """Mean episode score under a fixed way of choosing."""
        scores = []
        for _ in range(CHECK_EPISODES):
            obs, total = self.reset(), 0.0
            while True:
                obs, reward, terminal, truncated = self.step(choose(obs))
                total += reward
                if terminal or truncated:
                    break
            kept = self.episode_score()
            scores.append(total if kept is None else kept)
        return float(np.mean(scores))

    def _any(self, _: np.ndarray) -> int:
        return int(self.rng.integers(self.motor.size))


class Reflex(Family):
    """Discrete choice from a nonlinear rule over real senses."""

    name = "reflex"

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        n, actions = int(self.rule.integers(3, 21)), int(self.rule.integers(2, 7))
        self.nerves, self.motor = NerveSpec(size=n), MotorSpec(size=actions)
        self.inner = self.rule.normal(size=(16, n))
        self.outer = self.rule.normal(size=(actions, 16))
        self.shift = 0

    def label(self, x: np.ndarray) -> int:
        best = int((self.outer @ np.tanh(self.inner @ x)).argmax())
        return (best + self.shift) % self.motor.size

    def reset(self) -> np.ndarray:
        self.x = self.rng.normal(size=self.nerves.size)
        return self.x

    def step(self, action: Action) -> StepResult:
        return self.x, float(int(action) == self.label(self.x)), True, False

    def reference(self) -> Tuple[float, float]:
        return 1.0 / self.motor.size, 1.0


class Shifting(Reflex):
    """The rule changes every so often, without warning."""

    name = "shifting"
    PERIOD = 2750  # does not divide the probe budget, so tests never land just after a change

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.age = 0

    def step(self, action: Action) -> StepResult:
        result = super().step(action)
        self.age += 1
        if self.split == "train" and self.age % self.PERIOD == 0:
            self.shift += 1
        return result

    def sync_from(self, other: World) -> None:
        self.shift = other.shift


class Recall(Family):
    """A cue is shown once; the right answer is due after a silent delay."""

    name = "recall"

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.cues, self.delay = int(self.rule.integers(2, 6)), int(self.rule.integers(3, 11))
        self.nerves, self.motor = NerveSpec(size=self.cues + 1), MotorSpec(size=self.cues)
        self.answers = self.rule.permutation(self.cues)

    def reset(self) -> np.ndarray:
        self.cue, self.t = int(self.rng.integers(self.cues)), 0
        return np.eye(self.cues + 1)[self.cue]

    def step(self, action: Action) -> StepResult:
        self.t += 1
        if self.t > self.delay:
            return np.zeros(self.cues + 1), float(int(action) == self.answers[self.cue]), True, False
        go = self.t == self.delay
        return np.eye(self.cues + 1)[self.cues] * float(go), 0.0, False, False

    def reference(self) -> Tuple[float, float]:
        return 1.0 / self.cues, 1.0


class Reach(Family):
    """Continuous control: output the right vector for what is sensed."""

    name = "reach"

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        n, m = int(self.rule.integers(2, 11)), int(self.rule.integers(1, 5))
        self.nerves, self.motor = NerveSpec(size=n), MotorSpec(size=m, kind="continuous")
        self.map = self.rule.normal(size=(m, n)) / np.sqrt(n)

    def reset(self) -> np.ndarray:
        self.x = self.rng.normal(size=self.nerves.size)
        return self.x

    def step(self, action: Action) -> StepResult:
        if np.ndim(action) != 1 or len(action) != self.motor.size:
            raise TypeError("this body needs a continuous motor vector")
        error = np.clip(action, -1.0, 1.0) - np.tanh(self.map @ self.x)
        return self.x, -float(np.mean(error ** 2)), True, False

    def reference(self) -> Tuple[float, float]:
        return self._roll(lambda _: self.rng.uniform(-1, 1, self.motor.size)), 0.0


class Signal(Family):
    """Predict the next reading of real-valued sensors."""

    name = "signal"
    kind = "prediction"
    LENGTH = 256
    NOISE = 0.1

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        n = int(self.rule.integers(2, 7))
        self.nerves, self.motor = NerveSpec(size=n), MotorSpec(size=1)
        self.speed = self.rule.uniform(0.05, 0.6, (n, 3))
        self.phase = self.rule.uniform(0, 6.28, (n, 3))

    def _read(self, t: int) -> np.ndarray:
        clean = np.sin(self.speed * t + self.phase).sum(1) / np.sqrt(1.5)
        return clean + self.rng.normal(0, self.NOISE, self.nerves.size)

    def reset(self) -> np.ndarray:
        self.t = int(self.rng.integers(100_000))
        self.start, now = self.t, self._read(self.t)
        self.coming = self._read(self.t + 1)
        return now

    def step(self, action: Action) -> StepResult:
        now = self.coming
        self.t += 1
        self.coming = self._read(self.t + 1)
        return now, 0.0, False, self.t - self.start >= self.LENGTH

    def prediction_error(self, prediction: np.ndarray) -> float:
        return float(np.mean((np.asarray(prediction) - self.coming) ** 2))

    def reference(self) -> Tuple[float, float]:
        return 1.0 + self.NOISE ** 2, self.NOISE ** 2


class Stream(Family):
    """Base for symbol streams: tokens are laid out at the start of an episode."""

    kind = "prediction"

    def _tokens(self) -> np.ndarray:
        raise NotImplementedError

    def reset(self) -> np.ndarray:
        self.tokens, self.pos = self._tokens(), 0
        return np.eye(self.nerves.size)[self.tokens[0]]

    def target(self) -> int:
        return int(self.tokens[self.pos + 1])

    def step(self, action: Action) -> StepResult:
        self.pos += 1
        over = self.pos >= len(self.tokens) - 1
        return np.eye(self.nerves.size)[self.tokens[self.pos]], 0.0, False, over


class Chain(Stream):
    """Symbols follow hidden rules that depend on the last few symbols."""

    name = "chain"
    LENGTH = 512

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.size, self.order = int(self.rule.integers(4, 13)), int(self.rule.integers(1, 4))
        self.nerves, self.motor = NerveSpec(size=self.size, kind="categorical"), MotorSpec(size=1)
        self.table = self.rule.dirichlet(np.full(self.size, 0.2), self.size ** self.order)

    def _tokens(self) -> np.ndarray:
        out = list(self.rng.integers(self.size, size=self.order))
        for _ in range(self.LENGTH):
            context = 0
            for token in out[-self.order:]:
                context = context * self.size + int(token)
            out.append(int(self.rng.choice(self.size, p=self.table[context])))
        return np.array(out)

    def reference(self) -> Tuple[float, float]:
        rows = self.table + 1e-12
        entropy = -(rows * np.log2(rows)).sum(1).mean()
        return float(np.log2(self.size)), float(entropy)


class Copy(Stream):
    """A random passage, a marker, then the same passage again: long-range structure."""

    name = "copy"
    ROUNDS = 16

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.symbols, self.span = int(self.rule.integers(3, 9)), int(self.rule.integers(4, 13))
        self.nerves = NerveSpec(size=self.symbols + 1, kind="categorical")
        self.motor = MotorSpec(size=1)

    def _tokens(self) -> np.ndarray:
        rounds = []
        for _ in range(self.ROUNDS):
            passage = self.rng.integers(self.symbols, size=self.span)
            rounds += [passage, [self.symbols], passage, [self.symbols]]
        return np.concatenate(rounds)

    def reference(self) -> Tuple[float, float]:
        unknown = self.span * np.log2(self.symbols) / (2 * self.span + 2)
        return float(np.log2(self.symbols + 1)), float(unknown)


class Grid(Family):
    """Walk to a target on a picture of the world: spatial senses."""

    name = "grid"
    LENGTH = 40
    MOVES = ((0, 1), (0, -1), (1, 0), (-1, 0))

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.side = int(self.rule.integers(4, 9))
        self.nerves, self.motor = NerveSpec(size=2 * self.side ** 2), MotorSpec(size=4)

    def _place(self) -> np.ndarray:
        return self.rng.integers(self.side, size=2)

    def _see(self) -> np.ndarray:
        picture = np.zeros((2, self.side, self.side))
        picture[0, self.me[0], self.me[1]] = picture[1, self.goal[0], self.goal[1]] = 1.0
        return picture.ravel()

    def reset(self) -> np.ndarray:
        self.me, self.goal, self.t = self._place(), self._place(), 0
        return self._see()

    def step(self, action: Action) -> StepResult:
        self.me = np.clip(self.me + self.MOVES[int(action)], 0, self.side - 1)
        self.t += 1
        reward = 0.0
        if (self.me == self.goal).all():
            reward, self.goal = 1.0, self._place()
        return self._see(), reward, False, self.t >= self.LENGTH

    def _best(self, _: np.ndarray) -> int:
        gap = self.goal - self.me
        axis = int(np.abs(gap).argmax())
        return (2 if gap[0] > 0 else 3) if axis == 0 else (0 if gap[1] > 0 else 1)

    def reference(self) -> Tuple[float, float]:
        return self._roll(self._any), self._roll(self._best)


class Maze(Family):
    """Find a far goal in a fixed random graph: reward only on arrival."""

    name = "maze"
    LIMIT = 40

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.nodes = int(self.rule.integers(12, 31))
        self.nerves, self.motor = NerveSpec(size=2 * self.nodes), MotorSpec(size=3)
        ring = self.rule.permutation(self.nodes)
        self.edges = self.rule.integers(self.nodes, size=(self.nodes, 3))
        self.edges[ring, 0] = np.roll(ring, -1)  # every node can reach every other

    def _see(self) -> np.ndarray:
        return np.concatenate([np.eye(self.nodes)[self.at], np.eye(self.nodes)[self.goal]])

    def reset(self) -> np.ndarray:
        self.at, self.goal = self.rng.choice(self.nodes, 2, replace=False)
        self.t = 0
        return self._see()

    def step(self, action: Action) -> StepResult:
        self.at = int(self.edges[self.at, int(action)])
        self.t += 1
        arrived = self.at == self.goal
        reward = 1.0 - self.t / self.LIMIT if arrived else 0.0
        return self._see(), reward, bool(arrived), self.t >= self.LIMIT

    def _best(self, _: np.ndarray) -> int:
        seen, queue = {int(self.at)}, deque()
        for move in range(3):
            queue.append((int(self.edges[self.at, move]), move))
        while queue:
            node, first = queue.popleft()
            if node == self.goal:
                return first
            if node not in seen:
                seen.add(node)
                queue.extend((int(n), first) for n in self.edges[node])
        return 0

    def reference(self) -> Tuple[float, float]:
        return self._roll(self._any), self._roll(self._best)


class Needs(Family):
    """No reward at all: a body that starves unless it finds food."""

    name = "needs"
    LIMIT = 300
    HUNGER = 1.0 / 40.0

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.ring = int(self.rule.integers(8, 17))
        self.nerves, self.motor = NerveSpec(size=self.ring + 1, intero=1), MotorSpec(size=3)

    def _see(self) -> np.ndarray:
        gap = np.eye(self.ring)[(self.food - self.at) % self.ring]
        return np.concatenate([gap, [self.energy]])

    def reset(self) -> np.ndarray:
        self.at, self.food = self.rng.integers(self.ring, size=2)
        self.energy, self.t = 1.0, 0
        return self._see()

    def step(self, action: Action) -> StepResult:
        self.at = (self.at + int(action) - 1) % self.ring
        self.energy -= self.HUNGER
        self.t += 1
        if self.at == self.food:
            self.energy, self.food = 1.0, int(self.rng.integers(self.ring))
        return self._see(), 0.0, self.energy <= 0.0, self.t >= self.LIMIT

    def episode_score(self) -> Optional[float]:
        return float(self.t)

    def _best(self, _: np.ndarray) -> int:
        gap = (self.food - self.at) % self.ring
        return 1 if gap == 0 else (2 if gap <= self.ring // 2 else 0)

    def reference(self) -> Tuple[float, float]:
        return self._roll(self._any), self._roll(self._best)


class Nesting(Stream):
    """Brackets of several kinds, nested: what closes next depends on a hidden stack."""

    name = "nesting"
    LENGTH = 512
    CLOSE = 0.5  # chance of closing when both opening and closing are allowed

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.kinds, self.deepest = int(self.rule.integers(2, 5)), int(self.rule.integers(6, 13))
        self.nerves = NerveSpec(size=2 * self.kinds, kind="categorical")
        self.motor = MotorSpec(size=1)

    def _tokens(self) -> np.ndarray:
        stack, out = [], []
        for _ in range(self.LENGTH):
            closing = len(stack) == self.deepest or (stack and self.rng.random() < self.CLOSE)
            if closing:
                out.append(self.kinds + stack.pop())
            else:
                stack.append(int(self.rng.integers(self.kinds)))
                out.append(stack[-1])
        return np.array(out)

    def reference(self) -> Tuple[float, float]:
        choice = float(np.log2(self.kinds))
        mixed = 1.0 + (1.0 - self.CLOSE) * choice  # close or open, then which kind to open
        tokens = self._tokens()
        depth, total = 0, 0.0
        for token in tokens:
            total += choice if depth == 0 else (0.0 if depth == self.deepest else mixed)
            depth += 1 if token < self.kinds else -1
        return float(np.log2(self.nerves.size)), total / len(tokens)


class Compose(Family):
    """The right action comes from combining two symbols: neither one alone says anything."""

    name = "compose"

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.symbols = int(self.rule.integers(3, 8))
        self.nerves, self.motor = NerveSpec(size=2 * self.symbols), MotorSpec(size=self.symbols)
        self.first, self.second = self.rule.permutation(self.symbols), self.rule.permutation(self.symbols)

    def reset(self) -> np.ndarray:
        self.a, self.b = self.rng.integers(self.symbols, size=2)
        return np.concatenate([np.eye(self.symbols)[self.a], np.eye(self.symbols)[self.b]])

    def step(self, action: Action) -> StepResult:
        right = (self.first[self.a] + self.second[self.b]) % self.symbols
        return np.zeros(self.nerves.size), float(int(action) == right), True, False

    def reference(self) -> Tuple[float, float]:
        return 1.0 / self.symbols, 1.0


class Reroute(Maze):
    """Paths close at random each episode, and the closures are visible: a fixed habit
    cannot work, so reaching the goal takes working out a new route."""

    name = "reroute"
    CLOSED = 0.25

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.nerves = NerveSpec(size=2 * self.nodes + 3 * self.nodes)

    def _see(self) -> np.ndarray:
        return np.concatenate([super()._see(), self.closed.ravel().astype(float)])

    def reset(self) -> np.ndarray:
        self.closed = self.rng.random((self.nodes, 3)) < self.CLOSED
        return super().reset()

    def step(self, action: Action) -> StepResult:
        if self.closed[self.at, int(action)]:
            self.t += 1
            return self._see(), 0.0, False, self.t >= self.LIMIT
        return super().step(action)

    def _best(self, _: np.ndarray) -> int:
        seen, queue = {int(self.at)}, deque()
        for move in range(3):
            if not self.closed[self.at, move]:
                queue.append((int(self.edges[self.at, move]), move))
        while queue:
            node, first = queue.popleft()
            if node == self.goal:
                return first
            if node not in seen:
                seen.add(node)
                queue.extend((int(self.edges[node, m]), first) for m in range(3)
                             if not self.closed[node, m])
        return 0


FAMILIES: Dict[str, Type[Family]] = {
    cls.name: cls for cls in (Reflex, Shifting, Recall, Reach, Signal, Chain, Copy, Grid, Maze, Needs,
                                Nesting, Compose, Reroute)
}


def make_family(name: str, seed: int, split: str, scrambled: bool = True) -> World:
    world = FAMILIES[name](seed, split)
    return ScrambledWorld(world, seed) if scrambled else world
