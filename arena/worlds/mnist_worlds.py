"""MNIST as a run of tasks that all go through one body (continual learning).

Each episode is one image and one decision, as in the spirals world: the reward is
+1 for the right digit and -1 otherwise. Every task has the same 784 nerves and
the same 10 actions, so one socket serves them all and nothing about the body
tells the brain which task it is in.

- **Permuted MNIST** (domain-incremental): every task is all ten digits, seen
  through its own fixed shuffle of the pixels. The first task is unshuffled.
- **Split MNIST** (class-incremental): task k is the digits 2k and 2k+1, answered
  on one shared 10-way output with no task label (van de Ven & Tolias 2019).

The last ``VALIDATION`` training images are held back for tuning rivals; training
streams never draw from them, and the test images are MNIST's own test set.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from arena.data import mnist
from arena.protocol import Action, MotorSpec, NerveSpec
from arena.worlds.base import StepResult, World

TASKS = 5
VALIDATION = 5_000
PERMUTATION_SEED = 4_441
ORDER_SEED = 8_117
SPLIT_CLASSES: Tuple[Tuple[int, ...], ...] = tuple((2 * k, 2 * k + 1) for k in range(TASKS))
ALL_DIGITS: Tuple[int, ...] = tuple(range(10))
BENCHMARKS = ("permuted", "split")


@dataclass(frozen=True)
class DigitTask:
    name: str
    classes: Tuple[int, ...]
    permutation: Optional[np.ndarray]  # pixel order, or None for the plain image

    def view(self, images: np.ndarray) -> np.ndarray:
        return images if self.permutation is None else images[..., self.permutation]


def tasks(benchmark: str, seed: int, count: int = TASKS) -> Tuple[DigitTask, ...]:
    """The tasks of one benchmark, fixed by the seed, so every arm meets the same ones."""
    if benchmark == "permuted":
        rng = np.random.default_rng(seed + PERMUTATION_SEED)
        return tuple(DigitTask(f"permuted-{k}", ALL_DIGITS,
                               None if k == 0 else rng.permutation(mnist.PIXELS))
                     for k in range(count))
    if benchmark == "split":
        if count > len(SPLIT_CLASSES):
            raise ValueError(f"split MNIST has only {len(SPLIT_CLASSES)} tasks")
        return tuple(DigitTask(f"split-{a}{b}", (a, b), None) for a, b in SPLIT_CLASSES[:count])
    raise ValueError(f"unknown benchmark {benchmark!r}; expected one of {BENCHMARKS}")


def _of(labels: np.ndarray, classes: Sequence[int]) -> np.ndarray:
    return np.flatnonzero(np.isin(labels, classes))


def train_ids(task: DigitTask, seed: int, index: int, count: int) -> np.ndarray:
    """The training images one task is learned from, in order, drawn without
    replacement from the training split minus the validation images."""
    _, labels = mnist.load("train")
    pool = _of(labels[:len(labels) - VALIDATION], task.classes)
    if count > len(pool):
        raise ValueError(f"{task.name} has only {len(pool)} training images, asked for {count}")
    rng = np.random.default_rng([seed, ORDER_SEED, index])
    return rng.choice(pool, size=count, replace=False)


def validation_ids(task: DigitTask, count: int) -> np.ndarray:
    _, labels = mnist.load("train")
    start = len(labels) - VALIDATION
    return start + _of(labels[start:], task.classes)[:count]


def test_ids(task: DigitTask, count: int) -> np.ndarray:
    """The first ``count`` test images of the task's digits; the same for every seed."""
    _, labels = mnist.load("test")
    return _of(labels, task.classes)[:count]


class DigitWorld(World):
    """Shows the given images of one task, one per episode, in the given order.
    ``rewind`` starts the list again, so a score always covers the same images."""

    kind = "control"
    nerves = NerveSpec(size=mnist.PIXELS)
    motor = MotorSpec(size=10)

    def __init__(self, task: DigitTask, split: str, ids: np.ndarray) -> None:
        super().__init__(0, "train" if split == "train" else "eval")
        if len(ids) == 0:
            raise ValueError(f"{task.name} has no images")
        images, labels = mnist.load(split)
        self.name = task.name
        self.task = task
        self.ids = np.asarray(ids, dtype=np.int64)
        self._images = task.view(images[self.ids])
        self._labels = labels[self.ids]
        self.position = 0
        self.shown: list = []  # image ids in the order they were shown
        self._label = -1

    def rewind(self) -> None:
        self.position = 0

    def reset(self) -> np.ndarray:
        at = self.position % len(self.ids)
        self.position += 1
        self._label = int(self._labels[at])
        self.shown.append(int(self.ids[at]))
        return self._images[at]

    def step(self, action: Action) -> StepResult:
        reward = 1.0 if int(action) == self._label else -1.0
        return np.zeros(mnist.PIXELS, dtype=np.float32), reward, True, False


def accuracy(mean_reward: float) -> float:
    """Share of right answers from the mean reward of +1 / -1 decisions."""
    return (mean_reward + 1.0) / 2.0
