"""Backprop rivals for continual MNIST, learned from labels as in the literature.

Each is a 784-128-128-10 MLP, the width of BIB-3 Base, trained online in one pass:
every image of a task is seen once, in the order the runner gives, in minibatches
of ``BATCH``. Only joint training, the upper bound, sees every task at once.

- ``finetune``: plain SGD on each task in turn; the lower bound.
- ``ewc``: elastic weight consolidation (Kirkpatrick et al. 2017). At the end of a
  task the diagonal Fisher is taken over the last ``FISHER`` images of that task,
  which are then let go.
- ``replay``: experience replay with ``memory`` images kept from each task; every
  step also learns from a batch of kept images.
- ``joint``: every task's images, shuffled together, in one pass.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

BATCH = 10
FISHER = 200
HIDDEN = 128
RIVALS = ("finetune", "ewc", "replay", "joint")


@dataclass(frozen=True)
class RivalConfig:
    method: str
    lr: float = 0.01
    ewc: float = 100.0  # lambda, for ewc only
    memory: int = 200  # images kept per task, for replay only

    def __post_init__(self) -> None:
        if self.method not in RIVALS:
            raise ValueError(f"unknown rival {self.method!r}")


@dataclass
class Stream:
    """One task's images and labels, as the rival sees them."""
    x: np.ndarray
    y: np.ndarray


@dataclass
class RivalResult:
    r: List[List[float]] = field(default_factory=list)  # accuracy on each task after each task
    before: List[float] = field(default_factory=list)
    kept: List[int] = field(default_factory=list)  # images held in memory after each task


def net(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN),
                         nn.ReLU(), nn.Linear(HIDDEN, outputs))


def accuracy(model: nn.Module, x: np.ndarray, y: np.ndarray) -> float:
    with torch.no_grad():
        guess = model(torch.from_numpy(np.ascontiguousarray(x))).argmax(1).numpy()
    return float(np.mean(guess == y))


class Learner:
    def __init__(self, cfg: RivalConfig, seed: int, inputs: int = 784, outputs: int = 10) -> None:
        torch.manual_seed(seed)
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.model = net(inputs, outputs)
        self.opt = torch.optim.SGD(self.model.parameters(), lr=cfg.lr)
        self.anchors: List[Dict[str, torch.Tensor]] = []  # (weights, fisher) per finished task
        self.fishers: List[Dict[str, torch.Tensor]] = []
        self.kept_x: List[np.ndarray] = []
        self.kept_y: List[np.ndarray] = []

    def _penalty(self) -> torch.Tensor:
        total = torch.zeros(())
        for anchor, fisher in zip(self.anchors, self.fishers):
            for name, p in self.model.named_parameters():
                total = total + (fisher[name] * (p - anchor[name]) ** 2).sum()
        return 0.5 * self.cfg.ewc * total

    def _step(self, x: np.ndarray, y: np.ndarray) -> None:
        xs, ys = torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(y)
        loss = F.cross_entropy(self.model(xs), ys)
        if self.cfg.method == "replay" and self.kept_x:
            pool_x, pool_y = np.concatenate(self.kept_x), np.concatenate(self.kept_y)
            pick = self.rng.integers(0, len(pool_y), size=len(y))
            loss = loss + F.cross_entropy(self.model(torch.from_numpy(pool_x[pick])),
                                          torch.from_numpy(pool_y[pick]))
        if self.cfg.method == "ewc" and self.anchors:
            loss = loss + self._penalty()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

    def learn(self, stream: Stream) -> None:
        """One pass over a task, in the given order."""
        for start in range(0, len(stream.y), BATCH):
            self._step(stream.x[start:start + BATCH], stream.y[start:start + BATCH])
        if self.cfg.method == "ewc":
            self._consolidate(stream.x[-FISHER:], stream.y[-FISHER:])
        if self.cfg.method == "replay":
            keep = self.rng.choice(len(stream.y), size=min(self.cfg.memory, len(stream.y)),
                                   replace=False)
            self.kept_x.append(stream.x[keep])
            self.kept_y.append(stream.y[keep])

    def _consolidate(self, x: np.ndarray, y: np.ndarray) -> None:
        fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters()}
        for i in range(len(y)):
            self.model.zero_grad()
            out = self.model(torch.from_numpy(np.ascontiguousarray(x[i:i + 1])))
            F.cross_entropy(out, torch.from_numpy(y[i:i + 1])).backward()
            for n, p in self.model.named_parameters():
                fisher[n] += p.grad.detach() ** 2 / len(y)
        self.fishers.append(fisher)
        self.anchors.append({n: p.detach().clone() for n, p in self.model.named_parameters()})

    def kept(self) -> int:
        return int(sum(len(k) for k in self.kept_y))


def run_rival(cfg: RivalConfig, seed: int, train: Sequence[Stream],
              test: Sequence[Stream]) -> RivalResult:
    """Learn the tasks in order and score every task after each one."""
    learner = Learner(cfg, seed)
    result = RivalResult(before=[accuracy(learner.model, t.x, t.y) for t in test])
    if cfg.method == "joint":
        x = np.concatenate([s.x for s in train])
        y = np.concatenate([s.y for s in train])
        order = learner.rng.permutation(len(y))
        learner.learn(Stream(x[order], y[order]))
        result.r.append([accuracy(learner.model, t.x, t.y) for t in test])
        result.kept.append(0)
        return result
    for stream in train:
        learner.learn(stream)
        result.r.append([accuracy(learner.model, t.x, t.y) for t in test])
        result.kept.append(learner.kept())
    return result
