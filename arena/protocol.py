"""The universal socket contract shared by BIB brains and every rival.

A world never tells an agent what the task is. It only declares the *shape*
of the nerves: how many real-valued or categorical sensory channels arrive,
which of them are interoceptive (body state), and how many motor outputs
there are. Everything else must be learned.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, Union

import numpy as np

Action = Union[int, np.ndarray]


@dataclass(frozen=True)
class NerveSpec:
    """Shape of one bundle of sensory nerves."""

    size: int
    kind: str = "real"  # "real" (continuous values) or "categorical" (one-hot)
    intero: int = 0  # trailing channels that carry body state (vitals)

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError("size must be positive")
        if self.kind not in ("real", "categorical"):
            raise ValueError(f"unknown nerve kind {self.kind!r}")
        if not 0 <= self.intero <= self.size:
            raise ValueError("intero must be within [0, size]")


@dataclass(frozen=True)
class MotorSpec:
    """Shape of the motor output: n discrete actions or n continuous dims."""

    size: int
    kind: str = "discrete"  # "discrete" or "continuous"

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError("size must be positive")
        if self.kind not in ("discrete", "continuous"):
            raise ValueError(f"unknown motor kind {self.kind!r}")


class Socket(Protocol):
    """One plugged connection between an agent and a world."""

    def act(self, obs: np.ndarray, reward: float, learn: bool) -> Action:
        """Receive the current observation and the reward earned by the
        previous action; return the next action."""

    def end(self, obs: Optional[np.ndarray], reward: float, terminal: bool,
            learn: bool) -> None:
        """Close the episode. ``terminal`` is False when time ran out."""

    def predict(self) -> np.ndarray:
        """Probability distribution over the next categorical observation.
        Only used by prediction worlds."""


class Agent(Protocol):
    """Anything that can be plugged into a world."""

    name: str

    def plug(self, nerves: NerveSpec, motor: MotorSpec, seed: int) -> Socket:
        """Open a new socket. Each world gets its own socket, but the agent
        instance (and everything it has learned) is shared across sockets."""
