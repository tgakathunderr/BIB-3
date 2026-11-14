"""Motor systems: turning cortical output into action, and action back into credit.

The basal ganglia reinforce whatever was just done, by the same rule for any
body. A motor system only says how output becomes an action, and which output
pattern to credit afterwards.
"""
from __future__ import annotations

from typing import List, Protocol, Union

import numpy as np

Move = Union[int, np.ndarray]
SPREAD = 0.3  # how widely continuous movements explore around the intended one
TRIED = 6  # movements imagined around the intended one


def policy(preferences: np.ndarray) -> np.ndarray:
    shifted = np.exp(preferences - preferences.max())
    return shifted / shifted.sum()


class Motor(Protocol):
    def choose(self, output: np.ndarray, learn: bool, rng: np.random.Generator) -> Move:
        """The action for this output; exploring only while learning."""

    def credit(self, output: np.ndarray, action: Move) -> np.ndarray:
        """Which way to push the output to make this action more likely."""

    def strength(self, output: np.ndarray, action: Move) -> float:
        """How strongly the output favoured this action."""

    def likelihood(self, output: np.ndarray, action: Move) -> float:
        """How likely this output was to produce this action, as a logarithm."""

    def options(self, output: np.ndarray, rng: np.random.Generator) -> List[Move]:
        """Actions worth imagining from here."""

    def command(self, output: np.ndarray, action: Move) -> np.ndarray:
        """The copy of an action that is sent to the cerebellum."""

    def lean(self, output: np.ndarray, options: List[Move], worth: np.ndarray) -> np.ndarray:
        """The change in output that favours the options imagined to be worth most."""


class Choice:
    """One of a set of discrete actions."""

    def choose(self, output: np.ndarray, learn: bool, rng: np.random.Generator) -> Move:
        return int(rng.choice(len(output), p=policy(output))) if learn else int(output.argmax())

    def credit(self, output: np.ndarray, action: Move) -> np.ndarray:
        return np.eye(len(output))[int(action)] - policy(output)

    def strength(self, output: np.ndarray, action: Move) -> float:
        return float(output[int(action)])

    def likelihood(self, output: np.ndarray, action: Move) -> float:
        return float(np.log(policy(output)[int(action)] + 1e-12))

    def options(self, output: np.ndarray, rng: np.random.Generator) -> List[Move]:
        return list(range(len(output)))

    def command(self, output: np.ndarray, action: Move) -> np.ndarray:
        return np.eye(len(output))[int(action)]

    def lean(self, output: np.ndarray, options: List[Move], worth: np.ndarray) -> np.ndarray:
        return worth - worth.mean()


class Movement:
    """A vector of continuous values: an intended movement plus exploring noise."""

    def choose(self, output: np.ndarray, learn: bool, rng: np.random.Generator) -> Move:
        return output + SPREAD * rng.normal(size=len(output)) if learn else output.copy()

    def credit(self, output: np.ndarray, action: Move) -> np.ndarray:
        return (np.asarray(action) - output) / SPREAD

    def strength(self, output: np.ndarray, action: Move) -> float:
        return 0.0

    def likelihood(self, output: np.ndarray, action: Move) -> float:
        return float(-np.sum((np.asarray(action) - output) ** 2) / (2.0 * SPREAD ** 2))

    def options(self, output: np.ndarray, rng: np.random.Generator) -> List[Move]:
        return [output.copy()] + [output + SPREAD * rng.normal(size=len(output))
                                  for _ in range(TRIED)]

    def command(self, output: np.ndarray, action: Move) -> np.ndarray:
        return np.asarray(action, dtype=np.float64)

    def lean(self, output: np.ndarray, options: List[Move], worth: np.ndarray) -> np.ndarray:
        """Towards each option by how much better than the rest it looks."""
        better = worth - worth.mean()
        return sum(b * (np.asarray(o) - output) for b, o in zip(better, options)) / SPREAD


def motor_for(kind: str) -> Motor:
    return Movement() if kind == "continuous" else Choice()
