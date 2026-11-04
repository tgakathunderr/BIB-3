"""Gives any agent the same drive-reduction reward a BIB brain computes for
itself, so worlds without external reward compare like with like.

Drive = squared distance of each interoceptive channel from its setpoint
(1.0 = fully fed / hydrated / intact). Reward = how much the drive dropped.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from arena.protocol import Action, Agent, MotorSpec, NerveSpec, Socket

SCALE = 10.0


def drive(intero: np.ndarray) -> float:
    return float(np.sum((1.0 - np.clip(intero, 0.0, 1.0)) ** 2))


class DriveSocket:
    def __init__(self, inner: Socket, intero: int) -> None:
        self.inner = inner
        self.intero = intero
        self.prev: Optional[float] = None

    def _shaped(self, obs: Optional[np.ndarray], reward: float) -> float:
        if obs is None or self.prev is None:
            return reward
        now = drive(np.asarray(obs)[-self.intero:])
        return reward + SCALE * (self.prev - now)

    def act(self, obs: np.ndarray, reward: float, learn: bool) -> Action:
        shaped = self._shaped(obs, reward)
        self.prev = drive(np.asarray(obs)[-self.intero:])
        return self.inner.act(obs, shaped, learn)

    def end(self, obs, reward: float, terminal: bool, learn: bool) -> None:
        shaped = self._shaped(obs, reward)
        self.prev = None
        self.inner.end(obs, shaped, terminal, learn)

    def predict(self) -> np.ndarray:
        return self.inner.predict()


class DriveAgent:
    """Wraps an agent; worlds without interoception pass straight through."""

    def __init__(self, inner: Agent) -> None:
        self.inner = inner
        self.name = f"{inner.name}+drive"

    def plug(self, nerves: NerveSpec, motor: MotorSpec, seed: int) -> Socket:
        sock = self.inner.plug(nerves, motor, seed)
        return DriveSocket(sock, nerves.intero) if nerves.intero else sock
