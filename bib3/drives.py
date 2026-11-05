"""Drives: the brain's own source of motivation.

Interoceptive channels report body state, with 1.0 as the setpoint. Drive is
the squared distance from the setpoints; a fall in drive feels good and a rise
feels bad, whether or not the world pays any reward.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

GAIN = 10.0


def drive(vitals: np.ndarray) -> float:
    return float(np.sum((1.0 - np.clip(vitals, 0.0, 1.0)) ** 2))


class Drives:
    def __init__(self, intero: int) -> None:
        self.intero = intero
        self.last: Optional[float] = None

    def feel(self, obs: Optional[np.ndarray]) -> float:
        """Reward the body generates for itself at this tick."""
        if not self.intero or obs is None:
            return 0.0
        now = drive(np.asarray(obs, dtype=np.float64)[-self.intero:])
        relief = 0.0 if self.last is None else GAIN * (self.last - now)
        self.last = now
        return relief

    def rest(self) -> None:
        self.last = None
