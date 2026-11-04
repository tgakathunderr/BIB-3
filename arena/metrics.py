"""Summary statistics for arena results."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

# Two-sided 95% Student-t critical values by degrees of freedom.
_T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31,
        9: 2.26, 10: 2.23, 15: 2.13, 20: 2.09, 30: 2.04}


def _t95(dof: int) -> float:
    if dof <= 0:
        return float("nan")
    keys = [k for k in _T95 if k <= dof]
    return _T95[max(keys)] if keys else _T95[1]


@dataclass(frozen=True)
class Summary:
    mean: float
    ci95: float  # half-width
    n: int

    def __str__(self) -> str:
        if self.n < 2:
            return f"{self.mean:.3f}"
        return f"{self.mean:.3f} ± {self.ci95:.3f}"


def summarize(values: Sequence[float]) -> Summary:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return Summary(float("nan"), float("nan"), 0)
    if arr.size == 1:
        return Summary(float(arr[0]), float("nan"), 1)
    half = _t95(arr.size - 1) * arr.std(ddof=1) / np.sqrt(arr.size)
    return Summary(float(arr.mean()), float(half), int(arr.size))


def curve_auc(curve: List[Tuple[int, float]]) -> float:
    """Sample efficiency: mean held-out score across all checkpoints. Higher
    means the agent was good earlier, not just at the end."""
    return float(np.mean([score for _, score in curve])) if curve else float("nan")


def forgetting(peak: float, after: float, higher_is_better: bool = True) -> float:
    """How much of a skill was lost after learning later worlds (>= 0)."""
    drop = (peak - after) if higher_is_better else (after - peak)
    return max(0.0, drop)
