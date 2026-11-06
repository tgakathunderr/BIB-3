"""Cortex: a predictive-coding hierarchy.

Each layer holds value neurons ``x`` and error neurons ``e = x - prediction``.
A layer's prediction comes only from the layer below. Credit reaches a synapse
through relaxation: a weak nudge at one output unit disturbs the error neurons
next to it, and one pass carries that disturbance down the layers. No neuron
reads anything but its immediate neighbours, and a synapse's tag is just
(post-synaptic error) x (pre-synaptic rate)
(Whittington & Bogacz 2017; Millidge et al. 2022).

Be plain about what this is. With a weak nudge and one pass, the tags are
exactly backprop's gradients, computed the same way: a layer-by-layer sweep
through the transposed forward weights ("weight transport"), which
``tests/test_cortex.py`` confirms. The locality is in how it is expressed, not
in the numbers. It is not a different learning rule
from backprop, and a real neuron has no such transposed copy of its weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Activity:
    """Neural state after one bottom-up sweep."""

    rates: List[np.ndarray]  # firing rate of each layer, input first
    drives: List[np.ndarray]  # bottom-up prediction of each hidden layer
    output: np.ndarray


@dataclass
class Tags:
    """Per-synapse credit left behind by one relaxation."""

    weights: List[np.ndarray]
    biases: List[np.ndarray]


@dataclass
class Core:
    """The layers between senses and muscles. They belong to the brain, not to
    a body, so every body it is plugged into uses and changes the same ones."""

    weights: List[np.ndarray]
    biases: List[np.ndarray]
    ticks: int = 0  # the core's age, across all bodies


class PredictiveCortex:
    NORM_EPS = 1e-5
    LEAK = 0.01
    NUDGE = 1e-6
    SWEEPS = 1  # settling passes; a weak nudge is at equilibrium after one

    def __init__(self, inputs: int, hidden: Sequence[int], outputs: int,
                 rng: np.random.Generator, sparsity: float = 0.9,
                 empty_input: bool = False, core: Optional[Core] = None) -> None:
        """``empty_input`` starts with no synapses from the senses, so that
        wiring grows from experience. Layer normalisation magnifies tiny
        weights, which makes that layer very plastic at first and steadier as
        it grows. ``core`` joins this cortex to layers another body already
        uses."""
        sizes = [inputs, *hidden, outputs]
        weights = [self._sparse(n_out, n_in, sparsity, rng)
                   for n_in, n_out in zip(sizes, sizes[1:])]
        if empty_input:
            weights[0] = np.zeros_like(weights[0])
        biases = [np.zeros(n) for n in sizes[1:]]
        self.core = core or Core(weights[1:-1], biases[1:-1])
        self._ends = [weights[0], weights[-1]]
        self._end_biases = [biases[0], biases[-1]]

    @property
    def weights(self) -> List[np.ndarray]:
        return [self._ends[0], *self.core.weights, self._ends[1]]

    @weights.setter
    def weights(self, layers: List[np.ndarray]) -> None:
        self._ends = [layers[0], layers[-1]]
        self.core.weights = layers[1:-1]

    @property
    def biases(self) -> List[np.ndarray]:
        return [self._end_biases[0], *self.core.biases, self._end_biases[1]]

    @biases.setter
    def biases(self, layers: List[np.ndarray]) -> None:
        self._end_biases = [layers[0], layers[-1]]
        self.core.biases = layers[1:-1]

    @staticmethod
    def _sparse(n_out: int, n_in: int, sparsity: float, rng: np.random.Generator) -> np.ndarray:
        """Sparse start: each unit listens to a random few of its inputs."""
        bound = 1.0 / np.sqrt(n_in)
        w = rng.uniform(-bound, bound, (n_out, n_in))
        silent = min(int(round(sparsity * n_in)), n_in - 1)  # always keep one input
        for row in w:
            row[rng.permutation(n_in)[:silent]] = 0.0
        return w

    # --- neuron dynamics --------------------------------------------------
    def _rate(self, value: np.ndarray) -> np.ndarray:
        """Divisive normalisation across the layer, then a leaky threshold."""
        centred = value - value.mean()
        normed = centred / np.sqrt(centred.var() + self.NORM_EPS)
        return np.where(normed > 0, normed, self.LEAK * normed)

    def _rate_feedback(self, value: np.ndarray, signal: np.ndarray) -> np.ndarray:
        """How a top-down signal reaches ``value`` through ``_rate``. The mean
        and projection terms are lateral: they stay inside the layer."""
        centred = value - value.mean()
        scale = np.sqrt(centred.var() + self.NORM_EPS)
        normed = centred / scale
        through = signal * np.where(normed > 0, 1.0, self.LEAK)
        return (through - through.mean() - normed * (through * normed).mean()) / scale

    def sweep(self, x: np.ndarray) -> Activity:
        rates, drives = [np.asarray(x, dtype=np.float64)], []
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            drives.append(w @ rates[-1] + b)
            rates.append(self._rate(drives[-1]))
        return Activity(rates, drives, self.weights[-1] @ rates[-1] + self.biases[-1])

    def _relax(self, activity: Activity, top: np.ndarray) -> List[np.ndarray]:
        """Settle hidden values under a weak top error. Each pass carries errors
        down one layer at a time, then re-seats values from the bottom up."""
        values = [d.copy() for d in activity.drives]
        errors = [np.zeros_like(v) for v in values]
        for _ in range(self.SWEEPS):
            above = top
            for i in range(len(values) - 1, -1, -1):
                errors[i] = self._rate_feedback(values[i], self.weights[i + 1].T @ above)
                above = errors[i]
            for i, error in enumerate(errors):
                below = activity.rates[0] if i == 0 else self._rate(values[i - 1])
                values[i] = self.weights[i] @ below + self.biases[i] + error
        return values

    def _synapse_signals(self, activity: Activity, values: List[np.ndarray],
                         top: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Pre-synaptic rates and post-synaptic error neurons, per synapse layer."""
        pre = [activity.rates[0]] + [self._rate(v) for v in values]
        post = [v - (w @ p + b) for v, w, p, b
                in zip(values, self.weights, pre, self.biases)] + [top]
        return pre, post

    def tags(self, activity: Activity, signal: np.ndarray) -> Tags:
        """Credit for a pattern of output nudges: each synapse is tagged with
        post-synaptic error x pre-synaptic rate."""
        top = self.NUDGE * np.asarray(signal, dtype=np.float64)
        pre, post = self._synapse_signals(activity, self._relax(activity, top), top)
        scaled = [e / self.NUDGE for e in post]
        return Tags([np.outer(e, p) for e, p in zip(scaled, pre)], scaled)
