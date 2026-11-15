"""Imagination: trying actions in the head before the body commits to one.

The cerebellum says what each action would lead to, and the critic says how
good that would be. Looking a few steps ahead this way finds a route to a goal
that no habit has yet learned, and notices when a usual route is closed. The
result only leans on what the cortex already wants; it never replaces it.

Imagination has to earn its say twice over. The cerebellum must guess the
senses well. And its advice must be borne out by dopamine: each time the body
acts, imagination has already said whether that action was better or worse
than the others, and dopamine then says how it really went. The advice is
scaled by how much real surprise each unit of promised advantage has brought,
so an imagination that promises at random is not heard at all.
"""
from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np

from bib3.cerebellum import Cerebellum
from bib3.motor import Motor, Move

DOUBT = 0.999  # how slowly its standing follows its recent record


class Imagination:
    def __init__(self, model: Cerebellum, value: Callable[[np.ndarray], float],
                 intent: Callable[[np.ndarray, np.ndarray], np.ndarray], motor: Motor,
                 gamma: float, depth: int, seed: int, beyond: float = 1.0) -> None:
        """``value`` is the critic's judgement of a scene. ``intent`` is what the actor
        would want in an imagined scene, given what it wants now."""
        self.model, self.value, self.intent = model, value, intent
        self.motor, self.gamma, self.depth = motor, gamma, depth
        self.beyond = beyond  # how much the critic's view counts past the last imagined step
        self.rng = np.random.default_rng(seed)
        self.advice = np.zeros(0)  # its latest advice, before any scaling
        self.promised = 0.0  # the advantage it gave the action the body then took
        self.kept = 0.0  # recent promise x the dopamine that followed
        self.said = 0.0  # recent size of its promises

    def _worth(self, x: np.ndarray, output: np.ndarray,
               depth: int) -> Tuple[List[Move], np.ndarray]:
        """Each action open from here, and what taking it is expected to be worth. The
        whole tree of imagined futures is grown a level at a time, then read back."""
        scenes, wants, levels = x[None, :], [output], []
        for _ in range(depth):
            options = [self.motor.options(want, self.rng) for want in wants]
            commands = np.array([[self.motor.command(want, action) for action in open_]
                                 for want, open_ in zip(wants, options)])
            senses, reward, ending = self.model.fan(scenes, commands)
            levels.append((options, reward, ending))
            scenes = senses.reshape(-1, senses.shape[-1])
            wants = [self.intent(scene, want) for scene, want in
                     zip(scenes, [w for w, open_ in zip(wants, options) for _ in open_])]
        later = np.array([self.beyond * self.value(scene) for scene in scenes]) if self.beyond             else np.zeros(len(scenes))
        for options, reward, ending in reversed(levels):
            # Each imagined step is a guess built on a guess, so what lies further off
            # counts for less: a reward within reach now beats the same reward later.
            worth = reward + self.gamma * self.model.trust * (1.0 - ending) * later.reshape(
                reward.shape)
            later = worth.max(axis=1)
        return options[0], worth[0]

    def lean(self, x: np.ndarray, output: np.ndarray) -> np.ndarray:
        """How imagination would shift what the cortex wants, in the cortex's own terms."""
        options, worth = self._worth(x, output, self.depth)
        self.advice = self.motor.lean(output, options, worth)
        return self.skill * self.model.trust * self.advice

    def commit(self, credit: np.ndarray) -> None:
        """Note what was promised for the action the body is now taking. ``credit`` is the
        push on the output that makes that action more likely."""
        self.promised = float(self.advice @ credit) if self.advice.size else 0.0

    def check(self, dopamine: float) -> None:
        """Hold the last promise against the dopamine that really came."""
        self.kept = DOUBT * self.kept + (1.0 - DOUBT) * self.promised * dopamine
        self.said = DOUBT * self.said + (1.0 - DOUBT) * self.promised ** 2

    @property
    def skill(self) -> float:
        """Real surprise per unit of promised advantage, between none and all of it."""
        if self.said <= 0.0:
            return 0.0
        return float(np.clip(self.kept / self.said, 0.0, 1.0))
