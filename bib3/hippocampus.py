"""Hippocampus: one-shot memory, recalled by similarity to the present.

Each moment is stored at once, as a pattern of what was happening (the key)
paired with what came next (the value). The current moment then cues whichever
stored keys it resembles, and competition between them lets the closest win, as
in a modern Hopfield network. Nothing here is trained: a memory is written in a
single Hebbian step, which is what lets the brain use something it has seen
only once.

Memory comes in two spans, each answering with what it recalls and how familiar
the moment feels, so the cortex can tell when a memory is worth trusting. Recent
memory is small and covers the episode being lived, so old look-alikes cannot
drown it out. Lasting memory keeps what was lived while learning. A brain that
is not learning still has recent memory, as it has working memory, but nothing
it lives through then reaches lasting memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

SEED_OFFSET = 3701


@dataclass(frozen=True)
class HippocampusConfig:
    slots: int = 131_072  # lasting memories, oldest overwritten first
    recent: int = 32  # memories of the last few moments
    code: int = 64  # size of a key
    sharpness: float = 30.0  # how strongly the closest memory wins
    certainty: float = 20.0  # how quickly familiarity falls as a match weakens
    rivals: int = 32  # closest memories that compete to be recalled


class Store:
    """A ring of key and value patterns that takes up room only as it fills."""

    START = 1024

    def __init__(self, slots: int, code: int, size: int, scene: int = 0) -> None:
        self.slots = slots
        room = min(slots, self.START)
        self.keys = np.zeros((room, code), dtype=np.float32)
        self.values = np.zeros((room, size), dtype=np.float32)
        self.scenes = np.zeros((room, scene), dtype=np.float32)  # the moment itself, for replay
        self.count = 0

    @staticmethod
    def _roomier(old: np.ndarray, room: int) -> np.ndarray:
        new = np.zeros((room, old.shape[1]), dtype=np.float32)
        new[:len(old)] = old
        return new

    def _grow(self) -> None:
        room = min(self.slots, 2 * len(self.keys))
        self.keys, self.values = self._roomier(self.keys, room), self._roomier(self.values, room)
        self.scenes = self._roomier(self.scenes, room)

    def write(self, key: np.ndarray, value: np.ndarray, scene: np.ndarray = np.zeros(0)) -> None:
        if self.count >= len(self.keys) and len(self.keys) < self.slots:
            self._grow()
        self.keys[self.count % self.slots] = key
        self.values[self.count % self.slots] = value
        self.scenes[self.count % self.slots] = scene[:self.scenes.shape[1]]
        self.count += 1

    def filled(self) -> int:
        return min(self.count, self.slots)


class Hippocampus:
    def __init__(self, cue: int, size: int, seed: int, cfg: HippocampusConfig,
                 scene: int = 0) -> None:
        rng = np.random.default_rng(seed + SEED_OFFSET)
        self.size = size
        self.cfg = cfg
        self.project = rng.normal(size=(cfg.code, cue)) / np.sqrt(cue)
        self.lasting = Store(cfg.slots, cfg.code, size, scene)
        self.fresh = Store(cfg.recent, cfg.code, size)

    def key(self, cue: np.ndarray) -> np.ndarray:
        code = self.project @ cue
        return code / (np.linalg.norm(code) + 1e-9)

    def store(self, cue: np.ndarray, value: np.ndarray, lasting: bool,
              scene: np.ndarray = np.zeros(0)) -> None:
        """``scene`` is the moment in full, kept only by a memory that can live it again."""
        key = self.key(cue)
        self.fresh.write(key, value)
        if lasting:
            self.lasting.write(key, value, scene)

    def _closest(self, store: Store, key: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """The closest memories: how much each counts, what each holds, and the best match."""
        filled = store.filled()
        match = store.keys[:filled] @ key.astype(np.float32)
        values = store.values[:filled]
        if filled > self.cfg.rivals:  # only the closest memories compete
            close = np.argpartition(match, -self.cfg.rivals)[-self.cfg.rivals:]
            match, values = match[close], values[close]
        best = float(match.max())
        weights = np.exp(self.cfg.sharpness * (match - best))
        return (weights / weights.sum()).astype(np.float32), values, best

    def read(self, store: Store, key: np.ndarray) -> Tuple[np.ndarray, float]:
        """What one span of memory recalls, and how familiar the moment feels."""
        if store.filled() == 0:
            return np.zeros(self.size), 0.0
        weights, values, best = self._closest(store, key)
        return weights @ values, float(np.exp(-self.cfg.certainty * (1.0 - best)))

    def advise(self, cue: np.ndarray) -> np.ndarray:
        """What lasting memories of moments like this one say, spoken more softly
        the less familiar the moment is and the less those memories agree."""
        if self.lasting.filled() == 0:
            return np.zeros(self.size)
        weights, values, best = self._closest(self.lasting, self.key(cue))
        recalled = weights @ values
        spoken = float(weights @ np.linalg.norm(values, axis=1))
        agreement = float(np.linalg.norm(recalled)) / (spoken + 1e-12)
        return recalled * agreement * float(np.exp(-self.cfg.certainty * (1.0 - best)))

    def dream(self, rng: np.random.Generator) -> Tuple[int, np.ndarray]:
        """A lasting memory chosen to be lived again: where it is kept, and the moment.
        Any memory may come back, but recent ones come back most."""
        age = int(self.lasting.filled() * rng.random() ** 2)
        slot = (self.lasting.count - 1 - age) % self.lasting.slots
        return slot, self.lasting.scenes[slot].astype(np.float64)

    def after(self, slot: int) -> Optional[np.ndarray]:
        """The moment that followed this one, unless this one is the newest."""
        if slot == (self.lasting.count - 1) % self.lasting.slots:
            return None
        return self.lasting.scenes[(slot + 1) % self.lasting.slots].astype(np.float64)

    def rewrite(self, slot: int, value: np.ndarray) -> None:
        """A memory lived again is kept as it is now understood."""
        self.lasting.values[slot] = value

    def recall(self, cue: np.ndarray) -> np.ndarray:
        key = self.key(cue)
        recent, near = self.read(self.fresh, key)
        lasting, known = self.read(self.lasting, key)
        return np.concatenate([recent, [near], lasting, [known]])

    def rest(self) -> None:
        self.fresh.count = 0
