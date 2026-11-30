"""Rhythm: phase cells that keep a running count, each listening on its own beat.

Some things a stream says can only be known by adding up everything since a stretch of
life began: a balance, a score, how far one has come. A phase cell keeps such a sum as an
angle that never fades: each symbol turns it by an angle of its own, the way head-direction
and grid cells integrate movement into a place (McNaughton et al. 2006). Its angle, read on a
circle with one point per symbol, is the symbol it expects.

Which symbols carry the sum, and where they fall, is not known in advance. So cells come with
many beats, as time cells fire at many intervals (Eichenbaum 2014): each listens only every
few symbols, at its own offset, and adds up what falls between. When its beat comes, the
symbol that arrives teaches it: each angle moves by how far the cell was off, in proportion
to how often that symbol was added this stretch (error times eligibility; nothing else is
kept). Cells whose beat matches the stream's come to foretell it, and a cell is heeded only
as far as its guesses have come true.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

SEED_OFFSET = 9311


@dataclass(frozen=True)
class RhythmConfig:
    longest: int = 8  # the slowest beat, in symbols; lesion: 0
    copies: int = 16  # cells for each beat and offset
    rate: float = 0.05  # how far a miss turns the angles
    doubt: float = 0.999  # how slowly a cell's standing follows its record
    sure: float = 0.95  # how much of what it says a trusted cell stakes on its guess


class Rhythm:
    def __init__(self, symbols: int, seed: int, cfg: RhythmConfig) -> None:
        rng = np.random.default_rng(seed + SEED_OFFSET)
        beats = [(b, o) for b in range(2, cfg.longest + 1) for o in range(b) for _ in range(cfg.copies)]
        self.cfg, self.symbols = cfg, symbols
        self.beat = np.array([b for b, _ in beats], dtype=np.int64)
        self.offset = np.array([o for _, o in beats], dtype=np.int64)
        self.turn = rng.uniform(0.0, 2.0 * np.pi, (len(beats), symbols))  # each cell's angle per symbol
        self.trust = np.zeros(len(beats))  # how often each cell's guesses came true, lately
        self.rest()

    def rest(self) -> None:
        """A stretch of life ends: every sum starts again."""
        self.phase = np.zeros(len(self.beat))
        self.heard = np.zeros((len(self.beat), self.symbols))
        self.t = 0

    def _due(self) -> np.ndarray:
        return (self.t % np.maximum(self.beat, 1)) == self.offset

    def _guesses(self) -> np.ndarray:
        step = 2.0 * np.pi / self.symbols
        return (np.round(np.mod(self.phase, 2.0 * np.pi) / step) % self.symbols).astype(np.int64)

    def sense(self, symbol: int, learn: bool) -> None:
        if not len(self.beat):
            return
        due = self._due()
        if learn:
            right = (self._guesses() == symbol).astype(float)
            self.trust[due] += (1.0 - self.cfg.doubt) * (right[due] - self.trust[due])
            miss = np.sin(2.0 * np.pi * symbol / self.symbols - self.phase)
            held = self.heard[due] / (1.0 + self.heard[due].sum(axis=1, keepdims=True))
            self.turn[due] += self.cfg.rate * miss[due, None] * held
        between = ~due  # a cell adds up only what falls between its own beats
        self.phase[between] += self.turn[between, symbol]
        self.heard[between, symbol] += 1.0
        self.t += 1

    def expect(self) -> Tuple[np.ndarray, float]:
        """What the next symbol is likely to be, and how far to heed that (0 to 1)."""
        even = np.full(self.symbols, 1.0 / self.symbols)
        due = self._due() if len(self.beat) else np.zeros(0, dtype=bool)
        if not due.any():
            return even, 0.0
        best = int(np.flatnonzero(due)[np.argmax(self.trust[due])])
        chance = 1.0 / self.symbols
        heed = float(np.clip((self.trust[best] - chance) / (1.0 - chance), 0.0, 1.0))
        odds = np.full(self.symbols, (1.0 - self.cfg.sure) / self.symbols)
        odds[self._guesses()[best]] += self.cfg.sure
        return odds, heed
