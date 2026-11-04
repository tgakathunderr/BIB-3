"""W5: a stream of characters from tiny-Shakespeare.

This is a prediction world. Each observation is the current character as a
one-hot vector; the agent's job is to predict the next one (``predict()``).
Actions are ignored. Score = bits per character on held-out text (the last
10% of the corpus), lower is better.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Tuple

import numpy as np

from arena.protocol import Action, MotorSpec, NerveSpec
from arena.worlds.base import StepResult, World

CORPUS = Path(__file__).resolve().parents[1] / "data" / "tinyshakespeare.txt"
EPISODE_CHARS = 1024
EVAL_FRACTION = 0.1


@lru_cache(maxsize=1)
def load_corpus() -> Tuple[np.ndarray, int]:
    text = CORPUS.read_text(encoding="utf-8")
    vocab = sorted(set(text))
    index = {ch: i for i, ch in enumerate(vocab)}
    ids = np.fromiter((index[ch] for ch in text), dtype=np.int32, count=len(text))
    return ids, len(vocab)


_, VOCAB = load_corpus()


class TextWorld(World):
    name = "text"
    kind = "prediction"
    nerves = NerveSpec(size=VOCAB, kind="categorical")
    motor = MotorSpec(size=1)

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        ids, _ = load_corpus()
        cut = int(len(ids) * (1.0 - EVAL_FRACTION))
        self.ids = ids[:cut] if split == "train" else ids[cut:]
        self.pos = 0
        self.end = 0

    def _onehot(self, i: int) -> np.ndarray:
        v = np.zeros(VOCAB, dtype=np.float32)
        v[i] = 1.0
        return v

    def reset(self) -> np.ndarray:
        self.pos = int(self.rng.integers(0, len(self.ids) - EPISODE_CHARS - 1))
        self.end = self.pos + EPISODE_CHARS
        return self._onehot(int(self.ids[self.pos]))

    def target(self) -> int:
        return int(self.ids[self.pos + 1])

    def step(self, action: Action) -> StepResult:
        self.pos += 1
        truncated = self.pos >= self.end
        return self._onehot(int(self.ids[self.pos])), 0.0, False, truncated
