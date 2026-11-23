"""MinAtar: five miniature Atari games on a 10x10 screen (Young & Tian, 2019).

The agent sees every channel of the screen as 0/1 nerves and has only the
game's own actions. Sticky actions (10%) are kept, as in the published setup.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Type

import numpy as np
from minatar import Environment

from arena.protocol import Action, MotorSpec, NerveSpec
from arena.worlds.base import StepResult, World

LIMIT = 2500  # frames before an episode is cut short; Freeway ends itself at 2500


@dataclass(frozen=True)
class Game:
    channels: int
    actions: int


GAMES: Dict[str, Game] = {
    "breakout": Game(4, 3), "asterix": Game(4, 5), "freeway": Game(7, 3),
    "seaquest": Game(10, 6), "space_invaders": Game(6, 4),
}


class MinAtarWorld(World):
    game = ""

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.env = Environment(self.game, sticky_action_prob=0.1)
        self.env.seed(int(self.rng.integers(2**31 - 1)))
        self.actions = self.env.minimal_action_set()
        self.frames = 0

    def _screen(self) -> np.ndarray:
        return self.env.state().astype(np.float32).reshape(-1)

    def reset(self) -> np.ndarray:
        self.env.reset()
        self.frames = 0
        return self._screen()

    def step(self, action: Action) -> StepResult:
        reward, terminal = self.env.act(self.actions[int(action)])
        self.frames += 1
        return self._screen(), float(reward), bool(terminal), self.frames >= LIMIT


def _world(game: str) -> Type[MinAtarWorld]:
    shape = GAMES[game]
    return type(f"MinAtar_{game}", (MinAtarWorld,), {
        "name": game, "game": game,
        "nerves": NerveSpec(size=100 * shape.channels), "motor": MotorSpec(size=shape.actions)})


MINATAR_WORLDS = tuple(_world(game) for game in GAMES)
