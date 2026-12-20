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


SHARED_CHANNELS = max(game.channels for game in GAMES.values())
SHARED_ACTIONS = 6  # MinAtar's full action set, the same in every game
SHARED_ORDER = ("breakout", "asterix", "freeway", "space_invaders", "seaquest")


class SharedMinAtarWorld(MinAtarWorld):
    """One game seen through the body every game shares, for continual learning: the
    screen padded to the most channels any game has, and the full action set. Nothing
    in the body says which game is being played."""

    nerves = NerveSpec(size=100 * SHARED_CHANNELS)
    motor = MotorSpec(size=SHARED_ACTIONS)

    def __init__(self, game: str, seed: int, split: str) -> None:
        if game not in GAMES:
            raise ValueError(f"unknown MinAtar game {game!r}")
        self.game = game
        self.name = game
        super().__init__(seed, split)
        self.actions = list(range(SHARED_ACTIONS))

    def _screen(self) -> np.ndarray:
        state = self.env.state().astype(np.float32)
        padded = np.zeros(state.shape[:2] + (SHARED_CHANNELS,), dtype=np.float32)
        padded[..., :state.shape[2]] = state
        return padded.reshape(-1)
