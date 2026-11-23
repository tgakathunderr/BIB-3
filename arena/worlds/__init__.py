"""Registry of arena worlds. Held-back worlds live elsewhere and are added
here only when a gate check opens them."""
from __future__ import annotations

from typing import Dict, Type

from arena.worlds.bandit import ShiftingBanditWorld
from arena.worlds.chess_world import ChessWorld
from arena.worlds.base import ScrambledWorld, World
from arena.worlds.gym_worlds import AcrobotWorld, CartPoleWorld, PendulumWorld
from arena.worlds.market import MarketWorld
from arena.worlds.minatar_worlds import MINATAR_WORLDS
from arena.worlds.patterns import SpiralWorld
from arena.worlds.pong import PongWorld
from arena.worlds.survival import SurvivalWorld
from arena.worlds.text import TextWorld

WORLDS: Dict[str, Type[World]] = {
    cls.name: cls
    for cls in (SpiralWorld, PongWorld, SurvivalWorld, ShiftingBanditWorld,
                TextWorld, CartPoleWorld, AcrobotWorld, *MINATAR_WORLDS, ChessWorld, MarketWorld,
                PendulumWorld)
}


def make_world(name: str, seed: int, split: str, scrambled: bool = True) -> World:
    """Build a world. Scrambling is on by default; the scramble depends only
    on the seed, so train and eval splits share the same wiring."""
    if name not in WORLDS:
        raise KeyError(f"unknown world {name!r}; known: {sorted(WORLDS)}")
    world = WORLDS[name](seed, split)
    return ScrambledWorld(world, seed) if scrambled else world


__all__ = ["WORLDS", "World", "ScrambledWorld", "make_world"]
