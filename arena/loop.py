"""Episode loops, training schedule and evaluation shared by every agent."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, List, Tuple

import numpy as np

from arena.protocol import Socket
from arena.worlds.base import World

MIN_PROB = 1e-12


def control_episode(world: World, sock: Socket, learn: bool) -> Tuple[float, int]:
    """Play one episode. Returns (score, steps)."""
    obs = world.reset()
    reward, ret, steps = 0.0, 0.0, 0
    while True:
        action = sock.act(obs, reward, learn)
        obs, reward, terminal, truncated = world.step(action)
        ret += reward
        steps += 1
        if terminal or truncated:
            sock.end(obs, reward, terminal, learn)
            break
    score = world.episode_score()
    return (ret if score is None else score), steps


def checked_probs(raw: np.ndarray, size: int) -> np.ndarray:
    """Validate an agent's prediction so it cannot score by returning an
    unnormalised or malformed vector. Invalid output is an error (a FAIL)."""
    probs = np.asarray(raw, dtype=np.float64)
    if probs.shape != (size,):
        raise ValueError(f"prediction has shape {probs.shape}, expected ({size},)")
    if not np.all(np.isfinite(probs)) or np.any(probs < 0) or probs.sum() <= 0:
        raise ValueError("prediction must be finite, non-negative and not all zero")
    return probs / probs.sum()


def prediction_episode(world: World, sock: Socket, learn: bool) -> Tuple[float, int]:
    """Stream one episode of symbols. Returns (bits per symbol, steps).

    Predictions are only scored on held-out episodes (``learn=False``); while
    learning, the agent just sees the stream, so the returned bits are nan."""
    obs = world.reset()
    bits, steps = 0.0, 0
    while True:
        sock.act(obs, 0.0, learn)
        if not learn and world.nerves.kind == "categorical":
            probs = checked_probs(sock.predict(), world.nerves.size)
            bits -= math.log2(max(float(probs[world.target()]), MIN_PROB))
        elif not learn:
            bits += world.prediction_error(sock.predict())
        steps += 1
        obs, _, terminal, truncated = world.step(0)
        if terminal or truncated:
            sock.end(obs, 0.0, terminal, learn)
            break
    return (float("nan") if learn else bits / steps), steps


def run_episode(world: World, sock: Socket, learn: bool) -> Tuple[float, int]:
    fn = prediction_episode if world.kind == "prediction" else control_episode
    return fn(world, sock, learn)


def evaluate(train_world: World, eval_world: World, sock: Socket, episodes: int) -> float:
    """Mean score over held-out episodes with learning switched off."""
    eval_world.sync_from(train_world)
    return float(np.mean([run_episode(eval_world, sock, learn=False)[0]
                          for _ in range(episodes)]))


@dataclass
class TrainResult:
    curve: List[Tuple[int, float]] = field(default_factory=list)  # (steps, eval score)
    final: float = float("nan")
    seconds: float = 0.0


def train(train_world: World, eval_world: World, sock: Socket, budget: int,
          checkpoints: int, eval_episodes: int, final_episodes: int,
          on_checkpoint: Callable[[int, float], None] = lambda s, v: None) -> TrainResult:
    """Learn for ``budget`` environment steps, evaluating on held-out
    episodes at evenly spaced checkpoints. Budget is counted in world steps
    (symbols for prediction worlds), the same for every agent."""
    result = TrainResult()
    start = time.perf_counter()
    marks = [int(budget * (i + 1) / checkpoints) for i in range(checkpoints)]
    steps = 0
    for mark in marks:
        while steps < mark:
            steps += run_episode(train_world, sock, learn=True)[1]
        score = evaluate(train_world, eval_world, sock, eval_episodes)
        result.curve.append((steps, score))
        on_checkpoint(steps, score)
    result.final = evaluate(train_world, eval_world, sock, final_episodes)
    result.seconds = time.perf_counter() - start
    return result
