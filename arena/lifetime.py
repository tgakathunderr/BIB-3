"""One brain, one lifetime, every kind of world: text, games, control, memory and planning.

A single brain is plugged into each world in turn and only ever learns the
current one. After every stage all earlier worlds are scored again with
learning off (forgetting). Each world is also learned by a newborn brain on the
same budget; learning faster after a life of other worlds is transfer.

    python -m arena.lifetime --seeds 820 821 822 --scale 0.5 --out phase3_lifetime.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


from arena import probes
from arena.loop import evaluate, train
from arena.metrics import curve_auc
from arena.runner import BUDGETS, REPORTS, Budget
from arena.worlds import make_world
from arena.worlds.generated import make_family
from bib3 import BIB, BrainConfig

QUICK = 0.05  # below this share of the budget, held-out episodes shrink too
# Scales for full worlds, used only to express transfer as a share: (random play, strong play).
# Text is in bits per character, where lower is better, so its scale runs downwards.
WORLD_RANGE: Dict[str, Tuple[float, float]] = {
    "spirals": (0.5, 1.0), "bandit": (0.35, 0.8), "pong": (-0.8, 12.0),
    "survival": (52.0, 186.0), "text": (math.log2(65), 1.5),
}
ORDER = ("family:reflex", "family:grid", "family:maze", "family:recall", "family:chain",
         "family:reach", "world:pong", "world:survival", "world:text")


@dataclass(frozen=True)
class Stage:
    kind: str  # "family" or "world"
    name: str

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.name}"

    @staticmethod
    def parse(key: str) -> "Stage":
        kind, name = key.split(":")
        return Stage(kind, name)


@dataclass
class Plugged:
    learning: object
    held_out: object
    sock: object
    episodes: int
    floor: float
    best: float


def _budget(stage: Stage, scale: float) -> Budget:
    full = (Budget(probes.BUDGET, probes.CHECKPOINTS, probes.EVAL_EPISODES, probes.FINAL_EPISODES)
            if stage.kind == "family" else BUDGETS[stage.name])
    shrink = 1.0 if scale >= QUICK else scale / QUICK
    return Budget(max(200, int(full.steps * scale)), full.checkpoints,
                  max(1, int(full.eval_episodes * shrink)), max(1, int(full.final_episodes * shrink)))


def _worlds(stage: Stage, seed: int):
    """(learning world, held-out world, floor, best). Family scores become shares of the
    way from random to best play, so the floor is 0 and the best is 1."""
    if stage.kind == "family":
        chance, best = make_family(stage.name, seed, "eval", scrambled=False).reference()
        return (make_family(stage.name, seed, "train"), make_family(stage.name, seed, "eval"),
                chance, best)
    floor, best = WORLD_RANGE.get(stage.name, (float("nan"), float("nan")))
    return make_world(stage.name, seed, "train"), make_world(stage.name, seed, "eval"), floor, best


def _scored(stage: Stage, raw: float, floor: float, best: float) -> float:
    return (raw - floor) / (best - floor) if stage.kind == "family" else raw


def _learn(brain: BIB, stage: Stage, seed: int, scale: float) -> Tuple[Plugged, List[float]]:
    learning, held_out, floor, best = _worlds(stage, seed)
    budget = _budget(stage, scale)
    sock = brain.plug(learning.nerves, learning.motor, seed)
    result = train(learning, held_out, sock, budget.steps, budget.checkpoints,
                   budget.eval_episodes, budget.final_episodes)
    curve = [_scored(stage, score, floor, best) for _, score in result.curve]
    return Plugged(learning, held_out, sock, budget.final_episodes, floor, best), curve


def _rescore(stage: Stage, p: Plugged) -> float:
    return _scored(stage, evaluate(p.learning, p.held_out, p.sock, p.episodes), p.floor, p.best)


def run_lifetime(seed: int, order: Sequence[Stage], scale: float = 1.0,
                 cfg: BrainConfig = BrainConfig()) -> dict:
    start = time.perf_counter()
    brain = BIB(cfg)
    plugged: Dict[Stage, Plugged] = {}
    rows, aucs = [], {}
    for stage in order:
        plugged[stage], curve = _learn(brain, stage, seed, scale)
        aucs[stage.key] = curve_auc(list(enumerate(curve)))
        rows.append({s.key: _rescore(s, p) for s, p in plugged.items()})
    return {"seed": seed, "order": [s.key for s in order], "scores": rows, "auc": aucs,
            "seconds": time.perf_counter() - start}


def run_alone(seed: int, stage: Stage, scale: float = 1.0,
              cfg: BrainConfig = BrainConfig()) -> dict:
    """The same world learned by a newborn brain on the same budget."""
    p, curve = _learn(BIB(cfg), stage, seed, scale)
    return {"auc": curve_auc(list(enumerate(curve))), "final": _rescore(stage, p)}


def transfer_share(after: float, alone: float, floor: float, best: float) -> float:
    """How much faster a world was learned after others, as a share of the room between
    random and strong play. Negative means earlier worlds got in the way."""
    room = best - floor
    return (after - alone) / room if room else float("nan")


def range_of(key: str) -> Tuple[float, float]:
    stage = Stage.parse(key)
    return (0.0, 1.0) if stage.kind == "family" else WORLD_RANGE.get(stage.name, (math.nan, math.nan))


def _job(task: tuple) -> dict:
    what, seed, scale, payload = task
    if what == "life":
        return {"what": "life", **run_lifetime(seed, [Stage.parse(k) for k in payload], scale)}
    return {"what": "alone", "seed": seed, "stage": payload,
            **run_alone(seed, Stage.parse(payload), scale)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="*", default=[820, 821, 822])
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--order", nargs="*", default=list(ORDER))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", default="phase3_lifetime.jsonl")
    args = parser.parse_args()
    tasks = [("life", s, args.scale, tuple(args.order)) for s in args.seeds]
    tasks += [("alone", s, args.scale, k) for s in args.seeds for k in args.order]
    with ProcessPoolExecutor(max_workers=args.jobs, max_tasks_per_child=1) as pool:
        futures = {pool.submit(_job, t): t for t in tasks}
        for done in as_completed(futures):
            try:
                row = done.result()
            except Exception as exc:  # one failed job must not lose the others' results
                row = {"failed": repr(exc), "task": [str(part) for part in futures[done]]}
            with (REPORTS / args.out).open("a", encoding="utf-8") as log:
                print(json.dumps(row), file=log, flush=True)


if __name__ == "__main__":
    main()
