"""One agent, many worlds, in order: the test of forgetting and lasting plasticity.

An agent instance is plugged into each world in turn and only ever learns the
current one. After every stage all earlier worlds are scored again with
learning off.

    python -m arena.sequence --seeds 10 --jobs 8 --agents bib3 dqn mlp
"""
from __future__ import annotations

import argparse
import json
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Callable, Dict, List, Sequence

import numpy as np

from arena.baselines.dqn import DQNAgent
from arena.baselines.drive import DriveAgent
from arena.baselines.mlp import MLPAgent
from arena.loop import evaluate, train
from arena.metrics import curve_auc
from arena.runner import BRAINS, BUDGETS, QUICK_FACTOR, REPORTS
from arena.worlds import make_world
from bib3 import BIB

ORDER = ("spirals", "pong", "bandit", "survival")
LEARNED = 0.25  # a skill counts once it reaches this share of DQN's lead when trained alone
AGENTS: Dict[str, Callable] = {
    "dqn": lambda: DriveAgent(DQNAgent(shared=True)),
    "mlp": lambda: DriveAgent(MLPAgent(shared=True)),
    **{name: (lambda c=cfg: BIB(c)) for name, cfg in BRAINS.items()},
}


def run_sequence(agent: str, seed: int, quick: bool = False, order: Sequence[str] = ORDER,
                 scale: float = 1.0) -> dict:
    import torch

    torch.set_num_threads(1)
    start = time.perf_counter()
    brain = AGENTS[agent]()
    plugged, rows, aucs = {}, [], {}
    for world in order:
        budget = BUDGETS[world]
        steps = max(500, int(budget.steps * scale * (QUICK_FACTOR if quick else 1.0)))
        learning, held_out = make_world(world, seed, "train"), make_world(world, seed, "eval")
        sock = brain.plug(learning.nerves, learning.motor, seed)
        result = train(learning, held_out, sock, steps, budget.checkpoints,
                       budget.eval_episodes, budget.final_episodes)
        aucs[world] = curve_auc(result.curve)
        plugged[world] = (learning, held_out, sock, budget.final_episodes)
        rows.append({w: evaluate(t, e, s, n) for w, (t, e, s, n) in plugged.items()})
    return {"agent": agent, "seed": seed, "order": list(order), "scores": rows, "auc": aucs,
            "seconds": time.perf_counter() - start}


def forgetting_share(run: dict, floors: Dict[str, float], reference: Dict[str, float]) -> float:
    """Mean share of each skill's lead over random lost by the end. Only skills
    the agent really learned count, so never learning is not perfect memory;
    nan if there were none."""
    lost: List[float] = []
    for stage, world in enumerate(run["order"][:-1]):
        peak, after = run["scores"][stage][world], run["scores"][-1][world]
        lead = peak - floors[world]
        if lead >= LEARNED * reference[world]:
            lost.append(float(np.clip((peak - after) / lead, 0.0, 1.0)))
    return float(np.mean(lost)) if lost else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--agents", nargs="*", default=["bib3", "dqn", "mlp"])
    parser.add_argument("--out", default="phase2_sequence.jsonl")
    args = parser.parse_args()
    tasks = [(a, s) for a in args.agents for s in range(args.first, args.first + args.seeds)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool, \
            (REPORTS / args.out).open("a", encoding="utf-8") as log:
        for done in as_completed([pool.submit(run_sequence, a, s) for a, s in tasks]):
            print(json.dumps(done.result()), file=log, flush=True)


if __name__ == "__main__":
    main()
