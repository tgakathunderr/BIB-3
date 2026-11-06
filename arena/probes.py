"""Fast map of what the brain can and cannot do, across generated worlds.

    python -m arena.probes --out probes_baseline.jsonl

Each score is the share of the distance from random play (0) to the best
possible play (1). "cannot" means the brain has no way to attempt that world.
"""
from __future__ import annotations

import argparse
import json
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List

import numpy as np

from arena.loop import train
from arena.runner import REPORTS
from arena.worlds.generated import FAMILIES, make_family
from bib3 import BIB

BUDGET = 30_000
CHECKPOINTS = 4
EVAL_EPISODES = 20
FINAL_EPISODES = 100
SEEDS = (820, 821, 822)


def run_probe(family: str, seed: int, budget: int = BUDGET) -> dict:
    learning, held_out = make_family(family, seed, "train"), make_family(family, seed, "eval")
    chance, best = make_family(family, seed, "eval", scrambled=False).reference()
    row = {"family": family, "seed": seed, "chance": chance, "best": best}
    try:
        sock = BIB().plug(learning.nerves, learning.motor, seed)
        result = train(learning, held_out, sock, budget, CHECKPOINTS, EVAL_EPISODES, FINAL_EPISODES)
    except (TypeError, NotImplementedError) as exc:
        return {**row, "cannot": str(exc)}
    return {**row, "final": result.final, "share": (result.final - chance) / (best - chance),
            "curve": [c[1] for c in result.curve], "seconds": result.seconds}


def summary(rows: List[dict]) -> str:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["family"]].append(row)
    lines = [f"{'family':10s} share of best (0 = random, 1 = best)"]
    for family in FAMILIES:
        got = grouped.get(family, [])
        shares = [r["share"] for r in got if "share" in r]
        text = "cannot" if not shares else (
            f"{np.mean(shares):6.2f}   seeds {' '.join(f'{s:.2f}' for s in shares)}")
        lines.append(f"{family:10s} {text}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="probes.jsonl")
    parser.add_argument("--jobs", type=int, default=14)
    parser.add_argument("--families", nargs="*", default=list(FAMILIES))
    args = parser.parse_args()
    rows: List[dict] = []
    tasks = [(f, s) for f in args.families for s in SEEDS]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool, \
            (REPORTS / args.out).open("a", encoding="utf-8") as log:
        for done in as_completed([pool.submit(run_probe, f, s) for f, s in tasks]):
            rows.append(done.result())
            print(json.dumps(rows[-1]), file=log, flush=True)
    print(summary(rows))


if __name__ == "__main__":
    main()
