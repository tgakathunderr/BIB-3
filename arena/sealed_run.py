"""The held-back test: the brain on the sealed worlds, scored as the probes are.

Each score is the share of the distance from random play (0) to the best play (1).

    python -m arena.sealed_run --seeds 0 1 2 --jobs 6
"""
from __future__ import annotations

import argparse
import json
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402

from arena.loop import train  # noqa: E402
from arena.probes import BUDGET, CHECKPOINTS, EVAL_EPISODES, FINAL_EPISODES  # noqa: E402
from arena.runner import REPORTS  # noqa: E402
from arena.worlds.sealed import SEALED, make_sealed  # noqa: E402
from bib3 import BIB  # noqa: E402


def run_sealed(world: str, seed: int) -> dict:
    learning, held_out = make_sealed(world, seed, "train"), make_sealed(world, seed, "eval")
    chance, best = make_sealed(world, seed, "eval", scrambled=False).reference()
    row = {"world": world, "seed": seed, "chance": chance, "best": best}
    try:
        sock = BIB().plug(learning.nerves, learning.motor, seed)
        result = train(learning, held_out, sock, BUDGET, CHECKPOINTS, EVAL_EPISODES, FINAL_EPISODES)
    except (TypeError, NotImplementedError) as exc:
        return {**row, "cannot": str(exc)}
    return {**row, "final": result.final, "share": (result.final - chance) / (best - chance),
            "curve": [c[1] for c in result.curve], "seconds": result.seconds}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", default="sealed.jsonl")
    args = parser.parse_args()
    path = REPORTS / args.out
    tasks = [(w, s) for w in SEALED for s in args.seeds]
    with ProcessPoolExecutor(max_workers=args.jobs, max_tasks_per_child=1) as pool:
        futures = {pool.submit(run_sealed, w, s): (w, s) for w, s in tasks}
        for future in as_completed(futures):
            w, s = futures[future]
            try:
                row = future.result()
            except Exception as exc:  # one failed run must not lose the others
                row = {"world": w, "seed": s, "error": repr(exc)}
            with path.open("a", encoding="utf-8") as log:
                print(json.dumps(row), file=log, flush=True)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for w in SEALED:
        shares = [r["share"] for r in rows if r.get("world") == w and "share" in r]
        print(f"{w:12s}", f"{np.mean(shares):6.2f}" if shares else "  none",
              " ".join(f"{s:.2f}" for s in shares))


if __name__ == "__main__":
    main()
