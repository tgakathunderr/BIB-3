"""Stage 4: the brain against finished rivals in every domain, on the general measure.

In each world, random play scores 0 and the best rival scores 1; the brain's
share is where it lands between them. Text is scored in bits, where lower is
better, so its scale runs the other way. The brain passes a world when its share
is at least FLOOR, and the general measure is its smallest share: being nearly
as good as the best specialist everywhere counts for more than winning a few.

    python -m arena.benchmark run --agents dqn ppo random --worlds breakout chess --seeds 0 1 2
    python -m arena.benchmark report
"""
from __future__ import annotations

import argparse
import json
import os
import sys

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, Iterable, List, Optional, Tuple  # noqa: E402

import numpy as np  # noqa: E402

from arena.runner import REPORTS, compatible, run_one  # noqa: E402
from arena.worlds import WORLDS  # noqa: E402

FLOOR = 0.8
BRAIN = "bib3"
LOG = "stage4.jsonl"


def done(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a run killed mid-write
    return rows


def run(agents: Iterable[str], worlds: Iterable[str], seeds: Iterable[int], jobs: int,
        path: Path) -> None:
    finished = {(r["agent"], r["world"], r["seed"]) for r in done(path) if "final" in r}
    tasks = [(a, w, s) for w in worlds for a in agents for s in seeds
             if compatible(a, w) and (a, w, s) not in finished]
    with ProcessPoolExecutor(max_workers=jobs, max_tasks_per_child=1) as pool:
        futures = {pool.submit(run_one, a, w, s, False): (a, w, s) for a, w, s in tasks}
        for future in as_completed(futures):
            a, w, s = futures[future]
            try:
                row = future.result()
            except Exception as exc:  # one failed run must not lose the others
                row = {"agent": a, "world": w, "seed": s, "error": repr(exc)}
            with path.open("a", encoding="utf-8") as log:
                print(json.dumps(row, default=str), file=log, flush=True)


def means(rows: List[dict]) -> Dict[Tuple[str, str], float]:
    """Mean final score of each agent in each world, over the seeds it finished."""
    got: Dict[Tuple[str, str], List[float]] = {}
    for r in rows:
        if "final" in r:
            got.setdefault((r["agent"], r["world"]), []).append(float(r["final"]))
    return {k: float(np.mean(v)) for k, v in got.items()}


def share(score: float, random: float, best: float, lower_is_better: bool) -> float:
    lead = (random - best) if lower_is_better else (best - random)
    gained = (random - score) if lower_is_better else (score - random)
    return gained / lead if lead > 0 else float("nan")


def verdicts(rows: List[dict], brain: str = BRAIN) -> List[dict]:
    scores = means(rows)
    out = []
    for world in sorted({w for _, w in scores}):
        lower = WORLDS[world].kind == "prediction"
        rivals = {a: v for (a, w), v in scores.items() if w == world and a not in (brain, "random")}
        random = scores.get(("random", world))
        mine = scores.get((brain, world))
        if random is None or not rivals:
            continue
        pick = min if lower else max
        best = pick(rivals, key=rivals.get)
        row = {"world": world, "random": random, "best": best, "best_score": rivals[best],
               "brain": mine}
        row["share"] = None if mine is None else share(mine, random, rivals[best], lower)
        out.append(row)
    return out


def report(rows: List[dict], brain: str = BRAIN) -> str:
    table = verdicts(rows, brain)
    lines = ["| World | Random | Best rival | Brain | Share | Floor |", "|---|---|---|---|---|---|"]
    shares = []
    for v in table:
        brain_score = "not run" if v["brain"] is None else f"{v['brain']:.3f}"
        if v["share"] is not None and np.isnan(v["share"]):
            mark, cell = "no rival beat random", ""
        elif v["share"] is None:
            mark, cell = "", ""
        else:
            shares.append(v["share"])
            mark, cell = ("pass" if v["share"] >= FLOOR else "FAIL"), f"{v['share']:.2f}"
        lines.append(f"| {v['world']} | {v['random']:.3f} | {v['best']} {v['best_score']:.3f} "
                     f"| {brain_score} | {cell} | {mark} |")
    if shares:
        lines += ["", f"General measure (smallest share): {min(shares):.2f}; mean share "
                      f"{np.mean(shares):.2f}; worlds at or above the {FLOOR:.0%} floor: "
                      f"{sum(s >= FLOOR for s in shares)} of {len(shares)}."]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "report"])
    parser.add_argument("--agents", nargs="*", default=[BRAIN, "dqn", "ppo", "random"])
    parser.add_argument("--worlds", nargs="*", default=sorted(WORLDS))
    parser.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", default=LOG)
    args = parser.parse_args(argv)
    path = REPORTS / args.out
    if args.command == "run":
        run(args.agents, args.worlds, args.seeds, args.jobs, path)
    else:
        print(report(done(path)))


if __name__ == "__main__":
    main(sys.argv[1:])
