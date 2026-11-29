"""Development tool: compare brain settings on full worlds and generated families.

    python -m lab.compare out.jsonl '{"base": {}, "wide": {"h": [1024]}}' world:text:900 family:chain:820,821

Use development seeds only. Results append to ``reports/<out>``. Scores for
families are the share of the way from random play to the best possible.
"""
from __future__ import annotations

import json
import os
import sys

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List

import arena.probes as probes
from arena.loop import train
from arena.runner import BUDGETS, REPORTS
from arena.worlds import make_world
from bib3 import BIB, BrainConfig
from bib3.basal_ganglia import GangliaConfig
from bib3.cerebellum import CerebellumConfig
from bib3.context import ContextConfig
from bib3.forecast import ForecastConfig
from bib3.hippocampus import HippocampusConfig, Store
from bib3.memory import MemoryConfig
from bib3.striatum import StriatumConfig

JOBS = int(os.environ.get("COMPARE_JOBS", "4"))  # each brain can hold a large memory, so RAM limits this


def config(c: dict) -> BrainConfig:
    episodes = HippocampusConfig(**{k: c[k] for k in ("slots", "code", "recent", "sharpness", "rivals")
                                    if k in c})
    forecast = ForecastConfig(episodes=episodes, context=ContextConfig(**c.get("context", {})),
                              **({"hidden": tuple(c["h"])} if "h" in c else {}),
                              **({"spans": tuple(c["spans"])} if "spans" in c else {}),
                              **{k: c[k] for k in ("rate", "settling") if k in c})
    extra = {"hidden": tuple(c["hidden"])} if "hidden" in c else {}
    extra.update({k: c[k] for k in ("habit", "lessons", "sleep", "dreams", "foresight", "depth", "beyond", "vitals", "will", "vitality", "course", "paths", "thread", "vivid", "felt") if k in c})
    if "ganglia" in c:
        extra["ganglia"] = GangliaConfig(**c["ganglia"])
    if "cerebellum" in c:
        extra["cerebellum"] = CerebellumConfig(**c["cerebellum"])
    if "striatum" in c:
        extra["striatum"] = StriatumConfig(**c["striatum"])
    return BrainConfig(forecast=forecast, memory=c.get("m", 4), held=MemoryConfig(**c.get("held", {})),
                       **extra)


def one(variant: str, c: dict, kind: str, name: str, seed: int) -> dict:
    cfg = config(c)
    if "direct" in c:  # memories searched one by one before landmarks are used
        Store.DIRECT = c["direct"]
    curve: list = []
    if kind == "family":
        probes.BIB = lambda: BIB(cfg)
        row = probes.run_probe(name, seed)
        score, seconds = row.get("share", float("nan")), row.get("seconds", 0.0)
    else:
        b = BUDGETS[name]
        learning, held_out = make_world(name, seed, "train"), make_world(name, seed, "eval")
        result = train(learning, held_out, BIB(cfg).plug(learning.nerves, learning.motor, seed),
                       c.get("steps", b.steps), c.get("checkpoints", b.checkpoints), b.eval_episodes,
                       c.get("finals", b.final_episodes))
        score, seconds = result.final, result.seconds
        curve = [[int(step), round(float(value), 3)] for step, value in result.curve]
    return {"variant": variant, "name": name, "seed": seed, "score": round(score, 3),
            "seconds": int(seconds), **({"curve": curve} if curve else {})}


def main() -> None:
    out, variants = REPORTS / sys.argv[1], json.loads(sys.argv[2])
    tasks = []
    for spec in sys.argv[3:]:
        kind, name, seeds = spec.split(":")
        tasks += [(v, c, kind, name, int(s)) for v, c in variants.items() for s in seeds.split(",")]
    tasks.sort(key=lambda t: t[2] == "family")  # long world runs first
    rows: List[Dict] = []
    with ProcessPoolExecutor(max_workers=min(len(tasks), JOBS), max_tasks_per_child=1) as pool, \
            out.open("a", encoding="utf-8") as log:
        runs = {pool.submit(one, *t): t for t in tasks}
        for done in as_completed(runs):
            try:
                rows.append(done.result())
            except Exception as exc:  # one failed run must not hide or stop the others
                print(json.dumps({"error": repr(exc), "run": str(runs[done])}), file=log, flush=True)
                continue
            print(json.dumps(rows[-1]), file=log, flush=True)
    if len(rows) < len(tasks):
        print(f"{len(tasks) - len(rows)} of {len(tasks)} runs failed: see {out}")
    for name in sorted({r["name"] for r in rows}):
        for variant in variants:
            got = [r["score"] for r in sorted(rows, key=lambda r: r["seed"])
                   if r["name"] == name and r["variant"] == variant]
            if not got:
                continue
            print(f"{name:9s} {variant:14s} {sum(got) / len(got):8.3f}  {got}")


if __name__ == "__main__":
    main()
