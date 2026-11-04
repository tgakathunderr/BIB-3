"""Run agents across worlds and seeds, then write a report with gate verdicts.

    python -m arena.runner --phase 0 --seeds 10 --jobs 6
    python -m arena.runner --phase 0 --quick          # smoke run, minutes
    python -m arena.runner --phase 0 --agents ppo --merge   # redo some cells only
    python -m arena.runner --phase 0 --resume         # continue a killed run
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from arena.baselines import BASELINES
from arena.loop import train
from arena.metrics import curve_auc, summarize
from arena.worlds import WORLDS, make_world

REPORTS = Path(__file__).resolve().parents[1] / "reports"


@dataclass(frozen=True)
class Budget:
    steps: int
    checkpoints: int = 8
    eval_episodes: int = 10
    final_episodes: int = 30


BUDGETS: Dict[str, Budget] = {
    "spirals": Budget(20_000, eval_episodes=200, final_episodes=1000),
    "pong": Budget(150_000),
    "survival": Budget(150_000),
    "bandit": Budget(12_000, eval_episodes=200, final_episodes=1000),
    "text": Budget(300_000, checkpoints=4, eval_episodes=2, final_episodes=8),
    "cartpole": Budget(500_000),  # CleanRL's reference budget for DQN and PPO
    "acrobot": Budget(100_000),
}
QUICK_FACTOR = 0.05

DRIVE_ONLY = {"dqn+drive", "ppo+drive", "lookup+drive", "knn_episodic+drive"}
CONTROL_ONLY = {"knn_episodic", "dqn", "ppo"} | DRIVE_ONLY
PREDICTION_ONLY = {"gru", "transformer"}


def compatible(agent: str, world: str) -> bool:
    kind = WORLDS[world].kind
    if agent in PREDICTION_ONLY:
        return kind == "prediction"
    if agent in CONTROL_ONLY and kind != "control":
        return False
    if agent in DRIVE_ONLY:
        return WORLDS[world].nerves.intero > 0
    return True


def run_one(agent: str, world: str, seed: int, quick: bool) -> dict:
    import torch

    torch.set_num_threads(1)
    budget = BUDGETS[world]
    steps = max(500, int(budget.steps * (QUICK_FACTOR if quick else 1.0)))
    train_world = make_world(world, seed, "train")
    eval_world = make_world(world, seed, "eval")
    sock = BASELINES[agent]().plug(train_world.nerves, train_world.motor, seed)
    res = train(train_world, eval_world, sock, steps, budget.checkpoints,
                budget.eval_episodes, budget.final_episodes)
    return {"agent": agent, "world": world, "seed": seed, "final": res.final,
            "curve": res.curve, "auc": curve_auc(res.curve), "seconds": res.seconds}


def load_journal(path: Path) -> List[dict]:
    """Finished runs saved so far. A run killed mid-write leaves a torn last line."""
    if not path.exists():
        return []
    runs: List[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            runs.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"journal: skipping unreadable line in {path}", flush=True)
    return runs


def pending(tasks: List[Tuple[str, str, int]], finished: List[dict]) -> List[Tuple[str, str, int]]:
    done = {(r["agent"], r["world"], r["seed"]) for r in finished}
    return [t for t in tasks if t not in done]


def run_matrix(agents: List[str], worlds: List[str], seeds: int, quick: bool,
               jobs: int, journal: Path) -> List[dict]:
    """Run every compatible cell, saving each finished run to ``journal`` so a
    killed process loses only the runs in flight."""
    tasks = [(a, w, s) for w in worlds for a in agents if compatible(a, w) for s in range(seeds)]
    results = load_journal(journal)
    todo = pending(tasks, results)
    with ProcessPoolExecutor(max_workers=jobs) as pool, journal.open("a", encoding="utf-8") as log:
        futures = {pool.submit(run_one, a, w, s, quick): (a, w, s) for a, w, s in todo}
        for fut in as_completed(futures):
            a, w, s = futures[fut]
            try:
                r = fut.result()
                results.append(r)
                print(json.dumps(r, default=str), file=log, flush=True)
                print(f"[{len(results)}/{len(tasks)}] {w:9s} {a:13s} seed={s} "
                      f"final={r['final']:.3f} ({r['seconds']:.0f}s)", flush=True)
            except Exception as exc:  # report and keep going; a crash is a FAIL
                print(f"FAILED {w} {a} seed={s}: {exc!r}", flush=True)
                results.append({"agent": a, "world": w, "seed": s, "error": repr(exc)})
    return results


def table(results: List[dict]) -> Dict[Tuple[str, str], dict]:
    cells: Dict[Tuple[str, str], dict] = {}
    for r in results:
        if "error" in r:
            continue
        cell = cells.setdefault((r["world"], r["agent"]), {"final": [], "auc": [], "seconds": []})
        for key in ("final", "auc", "seconds"):
            cell[key].append(r[key])
    return {k: {m: summarize(v) for m, v in c.items()} for k, c in cells.items()}


def phase0_gates(cells: Dict[Tuple[str, str], dict], errors: int,
                 seeds: int) -> List[Tuple[str, bool, str]]:
    def mean(world: str, agent: str) -> float:
        """Mean over seeds; nan (so the gate FAILS) if any seed is missing."""
        cell = cells.get((world, agent))
        return cell["final"].mean if cell and cell["final"].n == seeds else float("nan")

    gates = [("no crashed runs", errors == 0, f"{errors} errors")]
    for agent in ("dqn", "ppo"):
        v = mean("cartpole", agent)
        gates.append((f"{agent} solves CartPole (>=475)", v >= 475, f"{v:.1f}"))
    t, ng = mean("text", "transformer"), mean("text", "lookup")
    gates.append(("transformer beats n-gram lookup on held-out text (bits/char)",
                  t < ng, f"{t:.3f} vs {ng:.3f}"))
    gates.append(("transformer <= 3.0 bits/char on held-out text", t <= 3.0, f"{t:.3f}"))
    for world in ("spirals", "pong", "bandit", "cartpole", "acrobot", "survival"):
        drive = world == "survival"  # no external reward: everyone gets the drive signal
        rivals = ["dqn+drive", "ppo+drive"] if drive else ["dqn", "ppo"]
        floor = "lookup+drive" if drive else "lookup"
        scores = [mean(world, a) for a in rivals]
        best = float("nan") if any(np.isnan(scores)) else max(scores)
        lk = mean(world, floor)
        gates.append((f"best backprop rival beats {floor} on held-out {world}",
                      best > lk, f"{best:.3f} vs {lk:.3f}"))
    return gates


def merge_previous(phase: int, quick: bool, fresh: List[dict]) -> List[dict]:
    """Keep earlier results for every (world, agent) cell that was not re-run."""
    path = REPORTS / f"phase{phase}{'_quick' if quick else ''}.json"
    if not path.exists():
        return fresh
    redone = {(r["world"], r["agent"]) for r in fresh}
    old = json.loads(path.read_text())
    return [r for r in old if (r["world"], r["agent"]) not in redone] + fresh


def write_report(phase: int, results: List[dict], quick: bool, seeds: int) -> Path:
    REPORTS.mkdir(exist_ok=True)
    tag = f"phase{phase}{'_quick' if quick else ''}"
    (REPORTS / f"{tag}.json").write_text(json.dumps(results, indent=1, default=str))
    cells = table(results)
    errors = sum("error" in r for r in results)
    lines = [f"# Arena report: Phase {phase}{' (quick smoke run)' if quick else ''}", "",
             "Held-out scores, mean ± 95% CI across seeds. Text is bits/char (lower is better); "
             "survival is steps survived; other worlds are return per episode.", "",
             "| World | Agent | Final (held-out) | Learning-curve AUC | Seeds | Sec/run |",
             "|---|---|---|---|---|---|"]
    for (world, agent), c in sorted(cells.items()):
        lines.append(f"| {world} | {agent} | {c['final']} | {c['auc']} | {c['final'].n} | "
                     f"{c['seconds'].mean:.0f} |")
    if phase == 0:
        lines += ["", "## Phase 0 gates", "", "| Gate | Verdict | Value |", "|---|---|---|"]
        for name, ok, value in phase0_gates(cells, errors, seeds):
            lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} | {value} |")
    path = REPORTS / f"{tag}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--agents", nargs="*", default=list(BASELINES))
    parser.add_argument("--worlds", nargs="*", default=list(WORLDS))
    parser.add_argument("--merge", action="store_true",
                        help="replace only the re-run cells in the existing report")
    parser.add_argument("--resume", action="store_true",
                        help="keep finished runs from a killed run with the same arguments")
    args = parser.parse_args()
    REPORTS.mkdir(exist_ok=True)
    journal = REPORTS / f"phase{args.phase}{'_quick' if args.quick else ''}.journal.jsonl"
    if not args.resume:
        journal.unlink(missing_ok=True)
    results = run_matrix(args.agents, args.worlds, args.seeds, args.quick, args.jobs, journal)
    if args.merge:
        results = merge_previous(args.phase, args.quick, results)
    print(f"report: {write_report(args.phase, results, args.quick, args.seeds)}")
    journal.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
