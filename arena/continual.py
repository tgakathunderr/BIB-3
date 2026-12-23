"""Continual learning through one body: Permuted MNIST, Split MNIST and MinAtar.

Unlike ``arena.lifetime``, where each world gets its own nerves, muscles and
memories, here every task goes through the **same socket**: one ``plug`` serves
them all, and nothing in the body says which task is on. After each task every
task is scored with learning off, giving the matrix ``r[i][j]`` (score on task j
after learning tasks 0..i). Every arm sees the same images or games, in the same
order, once.

The results describe the model **BIB-3 Base**, not the architecture. Its lasting
memories (lessons, which sleep lives again, and the forecast's episodes) are
replay by another name, so their size is logged after every task and set by
the arm.

    python -m arena.continual mnist --benchmark permuted split --seeds 820 821 822
    python -m arena.continual tune --benchmark permuted split
    python -m arena.continual minatar --seeds 820 821 822
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from arena import metrics
from arena.data import mnist
from arena.loop import run_episode
from arena.worlds import mnist_worlds as mw
from bib3 import BIB, BrainConfig
from bib3.forecast import ForecastConfig
from bib3.hippocampus import HippocampusConfig

REPORTS = Path(__file__).resolve().parent.parent / "reports"  # as in arena.runner, without its imports
MODEL = "BIB-3 Base"
MEMORY_PER_TASK = 200
TUNING_SEED = 900
SEEDS = (820, 821, 822)
CHANCE = 0.1  # ten digits

BIB_ARMS = ("bib3base", "bib3base-mem200", "bib3base-nomem", "bib3base-nosleep",
            "bib3base-mem200-nosleep")
MNIST_RIVALS = ("mlp-reward", "finetune", "ewc", "replay200", "replay-matched", "joint")
MINATAR_ARMS = ("bib3base", "bib3base-nomem", "bib3base-nosleep", "dqn")
LABELS = {
    "bib3base": f"{MODEL} (default memory)",
    "bib3base-mem200": f"{MODEL}, memory 200 per task",
    "bib3base-nomem": f"{MODEL}, no stored memories, no sleep",
    "bib3base-nosleep": f"{MODEL}, no sleep",
    "bib3base-mem200-nosleep": f"{MODEL}, memory 200 per task, no sleep",
    "mlp-reward": "MLP from reward only (backprop)",
    "finetune": "MLP fine-tuning (backprop)",
    "ewc": "MLP + EWC (backprop)",
    "replay200": "MLP + replay, 200 per task (backprop)",
    "replay-matched": f"MLP + replay, memory of {MODEL} default (backprop)",
    "joint": "MLP, all tasks at once (backprop, upper bound)",
    "dqn": "DQN fine-tuning (backprop)",
}


# ---------------------------------------------------------------- BIB-3 Base arms

def _capped(cfg: BrainConfig, slots: int) -> BrainConfig:
    """Both lasting stores hold at most ``slots`` memories."""
    episodes = replace(HippocampusConfig(), slots=slots)
    return replace(cfg, lessons=slots, forecast=replace(ForecastConfig(), episodes=episodes))


def bib_config(arm: str, tasks: int) -> BrainConfig:
    base = BrainConfig()
    cap = MEMORY_PER_TASK * tasks
    configs = {
        "bib3base": base,
        "bib3base-mem200": _capped(base, cap),
        "bib3base-nomem": replace(_capped(base, 1), habit=0.0, sleep=0),
        "bib3base-nosleep": replace(base, sleep=0),
        "bib3base-mem200-nosleep": replace(_capped(base, cap), sleep=0),
    }
    if arm not in configs:
        raise ValueError(f"not a {MODEL} arm: {arm!r}")
    return configs[arm]


def memory_of(sock: object) -> Dict[str, int]:
    """How much past experience a socket holds, read from its own state."""
    if hasattr(sock, "lessons"):  # a BIB-3 Base body
        forecast = sum(m.lasting.filled() for m in sock.foresight.episodes)
        lessons = sock.lessons.lasting.filled()
        dreams = min(sock.cfg.dreams, lessons) if sock.cfg.sleep else 0
        return {"lessons": int(lessons), "forecast": int(forecast), "sleeps": int(sock.slept),
                "dreams_per_sleep": int(dreams)}
    if hasattr(sock, "obs_buf"):  # DQN
        return {"buffer": int(min(sock.size, sock.cfg.buffer))}
    return {}


# ---------------------------------------------------------------- MNIST

@dataclass(frozen=True)
class DigitPlan:
    benchmark: str
    seed: int
    per_task: int  # training images per task, seen once
    test_per_task: int
    validation: bool = False  # score on held-back training images (tuning only)


def _digit_worlds(plan: DigitPlan):
    tasks = mw.tasks(plan.benchmark, plan.seed)
    train = [mw.DigitWorld(t, "train", mw.train_ids(t, plan.seed, k, plan.per_task))
             for k, t in enumerate(tasks)]
    if plan.validation:
        test = [mw.DigitWorld(t, "train", mw.validation_ids(t, plan.test_per_task)) for t in tasks]
    else:
        test = [mw.DigitWorld(t, "test", mw.test_ids(t, plan.test_per_task)) for t in tasks]
    return tasks, train, test


def score_digits(sock, world: mw.DigitWorld) -> float:
    world.rewind()
    rewards = [run_episode(world, sock, learn=False)[0] for _ in range(len(world.ids))]
    return mw.accuracy(float(np.mean(rewards)))


def _socket_for(arm: str, tasks: int, seed: int, nerves, motor, lr: Optional[float] = None):
    if arm in BIB_ARMS:
        return BIB(bib_config(arm, tasks)).plug(nerves, motor, seed)
    if arm == "mlp-reward":
        from arena.baselines.mlp import MLPConfig, MLPSocket
        cfg = MLPConfig() if lr is None else replace(MLPConfig(), lr=lr)
        return MLPSocket(nerves, motor, seed, cfg)
    raise ValueError(f"{arm!r} is not a socket arm")


def run_digits_socket(arm: str, plan: DigitPlan, lr: Optional[float] = None) -> dict:
    """One body learns every task in turn, by reward, with no word of which task is on."""
    start = time.perf_counter()
    tasks, train, test = _digit_worlds(plan)
    sock = _socket_for(arm, len(tasks), plan.seed, mw.DigitWorld.nerves, mw.DigitWorld.motor, lr)
    before = [score_digits(sock, w) for w in test]
    r, memory = [], []
    for world in train:
        for _ in range(len(world.ids)):
            run_episode(world, sock, learn=True)
        r.append([score_digits(sock, w) for w in test])
        memory.append(memory_of(sock))
    return {"bench": plan.benchmark, "arm": arm, "label": LABELS[arm], "seed": plan.seed,
            "per_task": plan.per_task, "lr": lr, "r": r, "before": before, "memory": memory,
            "shown": [w.shown for w in train], "seconds": time.perf_counter() - start}


def _streams(worlds: Sequence[mw.DigitWorld]):
    from arena.baselines.continual import Stream
    return [Stream(w._images.astype(np.float32), np.asarray(w._labels)) for w in worlds]


def run_digits_rival(arm: str, plan: DigitPlan, lr: float, ewc: float = 100.0,
                     memory: int = MEMORY_PER_TASK) -> dict:
    from arena.baselines.continual import RivalConfig, run_rival
    start = time.perf_counter()
    tasks, train, test = _digit_worlds(plan)
    method = {"replay200": "replay", "replay-matched": "replay"}.get(arm, arm)
    cfg = RivalConfig(method, lr=lr, ewc=ewc, memory=memory)
    result = run_rival(cfg, plan.seed, _streams(train), _streams(test))
    return {"bench": plan.benchmark, "arm": arm, "label": LABELS[arm], "seed": plan.seed,
            "per_task": plan.per_task, "lr": lr, "ewc": ewc if method == "ewc" else None,
            "r": result.r, "before": result.before,
            "memory": [{"images": k} for k in result.kept],
            "shown": [[int(i) for i in w.ids] for w in train],
            "seconds": time.perf_counter() - start}


def matched_memory(per_task: int, tasks: int = mw.TASKS) -> int:
    """Images per task that BIB-3 Base's default lesson store can hold over the run."""
    return min(per_task, BrainConfig().lessons // tasks)


# ---------------------------------------------------------------- tuning (rivals only)

LR_GRID = (0.003, 0.01, 0.03)
EWC_GRID = (10.0, 100.0, 1000.0)
TUNED = REPORTS / "continual_tuning.json"


def tuning_tasks(benchmarks: Sequence[str], per_task: int, test_per_task: int) -> List[tuple]:
    jobs = []
    for bench in benchmarks:
        plan = DigitPlan(bench, TUNING_SEED, per_task, test_per_task, validation=True)
        for lr in LR_GRID:
            jobs += [("rival", arm, plan, {"lr": lr})
                     for arm in ("finetune", "replay200", "replay-matched", "joint")]
            jobs.append(("socket", "mlp-reward", plan, {"lr": lr}))
    return jobs


def final_mean(row: dict) -> float:
    """Mean accuracy over every task at the end; joint training has one row only."""
    return float(np.mean(row["r"][-1]))


def best(rows: Sequence[dict], key: Callable[[dict], tuple]) -> Dict[tuple, dict]:
    """The row with the highest final mean accuracy for each key."""
    chosen: Dict[tuple, dict] = {}
    for row in rows:
        k = key(row)
        if k not in chosen or final_mean(row) > final_mean(chosen[k]):
            chosen[k] = row
    return chosen


# ---------------------------------------------------------------- MinAtar

@dataclass(frozen=True)
class GamePlan:
    seed: int
    steps: int  # environment steps per game, the same for every arm
    episodes: int  # held-out episodes per score
    games: Tuple[str, ...] = ("breakout", "asterix", "freeway", "space_invaders", "seaquest")


def score_game(sock, world, episodes: int) -> float:
    return float(np.mean([run_episode(world, sock, learn=False)[0] for _ in range(episodes)]))


def run_minatar(arm: str, plan: GamePlan) -> dict:
    from arena.worlds.minatar_worlds import SHARED_ORDER, SharedMinAtarWorld
    start = time.perf_counter()
    train = [SharedMinAtarWorld(g, plan.seed, "train") for g in plan.games]
    test = [SharedMinAtarWorld(g, plan.seed, "eval") for g in plan.games]
    nerves, motor = SharedMinAtarWorld.nerves, SharedMinAtarWorld.motor
    if arm in BIB_ARMS:
        sock = BIB(bib_config(arm, len(train))).plug(nerves, motor, plan.seed)
    elif arm == "dqn":
        from arena.baselines.dqn import DQNConfig, DQNSocket
        sock = DQNSocket(nerves, motor, plan.seed, DQNConfig())
    elif arm == "random":
        sock = RandomSocket(motor.size, plan.seed)
    else:
        raise ValueError(f"not a MinAtar arm: {arm!r}")
    before = [score_game(sock, w, plan.episodes) for w in test]
    r, memory = [], []
    for world in train:
        if arm == "dqn":  # DQN is told a new game began: its buffer and exploration restart
            sock.size, sock.steps = 0, 0
        steps = 0
        while steps < plan.steps:
            steps += run_episode(world, sock, learn=True)[1]
        r.append([score_game(sock, w, plan.episodes) for w in test])
        memory.append(memory_of(sock))
    # A game played alone by a fresh brain, through the same body, is the reference for what the
    # sequence costs; it is labelled apart so it never mixes with the sequence's rows.
    bench = "minatar" if tuple(plan.games) == tuple(SHARED_ORDER) else "minatar-alone"
    return {"bench": bench, "arm": arm, "label": LABELS.get(arm, arm), "seed": plan.seed,
            "steps": plan.steps, "r": r, "before": before, "memory": memory,
            "games": list(plan.games), "seconds": time.perf_counter() - start}


class RandomSocket:
    """Uniform random play, the floor of each game's score."""

    def __init__(self, actions: int, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.actions = actions

    def act(self, obs, reward, learn):
        return int(self.rng.integers(self.actions))

    def end(self, obs, reward, terminal, learn):
        pass


# ---------------------------------------------------------------- jobs

def _job(task: tuple) -> dict:
    kind, arm, plan, params = task
    if kind == "socket":
        return run_digits_socket(arm, plan, params.get("lr"))
    if kind == "rival":
        return run_digits_rival(arm, plan, **params)
    if kind == "game":
        return run_minatar(arm, plan)
    raise ValueError(f"unknown job kind {kind!r}")


def run_jobs(tasks: Sequence[tuple], out: str, jobs: int) -> None:
    path = REPORTS / out
    path.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs, max_tasks_per_child=1) as pool:
        futures = {pool.submit(_job, t): t for t in tasks}
        for done in as_completed(futures):
            kind, arm, plan, params = futures[done]
            try:
                row = done.result()
            except Exception as exc:  # one failed job must not lose the others' results
                row = {"failed": repr(exc), "kind": kind, "arm": arm, "plan": repr(plan),
                       "params": params}
            with path.open("a", encoding="utf-8") as log:
                print(json.dumps(row), file=log, flush=True)


def _tuned_params(bench: str) -> Dict[str, dict]:
    if not TUNED.exists():
        raise FileNotFoundError(f"run `python -m arena.continual tune` first ({TUNED})")
    return json.loads(TUNED.read_text(encoding="utf-8"))[bench]


def mnist_tasks(benchmarks: Sequence[str], seeds: Sequence[int], arms: Sequence[str],
                per_task: int, test_per_task: int) -> List[tuple]:
    jobs = []
    for bench in benchmarks:
        tuned = _tuned_params(bench) if set(arms) & set(MNIST_RIVALS) else {}
        for seed in seeds:
            plan = DigitPlan(bench, seed, per_task, test_per_task)
            for arm in arms:
                if arm in BIB_ARMS:
                    jobs.append(("socket", arm, plan, {}))
                elif arm == "mlp-reward":
                    jobs.append(("socket", arm, plan, {"lr": tuned[arm]["lr"]}))
                elif arm in MNIST_RIVALS:
                    params = dict(tuned[arm])
                    if arm == "replay-matched":
                        params["memory"] = matched_memory(per_task)
                    jobs.append(("rival", arm, plan, params))
                else:
                    raise ValueError(f"not an MNIST arm: {arm!r}")
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("mnist", "tune", "minatar"))
    parser.add_argument("--benchmark", nargs="*", default=list(mw.BENCHMARKS))
    parser.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    parser.add_argument("--arms", nargs="*")
    parser.add_argument("--per-task", type=int, default=2_000)
    parser.add_argument("--test-per-task", type=int, default=2_000)
    parser.add_argument("--steps", type=int, default=100_000, help="MinAtar steps per game")
    parser.add_argument("--episodes", type=int, default=5, help="MinAtar episodes per score")
    parser.add_argument("--games", nargs="*", help="MinAtar games, in order (default: all five)")
    parser.add_argument("--each", action="store_true",
                        help="MinAtar: play each game alone on a fresh brain through the shared body")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.what == "tune":
        tasks = tuning_tasks(args.benchmark, args.per_task, args.test_per_task)
        run_jobs(tasks, args.out or "continual_tuning.jsonl", args.jobs)
        write_tuning(REPORTS / (args.out or "continual_tuning.jsonl"), args.per_task,
                     args.test_per_task, args.jobs)
    elif args.what == "mnist":
        arms = args.arms or [*BIB_ARMS, *MNIST_RIVALS]
        run_jobs(mnist_tasks(args.benchmark, args.seeds, arms, args.per_task, args.test_per_task),
                 args.out or "continual_mnist.jsonl", args.jobs)
    else:
        arms = args.arms or [*MINATAR_ARMS, "random"]
        order = tuple(args.games) if args.games else GamePlan(0, 0, 0).games
        runs = [(g,) for g in order] if args.each else [order]
        tasks = [("game", arm, GamePlan(s, args.steps, args.episodes, games), {})
                 for s in args.seeds for arm in arms for games in runs]
        run_jobs(tasks, args.out or "continual_minatar.jsonl", args.jobs)


def write_tuning(path, per_task: int, test_per_task: int, jobs: int) -> None:
    """Pick each rival's learning rate on validation images, then EWC's lambda at the
    learning rate fine-tuning chose, and keep the choices in ``continual_tuning.json``."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if "failed" not in r and r["seed"] == TUNING_SEED]
    chosen = best(rows, lambda r: (r["bench"], r["arm"]))
    tuned: Dict[str, dict] = {}
    for (bench, arm), row in chosen.items():
        tuned.setdefault(bench, {})[arm] = {"lr": row["lr"]}
    ewc_jobs = []
    for bench, arms in tuned.items():
        plan = DigitPlan(bench, TUNING_SEED, per_task, test_per_task, validation=True)
        ewc_jobs += [("rival", "ewc", plan, {"lr": arms["finetune"]["lr"], "ewc": lam})
                     for lam in EWC_GRID]
    run_jobs(ewc_jobs, path.name, jobs)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    ewc_rows = [r for r in rows if "failed" not in r and r["arm"] == "ewc"]
    for (bench, _), row in best(ewc_rows, lambda r: (r["bench"], r["arm"])).items():
        tuned[bench]["ewc"] = {"lr": row["lr"], "ewc": row["ewc"]}
    TUNED.write_text(json.dumps(tuned, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
