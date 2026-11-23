"""Development tool: let a brain read text, score it on held-out text, then let it write.

    python -m lab.write out.jsonl 900 300000            # the brain
    python -m lab.write out.jsonl 900 300000 transformer  # or any rival that predicts

The writer feeds its own guesses back through the same socket, with learning
off, so the brain and a rival write the same way from the same prompt. Results
append to ``reports/<out>``.
"""
from __future__ import annotations

import json
import os
import sys

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

from arena.loop import train
from arena.runner import AGENTS, BUDGETS, REPORTS
from arena.worlds import make_world
from arena.worlds.text import CORPUS

PROMPT = 64
LENGTH = 500
HEAT = 0.8  # below 1, the brain prefers its likelier guesses


def write(sock, world, rng: np.random.Generator) -> tuple:
    """Show the brain the start of a held-out passage, then let it continue."""
    letters = sorted(set(CORPUS.read_text(encoding="utf-8")))
    seen = world.obs_perm  # scrambled wire for each letter
    obs = world.reset()
    shown = []
    for _ in range(PROMPT):
        shown.append(letters[int(seen[int(np.argmax(obs))])])
        sock.act(obs, 0.0, False)
        obs = world.step(0)[0]
    written = []
    for _ in range(LENGTH):
        odds = sock.predict() ** (1.0 / HEAT)
        wire = int(rng.choice(len(odds), p=odds / odds.sum()))
        written.append(letters[int(seen[wire])])
        sock.act(np.eye(len(odds))[wire], 0.0, False)
    sock.end(None, 0.0, False, False)
    return "".join(shown), "".join(written)


def main() -> None:
    out, seed, steps = REPORTS / sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    agent = sys.argv[4] if len(sys.argv) > 4 else "bib3"
    budget = BUDGETS["text"]
    learning, held_out = make_world("text", seed, "train"), make_world("text", seed, "eval")
    sock = AGENTS[agent]().plug(learning.nerves, learning.motor, seed)
    result = train(learning, held_out, sock, steps, budget.checkpoints, budget.eval_episodes,
                   budget.final_episodes)
    prompt, written = write(sock, held_out, np.random.default_rng(seed))
    row = {"agent": agent, "seed": seed, "steps": steps, "bits": round(result.final, 3),
           "curve": [round(c[1], 3) for c in result.curve], "seconds": int(result.seconds),
           "prompt": prompt, "written": written}
    with out.open("a", encoding="utf-8") as log:
        print(json.dumps(row), file=log, flush=True)
    print(row["bits"], row["curve"], row["seconds"])


if __name__ == "__main__":
    main()
