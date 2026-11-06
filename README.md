# BIB-3

BIB-3 is the next generation of BIB, UnikAI's universal brain architecture (see `../BIB_CHARTER.md`).
This repository is built in phases, and every claim about the brain must come from an Arena report.

**Status: Phase 0 gates pass (`reports/phase0.md`). Phase 1 has not passed: 22 of 23 gates pass on seeds 0-9 (`reports/phase1.md`), and a second spirals gate fails on untouched seeds 700-704. `reports/phase1_notes.md` lists the failures and the limits of these results.** The brain now plugs into all seven worlds, including text, through one socket. It is behind the best rival on spirals, survival, text and narrowly Pong, and level on CartPole, Acrobot and bandit. Those Phase 1 scores used backprop's math. The brain has since replaced it with local learned feedback (`tests/test_oai.py`), and early results on development seeds are in `reports/phase2_no_backprop_mirror.jsonl`. The current plan puts generality first: one brain that works on anything, including complex tasks.

## Layout

- `arena/`: the test harness every BIB brain is judged by.
  - `protocol.py`: the universal socket contract (`plug`, `act`, `end`, `predict`).
  - `worlds/`: spirals, Pong, survival (no external reward), shifting bandit, Shakespeare text, CartPole and Acrobot. Every world has separate train and eval splits and scrambled wiring.
  - `baselines/`: random, lookup table / n-gram, kNN episodic memory, DQN and PPO (CleanRL-style), GRU and transformer, and drive-reward wrappers.
  - `guardrails.py`: a static scan that keeps the brain package task-blind and bans autograd by name. It cannot prove a learning rule is not backprop.
  - `runner.py`: runs agents × worlds × seeds and writes `reports/phaseN.md` with gate verdicts.
- `bib3/`: the brain: socket, drives, predictive cortex and basal ganglia.
- `tests/`: pytest suite. The `slow` marker covers full-length runs.

## Running

These commands use the Python 3.12 environment at `C:\Users\samag\.venvs\bib3`.

```bash
python -m pytest -m "not slow"
python -m arena.runner --phase 0 --quick --seeds 2 --jobs 3
python -m arena.runner --phase 0 --seeds 10 --jobs 3
python -m arena.runner --phase 1 --seeds 10 --jobs 5
```

Keep `--jobs` at 3 or below on a 16 GB machine, because each worker loads PyTorch.
