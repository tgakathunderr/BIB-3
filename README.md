# BIB-3

BIB-3 is the next generation of BIB, UnikAI's universal brain architecture (see `../BIB_CHARTER.md`).
This repository is built in phases, and every claim about the brain must come from an Arena report.

**Status: Phase 0 gates pass (`reports/phase0.md`). Phase 1 has not passed: 16 of 17 gates pass (`reports/phase1.md`), and `reports/phase1_notes.md` lists the failure, the unreliable Acrobot results and the limits of these results.** The brain does not yet attempt language, and its cortex computes exactly backprop's gradients through local-looking steps.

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
