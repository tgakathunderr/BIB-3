# How BIB-3 is evaluated

## 1. The Arena

`arena/` is a test bench kept separate from the brain. It provides:

- **Worlds** (`arena/worlds/`): two spirals, Pong, a survival world with body state and no external
  reward, a bandit whose rules change, Shakespeare text, CartPole, Acrobot, Pendulum (continuous
  movement), the five MinAtar games (Asterix, Breakout, Freeway, Seaquest, Space Invaders), chess
  against random moves, and a market stream. `generated.py` makes families of small worlds that
  isolate one ability each (reflexes, memory, maps, routing, prediction).
- **Rivals** (`arena/baselines/`): random play, lookup and n-gram tables, nearest-neighbour episodic
  memory, DQN and PPO (CleanRL-style), SAC for continuous movement, a GRU and a transformer. These use
  PyTorch; the brain never does.
- **Held-back worlds** (`arena/worlds/sealed.py`): six reserve worlds for testing generality.

Every world has a training split and a held-out split, and its wires are scrambled and sign-flipped
per seed, so nothing about a world's layout can be known in advance.

## 2. The measure

For each world, random play scores 0 and the best rival scores 1. The brain's **share** is where its
mean final score over three seeds lands on that scale. A world passes at a share of 0.8. The
**general measure** is the smallest share: being nearly as good as the best specialist everywhere
counts for more than winning a few. Text is scored in bits per character, where lower is better.

## 3. Budgets

Every agent gets the same number of steps per world (`arena/runner.py`): 12,000 for Bandit, 20,000 for
Spirals, 150,000 for Pong and Survival, 500,000 for CartPole, 300,000 characters of text, 100,000 for every
other benchmark world, and 30,000 for the generated families and held-back worlds. Compute is not matched:
BIB-3 Base is much slower.

## 4. Discipline

- Brain settings are developed on development seeds (820-822 for families, 900-916 for worlds) and
  frozen. The benchmark uses seeds 0-2, never used to tune the brain. They have, however, been used for
  two benchmark runs: the first with brain `0d4668d`, and, after further development on other seeds and
  on the opened held-back worlds, the second with `b30cf1d` (section 5). Both are published.
- Every change to the brain is tested against a rule written down before it runs, in
  `reports/phase4_notes.md`. Most changes failed their rule and were dropped; the log keeps them.
- Held-back worlds are not read by the builder until a checkpoint, and are then run once.
- Backprop is kept out by two checks. `arena/guardrails.py` is a static scan of `bib3/` that fails if
  the package imports an autodiff library, names an optimiser, names a world, imports the arena or any
  game library, or holds anything but source code. `tests/test_oai.py` adds behavioural checks: the
  feedback weights must start unrelated to the forward weights, and a layer's credit must not change
  when the forward weights above it are swapped (no weight transport). A static scan cannot rule out
  every hand-written equivalent of backprop, so the checks are a guard, not a proof; the code itself is
  short enough to read.

## 5. Results (brain at commit `b30cf1d`, seeds 0-2)

| World | Share | | World | Share |
|---|---|---|---|---|
| Bandit | 1.96 | | Market | 0.97 |
| Freeway | 1.50 | | Text | 0.94 |
| Survival | 1.49 | | Asterix | 0.91 |
| Space Invaders | 1.05 | | Pendulum | 0.84 |
| Breakout | 1.01 | | Pong | 0.82 |
| Spirals | 1.01 | | Seaquest | **0.69** |
| CartPole | 1.00 | | Chess | not scored |
| Acrobot | 0.99 | | | |

13 of 14 scored worlds pass; mean share 1.08; general measure 0.69. Seaquest's finals score a point or
none in each of ten games; on six development seeds with thirty final games the same brain scores a
share of about 1.19, so the shortfall is most likely noise, but 0.69 is the reported number. Chess is
not scored because no learner, rival or brain, beat random moves within the budget.

**Held-back worlds**, first contact (brain `0d4668d`, the earlier brain, not `b30cf1d`): regulate 1.00
(no external reward; the only signal is the drive on a body channel the world declares, whose setpoint
matches the brain's built-in drive),
duel 0.87, lattice 0.69, switchboard 0.58, lagged 0.09, ledger -0.03. Two of six pass. These worlds have
now been opened and can no longer serve as a blind test.

Every rival's score in every world: `docs/BENCHMARK.md`. Full tables: `reports/stage4.md`. Discussion against the charter: `papers/BIB-3_one_brain_many_worlds.md`.

## 6. Continual learning through one body (protocol, written before the runs)

`arena/lifetime.py` gives each world its own nerves, muscles and memories, so it measures the easy case: the task is
always known and each task has private parts. This protocol tests the hard case: **every task goes through one
socket**, and nothing in the body says which task is on (`arena/continual.py`). The results describe the model
**BIB-3 Base**, not the architecture.

**Benchmarks.**
- Permuted MNIST: 5 tasks of all ten digits, each seen through its own fixed pixel shuffle; the first is unshuffled.
  This is domain-incremental.
- Split MNIST: digits 0/1, 2/3, 4/5, 6/7, 8/9 on one shared 10-way output, with no task label. This is
  class-incremental (van de Ven & Tolias 2019).
- MinAtar: breakout, asterix, freeway, space_invaders and seaquest in that order. Every screen is padded to 10
  channels (1,000 nerves), and every game uses the full 6-action set.

**Budgets.**
- MNIST: 10,000 training images per task, each seen once (one pass), drawn without replacement from the first 55,000
  training images. Every arm sees the same image ids in the same order. Scores use up to 2,000 test images per task,
  from MNIST's test set.
- MinAtar: 100,000 steps per game; each score is the mean of 5 held-out episodes.
- Seeds: 820, 821, 822.

**Metrics** (Lopez-Paz & Ranzato 2017), from the matrix `r[i][j]`, the score on task j after learning tasks 0..i:
- ACC: the mean of the last row;
- BWT: the mean of `r[T-1][j] - r[j][j]`; negative means forgetting;
- FWT: the mean of `r[j-1][j]` minus the same untrained body's score on task j;
- the share of each task's lead over chance (10%) or random play that is kept at the end.

**Memory is counted as replay.** BIB-3 Base's lasting memories hold past moments: its lessons, which drive action
through `habit` and are lived again in sleep, and the forecast's episodes. That is replay by another name. Their
filled size, the number of sleeps and the dreams per sleep are logged after every task, and every table shows them
next to the rivals' buffers. Arms:

| Arm | What it is |
|---|---|
| `bib3base` | Published configuration: up to 131,072 lessons |
| `bib3base-mem200` | Both stores capped at 200 per task (1,000 in all). **Headline comparison** with `replay200` |
| `bib3base-nomem` | `habit=0`, stores of one moment, no sleep: no stored examples. Compared with `finetune` and `ewc` |
| `bib3base-nosleep`, `bib3base-mem200-nosleep` | Sleep lesion (`sleep=0`), at both memory sizes |
| `mlp-reward` | 2×128 MLP learning from the same ±1 reward (backprop) |
| `finetune`, `ewc`, `replay200`, `replay-matched`, `joint` | 2×128 MLPs learning from labels (backprop), minibatches of 10 |

- `replay-matched` keeps as many images per task as `bib3base`'s lesson store can hold over the run (10,000 here).
- `joint` sees every task's images shuffled together, still in one pass; it is the upper bound.
- EWC takes its Fisher from the last 200 images of each task.

**Tuning.**
- The rivals get the same small grid: learning rate in {0.003, 0.01, 0.03} for fine-tuning, both replay arms, joint
  and `mlp-reward`. EWC's λ is chosen from {10, 100, 1000} at fine-tuning's chosen rate.
- Tuning uses seed 900 and scores on the 5,000 held-back validation images, never on the test set or the reported
  seeds. The choices are kept in `reports/continual_tuning.json`.
- BIB-3 Base runs in its published configuration with no tuning, which, if anything, favours the rivals.
- The rivals learn from labels, which carry more information than BIB-3 Base's ±1 reward; `mlp-reward` is the
  like-for-like rival.
- In MinAtar, DQN is told when a new game begins: its buffer and exploration restart. BIB-3 Base is told nothing.

**What we expect, said before running.**
- Split MNIST is brutal. With one shared output and no task label, fine-tuning and EWC usually end near 20% (about
  the last pair's digits), and only replay does much better. A low score there for every arm is the setting, not a
  broken test. A low score for BIB-3 Base reads the same way, unless the sanity checks below fail.
- Sanity checks; if any fails, the benchmark is broken and no result is reported until it is fixed:
  - joint training scores at least as well as fine-tuning;
  - fine-tuning forgets clearly on Split MNIST;
  - every arm starts near chance.

**The comparisons that matter:** `bib3base-mem200` against `replay200`; `bib3base-nomem` against `finetune` and
`ewc`; BIB-3 Base with and without sleep. Every result is published, whichever way it goes.

## 7. Reproduce

```bash
pip install -e ".[arena,dev]"
python -m pytest -m "not slow"                                       # includes the no-backprop test
python -m arena.benchmark run --agents bib3 --seeds 0 1 2 --jobs 4   # about a day on one machine
python -m arena.benchmark report
python -m arena.sealed_run --seeds 0 1 2                             # the held-back worlds
python -m arena.lifetime --seeds 820 821 822 --scale 0.5             # one brain through many worlds
python -m arena.continual tune --per-task 10000                      # rivals' grid, seed 900, validation images
python -m arena.continual mnist --per-task 10000                     # continual MNIST through one body
python -m arena.continual minatar                                    # continual MinAtar through one body
```
