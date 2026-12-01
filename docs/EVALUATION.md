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

Every agent gets the same number of steps per world (`arena/runner.py`): 100,000 for most games and
control, 150,000 for Pong and survival, 500,000 for CartPole, 300,000 characters of text, and 30,000
for the generated families and held-back worlds. Compute is not matched: the brain is much slower.

## 4. Discipline

- Brain settings are developed on development seeds (820-822 for families, 900-916 for worlds) and
  frozen. The benchmark uses seeds 0-2, never used in development.
- Every change to the brain is tested against a rule written down before it runs, in
  `reports/phase4_notes.md`. Most changes failed their rule and were dropped; the log keeps them.
- Held-back worlds are not read by the builder until a checkpoint, and are then run once.
- `tests/test_oai.py` fails if anything in `bib3/` computes backprop's gradients, and
  `arena/guardrails.py` fails if the brain package names a world, imports the arena or any game
  library, uses an optimiser, or holds anything but source code.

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

**Held-back worlds**, first contact (brain `0d4668d`): regulate 1.00 (a body with no reward at all),
duel 0.87, lattice 0.69, switchboard 0.58, lagged 0.09, ledger -0.03. Two of six pass. These worlds have
now been opened and can no longer serve as a blind test.

Every rival's score in every world: `docs/BENCHMARK.md`. Full tables: `reports/stage4.md`. Discussion against the charter: `papers/BIB-3_one_brain_many_worlds.md`.

## 6. Reproduce

```bash
pip install -e ".[arena,dev]"
python -m pytest -m "not slow"                                       # includes the no-backprop test
python -m arena.benchmark run --agents bib3 --seeds 0 1 2 --jobs 4   # about a day on one machine
python -m arena.benchmark report
python -m arena.sealed_run --seeds 0 1 2                             # the held-back worlds
python -m arena.lifetime --seeds 820 821 822 --scale 0.5             # one brain through many worlds
```
