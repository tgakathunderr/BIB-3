# Benchmark: BIB-3 against every rival

One BIB-3 brain (commit `b30cf1d`, one configuration, no task logic, no backprop) against standard
specialists, each trained afresh on each world with its usual recipe. Every agent gets the same
environment steps. Scores are the mean final score on held-out episodes over seeds 0, 1 and 2
(Pendulum's SAC and random baselines: seeds 0 and 1). Higher is better except text, which is bits per
character. **Bold** marks the best agent in each world.

With three seeds, most of the gaps below are within seed-to-seed noise. The per-seed results are in
[Head to head](#head-to-head), and the limits of the comparison are in
[Read this with the following in mind](#read-this-with-the-following-in-mind).

## Full comparison

| World | BIB-3 (no backprop) | DQN | PPO | SAC | GRU | Transformer | kNN memory | Lookup | Random |
|---|---|---|---|---|---|---|---|---|---|
| Acrobot | -87.4 | -114.6 | **-85.2** | | | | -268.8 | -499.2 | -499.3 |
| Asterix | 0.70 | 0.63 | **0.73** | | | | | | 0.37 |
| Bandit | **0.689** | 0.521 | 0.473 | | | | 0.444 | 0.350 | 0.345 |
| Breakout | **6.33** | 6.30 | 4.97 | | | | | | 0.33 |
| CartPole | **500** | **500** | 476.5 | | | | 309.8 | 205.3 | 23.2 |
| Freeway | **27.2** | 18.2 | 18.3 | | | | | | 0.5 |
| Market | 54.9 | 54.4 | **57.0** | | | | | | -12.0 |
| Pendulum | -339.2 | | | **-151.3** | | | | | -1291.2 |
| Pong | 8.80 | **10.96** | 9.28 | | | | 0.00 | 0.20 | -0.87 |
| Seaquest | 0.50 | **0.67** | **0.67** | | | | | | 0.13 |
| Space Invaders | **25.1** | 24.1 | 10.5 | | | | | | 3.6 |
| Spirals | **0.999** | 0.987 | 0.305 | | | | 0.988 | 0.865 | 0.017 |
| Survival | **214.9** | 161.9 | 49.3 | | | | 54.0 | 57.6 | 53.9 |
| Text (bits/char, lower is better) | 2.682 | | | | **2.487** | 2.603 | | 2.830 | 6.022 |
| Chess vs random moves | -5.66 | -5.45 | -5.28 | | | | | | **-4.42** |

Raw runs: `reports/stage4_b30cf1d.jsonl` (BIB-3) and `reports/stage4.jsonl` (rivals).

- **Survival** pays an external reward of 0. BIB-3 feels its own drive (relief when a body channel
  recovers); DQN and PPO here are the plain versions and get no reward at all. It is not a
  like-for-like comparison, and it is left out of the head-to-head counts below. The arena already has
  drive-wrapped rivals (`arena/baselines/drive.py`, agents `dqn+drive` and `ppo+drive`) that receive the
  same drive reward; they were not part of this run. In the Arena's first baselines (`reports/phase0.md`),
  DQN with the drive reward survived about 185 steps against about 156 without it.
- **Chess** scores the moves of a learner against random replies. Each illegal pick costs a small
  penalty, up to four times a move before a legal move is made at random. A greedy policy that keeps
  repeating the same illegal pick takes that penalty every move, which most likely explains why every
  learner here, rivals included, scores below random play. The world measures nothing useful yet and is
  not scored. A fix (masking illegal moves, or scoring by game outcome) is planned.

## Share of the best specialist

The benchmark's measure places the brain between random play (0) and the best rival in each world (1),
and passes a world at 0.8.

| World | Share | | World | Share |
|---|---|---|---|---|
| Bandit | 1.96 | | Market | 0.97 |
| Freeway | 1.50 | | Text | 0.94 |
| Survival | 1.49 | | Asterix | 0.91 |
| Space Invaders | 1.05 | | Pendulum | 0.84 |
| Breakout | 1.01 | | Pong | 0.82 |
| Spirals | 1.01 | | Seaquest | 0.69 |
| CartPole | 1.00 | | Chess | not scored |
| Acrobot | 0.99 | | | |

13 of 14 scored worlds at or above 0.8; mean share 1.08; smallest 0.69 (Seaquest). Chess is not scored:
every learner, rivals included, played worse than random moves within the budget (see the note above).
Shares above 1 rest on three seeds and would likely shrink towards 1 with more. Survival's 1.49 is against
rivals that got no reward (see above).

**Text against a simpler baseline.** The text share uses uniform random guessing (6.02 bits per character)
as its zero. Measured instead from the n-gram lookup (2.83) to the GRU (2.49), BIB-3's 2.68 covers about
43% of that gap.

## Head to head

Final scores seed by seed, from the raw runs above:

| World | BIB-3 | DQN | PPO | BIB-3 higher than DQN | than PPO |
|---|---|---|---|---|---|
| Acrobot | -87.3, -93.5, -81.3 | -84.6, -181.6, -77.5 | -85.4, -82.8, -87.3 | 1 of 3 seeds | 1 of 3 seeds |
| Asterix | 0.700, 1.200, 0.200 | 0.400, 0.500, 1.000 | 1.200, 0.500, 0.500 | 2 of 3 seeds | 1 of 3 seeds |
| Bandit | 0.702, 0.656, 0.710 | 0.563, 0.424, 0.575 | 0.615, 0.341, 0.464 | 3 of 3 seeds | 3 of 3 seeds |
| Breakout | 8.0, 4.8, 6.2 | 7.4, 5.7, 5.8 | 5.3, 5.3, 4.3 | 2 of 3 seeds | 2 of 3 seeds |
| CartPole | 500.0, 500.0, 500.0 | 500.0, 500.0, 500.0 | 429.6, 500.0, 500.0 | 0 of 3 seeds, 3 tied | 1 of 3 seeds, 2 tied |
| Chess | -5.5, -5.5, -5.9 | -5.4, -5.5, -5.5 | -5.0, -5.6, -5.2 | 0 of 3 seeds | 1 of 3 seeds |
| Freeway | 26.5, 25.3, 29.9 | 14.6, 21.6, 18.5 | 22.1, 17.9, 14.8 | 3 of 3 seeds | 3 of 3 seeds |
| Market | 59.4, 64.5, 40.8 | 57.4, 63.7, 42.1 | 60.6, 65.3, 45.2 | 2 of 3 seeds | 0 of 3 seeds |
| Pong | 8.3, 10.1, 8.0 | 10.1, 11.5, 11.2 | 5.6, 11.0, 11.2 | 0 of 3 seeds | 1 of 3 seeds |
| Seaquest | 0.700, 0.300, 0.500 | 0.400, 0.500, 1.100 | 0.400, 0.700, 0.900 | 1 of 3 seeds | 1 of 3 seeds |
| Space Invaders | 28.2, 27.6, 19.5 | 19.2, 28.1, 25.1 | 6.3, 11.3, 13.9 | 1 of 3 seeds | 3 of 3 seeds |
| Spirals | 1.000, 1.000, 0.998 | 0.994, 0.992, 0.974 | 0.312, 0.294, 0.310 | 3 of 3 seeds | 3 of 3 seeds |
| Survival (see note) | 191.4, 263.1, 190.0 | 145.9, 185.6, 154.2 | 48.5, 51.0, 48.5 | 3 of 3 seeds | 3 of 3 seeds |

- **Against DQN**, leaving out Survival (no reward signal for DQN) and Chess (not scored): BIB-3 is
  clearly ahead on Bandit and Freeway, higher on every seed in both. It is also higher on every seed on
  Spirals, where both are close to perfect. On Acrobot, Asterix, Breakout, Market and Space Invaders its
  mean is higher, but it is higher on only one or two of three seeds, and on Acrobot the gap comes from
  one poor DQN seed. CartPole is tied. DQN is ahead on Pong on every seed, and on Seaquest by mean. In
  short, BIB-3 matches DQN in most worlds and is clearly ahead in two.
- **Against PPO**, on the same basis: BIB-3 is higher on every seed on Bandit, Freeway, Space Invaders
  and Spirals, and higher by mean on Breakout and CartPole. PPO is higher by mean on Acrobot, Asterix,
  Market, Pong and Seaquest, mostly by small margins.
- Three seeds are too few for confidence intervals to mean much. These are counts of seeds, not tests
  of significance.
- **Against the sequence models on text:** behind the GRU by 0.20 bits per character and the transformer
  by 0.08; ahead of the n-gram lookup.
- **Against SAC on Pendulum:** behind (-339 against -151), though well clear of random (-1291).

BIB-3 is the only agent here that ran on every world. Each rival is a specialist for one kind of world:
DQN and PPO for actions, SAC for continuous movement, the GRU and transformer for sequences.

## Read this with the following in mind

- **Same data, not the same compute.** All agents get the same environment steps. In these logs BIB-3
  takes about 12 to 43 times DQN's wall time per run (Space Invaders: about 6,500 s against about 320 s
  for DQN; chess about 12,100 s; CartPole about 8,300 s).
- **Rivals at their standard recipe.** DQN, PPO and SAC follow CleanRL-style defaults; they were not tuned
  per world to their best. PPO runs one environment with 64-unit layers.
- **Observations.** DQN and PPO see raw, unnormalised observations, while BIB-3 normalises each sense
  channel with a running mean and variance (`bib3/socket.py`). This may favour BIB-3 in worlds whose
  channels differ widely in scale.
- **Small budgets.** 12,000 steps for Bandit, 20,000 for Spirals, 150,000 for Pong and Survival, 500,000 for
  CartPole, 300,000 characters of text and 100,000 for every other world. For the MinAtar games, 100,000 steps is about 2% of the usual
  5 million, so every rival is far from its best there. Results at larger budgets are not measured.
- **Three seeds, ten final episodes.** In the MinAtar games one point in one episode moves a score
  noticeably. On six development seeds with thirty final episodes, BIB-3 scores 0.77 in Seaquest
  (above both rivals), so its benchmark shortfall there is most likely noise.
- **Held-out but not unseen.** Benchmark seeds were never used to tune the brain, but its settings were
  developed on the same games at other seeds, as any method's hyperparameters are. Generality on truly
  unseen worlds is tested separately (`docs/EVALUATION.md`): two of six passed at first contact.
- **The benchmark seeds were used twice.** The benchmark was first run with brain `0d4668d` (12 of 14
  worlds passed; Pong failed at 0.74). Work then continued on development seeds and on the opened
  held-back worlds, partly aimed at Pong and Seaquest; it changed the brain (felt commands, and a
  striatum that does not hear them, at `b30cf1d`), and the whole benchmark was run again on the same
  seeds 0-2 for the numbers above. Both runs are published (`reports/stage4.md`,
  `reports/stage4.jsonl`). Pendulum and text were also run once on seeds 0 and 1 with an earlier snapshot;
  those rows were set aside, as `reports/phase4_notes.md` records. Because the seeds had been seen
  once, this table is not a fully blind test. A run of `b30cf1d` on fresh seeds would remove the doubt.

## Reproduce

```bash
pip install -e ".[arena]"
python -m arena.benchmark run --agents bib3 dqn ppo sac gru transformer knn_episodic lookup random --seeds 0 1 2 --jobs 4
python -m arena.benchmark report
```
