# Benchmark: BIB-3 against every rival

One BIB-3 brain (commit `b30cf1d`, one configuration, no task logic, no backprop) against standard
specialists, each trained afresh on each world with its usual recipe. Every agent gets the same
environment steps. Scores are the mean final score on held-out episodes over seeds 0, 1 and 2
(Pendulum's SAC and random baselines: seeds 0 and 1). Higher is better except text, which is bits per
character. **Bold** marks the best agent in each world.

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
every learner, rivals included, played worse than random moves within the budget.

## Head to head

- **Against DQN** (13 worlds where both ran): BIB-3 scores higher in 9 (Acrobot, Asterix, Bandit,
  Breakout, Freeway, Market, Space Invaders, Spirals, Survival), ties in CartPole, and is lower in 3
  (Pong, Seaquest, Chess).
- **Against PPO** (13 worlds): higher in 7 (Bandit, Breakout, CartPole, Freeway, Space Invaders,
  Spirals, Survival) and lower in 6 (Acrobot, Asterix, Market, Pong, Seaquest, Chess).
- **Against the sequence models on text:** behind the GRU by 0.20 bits per character and the transformer
  by 0.08; ahead of the n-gram lookup.
- **Against SAC on Pendulum:** behind (-339 against -151), though well clear of random (-1291).

BIB-3 is the only agent here that ran on every world. Each rival is a specialist for one kind of world:
DQN and PPO for actions, SAC for continuous movement, the GRU and transformer for sequences.

## Read this with the following in mind

- **Same data, not the same compute.** All agents get the same environment steps. BIB-3 is far slower per
  step (Space Invaders: about 5,300 s against about 320 s for DQN).
- **Rivals at their standard recipe.** DQN, PPO and SAC follow CleanRL-style defaults; they were not tuned
  per world to their best.
- **Small budgets.** 100,000 steps for most games and control, 150,000 for Pong and survival, 500,000 for
  CartPole, 300,000 characters of text. Results at larger budgets are not measured.
- **Three seeds, ten final episodes.** In the MinAtar games one point in one episode moves a score
  noticeably. On six development seeds with thirty final episodes, BIB-3 scores 0.77 in Seaquest
  (above both rivals), so its benchmark shortfall there is most likely noise.
- **Held-out but not unseen.** Benchmark seeds were never used in development, but the brain's settings
  were developed on the same games at other seeds, as any method's hyperparameters are. Generality on
  truly unseen worlds is tested separately (`docs/EVALUATION.md`): two of six passed at first contact.

## Reproduce

```bash
pip install -e ".[arena]"
python -m arena.benchmark run --agents bib3 dqn ppo sac gru transformer knn_episodic lookup random --seeds 0 1 2 --jobs 4
python -m arena.benchmark report
```
