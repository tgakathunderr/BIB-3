# Stage 4: one brain against finished specialists

One BIB-3 brain learns every world below from nothing, through the same system, with local
plasticity only. The current brain is `b30cf1d` (next section); the full report further down is the
earlier brain, `0d4668d`, kept as it was. Each rival is a specialist trained afresh on each
world with its usual method (DQN, PPO, SAC, GRU, a transformer, nearest-neighbour memory).

**The measure.** In each world random play scores 0 and the best rival 1; the brain's
*share* is where it lands between them. Text is scored in bits per character, where lower
is better, so its scale runs the other way. The brain passes a world at a share of 0.8,
and the general measure is its smallest share: being nearly as good as the best
specialist everywhere counts for more than winning a few.

**How it was run.** Seeds 0 and 1 on every world, then seed 2 on every world (reported
only where it finished everywhere; nothing is dropped for its score). Budgets are the
arena's, the same for every agent (`arena/runner.py`). The brain acts greedily when it is
not learning, as DQN does. `python -m arena.benchmark report` makes the table from
`reports/stage4.jsonl`.

## Latest: brain `b30cf1d` (the body feels its last commands)

Every agent's score in every world, side by side: `docs/BENCHMARK.md` (also at the top of the README).

After the sealed worlds showed that nothing in the brain held a push still on its way, the
body was made to feel exactly the last four commands it sent, as a sense (the striatum
excepted, see `reports/phase4_notes.md`). The whole benchmark was run again, seeds 0-2,
rows in `reports/stage4_b30cf1d.jsonl`:

| World | Share before (`0d4668d`) | Share now | Floor |
|---|---|---|---|
| acrobot | 1.01 | 0.99 | pass |
| asterix | 0.91 | 0.91 | pass |
| bandit | 2.31 | 1.96 | pass |
| breakout | 0.97 | 1.01 | pass |
| cartpole | 1.00 | 1.00 | pass |
| freeway | 1.35 | 1.50 | pass |
| market | 0.96 | 0.97 | pass |
| pendulum | 0.96 | 0.84 | pass |
| pong | 0.74 | **0.82** | pass |
| seaquest | 0.69 | 0.69 | FAIL |
| space_invaders | 0.81 | **1.05** | pass |
| spirals | 1.01 | 1.01 | pass |
| survival | 1.35 | 1.49 | pass |
| text | 0.94 | 0.94 | pass |

**13 of 14** worlds at or above the floor (12 before), mean share 1.08 (1.07). Pong and
Space Invaders are now above it; Seaquest (0.4-0.7 points a game, 0.69) is the one world
below, and sets the general measure at 0.69. On six development seeds (911-916) with 30 final games each
instead of ten, the same brain makes 0.767 points a game in Seaquest (share about 1.19;
`reports/phase4_seaquest_b30.jsonl`), so the shortfall on seeds 0-2 is most likely the
noise of ten one-point games; it is still the reported number. Pendulum fell from 0.96 to 0.84 (seed 0 made
-469), so feeling commands helps some control and costs some. Chess is still left out.
The section below is the earlier brain's full report, kept as it was.

## Results (brain `0d4668d`)

Seeds 0, 1 and 2, all finished on every world:

| World | Random | Best rival | Brain | Share | Floor |
|---|---|---|---|---|---|
| acrobot | -499.344 | ppo -85.178 | -81.689 | 1.01 | pass |
| asterix | 0.367 | ppo 0.733 | 0.700 | 0.91 | pass |
| bandit | 0.345 | dqn 0.521 | 0.750 | 2.31 | pass |
| breakout | 0.333 | dqn 6.300 | 6.133 | 0.97 | pass |
| cartpole | 23.167 | dqn 500.000 | 500.000 | 1.00 | pass |
| chess | -4.415 | ppo -5.282 | -5.409 |  | no rival beat random |
| freeway | 0.500 | ppo 18.267 | 24.433 | 1.35 | pass |
| market | -11.968 | ppo 57.029 | 54.500 | 0.96 | pass |
| pendulum | -1291.157 | sac -151.301 | -199.299 | 0.96 | pass |
| pong | -0.867 | dqn 10.956 | 7.900 | 0.74 | FAIL |
| seaquest | 0.133 | ppo 0.667 | 0.500 | 0.69 | FAIL |
| space_invaders | 3.633 | dqn 24.133 | 20.300 | 0.81 | pass |
| spirals | 0.017 | knn_episodic 0.988 | 0.999 | 1.01 | pass |
| survival | 53.933 | dqn 161.900 | 199.778 | 1.35 | pass |
| text | 6.022 | gru 2.487 | 2.682 | 0.94 | pass |

General measure (smallest share): **0.69** (Seaquest). Mean share 1.07. Worlds at or above
the 0.8 floor: **12 of 14**. The brain matches or beats the best specialist in seven worlds
(acrobot, bandit, cartpole, freeway, spirals, survival, and asterix within 0.03) and is
within 0.06 of it in five more (breakout, market, pendulum, text, asterix). Space Invaders
passes at 0.81 (23.9, 14.7, 22.3). Brain and rivals both ran seeds 0-2.

## World by world

- **Where it leads.** Survival (200 against DQN's 162) is where allostasis pays: the body's
  own needs are part of what it feels. Freeway, bandit and spirals are above every rival;
  cartpole is solved on every seed.
- **Pong (0.74).** Seeds 1 and 2 finished at 10.5 and 9.0; seed 0 finished at 4.2 after
  checkpoints of 11-12 for most of its life. Pong's greedy play swings after takeoff (an
  earlier finding, driven by sleep), so one final score is a poor reading of it: the mean
  of the last three checkpoints on seeds 0 and 1 is 9.6 and 9.3, a share of about 0.86. The measure is the
  final score, so it fails.
- **Space Invaders (0.81).** 23.9, 14.7 and 22.3; seed 1 is the outlier, and the per-seed
  spread on development seeds was about 3-4. It was the
  world most worked on in Stage 4: on development seeds the brain went from 13 to about 21,
  against DQN's 24.
- **Seaquest (0.69).** Scores are a point or none in each of ten final episodes, so one
  point moves a seed's share by 0.19. The brain made 0.4, 0.5 and 0.6; the rivals' own finals run
  from 0.4 to 1.1 over their seeds, and random play scores 0 to 0.2. On development seeds
  the brain made 0.1, 0.6 and 0.7.
- **Chess.** Against random moves, no learner here (DQN, PPO or the brain) did better than
  playing at random within the budget, so the world measures nothing yet and is left out of
  the general measure.

## What this does and does not show

- **Three seeds, ten final episodes.** In the MinAtar games and Pong a single final is ten
  episodes of one moment's policy, and seed-to-seed spread is large. Pong (4.2, 10.5, 9.0), Seaquest (0.4, 0.5, 0.6) and
  Space Invaders (23.9, 14.7, 22.3) sit near the floor and could move either way with more seeds; the
  shares above 1 would also shrink toward 1.
- **Development seeds are the same worlds.** Tuning used seeds 820-822 and 900-912, never
  0-2, but they are the same games, so the brain is tuned to these worlds in general, as
  any method's hyperparameters are.
- **Not the same budget of thought.** The rivals are standard specialists at the arena's
  budget, not tuned to their best. The brain is far slower: Space Invaders at 100,000 steps
  took it about 5,300 s, against about 320 s for DQN and 250 s for PPO.
- **Sealed worlds.** `arena/worlds/sealed.py` holds worlds the builder has never seen. They
  have not been opened; they are the real test of generality and are kept for the final
  check.
- **One brain, many lives.** Each world here is learned by a fresh brain with the same
  code and settings. One brain learning all of them in one life works (`arena/lifetime.py`)
  but carries little from one world to the next so far.

## What changed in Stage 4

The brain that entered Stage 4 (`f308227`) could not play Space Invaders (share 0.46) or
control a pendulum (0.40). Every trial since, with the rule it had to pass written down
before it ran, is in `reports/phase4_notes.md`. In short:

- **Continuous control.** Model-free fixes all failed on Pendulum. What worked was
  rehearsing whole courses of movement through the cerebellum's forward model before
  moving, with rewards judged against the largest met lately.
- **Action values learned in sleep (`bib3/striatum.py`).** The striatum learns what each
  action is worth only in sleep, by reliving batches of remembered moments, judged by the
  self that fell asleep. Its synapses learn at two speeds, and waking life hears the
  settled ones.
- **Gain control (`bib3/cortex/gain.py`).** Each neuron scales what teaches it by how
  loud that has lately been, so one learning rate serves any world. This, not an
  optimiser, is what lets replayed values learn: the synapse itself keeps nothing but its
  weight.
- **Standing (`bib3/standing.py`).** A voice that advises action is heard only as far as
  dopamine has borne its promises out. Seven ways of weighing the values against the rest
  of the brain were tried; each that let them speak louder cost the memory or planning
  worlds, so this one stayed.
- **Memories kept as sensed.** A remembered moment keeps its senses as they came in and
  is seen through the senses as they are now adapted. Scaling them when stored had cost a
  replay learner about 4 points on Space Invaders.

## The four principles

- **Allostasis.** Where a body marks some of its senses as its own state (in survival,
  three channels), the distance of each from its setpoint is a drive, and a fall in drive
  feels good whether or not the world pays (`bib3/drives.py`). Dopamine is the gap
  between what was felt and what was expected. A will to live with a learned sense of
  life left exists too, but is off by default: it cost Pong about 2 points.
- **Continuous time.** Life is one stream of `tick`s. Nothing is told when an episode
  starts; a pause only says that what is sensed next does not follow.
- **Local plasticity.** Every synapse changes by what its own neurons did and what reached
  them. Errors travel down separate feedback synapses that learn to mirror the forward
  ones. `tests/test_oai.py` and `arena/guardrails.py` keep backprop and optimisers out of
  `bib3/`.
- **Sleep.** The brain sleeps on its own every few thousand moments. Dreams relive
  remembered moments with today's judgement, and the striatum learns only then.

## Reproduce

```bash
python -m pytest -m "not slow"
python -m arena.benchmark run --agents bib3 --seeds 0 1 2 --jobs 4
python -m arena.benchmark report
```

## The sealed worlds

Opened once, with the benchmark brain (`0d4668d`), at the owner's go-ahead. Six worlds the
builder had never read, seeds 0-2, scored as the probes are: 0 is random play, 1 is best
play (`python -m arena.sealed_run`, `reports/sealed.jsonl`).

| World | What it asks | Seeds | Share |
|---|---|---|---|
| regulate | keep a drifting body alive with no reward at all | 1.00 1.00 1.00 | 1.00 |
| duel | beat a hidden machine that reacts to what you play | 0.99 0.74 0.89 | 0.87 |
| lattice | predict a scrambled ring of cells following one rule | 0.81 0.42 0.83 | 0.69 |
| switchboard | clear lamps when each switch toggles a hidden set | 0.95 0.34 0.46 | 0.58 |
| lagged | hold an unstable plant still when every push lands late | -0.12 0.21 0.17 | 0.09 |
| ledger | foretell a running balance kept over a whole episode | -0.11 -0.06 0.08 | -0.03 |

Two pass the 0.8 floor. Allostasis carries a body with no reward to perfect play, and the
duel is near best. What fails is memory that must hold an exact quantity for a long time:
pushes still on their way (lagged) and a sum over the whole episode (ledger). These worlds
are now seen, so any later work on them is no longer a held-back test.
