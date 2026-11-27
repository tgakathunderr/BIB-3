# Stage 4: one brain against finished specialists

One brain, BIB-3 at commit `0d4668d`, learns every world below from nothing, through the
same system, with local plasticity only. Each rival is a specialist trained afresh on each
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

## Results

Seeds 0 and 1 (seed 2 is running and will be added if it finishes on every world):

| World | Random | Best rival | Brain | Share | Floor |
|---|---|---|---|---|---|
| acrobot | -499.344 | ppo -85.178 | -82.483 | 1.01 | pass |
| asterix | 0.367 | ppo 0.733 | 0.750 | 1.05 | pass |
| bandit | 0.345 | dqn 0.521 | 0.780 | 2.48 | pass |
| breakout | 0.333 | dqn 6.300 | 6.000 | 0.95 | pass |
| cartpole | 23.167 | dqn 500.000 | 500.000 | 1.00 | pass |
| chess | -4.415 | ppo -5.282 | -5.161 |  | no rival beat random |
| freeway | 0.500 | ppo 18.267 | 21.400 | 1.18 | pass |
| market | -11.968 | ppo 57.029 | 60.305 | 1.05 | pass |
| pendulum | -1291.157 | sac -151.301 | -209.650 | 0.95 | pass |
| pong | -0.867 | dqn 10.956 | 7.333 | 0.69 | FAIL |
| seaquest | 0.133 | ppo 0.667 | 0.450 | 0.59 | FAIL |
| space_invaders | 3.633 | dqn 24.133 | 19.300 | 0.76 | FAIL |
| spirals | 0.017 | knn_episodic 0.988 | 1.000 | 1.01 | pass |
| survival | 53.933 | dqn 161.900 | 203.300 | 1.38 | pass |
| text | 6.022 | gru 2.487 | 2.711 | 0.94 | pass |

General measure (smallest share): **0.59** (Seaquest). Mean share 1.07. Worlds at or above
the 0.8 floor: **11 of 14**. The brain matches or beats the best specialist in eight worlds
(acrobot, asterix, bandit, cartpole, freeway, market, spirals, survival) and is within
0.06 of it in three more (breakout, pendulum, text). Rivals ran seeds 0-2; the brain's rows
are its seeds 0 and 1.

## World by world

- **Where it leads.** Survival (203 against DQN's 162) is where allostasis pays: the body's
  own needs are part of what it feels. Freeway, the market, bandit and spirals are above
  every rival; cartpole is solved on both seeds.
- **Pong (0.69).** Seed 1 finished at 10.5, at DQN's level; seed 0 finished at 4.2 after
  checkpoints of 11-12 for most of its life. Pong's greedy play swings after takeoff (an
  earlier finding, driven by sleep), so one final score is a poor reading of it: the mean
  of the last three checkpoints is 9.6 and 9.3, a share of about 0.86. The measure is the
  final score, so it fails.
- **Space Invaders (0.76).** 23.9 and 14.7 on the two seeds; the per-seed spread on
  development seeds was about 3-4, so this pair is unlucky but not unusual. It was the
  world most worked on in Stage 4: on development seeds the brain went from 13 to about 21,
  against DQN's 24.
- **Seaquest (0.59).** Scores are a point or none in each of ten final episodes, so one
  point moves the share by 0.19. The brain made 0.4 and 0.5; the rivals' own finals run
  from 0.4 to 1.1 over their seeds, and random play scores 0 to 0.2. On development seeds
  the brain made 0.1, 0.6 and 0.7.
- **Chess.** Against random moves, no learner here (DQN, PPO or the brain) did better than
  playing at random within the budget, so the world measures nothing yet and is left out of
  the general measure.

## What this does and does not show

- **Two seeds, ten final episodes.** In the MinAtar games and Pong a single final is ten
  episodes of one moment's policy, and seed-to-seed spread is large. Three of the
  fourteen verdicts (Pong, Seaquest, Space Invaders) would likely move with more seeds; the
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
