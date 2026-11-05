# Phase 1 notes

Read with `phase1.md`. **Phase 1 has not passed: 16 of 17 gates pass, 1 fails.**

## Failed gate

- **Brain beats kNN on held-out spirals:** 0.916 vs 0.987. Carried into Phase 2, where the hippocampus is the planned answer.

## Open problem outside the gates

**Acrobot is unreliable, and no gate catches it.** Acrobot is not a Phase 1 gated world. The brain often fails to find the goal at all and stays at -500.

| Seeds | Scores |
|---|---|
| 0-9 (gated) | mean -168; 8 learned, 2 stuck at -500 |
| 500-504 (untouched) | mean -367; 3 stuck at -500, one partial at -238 |

This is an exploration failure, not a collapse: replay of seed 300 showed no reward signal until about 85k steps. Without the critical period the brain also failed on most of seeds 600-604 (2 of 5 learned, the same as with it), so the -85 in run 3 was partly lucky seeds. The critical period probably adds some harm: seeds 0-9 went from 10 of 10 learned to 8 of 10.

## Exploration trials (not adopted)

Stuck Acrobot seeds are not over-decided: policy entropy stays near its maximum, and they reach the goal about as rarely as a random player (3-6 times per 100k steps). The brain has no drive towards the unfamiliar when the world is silent.

A curiosity prototype was tested from outside `bib3/`: novelty from random-network distillation with a local delta rule, added to dopamine's reward term. Six Acrobot seeds were used, five of them stuck without curiosity. Trial data is in `phase1_exploration_trials_*.jsonl`.

| Version | Acrobot learned | CartPole | Survival vs 121.8 | Rule |
|---|---|---|---|---|
| Curiosity 0.01, never fades | 6 of 6 | seed 5 collapsed (174) | 101.1 | Fail |
| Curiosity 0.03, never fades | 6 of 6 | 183 | 78.7 | Fail |
| Noise control, same size | 3 of 6 | not run | not run | Control |
| Fading 0.01 | 6 of 6 | 500 | 100.8 (-17%) | Fail: Pong and survival |
| Fading 0.03 | 6 of 6 | 500 | 99.7 (-18%) | Fail: survival only |

The limit for survival was -15%. All four survival seeds fell with fading 0.03, so the loss looks real. Noise alone helps Acrobot, so part of the gain is not specific to novelty.

## Untouched seeds

Seeds 500-504 played no part in any design decision. Whole brain only, from `run_one("bib3", world, seed, False)`; raw rows are in `phase1_fresh_seeds_final.jsonl`.

| World | Seeds 0-9 (gated) | Seeds 500-504 | Per seed |
|---|---|---|---|
| CartPole | 500.0 | 500.0 | 500 on all five |
| Pong | 10.91 | 11.49 | 11.2 to 11.9 |
| Spirals | 0.916 | 0.918 | 0.85 to 0.97 |
| Bandit | 0.781 | 0.778 | 0.68 to 0.83 |
| Survival | 119.6 | 131.3 | 63 to 183 |
| Acrobot | -168.3 | -367.0 | see above |

## What changed during Phase 1, and why

- **Run 1** (`phase1_run1.*`) had a bug: `_sparse` silenced every input connection when a world had 4 or fewer nerves, so spirals and CartPole began with an empty input layer by accident, and the frozen-cortex lesion was blind on both.
- **Run 2** (`phase1_run2_sparse_birth_log.txt`, stopped early) fixed that with one live input per neuron. Spirals fell to about 0.30.
- **Run 3** (`phase1_run3_empty_birth.*`) made an empty input layer the deliberate birth in every world, chosen after a test on seeds 100-103. The frozen-cortex lesion keeps random wiring so that it can still see. 15 of 17 gates passed; CartPole failed at 467.4 from one late collapse. Untouched seeds: `phase1_run3_fresh_seeds.jsonl`.
- **Final brain** adds a critical period: cortical plasticity follows `1 / (1 + ticks / 20000)` and the final synapses stay fully plastic. Only the whole brain was rerun, because neither lesion's results can change: the no-dopamine brain never learns and the frozen brain's only live layer does not settle.

## How the critical period was chosen

Trials are in `phase1_stability_trials_*.jsonl`, on seeds 400-403 plus some earlier failed seeds and CartPole seed 5, the seed that collapsed. Rules were written before each batch.

| Candidate | Outcome |
|---|---|
| Dopamine limit on the actor | Rejected: Pong's worst late score stayed near 0 |
| Smaller steps everywhere | Rejected: Pong's worst stayed at 0, one Acrobot seed never learned |
| Clock counting size of surprise | Rejected: spirals fell to 0.83 and 0.53 |
| Clock skipping quiet ticks | Rejected: Pong's worst late score 3.5, below the bar of 5, though it had the best Acrobot |
| Time clock, 20k | Kept: met the rule on seeds 400-403 |

The time clock also learned only 2 of 8 Acrobot seeds in the last trial against 3 of 8 without settling, but those 8 included seeds chosen because it had failed on them.

## Limits of these results

- **Lifelong learning:** the critical period works against the goal of learning for a whole life. A cortex 1M ticks old has about 2% of its plasticity. Only the final synapses stay fully plastic. Phase 2's sequence of worlds will test this directly.
- **Cost to spirals:** 0.938 to 0.916, with the MLP margin gate passing by 0.011.
- **Learning rule:** with one settling pass the cortex computes exactly backprop's gradients through transposed weights. It is not a different learning rule, and the guardrail scan checks names, not this property.
- **Frozen-cortex lesion:** it breaks 3 of 5 worlds. Random wiring plus a trained readout still scores 451 on CartPole and 0.761 on the bandit, so those worlds do not need a learning cortex.
- **Untrained-at-chance gate:** trivial, because an untrained brain has no input wiring.
- **Plain MLP rival:** collapses on CartPole and Acrobot, has no reward scaling, and its learning rate was chosen on spirals only. Only its spirals row is gated.
- **Bandit:** the plain MLP matches the brain, so the lead over DQN and PPO comes from learning online, not from this architecture.
- **Steps to solve:** measured at checkpoints 62.5k steps apart.
- **Tuning overlap:** gated seeds 0-9 overlap tuning seeds 0-4, and CartPole seed 5 was used when choosing the critical period, so the CartPole gate is not independent evidence for that seed. The untouched seeds are the cleaner check.
- **Plan deviations:** no SoftHebb encoder yet, and the brain does not attempt the text world.
- **Mechanisms:** the explanations for the empty birth and the critical period fit the measurements but have not been tested directly.
