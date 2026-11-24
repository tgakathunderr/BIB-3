# Phase 4 trial log

Written before the runs it describes, and kept so the report can say how much was tried.
All tuning is on development seeds (900s worlds, 820-822 families), never on benchmark seeds 0-1.

## Pendulum (continuous control), dev seed 902, about 20 short probes
Tried and rejected on 2026-11-23/24: exploring noise of 0.6, drifting noise (persistence 0.9), both, a critical
period ten times longer, critic at imagined leaves, 4x dreams, no habit, no planning, dopamine on its recent
scale for the actor (two spans, with and without habit and planning), saturating movement with and without
clipped credit. Kept: saturating movement, and rehearsing courses of movement with the judge's reward scale.
The choice was then checked once on fresh seeds 900 and 901 (-197, -237), and again with a gentler scale (-185, -317).
Reward scale: of three (none, usual size, largest lately) the last was kept by a rule stated before its run.

## Space Invaders: first trial, planned 2026-11-24 before running
Why: the base brain scores about 14 (dev seeds) where DQN scores 24. Hypothesis: it reuses each experience too little.
Variants: base; reverse dreams (thread 16); telling dreams (vivid 8); four times the dreams (4000); reverse with 4000.
Runs: dev seeds 900-903, 40,000 steps, 30 final episodes.
Measure: the final score, averaged over the four seeds, as the paired difference from base.
A variant is carried on only if its mean gain is above twice the standard error of the four paired differences.
A winner is then run once on fresh seeds 904-907 at the full 100,000 steps against base, and on Pong, reroute,
grid, cartpole and survival for damage, before it is kept. Outcomes are added below, winners or not.
