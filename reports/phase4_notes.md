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

## Prototypes outside the brain, 2026-11-24 (scratch scripts, Space Invaders dev seeds 910-912, 40,000 steps)
Question: how far does learning action values from batches of replayed moments get, with the cortex's local credit?
Every variant tried is listed. One batch of 32 moments every 4 ticks (8 replays a tick, like the DQN rival).
- normalised steps per layer (as the cerebellum learns): rate 0.3 -> 3.5; rate 1.0 -> 1.7 (one seed).
- `own`, each synapse scaling its step by the usual size of its own changes. This is the Adam formula, run only as a
  yardstick. The guardrail bans optimisers in the brain, so it must not enter bib3/ under any name.
  13.9 (910), 15.9 (911); variants: lr 1e-3, 1e-4, 1 batch a tick, raw senses, full birth wiring, no target, 3-step, wide.
- `gain`, each neuron scaling its teaching signal by the usual size of its own teaching signal, and each input its
  firing by the usual size of its own firing. Nothing is kept per synapse. Mean of three seeds:
  lr 3e-3 17.4; 1e-3 20.4 (23.6, 18.5, 19.1); 3e-4 15.3; without input scaling 14.1; with lingering tags 18.5.
For scale, at 40,000 steps: base brain 6.6 (seeds 900-903), DQN rival about 21 (seeds 0-2).
Further `gain` variants (batches as above; mean of seeds 911 and 912, where the plain rule gives 18.8): softmax 10 17.9,
softmax 30 17.2, raw senses 19.5, scaled but not centred 16.1, learning in bursts every 2,000 ticks 21.8, every 500 19.1,
no slow judge 12.8, a batch every tick 22.4, 3-step 16.8, width 256 16.2, softmax 10 with bursts of 500 18.1.
Yardstick (`own`, seeds 910-912): 12.8; lr 1e-3 12.8, 1e-4 16.8, a batch every tick 22.9, raw 18.0, full birth wiring 13.6,
no judge 11.6, 3-step 18.1, width 256 19.6. So the neuron-level rule is as good as the banned one, and no optimiser is needed.

## Outcome of the first Space Invaders trial (40,000 steps, seeds 900-903)
base 6.6; reverse 6.8 (gain 0.1, SE 2.2); telling 7.6 (gain 1.0, SE 1.5); four times the dreams 11.1, 14.4, 12.6 on seeds
901, 900, 902 (gain 5.5, SE 1.5). Reverse and telling dreams fail the rule and are not carried on. The trial was stopped
before seed 903 of `more` and all of `reverse_more`, because learning action values in sleep (the striatum) replaced it.
`more` is therefore not judged by the rule, and nothing is claimed for `reverse_more`.

## Breakout, Freeway and the market, base brain, dev seed 900, full budgets
6.1, 18.2, 59.0 (one seed each; needed for 0.8: about 5.1, 14.7, 43).

## How good the cerebellum is on Space Invaders (seed 910, stopped at 10,000 steps)
Share of the change explained: 0.64 one step ahead, 0.30 three steps, below 0 at five. Too poor for long rehearsal there.

## The striatum in the brain: plan, written before its first run
One change: values learned in sleep speak to action (say 30, rate 0.001, 8 replays a tick, settling 0.005). Space Invaders
dev seeds 900-903, 40,000 steps, 30 final episodes, against base (say 0) on the same seeds, already run above. Same rule:
carried on only if its mean gain is above twice the standard error of the four paired differences. Then the
full 100,000 steps on fresh seeds 904-907, and Pong, survival, cartpole, acrobot, bandit, spirals, reroute and grid for damage.
Amended before its first run: the prototype's consolidation round (seeds 911 and 912) gave bursts of 2,000 ticks 21.8,
with settling 0.005 18.4, settling at rate 3e-3 20.9, shrinking steps 18.7, a batch every tick 23.8, that with settling 19.9
(and softmax 30: 20.0). Differences of 3 are within seed noise. Chosen: a batch every tick (32 replays), settling 0.005,
because it learns fastest early (14 after 10,000 ticks, against 7).
Also changed before the run, for speed, only for senses wider than 256: the cerebellum and the forecast learn from batches
under gain control. On Space Invaders (random play, 8,000 ticks) the cerebellum explains 0.68 of the change one step ahead
(0.53 before) and 0.46 three steps ahead (0.00 before), at 4 ms a tick (82 before). Without rehearsed moments 0.59 and 0.33.
Batches do worse for narrow senses (pendulum 0.93 against 0.99), so those keep learning each moment as it is lived.
Tried first and dropped: gathering plain steps over 8 ticks in the forecast, which ran away.
So the control (say 0) is run again on the same code, and the trial is: control against striatum, seeds 900-903.
Ungated, at full strength, the striatum damaged the bandit (0.57 and 0.36 on seeds 900 and 901; control 0.78 on 900): what
matters there is out of sight, so the values are wrong. The check was stopped there. The voice now has to be borne out by
dopamine, as imagination's is (`Standing`, doubt 0.9995). Damage check rerun on the gated voice: bandit, spirals, acrobot
(900, 901), reroute, grid (820, 821), against control.
The ungated Space Invaders trial produced no rows: one job ran out of memory (the disk had filled, so the page file could
not grow) and the tool lost the rest. Nothing is known from it. Run again on the gated voice, control against striatum,
seeds 900-903, same rule. Changed before that run: gain control saturates at 10 times the usual; a wide forecast takes
steps 0.3 as large (its miss on Space Invaders: 0.134 under gain control, 0.104 learning every tick at 3 times the cost,
0.174 for guessing no change) and keeps 16,384 memories. Damage so far, gated: bandit 0.79 and 0.76 (control 0.78, 0.73);
spirals 0.998 and 1.000 (control 0.954, 0.960).

## Outcome of the gated striatum, Space Invaders 40,000 steps, seeds 900-903 (reports/phase4_striatum.jsonl)
striatum 20.5 (23.1, 22.1, 18.0, 18.6), control 8.9 (8.8, 5.7, 8.8, 12.2): gain 11.6, SE 2.3. The rule passes.
Damage (reports/phase4_striatum_damage.jsonl, two seeds each, striatum / control): spirals 0.999 / 0.957,
bandit 0.775 / 0.754, acrobot -85.8 / -88.4, grid 0.891 / 0.946, reroute 0.529 / 0.591. Grid and reroute may be hurt.
## Next, planned before running
1. Confirm at 100,000 steps on fresh seeds 904-907, striatum against control, 30 final episodes.
2. Grid and reroute on seeds 820-825, five runs each of control, say 30 and say 10 (seeds 820 and 821 for the first two are
already run). say 10 is taken instead of 30 only if it is better on both families' six-seed means and Space Invaders at
40,000 steps (seeds 900-903) is not lower by more than twice the SE of the paired differences.
3. Pong (905-907), survival (905, 906), cartpole (900) for damage.
Amended before running: the development seeds for families are 820-822, so step 2 uses those three, all variants run again
on the same code (the first damage check ran on code without saturation, which the striatum on narrow senses also uses).
Step 2 so far (reports/phase4_striatum_families.jsonl): grid, seeds 820-822, control 0.963 0.928 0.918, say 30 0.676 0.881
0.819, say 10 0.934 0.923 0.974. Say 30 is damage, so its full-length confirmation was stopped with no rows. A diagnosis run
(grid 820) showed why: the values' advice outgrew everything else (1.8 logits against 0.4 from the actor) while it agreed with
the rest of the brain only a fifth of the time. Say 10 is now run on Space Invaders, 40,000 steps, seeds 900-903.
Step 2 outcome: Space Invaders, 40,000 steps, seeds 900-903: say 10 gives 20.9 (23.2, 20.9, 20.4, 19.1), say 30 20.5, control
8.9. Grid 820-822: say 10 0.944, control 0.936, say 30 0.792. Reroute 820-822: control 0.666 0.516 0.430, say 30 -0.208 0.464
0.209, say 10 0.577 0.602 (822 still running when this was written). Say 10 is the default.
Reviewed and changed after these runs, none of it touching what they measured: moments waiting to be learned and advice in
flight are let go on loading, no striatum is built without kept moments, one threshold for wide senses, more tests.
Step 1 (say 10 against control, Space Invaders 904-907 at 100,000 steps) and step 3 (Pong 905-907, survival 905 and 906,
cartpole 900, striatum against control) are run next, from the committed brain.
Reroute 822 came in at 0.516 for say 10, so its three-seed mean is 0.565 against control's 0.537.
Correction to the message of commit 20373b0: bandit, acrobot and spirals were checked at say 30 only, not at 10.
Cut before running, to save hours: step 3 is Pong 905-907 and survival 905 (both variants), cartpole 900 (striatum only; the
earlier brain held 500 there), and bandit, spirals and acrobot 900-901 (striatum only; control ran above). Damage is called if
Pong's or survival's mean falls by more than 10% of control's lead over random, or any other world falls below its floor.

## Confirmation at full length (reports/phase4_striatum_confirm.jsonl), Space Invaders 100,000 steps, fresh seeds 904-907
striatum 19.4 (21.9, 19.9, 16.0, 20.0), control 11.6 (13.9, 7.7, 17.7, 7.2). Share 0.77: better than control, short of 0.8.
It plateaus: no better at 100,000 steps than at 40,000. Damage checks at say 10: Pong 905-907 9.3 against control's 7.7,
bandit 0.786, spirals 0.997, acrobot -87.1 (control -88.4). Survival and cartpole still running.
Next: what limits the plateau, looked for with the scratch prototype at 100,000 steps on seeds 911 and 912, eight variants.
The first run of that prototype round was thrown away: the senses were stored as whole numbers and the Arena rescales them.
Damage checks at say 10, finished: cartpole 500 (seed 900), Pong 905-907 9.33 against control's 7.71, survival 905 below.
Prototype at 100,000 steps, seeds 911 and 912 (batch every tick, sleeping every 2,000 ticks, softmax 10): as in the brain
22.6 20.1; greedy 25.2 20.7; steps that shrink with age 23.0 26.7; the judge copied once a night and the quick synapses
speaking 25.9 28.8; a little fading 25.5 (912 unfinished); width 256 23.3 (912 unfinished).
So the judge becomes the self that fell asleep, as first designed. Tried next, planned before running: the new judge on Space
Invaders 904-907 at 100,000 steps against 19.4, and grid and reroute 820-822 against 0.944 and 0.565 (settling judge, say 10).
It is kept if Space Invaders' mean is higher and neither family falls by more than 0.05. A final confirmation is then run once
on seeds nobody has used, 913-916.
Survival 905: striatum 170.8, control 144.3. No damage at say 10 anywhere checked.
Voices at test time (Space Invaders 905, settling judge, after 40,000 steps, 25 episodes each): full 15.9, values only 17.4,
no plan 16.8, no habit 18.8, no actor 19.5, values three times as loud 19.6, actor and habit only 4.3, no values 4.7. The
second seed and the 80,000-step reading were stopped to free memory.
The night judge with quick synapses speaking: grid 0.607 0.937 0.961 (820-822), mean 0.835, which fails its rule.
Next, planned before running: the night judge with settled synapses speaking (settling 0.005), same rule, grid and reroute
first, then Space Invaders.
Night judge with settled speakers: grid 0.885 0.965 0.990 (mean 0.947; control 0.936), reroute 0.586 0.588 0.587 (mean 0.587;
control 0.537). Prototype at 100,000 steps: 27.6 25.9 (911, 912). The families half of the rule passes.
Night judge with quick synapses speaking, Space Invaders 904-907 at 100,000 steps (reports/phase4_judge.jsonl): 21.0 (18.7,
21.7, 22.5, 21.3), share 0.85, against 19.4 for the settling judge. It fails on grid 820 as noted. The settled speakers' run on
the same seeds is in progress.
Planned for the benchmark, before it runs: seeds 0 and 1 on every world first, then seed 2 on every world. Seed 2 is reported
only if it finishes on every world; nothing is dropped because of its score.
