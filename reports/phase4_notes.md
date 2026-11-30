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
Night judge with settled speakers, Space Invaders 904-907 at 100,000 steps: 19.6 (21.0, 16.9, 18.4, 21.9). Against 19.4 for the
settling judge and 21.0 for the still judge with quick speakers: seeds spread by about 2.2, so these three cannot be told apart,
and the two-seed prototype result (27 against 21) did not carry over to the brain. The judge is not what limits it.
Hypothesis, tested next: the brain acts at an effective strength of 10 x 0.13 = 1.3, so it behaves almost at random while it
learns, while the prototype acts at 10. Prototype (night judge, settled speakers), seeds 911 and 912, softmax 1.3 and 4.
Commit 5b9454a also carried the code for the night judge with settled speakers, though its message names only the trial log.
Prototype softness test (night judge, settled speakers, 100,000 steps, 911 and 912): softmax 1.3 gave 25.8 32.4, softmax 4 gave
23.8 30.3. Acting softly is not what holds the brain back either; the values themselves must be learned worse in the brain.
(These runs, and a test, took about 10.5 hours of wall time for 15 minutes of work: the computer slept overnight.)
Changed since, before any run: the values are heard by what they foretold against what the rest of the brain foretold
(`Standing.told`, `weight`; doubt 0.9998), not by their own skill alone.
Next, planned before running, Space Invaders 900-903 at 40,000 steps, against 20.9 (say 10, settling judge) and 8.9 (control):
arbitration as it is; the same without curiosity; the same with working memory kept from the values.
Whichever is best is then checked on grid, reroute and bandit, and on Space Invaders at 100,000 steps.
Result (reports/phase4_arbiter.jsonl), Space Invaders 900-903 at 40,000 steps: arbitration 26.9 (27.8 24.2 25.2 30.3);
without curiosity 23.3 (25.8 26.8 20.0 20.6); with working memory kept from the values 23.1 (24.0 29.5 20.9 18.0). Against 20.9
for say 10 with its own skill alone and 8.9 for control. Arbitration as it is wins, and neither lesion helps on top of it.
Next, planned before running: arbitration on Space Invaders 904-907 at 100,000 steps, against 19.6 for the version now
committed (night judge, settled speakers); grid and reroute 820-822 against 0.947 and 0.587; bandit 900-901 against 0.786.
It is kept if Space Invaders' mean is higher and none of the other three falls by more than 0.05.
Planned before the benchmark, if arbitration is kept: one rehearsal, development seed 910, on every world where a striatum is
built (pong, survival, bandit, cartpole, acrobot, spirals, breakout, freeway, seaquest, asterix, market, chess), and the
confirmation planned earlier on Space Invaders 913-916. A world that lands below its pass mark (the score for a share of 0.8,
from the rivals in reports/stage4.jsonl) is looked into on development seeds before the benchmark runs. Pendulum and text
build no striatum (one moves continuously, the other reads symbols), so arbitration cannot change them; they run on benchmark
seeds 0 and 1 from the same snapshot as soon as there is memory to spare. If the brain changes again in a part they use, they
run again.
Result (reports/phase4_arbiter_check.jsonl): Space Invaders 904-907 at 100,000 steps 22.9 (20.6 23.9 28.8 18.3), share 0.94,
against 19.6; bandit 0.782 (0.802 0.762) against 0.786; reroute 0.568 (0.542 0.587 0.575) against 0.587; grid 0.793 (0.881
0.969 0.528) against 0.947. Grid falls by 0.15, so arbitration as it was is not kept.
Why (traces of grid 822 with and without it, and 820 with it, 10 checkpoints): with arbitration the values pushed about twice
as hard in the first half of learning (1.45 against 0.67, 2.3 against 1.2 logits), outvoicing the rest of the brain (spread
about 1.0) before they were any good. A weight of a third was meant as a third of the say, but it multiplied say (10) against
worth in reward units, while the rest speaks in logits. Traced again, 822 gave 0.72 with arbitration and 1.00 without.
Changed, before any run: worth is as loud beside the rest as its share of what was foretold is beside the rest's share, each
measured by how large its own promises have been (`Striatum.loudness`), and never louder than say times that share.
Planned before running: Space Invaders 900-903 at 40,000 steps and grid 820-822. It goes on to the full check (Space Invaders
904-907 at 100,000 steps against 19.6, reroute and bandit) only if Space Invaders is at least 24 and grid is within 0.05 of
0.947.
Result (reports/phase4_share.jsonl): Space Invaders 900-903 at 40,000 steps 24.3 (31.1 23.6 20.3 22.2); grid 820-822 0.952
(0.848 1.015 0.992). Both gates pass, so it goes on to the full check as planned. Pendulum, benchmark seeds 0 and 1, from the
snapshot with arbitration (no striatum there): -190.4 and -253.7, 4,950 s each.
Full check (reports/phase4_share_check.jsonl): Space Invaders 904-907 at 100,000 steps 18.75 (18.5 16.7 20.0 19.8), against
19.6, so the share of say is not kept either. Reroute 0.545 (0.668 0.531 0.435), bandit 0.772 (0.797 0.747), both within 0.05.
In both this and arbitration, Space Invaders swings between about 14 and 33 from checkpoint to checkpoint (means over seeds at
80,000 steps: 27.3 and 28.3), so the finals, ten episodes of one moment's policy, are noisy. The brain acts greedily when it is
not learning, as DQN does. Traced next, Space Invaders 900 at 40,000 steps under each: how large the share, the two voices'
promises and the resulting loudness are.
The traces so far (Space Invaders 900, first 25,000 steps) show the share of say giving worth almost the loudness arbitration
did (6.5-8.2 against 6.1-8.4): there the rest's promises are 4-5 times the size of worth's, so the cap of say times share
binds. So in Space Invaders the two behave alike, and their gap at 100,000 steps is mostly noise (together about 20.8).
The prototype used the brain's own gain control, reward scale, sense norm and cortex; run like the brain (settling judge) it
made 21.3, with the night judge 27.4 and with settled speakers 26.7 (seeds 911-912). What remains is that the prototype acts
on worth alone, while the brain adds worth on top of everything else it wants: in Space Invaders the rest (an actor that knows
little) adds noise of 0.3-0.9 logits to every choice, the greedy ones included, though worth has earned about 80% of the say.
Changed, before any run: the choice is a true mixture. The rest is heard for its own share (1 - share), and worth for its
share of the rest's voice, each measured by the size of its own promises (never more than say times its share).
Planned before running, straight at full length: Space Invaders 904-907 at 100,000 steps, grid and reroute 820-822, bandit
900-901. Kept if Space Invaders is higher than 19.6 and none of the others falls by more than 0.05 (grid 0.947, reroute 0.587,
bandit 0.786).
Full-life traces, Space Invaders 900 at 100,000 steps (arbitration 22.8, curve peaking at 39.0; share of say 16.8, peaking at
31.7): worth's share rises to 0.8-0.87 by 40,000 steps, then falls to 0.57-0.75, because the rest of the brain slowly learns to
foretell dopamine (0.002 early, 0.008-0.014 late, still rising) while worth levels off (0.02-0.03), and the rest's promises
grow (0.05 to 0.07-0.09). Play drifts back toward the rest's weaker level. The mixture on trial gives worth about 2:1 over the
rest late in life, against about 1:1 before.
Result (reports/phase4_mixture.jsonl): Space Invaders 904-907 at 100,000 steps 19.6 (15.3 26.0 18.6 18.4), no higher than 19.6;
reroute 0.381 (0.585 0.462 0.095), a fall of 0.21; grid 0.935 (0.999 0.982 0.823); bandit 0.790. Not kept. Five versions now
sit between 18.75 and 22.9 at full length on these seeds, all within each other's noise: how loudly worth speaks has stopped
mattering much. Checked next, since the prototype's 25-32 came from seeds 911-912 and DQN's own seeds run from 19.2 to 28.1:
the prototype (night judge, settled speakers; softmax 10 and 1.3) on 904-907 at 100,000 steps.
Prototype on the brain's seeds (q9, 904-907 at 100,000 steps): night judge with settled speakers 26.3 (32.2 20.0 26.0 26.9),
the same at softmax 1.3 23.8. So the gap of about 5 is real and lies inside the brain.
Diagnosis next, not a candidate: a lesion that silences the rest of the brain where a striatum is, so that worth alone chooses
(at say 10, as the prototype acts at softmax 10). Space Invaders 904-907 at 100,000 steps. Read beforehand: at 25 or more, the
rest's interference is the cost; at 21 or less, the cost is in what the values learn from inside the brain.
Prototype variants on the same seeds (q10, 904-907 at 100,000 steps, against 26.3): twice the moments relived per moment
lived 28.0 (29.3 26.3 29.0 27.5); batches of 64 28.7 (30.3 24.4 26.0 33.9); width 256 26.3; three-step returns 26.3. Reliving
more helps a little (within about one spread of the seeds); the width and the horizon do not.
Result (reports/phase4_alone.jsonl): worth alone, Space Invaders 904-907 at 100,000 steps, 23.1 (24.4 22.1 23.6 22.4). Between
the two readings set beforehand, so both count: beside the committed version (21.0 16.9 18.4 21.9) worth alone is higher on
every seed, by 3.6 on average, so the rest of the brain costs about that much; and it is still about 3 short of the prototype
on the same seeds, so the rest of the gap lies in how the values learn inside the brain.
Two differences between them remained. The prototype that made 26.3 judges what came next by the worth of what it would
likely do there (softmax 10 over the judge's values), while the brain's striatum judges it by the best action (double
learning: chosen by the quick synapses, valued by the judge). And the prototype learns with its own copy of gain control,
which has no ceiling, while the brain's Gain saturates at ten times what is usual (LOUD), so rare senses teach less there.
Planned before running, prototype on 904-907 at 100,000 steps against its 26.3: judged by the best action (dq); with the
brain's own Replay (brule); with both (dq_brule). If dq falls to about 23 or below and brule does not, the target is what
differs, and the brain's values are to be judged by what they would likely do. Alongside: worth alone on grid and reroute
820-822 and bandit 900-901, to see whether letting worth choose alone is safe there.
Result (q11, prototype, 904-907 at 100,000 steps): judged by the best action 29.7 (25.3 30.0 36.2 27.2); with the brain's own
Replay 25.8 (25.4 22.6 24.7 30.5); with both, so learning exactly as the brain's striatum does, 27.8 (24.6 28.3 29.3 28.9).
Neither the target nor the rule is what differs, so the target stays as it is. Worth alone on the families
(reports/phase4_alone_families.jsonl): bandit 0.40 (0.553 0.252), grid 0.884 (0.961 0.795 0.897), reroute -0.143 (-0.197
-0.170 -0.063). The rest of the brain is needed wherever what matters is out of sight, so worth alone is no candidate.
Next, both planned before running. (1) A candidate: arbitration as before (worth heard at say times its weight, the rest
untouched), but each voice weighed by the square of what it foretold, so the one that foretells more takes most of the
choice and a voice that foretells half as much as the rest is hardly heard (grid 822 at 11,000 steps: 0.18 instead of 0.31;
Space Invaders late in life about 0.84 instead of 0.65). Kept if Space Invaders 904-907 at 100,000 steps is above 19.6 and
grid (0.947), reroute (0.587) and bandit (0.786) each fall by no more than 0.05. (2) Diagnosis, prototype as the brain
learns (27.8): its senses scaled when stored rather than when relived, as the brain's are; and no random warm-up, as in the
brain. A fall to about 23 in either names the difference.
Result (reports/phase4_sharp_families.jsonl): the sharper weighing, bandit 0.785 (0.801 0.768), grid 0.820 (0.777 0.757
0.925), reroute 0.382 (0.636 0.586 -0.076). Grid and reroute both fall by far more than 0.05, so it is not kept, and its
Space Invaders run was stopped. Reroute closes a quarter of the paths at random each episode, in plain sight, so each
episode needs a new route: worth learned over thousands of other closures foretells the dopamine better than the rest of
the brain does there, yet choosing by it fails. Every rule tried that lets worth speak louder costs the families something;
only the committed one, which hears worth by how well its promises are kept, passes all three. So the committed rule stays,
and the way to lift Space Invaders is better values, not louder ones.
Prototype as the brain learns, so far (q12): senses scaled when stored, as in the brain, 21.4 and 25.0 on 904 and 905
against 24.6 and 28.3; no warm-up 27.8 on 904 against 24.6.
Changed, before any run, from the committed brain (5b9454a): moments keep the senses as they came in, and are seen through
the senses as they are adapted when they are lived again, by dreams and by the striatum alike (tests in test_brain and
test_striatum). Planned before running: Space Invaders 904-907 at 100,000 steps against 19.6; grid, reroute and bandit
against 0.947, 0.587 and 0.786. Kept if Space Invaders is higher and none of the three falls by more than 0.05.
Result (q12, prototype as the brain learns, 904-907 at 100,000 steps, against 27.8 = 24.6 28.3 29.3 28.9): senses scaled when
stored 23.8 (21.4 25.0 21.5 27.3), lower on every seed by 4.0 on average; no warm-up 27.2 (27.8 28.1 27.6 25.4), no
different. Scaled when stored, the prototype lands where the brain's values do when they choose alone (23.1): this is the
gap. Why it matters: early in life what is usual for each sense is still being learned, so a moment stored then is kept in
other units than one stored later, and all of life's memory stays in the replay. Candidate so far: bandit 0.795 (0.801
0.789), grid 0.938 (0.869 0.934 1.011).
Rehearsal planned earlier (development seed 910, every world with a striatum), started from the candidate's snapshot before
its Space Invaders verdict to save time: it counts only if the candidate is kept. Pass marks are the score for a share of 0.8
from the rivals in reports/stage4.jsonl; chess is left out of the measure, since no rival beat random there.
Result (reports/phase4_raw.jsonl, phase4_raw_families.jsonl): memories kept raw and seen through today's senses, Space
Invaders 904-907 at 100,000 steps 20.5 (21.0 23.4 22.2 15.5) against 19.6; bandit 0.795, grid 0.938, reroute 0.576 (0.635
0.564 0.528). Kept by its rule. The gain is within noise (seed by seed 0, +6.5, +3.8, -6.4; the last three checkpoints average
19.7 against 20.5): with worth heard at say times its skill (about 1.3 in Space Invaders) better values hardly reach the
choice. Worth alone (23.1) and arbitration (22.9) both had worth at about 6-10. What lifts Space Invaders is worth heard
louder there; what reroute needs is that it is not.
Hypothesis, checked next without changing behaviour: the planner (imagination's lean, added after worth) was left out of
every arbitration tried, which weighed worth only against the actor and habit. Reroute and grid are where the cerebellum's
model can be good and the planner can find a route; Space Invaders is where it cannot (0.30 of the change explained three
steps ahead). Silent trackers (scratchpad diag_voices.py, committed brain 0d4668d) record how much of the dopamine worth,
the rest and the planner each foretell: Space Invaders 904 to 40,000 steps, grid and reroute 820 and 822. Read beforehand:
if the planner foretells at least as much as worth in grid and reroute and much less in Space Invaders, worth weighed
against the rest and the planner together is the next candidate; if not, the hypothesis is dropped.
Result (silent trackers, committed brain 0d4668d; dragged along by the brain's choices, so a guide, not a verdict): the
planner foretold as much of the dopamine as worth in grid (822: 0.016 each mid-life, 0.064 against 0.083 late; 820: about
half of worth's), far more in reroute (820 late: 0.004-0.007 against worth's 0.0004-0.001; 822: 0.002-0.008 against
0.002), and little in Space Invaders (904: 0.002-0.003 against worth's 0.01-0.04). The rest of the brain foretold least in
reroute. So arbitration against the actor and habit alone gave worth about two thirds of the choice in reroute, where the
planner was the voice to follow. In Space Invaders, after the raw-memory fix, worth's skill rose to 0.4-0.65 (0.13 before).
Changed, before any run: worth is heard at say times its weight beside the actor and habit and the planner together
(Standing.weight over every rival; doubt 0.9998); the rest and the planner speak as before. Planned before running: Space
Invaders 904-907 at 100,000 steps against 20.5; grid, reroute and bandit against 0.938, 0.576 and 0.795 (the committed
brain). Kept if Space Invaders is higher and none of the three falls by more than 0.05. If kept, the rehearsal is run again.
Result (reports/phase4_three_families.jsonl): worth weighed against the rest and the planner together, bandit 0.779 (0.803
0.755), grid 0.855 (0.650 0.908 1.007) against 0.938. Grid falls by 0.083, so it is not kept; its Space Invaders run was
stopped. On grid 820 the planner foretold little early in life, so worth still had about a third of the choice while it
foretold half as much as the actor and habit, as with arbitration on 822. Seven ways of hearing worth have now been tried;
the committed one, by its skill, is the only one that passes all three families, and since the raw-memory fix its skill in
Space Invaders is about 0.4-0.65 (0.13 before), so worth already pushes at about 4-6 there. The brain for the benchmark is
0d4668d. The rehearsal goes on with it: Breakout, Freeway, Seaquest and Asterix on 910 next.
Benchmark, as planned: one brain, 0d4668d, from a detached worktree at that commit (scratchpad/final), seeds 0 and 1 on
every world first. Text and Pendulum build no striatum, so the rehearsal does not bear on them: text started first, as the
longest run. The rows from the older snapshot (Pendulum -190.4/-253.7, text 2.742/2.679) are not used, since dreams have
changed since. Each batch writes its own file, merged into stage4.jsonl for the report.
Three-way reroute, for the record: 0.555 (0.540 0.648 0.478) against 0.576. Rehearsal so far (910): acrobot -78.2, Pong
11.57, market 59.8, spirals 1.000, bandit 0.788, survival 189.1; every one above its pass mark.
Rehearsal results (reports/phase4_rehearsal.jsonl, phase4_rehearsal_minatar.jsonl; 0d4668d, seed 910): cartpole 500,
breakout 5.8, freeway 32.9, asterix 1.0, pong 11.57, survival 189.1, acrobot -78.2, market 59.8, spirals 1.000, bandit
0.788, all above their pass marks; chess -6.0 (random -4.4; no rival beat random, so it has no pass mark); seaquest 0.1,
below its pass mark of 0.56. Seaquest scores are a point or none per episode: on 910 its five checkpoints (three
episodes each) averaged 0.6, and the ten-episode final caught one point; the earlier frozen brain made 0.6 on benchmark
seeds 0 and 1, and the rivals' finals run from 0.4 to 1.1 (random 0 to 0.2). Looked into as planned, before its benchmark:
seaquest on development seeds 911 and 912 at 100,000 steps. Benchmark so far (seeds 0 and 1): text 2.742 2.679, pendulum
-216.1 -203.2, breakout 5.5 6.5, bandit 0.770 0.789, spirals 1.000 1.000.
Seaquest on development seeds 911 and 912 (reports/phase4_seaquest.jsonl): 0.6 and 0.7, above the pass mark of 0.56, so
910's 0.1 was the noise of a ten-episode final where one point is a tenth of the score. Every rehearsed world is cleared.

## After the benchmark: Pong and Seaquest, development seeds only
The benchmark (reports/stage4.md) left Pong at 0.74 and Seaquest at 0.69. Pong's finals swing late (seed 0 sat at 11-12
for most of life and finished at 4.2). Diagnosis, planned before running, brain unchanged (scratchpad
diag_settled_actor.py): a settled copy of the actor's synapses, a running average at rate 0.0001 or 0.001 a tick, heard
only when acting greedily, as the striatum's settled synapses are; Pong 905-907 at full length, against rate 0. Worth
building into the brain if the mean final rises by more than twice the standard error of the paired differences.

## After the sealed worlds
Sealed results at 0d4668d (reports/stage4.md): lagged 0.09 and ledger -0.03 fail outright; both need an exact quantity held
for long. Working memory heard only the senses, so nothing held a push already sent but not yet landed. Changed, before any
run: working memory also hears an efference copy of each command sent (MemoryConfig.efference, lesion False). The sealed
worlds are now seen, so they are used from here as development worlds at fresh seeds (100-102), never 0-2 again. Planned
before running: lagged and duel 100-102 against the brain without the copy (efference False), and grid, reroute and bandit
against 0.938, 0.576 and 0.795. Kept if lagged rises by more than twice the standard error of the paired differences and
none of grid, reroute, bandit or duel falls by more than 0.05.
Result (reports/phase4_efference_sealed.jsonl, phase4_efference_families.jsonl): lagged with the copy 0.117 (0.112 0.267
-0.029), without 0.046 (0.001 0.063 0.075); paired gain 0.070, standard error 0.091, so no clear gain. Duel was the same
with and without it on every seed (1.00, 0.66, 0.73). Grid 0.905 (0.963 0.784 0.968), bandit 0.780, reroute 0.518 (0.509
0.557 0.489) against 0.576, a fall of 0.058. Not kept (patch in scratchpad efference.patch). Lagged needs more than a
fading trace of what was sent: an exact memory of the last few commands, and a model that knows when they land.
Changed next, before any run: the body feels exactly the last four commands it sent, as a sense ahead of the others
(BrainConfig.felt, lesion 0; cleared at each pause; not for symbol streams), so the actor, critic, cerebellum and
striatum all see the pushes still on their way. Planned before running: lagged 100-102 against felt 0, grid, reroute
and bandit against 0.938, 0.576 and 0.795. Kept if lagged rises by more than twice the standard error of the paired
differences and none of the three falls by more than 0.05; then Space Invaders, Pendulum and Pong on development seeds.
Result (reports/phase4_felt_lagged.jsonl, phase4_felt_families.jsonl): lagged with the last four commands felt 0.852
(0.927 0.837 0.791), without 0.046 (0.001 0.063 0.075), gain 0.81 on every seed; reroute 0.776 (0.747 0.773 0.809)
against 0.576; grid 0.980 (0.947 1.003 0.989) against 0.938; bandit 0.753 (0.761 0.745) against 0.795, a fall of
0.042. Kept by its rule. (lab.compare ignored the new "felt" knob at first, so the first "without" runs were the new
brain; the baseline was rerun once it was passed through.) Next, as planned: Space Invaders, Pendulum and Pong on
development seeds.
Felt commands, Space Invaders 904-907 at 100,000 steps (reports/phase4_felt_si.jsonl): 16.3 (14.2 11.5 20.9 18.6)
against 20.5, a fall of 4.2. Pong 906 and 907 rose (10.8, 11.0; 906 was 8.3 without). Space Invaders is the world the
striatum carries, and worth that hears its own last action can learn that what it just did foretells reward. Changed,
before any run: the striatum does not hear the felt commands (worth depends on where the body is, not on what it just
did); every other part still does. Planned before running: Space Invaders 904-907, Pong 905-907, grid, reroute and
bandit. Kept if Space Invaders is at least 19.5 and the families stay within 0.05 of their felt results (grid 0.980,
reroute 0.776, bandit 0.753).
Result (reports/phase4_hide.jsonl; phase4_felt_control.jsonl): with the striatum deaf to the felt commands, Space
Invaders 20.8 (25.1 17.7 20.9 19.6), Pong 10.57 (10.8 10.37 10.53), grid 0.956, reroute 0.778 (0.786 0.725 0.824),
bandit 0.753. Kept by its rule. Felt commands with the striatum hearing them, against none: Pong 10.87 (906, 907)
against 10.30 (10.5 8.27 12.13); Pendulum -235.3 (-237.5 -233.0) against -328.8 (-184.4 -473.1).

## Seaquest after the second benchmark
Seaquest is the one benchmark world below the floor (0.5 points a game against a pass mark of 0.56). Measured before any
change: the benchmark brain b30cf1d on development seeds 911-916 at full length, with 30 final games instead of 10,
to see whether the shortfall is noise or real.
Result (reports/phase4_seaquest_b30.jsonl): Seaquest at b30cf1d on development seeds 911-916, 30 final games each: 0.767
points a game (0.867 0.867 0.433 0.933 0.633 0.867), a share of about 1.19 against the rivals' benchmark scores; five
seeds of six above the pass mark. The benchmark's 0.5 (seeds 0-2, ten games each) stands as the reported number; nothing
was changed to chase it.

## Ledger: a running sum kept over a whole stretch of life
Prototype outside the brain (scratchpad phase_proto.py, phase_rhythm.py): a phase cell turned by a learned angle per symbol,
taught at the balance by error times how often each symbol was added (a three-factor rule), names ledger's balance 100%,
100%, 90% on seeds 100-102 when told where balances fall, and at chance with the angles frozen. Not told: every symbol
teaching stays at chance; cells with beats (every 2-8 symbols, each offset), each teaching only on its beat and adding
only what falls between, reach 100%, 100% and 73% (16 cells a beat), each settling on the stream's own beat. Built into
the brain as bib3/rhythm.py, for symbol streams only, mixed into predict() as far as the best cell's guesses beat chance.
Planned before running: ledger 100-102 against rhythm lesion; duel 100-102, chain and nesting 820-822 against the same;
text dev seed 900 against the benchmark brain's text (2.68-2.74 on seeds 0-2). Kept if ledger rises by more than twice
the standard error of the paired differences and none of the others falls by more than 0.05 in share (text: 0.05 bits).
Result (reports/phase4_rhythm_ledger.jsonl): in the brain, ledger 100-102 with rhythm cells -0.108, -0.030, -0.114; without
-0.104, -0.028, -0.114. No change; duel was the same with and without (1.00 0.66 0.73). The sealed budget (30,000 symbols,
about 150 ledger episodes) is far too short: the prototype is still at chance after 150-200 episodes at rates 0.05 to 3.0,
and finds the balance only after 1,500-3,000. Not kept (saved in scratchpad rhythm_saved/); the other checks were stopped.
Learning a hidden modular sum from so few episodes needs more than error times eligibility: it is left open.
