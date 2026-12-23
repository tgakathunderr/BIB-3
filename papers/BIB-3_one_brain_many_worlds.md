# One Brain, Many Worlds: BIB-3, a Backpropagation-Free Brain Architecture for Organismic AI

*UnikAI Lab research note. Model: BIB-3 Base, reference implementation at commit `b30cf1d`. 1 December 2026; architecture section revised 11 December 2026.*

## Abstract

BIB-3 is a single, task-blind brain architecture built under the four principles of Organismic AI (OAI):
closed-loop allostasis, continuous time, local online plasticity and sleep consolidation. Nothing in the
architecture computes backpropagation's gradients; a static scan and behavioural tests guard this. BIB-3 is defined by its
equations, separately from any model of it. Its first model, BIB-3 Base, with one set of settings, is plugged into fifteen worlds through one socket that passes anonymous numbers in and actions
out: five MinAtar games, Pong, CartPole, Acrobot, continuous Pendulum control, a survival world with body
state, a bandit, a two-spirals classification, a market, chess against random moves, and Shakespeare text.
On three held-out seeds per world it reaches at least 80% of the way from random play to the best of several
standard specialists (DQN, PPO, SAC, GRU, transformer, nearest-neighbour memory) in 13 of 14 scored worlds,
with a mean share of 1.08; head to head it matches DQN and PPO in most worlds and is ahead of both on every seed
in Bandit and Freeway, with most other margins within the noise of three seeds, and trails the GRU and transformer
on text and SAC on continuous control. The benchmark seeds were used for two runs, before and after a later change
to the implementation; both are published. A model from an earlier commit was then plugged, once, into six worlds held back
from development; it passed two, including a body with no external reward (perfect play from its drive on a
declared body channel), and failed four, three of which
need memory that holds an exact quantity for a long time. A continual-learning benchmark that sends five
MNIST tasks through one socket finds that BIB-3 Base keeps old tasks as well as backprop replay with the same
memory when it stores every example and sleeps, but forgets far more than replay when both keep 200 examples per
task. Through five MinAtar games in sequence it keeps a late-learned game that DQN loses, but earlier games stop it
learning Freeway, which it learns alone through the same body. For Organismic AI this is the first working instance of
the paradigm; for backprop-free, biologically inspired learning it is evidence that local plasticity
alone can carry one brain architecture to about the level of standard specialists across many kinds of world. We report what
holds, what does not, and what the charter's own tests still leave unanswered.

## Contributions

1. **The first working brain architecture of the OAI paradigm.** All four OAI principles (allostasis, continuous
   time, local plasticity, sleep) are implemented and carry the results, where every earlier BIB
   generation relied on frozen cortices or help from outside the architecture.
2. **One backprop-free brain architecture across many kinds of world.** A single configuration, with no task logic,
   learns games, continuous control, text and series prediction, classification and memory tasks, and
   passes 13 of 14 scored worlds at 80% or more of the best specialist.
3. **Parity with standard backprop specialists at matched data**: it matches DQN and PPO in most worlds
   and is ahead of both on every seed in Bandit and Freeway.
4. **Local credit assignment that keeps pace with backprop as depth grows**, at depths 1 to 8 on text, as
   learned feedback of this family is expected to.
5. **Internal drives as a sufficient motive**: perfect play in an unseen world with no external reward.
6. **Mechanisms that let local learning work at the scale of a whole brain architecture**, each tested against a rule set
   before it ran:
   - action values learned only in sleep, under per-neuron gain control (a local step normaliser, close
     to Adafactor's) in place of per-synapse optimiser state;
   - advice weighed by its record with dopamine;
   - memories relived through today's senses;
   - a felt sense of commands in flight, which the value system does not hear.
7. **A held-back evaluation**, reported including its failures, and a full trial log of what did not work.

## 1. What we set out to build

The BIB charter (`docs/CHARTER.md`) is the yardstick for everything below. It asks for:

- **One task-blind brain architecture.** A model of it is never told the task; every domain arrives as anonymous numbers through one
  socket, `brain.plug()`, with no task logic inside or around it.
- **The four OAI principles as a hard boundary.** No score justifies crossing them, and there is no backprop.
- **Superiority through generality.** Not beating each specialist by a margin, but working well at a
  comparable level everywhere and never falling off in any domain.
- **Depth.** Mechanisms must keep working as the architecture grows deeper and larger.
- **Honest evidence.** Held-out evaluation, real environments, honest baselines, matched budgets, scaling
  curves, and reserve worlds nobody looks at during development.

The charter's end-state test has three parts: work well everywhere including held-back worlds; handle
complex tasks including coherent text and keep improving with size; and let one brain instance learn many
worlds in sequence without losing old skills. This note is scored against those, not against any rival's
leaderboard.

## 2. The architecture

BIB-3 is an architecture in the sense that the Transformer or the ResNet is one: a set of components,
each defined by its equations, and a way of joining them. Anyone may implement it in their own way, at
another size or in hardware, and the result is still a BIB-3. We separate three levels: the
**architecture** (defined in full, with every equation and the order of operations, in
`docs/ARCHITECTURE.md`); a **model**, which is the architecture given a body, a choice of components and
hyperparameter values; and an **implementation**, which is code or hardware that runs a model. Every
result in this note is for the model **BIB-3 Base** on the Python reference implementation.

**One learning block.** Every pathway is a *local-credit cortex*: a residual stream of normalised rate
neurons, `h_l = h_{l-1} + L^(-1/2) φ(W_l h_{l-1} + b_l)`. Error descends through feedback weights `B`
that are separate from the forward weights, `u_{l-1} = u_l + B_{l-1} e_l` (B_l partners W_{l+1}), and each synapse's credit is its
post-synaptic error times its pre-synaptic rate, `T = e hᵀ`. Feedback learns locally: it changes as its
forward partner does, and a burst of noise moves it towards how its own two neurons fire together (after
Akrout et al. 2019). There is no weight transport. Both rules pull the feedback towards the transpose of the
forward weights, so credit approaches backprop's by design; what is local is how it gets there.

**Joined by dopamine, memory, standing and sleep.**

| Component | Definition |
|---|---|
| Felt | `f = r/σ_R + drive relief + c·z/(1+t/τ)`: scaled reward, allostatic drives, and curiosity from the forecast's surprise z |
| Dopamine | `δ = f + γV(next) − V(now)`; traces `E ← γλE + T`; bounded step `η = 1/max(κ·max(|δ|+|c_leak|,1)·‖E‖₁, 1)`; `ΔW ∝ η δ E` |
| Working memory | a fixed recurrent pool with time constants from the present to about fifty ticks, never cleared |
| Hippocampus | one-shot key–value memory recalled by similarity, `w = softmax(β(μ − max μ))`; lessons are `δ ×` the credit of the action taken |
| Forecast | a cortex that predicts the next senses; its surprise drives curiosity |
| Standing | a voice not made of dopamine is heard by its skill, `clip(⟨pδ⟩/⟨p²⟩, 0, 1)`, how far dopamine bore out its promises |
| Intention | `y = actor + h·habit + σ·skill_Q·(Q − mean Q) + ψ·skill_I·trust·lean` |
| Striatum | the worth Q of each action, learned only in sleep towards `f + γ Q_judge(x′, argmax Q(x′))`, with a judge frozen for the night and two-speed synapses |
| Cerebellum, imagination | a forward model taught by what really happens, used to look a few actions ahead |
| Felt commands | the last k = 4 commands sent, sensed, because a push may land later; the striatum does not hear them |
| Sleep | at the first pause after 2,000 waking moments: dreams relive memories with today's critic, then the striatum's night |

**What makes a system BIB-3.** As with other architectures, a system is named for its defining mechanisms,
not every detail of its first model: local credit through separate learned feedback; dopamine turning
eligibility traces into learning; one-shot memory; standing for every voice not made of dopamine; and
sleep that relives memories. It keeps no optimiser statistics in any synapse, uses no pretrained weights,
holds no knowledge of any world, and learns throughout its life. Everything else (sizes, the neuron model,
the exact feedback rule, the bounded step, curiosity and drives, the striatum, imagination) is a model
choice.

**BIB-3 Base:** cortex 2 × 128; working memory 256; γ 0.99, λ 0.8; caution 3 (actor) and 2 (critic);
curiosity 0.03; habit 3; sleep after 2,000 waking moments, 1,000 dreams; striatum say 10; imagination say
10. One configuration serves every world.

**How each OAI principle is met.**
*Allostasis*: drives are felt from body state; dopamine is the gap between what was felt and what was expected.
*Continuous time*: life is one stream of moments, and nothing announces an episode; a pause only says that what
comes next does not follow. *Local plasticity*: every change is pre times post times a neuromodulator, through
the whole life, and `arena/guardrails.py` (a static scan) with `tests/test_oai.py` (behavioural checks of the
feedback pathway) guards against backprop, optimisers and task names in `bib3/`. *Sleep*: dreams relive moments, and the striatum learns only then.

## 3. Method

The arena (`arena/`) gives every agent the same data and steps per world, with train and held-out splits and
scrambled wiring, so nothing about a world's layout can be known in advance. The model's settings were developed
on seeds 820-822 (generated families) and 900-916 (worlds) and frozen; the benchmark uses seeds 0-2, never used to
tune the model. Those seeds were used twice: the benchmark was first run with commit `0d4668d` (12 of 14 passed;
Pong failed at 0.74), development then continued on other seeds and on the opened sealed worlds, partly aimed at
Pong and Seaquest, and the whole benchmark was run again with `b30cf1d`. The results below are the second run;
the first is in `reports/stage4.md`. Because the seeds had been seen once, the benchmark is not a fully blind test. Every change was tested against a rule written down before it ran, logged in
`reports/phase4_notes.md`; most changes failed their rule and were dropped. The six sealed worlds
(`arena/worlds/sealed.py`) were not read by the builder until the owner's go-ahead, and were then run once.

The headline measure is the **share**: where the model lands between random play (0) and the best rival (1) on
the mean final score of three seeds. A world passes at 0.8. Chess is left out: no learner, rival or brain, beat
random moves within the budget. Its scoring charges a small penalty for each illegal pick, up to four times a
move, and a greedy policy that repeats one illegal pick pays it every move, which most likely explains this.

## 4. Results

### 4.1 Fifteen worlds, three held-out seeds

Mean final score on held-out episodes over seeds 0-2, every agent with the same environment steps
(text in bits per character, lower is better; **bold** is the best agent):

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

With three seeds, most of these gaps are within seed-to-seed noise (per-seed scores in `docs/BENCHMARK.md`).
Read seed by seed, the model is ahead of both DQN and PPO on every seed in Bandit and Freeway, and on every
seed in Spirals, where it and DQN are near perfect and PPO reaches 0.305; it is level with them, within noise, in most other worlds; DQN is
ahead on Pong on every seed. Survival is not like for like: it pays no external reward, so the plain DQN and
PPO there get no reward while the model feels its own drive. The model trails the GRU and transformer
on text and SAC on Pendulum. The rivals see raw observations while the model normalises its senses, PPO runs
one environment, and the MinAtar budget is about 2% of the usual. As shares of the best specialist:

| World | Kind | Share |
|---|---|---|
| Bandit | changing rules, memory | 1.96 |
| Freeway | MinAtar game | 1.50 |
| Survival | body state, allostasis | 1.49 |
| Space Invaders | MinAtar game | 1.05 |
| Breakout | MinAtar game | 1.01 |
| Spirals | classification | 1.01 |
| CartPole | control | 1.00 (500 on every seed) |
| Acrobot | control | 0.99 |
| Market | stream of prices | 0.97 |
| Text (Shakespeare) | prediction, bits per character | 0.94 |
| Asterix | MinAtar game | 0.91 |
| Pendulum | continuous control | 0.84 |
| Pong | game | 0.82 |
| Seaquest | MinAtar game | 0.69, below the floor |
| Chess vs random | game | not scored: no learner beat random |

13 of 14 scored worlds pass; the mean share is 1.08 and the smallest is 0.69 (rows in `reports/stage4_b30cf1d.jsonl`).
Seaquest scores a point or none in each of ten final games, so one point moves a seed's share by 0.19; on six
development seeds with thirty final games the same model makes 0.767 points a game, a share of about 1.19. We report
the benchmark's 0.69 as the number and give the development evidence beside it. Text's 0.94 is measured from
uniform guessing; measured from the n-gram lookup (2.83) to the GRU (2.49), the model covers about 43% of the gap.
Survival's 1.49 is against rivals that got no reward.

### 4.2 Held-back worlds, first contact

Run with the earlier commit `0d4668d`, not the `b30cf1d` of 4.1.

| World | What it asks | Share (seeds 0, 1, 2) | Mean |
|---|---|---|---|
| Regulate | keep a drifting body alive with no external reward | 1.00 1.00 1.00 | 1.00 |
| Duel | beat a hidden machine that reacts to your moves | 0.99 0.74 0.89 | 0.87 |
| Lattice | predict a scrambled ring of cells following one rule | 0.81 0.42 0.83 | 0.69 |
| Switchboard | clear lamps when each switch toggles a hidden set | 0.95 0.34 0.46 | 0.58 |
| Lagged | hold an unstable plant still when pushes land late | -0.12 0.21 0.17 | 0.09 |
| Ledger | foretell a running balance kept over a whole episode | -0.11 -0.06 0.08 | -0.03 |

These are the honest test of generality, and the model passes two of six. *Regulate* is the cleanest support
for OAI in this work: with no external reward, allostasis alone brought the body to perfect play on every seed.
The world does declare a health channel as the body's own state, whose setpoint matches the model's built-in
drive, so the drive acts as a dense signal: a declared body channel is enough, not no signal at all. What fails is exact memory over long spans. After the sealed run, giving the body an exact felt
record of its last commands raised *lagged* from 0.05 to 0.85 on fresh development seeds (100-102; the sealed run
scored 0.09 on seeds 0-2); because that change was
guided by the opened world, it is a development result, not a held-back one.

### 4.3 Depth

Inside a text-only lab (`lab/scaling.py`, 2 million characters of Shakespeare), BIB-3's local learning rule
was compared with backpropagation on the same network at depths 1 to 8:

| Depth | Local rule (bits) | Backprop (bits) |
|---|---|---|
| 1 | 2.80 | 2.79 |
| 2 | 2.67 | 2.67 |
| 4 | 2.63, 2.59 | 2.60, 2.59 |
| 8 | 2.72, 2.47 | 2.74, 2.46 |

At this size the local rule matches backprop at every depth, so credit assignment without backprop is not what
limits BIB-3 on text. This is expected for Kolen-Pollack learning with weight mirrors, which pull feedback
towards the transpose of the forward weights; the result confirms it holds here. The curve over depth is noisy between seeds, and this is a lab for the cortex alone,
not the whole architecture.

### 4.4 One brain, many worlds

A single brain lived through nine worlds in sequence (`arena/lifetime.py`, `reports/phase3_lifetime.jsonl`) and
learned each later world about as fast as a fresh brain, a little faster on some (recall, reach, Pong), mixed on
grid, and no differently on text and the chain world. It works, but little carries over. Re-scored at the end
of its life, it kept 93-107% of each earlier world's score (Survival lost most, 7%). This is the easy setting:
each world was plugged in separately and had its own nerves, muscles, hippocampus, striatum and working memory;
only the cortex cores were shared, and the world was always known. It cannot show catastrophic forgetting.

### 4.5 Continual learning through one body

To test forgetting properly, every task goes through **one** socket and one body (`arena/continual.py`,
protocol in `docs/EVALUATION.md` §6, written before the runs). After each task, every task is scored with learning
off, giving a matrix of scores; we report final accuracy (ACC), backward transfer (BWT, below 0 is forgetting) and
forward transfer (FWT) as defined by Lopez-Paz and Ranzato (2017). Two standard benchmarks, in van de Ven and
Tolias's (2019) terms: **Permuted MNIST** (domain-incremental, five fixed pixel shuffles) and **Split MNIST**
(class-incremental, five pairs of digits, one shared ten-way output, no task label). Each task gives 10,000
training images, seen once in one pass and in the same order by every arm (checked by hashing the image ids), and
is scored on 2,000 test images. Three seeds (820-822); the BIB-3 Base runs used commit `4bba90e`.

BIB-3 Base sees one image per episode and gets +1 for the right digit and −1 otherwise. Its hippocampus stores
moments that feed action directly and sleep replays them, so **its memory counts as replay** and every table states
how much it holds. Arms: its published settings (which at this budget store all 50,000 images), the same with 200
stored moments per task, the same without sleep, and with neither memory nor sleep. Rivals are 2×128 MLPs, the same
width, trained by backprop from labels: plain fine-tuning, EWC (Kirkpatrick et al., 2017), replay of 200 examples
per task, replay of as many examples as BIB-3 Base stores, and joint training on all tasks mixed (one pass, the
upper bound). Their learning rate and EWC strength were chosen on validation images (seed 900) from a fixed grid of
three values each; BIB-3 Base ran untuned.

| Final accuracy (ACC), mean ± 95% interval | Memory at the end | Permuted | Split |
|---|---|---|---|
| BIB-3 Base, published settings | 50,000 moments, 25 sleeps | **0.920 ± 0.007** | 0.912 ± 0.122 |
| MLP + replay of the same number of images | 50,000 images | 0.897 ± 0.026 | 0.936 ± 0.027 |
| BIB-3 Base, 200 moments per task | 1,000 moments, 25 sleeps | 0.595 ± 0.186 | 0.255 ± 0.127 |
| MLP + replay, 200 per task | 1,000 images | 0.866 ± 0.018 | 0.895 ± 0.028 |
| BIB-3 Base, 200 per task, no sleep | 1,000 moments | 0.614 ± 0.025 | 0.437 ± 0.065 |
| BIB-3 Base, all moments, no sleep | 50,000 moments | 0.600 ± 0.156 | 0.324 ± 0.114 |
| BIB-3 Base, no stored moments, no sleep | none | 0.588 ± 0.131 | 0.360 ± 0.030 |
| MLP + EWC | none | 0.815 ± 0.022 | 0.195 ± 0.001 |
| MLP fine-tuning | none | 0.789 ± 0.046 | 0.195 ± 0.001 |
| MLP from reward only (like BIB-3 Base) | none | 0.098 ± 0.028 | 0.093 ± 0.000 |
| MLP, all tasks at once (upper bound) | n/a | 0.874 ± 0.016 | 0.947 ± 0.004 |

Backward transfer for the same arms, Permuted / Split: BIB-3 Base +0.004 / −0.099; at 200 per task −0.328 / −0.923;
with no memory −0.181 / −0.566; fine-tuning −0.117 / −0.992; EWC −0.074 / −0.991; replay at 200 per task
−0.026 / −0.106. The sanity checks set before the runs hold: joint training beats fine-tuning, fine-tuning
forgets, and every arm starts near chance. Full tables and score matrices: `reports/continual.md`.

What this shows:

- **With a large memory and sleep, BIB-3 Base keeps old tasks as well as backprop replay with the same memory**,
  and on Permuted MNIST it ends above the one-pass joint MLP. It does so with no labels and no tuning.
- **At equal small memory it forgets far more.** With 200 stored examples per task, the comparison the protocol
  names as the main one, replay keeps 0.87 and 0.90 while BIB-3 Base ends at 0.60 and 0.26; on Split it keeps
  almost nothing but the last task.
- **Its memory works through sleep.** Storing every moment without sleeping is no better than storing nothing
  (0.60 against 0.59, 0.32 against 0.36); sleeping on them lifts it to 0.92 and 0.91.
- **With a small memory, sleep does not help, and on Split it hurts** (0.26 with sleep against 0.44 without). We
  have not yet measured why. One guess is that a thousand moments replayed a thousand at a time each night
  over-train what is left of the old tasks into the newest; we report it rather than tune it away.
- **With no memory at all,** BIB-3 Base forgets less than fine-tuning and EWC on Split (0.36 against 0.20; both
  rivals collapse to the last two digits) but more on Permuted (0.59 against 0.79 and 0.82).

Caveats: rivals learn from labels while BIB-3 Base gets only right or wrong, a weaker signal (an MLP given the same
reward stayed at chance in one pass); most rivals chose the largest learning rate in the fixed grid, so they may be
slightly under-tuned; the budget is one pass over 10,000 images per task; three seeds.

**Five MinAtar games through one body.** The same test on reinforcement learning: Breakout, Asterix, Freeway, Space
Invaders and Seaquest, in that order, through one socket. Every screen is padded to ten channels (1,000 nerves) and
every game uses MinAtar's full six actions, so all five fit one body with no task label. Each game gives 100,000
environment steps; every score is the mean of five held-out episodes with learning off. The rival is DQN fine-tuned
in sequence, its replay buffer (50,000 transitions) and exploration reset at each new game. As a reference, a fresh brain also
played each game alone through the same padded body, so a low score can be traced either to the body or to the
sequence. Three seeds; the sequence used commit `4bba90e` and the single-game runs `8044dae`, which only adds the
option to choose the games (the first game, Breakout, scores identically in both).

| Game | BIB-3 Base: just learned | end of sequence | alone, same body | DQN: just learned | end of sequence | alone, same body | Random |
|---|---|---|---|---|---|---|---|
| Breakout | 6.60 | 0.40 | 6.60 | 5.80 | 0.73 | 5.80 | 0.47 |
| Asterix | 0.60 | 0.87 | 0.53 | 1.00 | 0.73 | 0.60 | 0.53 |
| Freeway | 0.93 | 0.00 | **24.93** | 8.33 | 0.00 | 17.73 | 0.07 |
| Space Invaders | 20.60 | **17.60** | 17.40 | 18.13 | 0.00 | 26.20 | 2.93 |
| Seaquest | 0.53 | 0.53 | 1.20 | 0.47 | 0.47 | 0.60 | 0.13 |

Mean over three seeds. BIB-3 Base ends at the published settings with 147,456 stored moments after 234 sleeps.

What this shows:

- **The padded body is not what fails.** Alone through it, BIB-3 Base scores 24.93 on Freeway, close to its 27.2
  when Freeway has a body of its own (§4.1), and DQN scores 17.73.
- **The sequence stops BIB-3 Base learning Freeway at all.** Met third, after Breakout and Asterix, it reaches 0.93
  against 24.93 alone; DQN is held back too (8.33 against 17.73), but less. Earlier learning gets in the way of new
  learning here, which is a different failure from forgetting; we have not yet measured its cause in BIB-3 Base.
- **What it learns late, it keeps.** At the end it still holds 17.60 of its 20.60 on Space Invaders, while DQN drops
  from 18.13 to 0. Both lose Breakout (6.60 to 0.40, 5.80 to 0.73).
- **Memory and sleep help here too.** Without sleep BIB-3 Base reaches 11.27 on Space Invaders, and with neither
  memory nor sleep 12.00, against 20.60 with both; mean final score over the five games 3.88, against 2.73 without
  sleep, 1.73 with neither, and 0.39 for DQN.
- Asterix and Seaquest stay near random for every arm at this budget, so they say little about forgetting.

Raw scores differ in scale between games, so the mean final score mostly measures Space Invaders, and backward
transfer and kept shares are too noisy over three seeds to rank arms (`reports/continual.md` has them all). The
budget is about 2% of the usual for MinAtar, DQN is not a strong continual-learning rival, and BIB-3 Base holds far
more memory than DQN's cleared buffer, so the Space Invaders result is a result about memory, not only about the
learning rule.

## 5. Findings from building it

- **Hearing advice by its record.** Seven ways of weighing the striatum's values against the rest of the architecture
  were tried. Every rule that let the values speak louder cost a memory or planning world; only weighing them by
  how well their promises were kept passed everywhere. Foretelling the dopamine is not proof of choosing well.
- **Memories seen through today's senses.** Moments stored already normalised by that moment's statistics cost a
  replay learner about 4 points on Space Invaders; keeping senses raw and normalising them when relived removed
  the gap.
- **What a body did is part of where it is, but not of what an action is worth.** Feeling its last commands
  rescued delayed control and lifted Pendulum (on development seeds; its benchmark share later fell from 0.96 to
  0.84, mostly on one seed) and reroute, but when the striatum heard them it learned that its
  own last move foretold reward and Space Invaders fell from 20.5 to 16.3. Deafening the striatum alone kept every
  gain.
- **Phase cells can learn a hidden modular sum with a local rule.** Outside the architecture, cells whose phase each
  symbol turns by a learned angle, each teaching only on its own beat, found ledger's running balance (100%, 100%,
  73% on three seeds) without being told where the balances fall. They needed 1,500-3,000 episodes, ten times the
  test budget, so they are not in the architecture.

## 6. What this means

**For Organismic AI.** Before BIB-3, OAI was a set of principles with no brain architecture that demonstrated them:
the lab's post-mortem of every earlier BIB generation (BIM-4, BIB-1, BIB-2, an earlier BIB-3
prototype, BIB-4) found frozen cortices, output that never reached action, and demonstrations that
depended on external networks, hand-made features or hidden backprop. BIB-3 is the first brain architecture in which
the four principles are each real and each necessary to the results: the striatum learns only in sleep,
allostasis alone solves a reward-free world, every synapse learns locally, and a model of it lives one
continuous stream. That makes OAI a demonstrated paradigm rather than a proposal.

**For bio-inspired, backprop-free learning.** Local learning rules (feedback alignment, weight mirrors and
Kolen-Pollack learning, target propagation, predictive coding, forward-forward) are mostly evaluated on
supervised image classification; local reinforcement learning (three-factor rules, eligibility
propagation) mostly on single control tasks; whole-brain models (Spaun, active-inference agents, HTM) are
often hand-wired or shown on small problems; and general agents with fixed settings across many domains
(such as DreamerV3) rely on backprop. BIB-3 sits where these meet: a task-blind, backprop-free whole brain architecture
evaluated across many kinds of world against backprop specialists. We do not claim a first for the
field; that judgement belongs to it. We offer the breadth, the seed-by-seed comparison, the depth sweep, the
reward-free result and the trial log as evidence that local plasticity can carry a general brain architecture much
further than one task, and as a reference for others to reproduce and challenge.

## 7. Against the charter, honestly

| Charter requirement | Status |
|---|---|
| Task-blind, one socket, no task logic | Met; enforced by guardrails and the arena's scrambled wiring. |
| No backprop; the four OAI principles | Met in `bib3/`; guarded by a static scan and behavioural tests. |
| Held-out evaluation, real environments | Partly: three seeds per world never used for tuning, real games, text and markets; but the seeds were used for two benchmark runs, before and after a change to the implementation. |
| Honest baselines | Partly: random, best play for families, and standard specialists, but rivals ran their usual recipe rather than tuned to their best, see raw observations, and get no reward in Survival. |
| Matched budget | Steps and data matched; compute is not. BIB-3 Base takes about 12 to 43 times DQN's wall time (Space Invaders: about 6,500 s against 320 s). |
| Scaling curves | Partly: depth sweeps for the cortex on text; no curve over budget for the whole model. |
| Held-back worlds | Run once: 2 of 6 passed. Generality is not established. |
| Works well everywhere, never falls off | Not yet: Seaquest on the benchmark, four of six sealed worlds. |
| Complex tasks, coherent text | Text prediction is near the GRU (0.94 share); coherence of generated text was not evaluated. |
| One brain keeps old skills and learns as fast | Learns as fast; carry-over is small. Through one body, it keeps old tasks as well as replay when it stores everything and sleeps, and forgets far more than replay at equal small memory. On MinAtar in sequence, earlier games can stop it learning a new one. |

## 8. Limitations

- **Small budgets.** Most worlds run for 100,000 steps; families and sealed worlds for 30,000. The ledger result shows
  some abilities exist but need far more experience than this.
- **Noisy finals.** Ten final episodes of one moment's policy decide many scores; several verdicts near the floor
  (Seaquest, Pong, Pendulum) could move either way with more seeds.
- **Tuned on the same worlds.** Development seeds never overlap the benchmark's, but they are the same games, as any
  method's hyperparameters are.
- **Benchmark seeds used twice.** Seeds 0-2 were run with `0d4668d`, then again with `b30cf1d` after development
  that was partly aimed at the worlds that had failed. A run on fresh seeds would remove this doubt.
- **Few seeds.** Three seeds leave most head-to-head margins within noise.
- **Comparison limits.** Rivals see raw observations, PPO runs one environment, MinAtar budgets are about 2% of
  the usual, and in Survival the rivals get no reward.
- **Speed.** A moment takes about 25-70 ms including sleep, far slower than the specialists.
- **Forgetting at small memory.** On MNIST through one body, BIB-3 Base needs to store nearly every example to keep
  old tasks; with 200 per task it forgets far more than backprop replay, and sleep does not rescue it.
- **Earlier learning can block new learning.** Through five MinAtar games in sequence, BIB-3 Base never learns
  Freeway, which it plays well alone through the same body.
- **Sealed worlds are now seen.** They can no longer serve as a blind test; new reserve worlds are needed.

## 9. What comes next

1. A run of the current implementation on fresh benchmark seeds, with more seeds and drive-wrapped rivals in Survival, and a
   chess world that masks illegal moves.
2. New held-back worlds, written by someone who does not build BIB-3, kept sealed until the next checkpoint.
3. Exact long-span memory that learns within a lifetime's budget: the phase-cell result shows the mechanism exists;
   it must learn ten times faster.
4. The charter's scaling curves for the whole model: several budgets per world, with the curve required to keep rising.
5. Continual learning at small memory: find why sleep on a small store does not protect old tasks, and make a
   few hundred moments per task enough; and find why earlier MinAtar games stop it learning Freeway.
6. An evaluation of generated text for coherence, not only bits per character.

## Reproduce

```bash
python -m pytest -m "not slow"                                       # includes the no-backprop test
python -m arena.benchmark run --agents bib3 --seeds 0 1 2 --jobs 4   # about a day on one machine
python -m arena.benchmark report
python -m arena.sealed_run --seeds 0 1 2                             # the reserve worlds (now opened)
python -m arena.continual tune                                       # rivals' settings, validation images
python -m arena.continual mnist --seeds 820 821 822                  # continual learning through one body
python -m arena.continual minatar --seeds 820 821 822                # five games in sequence
python -m arena.continual minatar --seeds 820 821 822 --each --arms bib3base dqn  # each game alone, same body
python -m lab.continual_report                                       # writes reports/continual.md
```

Every trial, with the rule it had to pass, is in `reports/phase4_notes.md`; full tables are in `reports/stage4.md`.
