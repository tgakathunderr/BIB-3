# OAI and BIB-3: what this architecture shows

## Organismic AI

Organismic AI (OAI) is the paradigm developed at UnikAI Lab (paper: https://www.unikai.in/oai). It holds
that general intelligence should be built as a living, self-preserving system rather than a frozen
predictor: one that acts from internal drives, runs in continuous time, learns throughout its life by
local plasticity, and consolidates in sleep. BIB, the Biologically Inspired Brain, is the line of brain
architectures that implement OAI. The full definition, and the tests any claim must pass, are in
`docs/CHARTER.md`.

## Within the OAI paradigm: the first working instance

Before BIB-3, no generation of the BIB line demonstrated OAI working. The lab's own post-mortem of
those generations (BIM-4, BIB-1, BIB-2, an earlier BIB-3 prototype, BIB-4) found that, in every one,
the cortical layers that should have learned were frozen random matrices, or their output was
discarded before it reached action selection, and the demonstrations that seemed to work relied on
something outside the architecture: external perceptrons, hand-computed features, hidden backprop-trained
models, or hard-coded responses. Sleep did nothing, or erased the cortex.

BIB-3 was rebuilt from the ground up against the charter, and is the first BIB in which all four OAI
principles are real and carry the results:

| | Earlier BIB generations | BIB-3 |
|---|---|---|
| Cortex | frozen random weights, or output discarded | every layer learns, by local rules only |
| Help from outside the architecture | external models and hand-made features | none: one socket, enforced by guardrails |
| Backpropagation | hidden in several demos | absent; a static scan and a behavioural test guard against it |
| Sleep | no effect, or erased the cortex | does essential work; action values are learned only in sleep |
| Evidence | single demos | 15 worlds (14 scored), held-out seeds, rules fixed before each test, held-back worlds |
| Language | untrained output disguised with fixed strings | text predicted at 2.68 bits per character, near a GRU |
| Allostasis | decoration | alone, it drives perfect play in an unseen world with no external reward |

For UnikAI Lab this is the breakthrough the OAI programme was aiming at: a single task-blind brain architecture,
built only from OAI's four principles, whose first model learns games, control, continuous movement, a market,
classification and language. On three seeds it reaches at least 80% of the best specialist's level in
13 of 14 scored worlds, matches DQN and PPO in most worlds and is ahead of both on every seed in Bandit
and Freeway (`docs/BENCHMARK.md`). With no external reward, its drive on a body channel alone brings it
to perfect play in an unseen world (`docs/EVALUATION.md`). It
turns OAI from a proposal into a demonstrated working paradigm.

What it is not yet is the charter's end state. On held-back worlds it passed two of six at first
contact; memory that holds an exact quantity over a long span, coherent text generation, and keeping
old skills across many worlds remain open. These are stated in full in
`papers/BIB-3_one_brain_many_worlds.md`.

## In the wider field: where BIB-3 sits

Backprop-free, biologically inspired learning is a broad research field, and its judgement belongs to
that community, not to us. We offer BIB-3 as evidence to be examined, and describe where it sits
relative to the main lines of work.

- **Local learning rules.** Feedback alignment, direct feedback alignment, weight mirrors and
  Kolen-Pollack learning, target propagation, predictive coding and the forward-forward algorithm study
  how deep networks can learn without backprop, mostly on supervised image classification. BIB-3's
  cortex uses a learned feedback pathway in this family (Kolen-Pollack learning plus weight mirrors,
  after Akrout et al. 2019) with per-neuron gain control, a local step normaliser close to Adafactor's.
  On text, at depths 1 to 8 and 2 million characters, its local rule performed on par with backprop on
  the same network. That is what this family is expected to do, since both rules pull the feedback
  towards the transpose of the forward weights; the result shows it holds in this setting.
- **Local reinforcement learning.** Three-factor rules, eligibility propagation and reward-modulated
  plasticity are usually shown on single control tasks. BIB-3 combines a three-factor actor-critic with
  replay in sleep, one-shot hippocampal memory, a learned forward model for planning, and a rule for
  weighing these voices by how well dopamine bears them out.
- **Whole-brain architectures.** Systems such as Spaun, active-inference agents and HTM model many
  brain functions, often hand-wired for particular tasks or shown on small problems. BIB-3 is
  task-blind: one configuration, no task logic, evaluated across fifteen worlds and six held-back ones.
- **General agents with backprop.** Single agents with fixed settings across many domains exist with
  backprop (for example DreamerV3). BIB-3 asks how far the same kind of generality can go without it.

What we believe BIB-3 contributes to this field, for others to test: breadth (one backprop-free system
evaluated across games, continuous control, prediction of text and series, classification and
memory tasks), parity with standard specialists at matched data in most of those worlds, depth
without falling behind backprop on text, evidence that internal drives alone can produce competent
behaviour in an unseen world, and a test discipline (held-out seeds, rules set before runs, held-back
worlds, failures reported) that makes the claims checkable. Its limits, including small scale, the
compute cost, untuned rivals and the held-back failures, are part of the evidence.

## Why the architecture, not the repository

BIB-3 is defined by its principles and its mechanisms (`docs/ARCHITECTURE.md`), not by this code. The
same architecture can be built in another language, at another scale, with spiking neurons, or on
neuromorphic hardware, and should be. This repository is the reference implementation: it is what the
measurements in `reports/` were taken from, so that any re-implementation has something exact to be
compared against.
