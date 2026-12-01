# The BIB-3 Architecture

BIB-3 is a brain architecture, not a program. This document specifies it independently of any
language or library, so that it can be built again elsewhere: in another language, on neuromorphic
hardware, or at a different scale. The Python package `bib3/` in this repository is one reference
implementation; where this document and the code disagree on intent, this document describes what
the architecture is meant to be, and the code is the measured instance.

## 1. Commitments

Every part of a BIB-3 brain obeys four principles of Organismic AI (see `docs/CHARTER.md`):

1. **Closed-loop allostasis.** Motivation comes from inside: from drives on the body's own state,
   from the surprise of its own predictions, and from reward when the world gives any.
2. **Continuous time.** The brain is one stream of ticks. It is never told that an episode begins;
   at most it is told that what comes next does not follow from what came before (a *pause*).
3. **Local, online plasticity.** Every weight change is computed from quantities available at that
   synapse: the activity of its two neurons and a broadcast neuromodulator. No quantity is carried
   backwards through the forward weights. Nothing is pretrained and nothing is frozen.
4. **Sleep consolidation.** Learning also happens offline, in sleep that the brain enters on its own,
   by reliving remembered moments.

And two of its own:

- **Task-blindness.** The brain receives anonymous vectors of numbers and returns actions. It
  contains no knowledge of any world, and no code outside it may add any.
- **One brain, any body.** The same architecture, with the same settings, is used for every world.

## 2. The socket

A body is described by two specifications:

- **Nerves:** a number of input channels, a kind (`real` or `categorical`), and optionally how many
  trailing channels report the body's own state (*interoception*).
- **Muscles:** a number of outputs and a kind (`discrete`: choose one of n, or `continuous`: a vector
  in [-1, 1]).

The brain's whole interface is `tick(senses, reward, learn, pause, final) -> action`. Nothing else
passes between world and brain.

**Sensory adaptation.** Real-valued senses are standardised by a running mean and variance learned
from the stream itself, and clipped. Remembered moments keep the raw senses and are standardised
again whenever they are relived, so old and new memories are seen on today's scale.

**Felt commands.** The body also senses exactly the last *k* commands it sent (k = 4 in the reference
build), placed ahead of the world's senses and cleared at each pause. A push can land several ticks
after it is sent; this is the only record of it. Symbol streams, which do not act, feel nothing.

## 3. Components

Each component is specified by what it computes and how it learns. Names follow the brain regions
they were modelled on; they are kept only because they earned their place in measured results.

### 3.1 Predictive cortex (the learning substrate)

A deep residual network of rate neurons: each layer adds what it computes to the stream from below,
with a leaky rectifier and per-layer normalisation, so depth does not wash out the signal.

**Credit without backprop.** Errors travel down through a *separate* set of feedback weights, never
through the forward weights. A synapse's eligibility is `post-synaptic error × pre-synaptic rate`.
Feedback weights start random and learn locally in two ways (after Akrout et al. 2019): they change
by the same amount as their forward partner, since they see the same two neurons; and in a brief
burst of noise each tick they learn from how their own two neurons fire together (a weight mirror,
renewed at a rate inversely proportional to layer width). Feedback thus comes to resemble the forward
weights without either reading the other. Credit is an estimate that improves with experience, not
backprop's exact gradient.

**Gain control.** Each neuron keeps a running estimate of the usual size of its teaching signal and
of each input's firing, and divides by it (saturating at ten times the usual size). This lets one
learning rate serve any world. It is kept per neuron, not per synapse: a synapse stores nothing but
its weight. It is not an optimiser.

A shared core can be grown once and joined by several bodies; each body adds its own input and output
ends.

### 3.2 Working memory

A fixed recurrent pool of neurons whose time constants range from following the present to holding on
for about fifty ticks. It needs no learning and is never cleared. Every pathway reads it beside the
senses.

### 3.3 Forecast

A cortex that predicts the next sensed vector from a short window of recent inputs and working memory:
categorical senses as a probability per symbol, real senses as values. The next input is its own
teacher. Its error is also the brain's measure of novelty (as a z-score against its recent history).

### 3.4 Basal ganglia: actor and critic

A three-factor rule. Each tick, the critic estimates how good the moment is, and dopamine is the
temporal-difference error:
`dopamine = felt + γ · value(next) − value(now)`. Synapses that took part in the last choice carry
fading eligibility traces; dopamine turns them into weight changes, with steps bounded so one surprise
cannot overshoot its target. The actor pathway proposes action preferences; while dopamine fires it
also leaks back towards indifference on the action just taken, which keeps preferences self-limiting.

`felt` is the sum of the world's reward (scaled by the running spread of returns), the drives' relief
(3.10), and a curiosity bonus from novelty that fades with age.

### 3.5 Hippocampus

One-shot memory recalled by similarity, after modern Hopfield networks: each moment is written in a
single Hebbian step as a key (what was happening) and a value (what was learned there); the present
cues the closest keys, which compete. Two spans: a recent store for the episode being lived and a
lasting store for everything lived while learning. Recall reports both what is remembered and how
familiar the moment is. The lasting store also keeps each whole moment for replay in sleep. Recalled
lessons speak to action as a *habit*.

### 3.6 Striatum: the worth of actions, learned in sleep

A cortex with one output per open action, estimating what each action is worth from here. It learns
only in sleep, from batches of remembered moments: the target is the reward felt then plus the
discounted worth of what came next, as judged by a frozen copy of itself taken when it fell asleep
(the judge holds still all night), with the best next action chosen by its own current synapses.
Its synapses learn at two speeds (after Benna & Fusi 2016): quick ones change with every batch, and
settled ones slowly follow; waking life hears only the settled ones. It does not hear the felt
commands: what an action is worth depends on where the body is, not on what it just did.

### 3.7 Cerebellum and imagination

The cerebellum is a forward model: from the senses and a copy of the motor command it predicts how
the senses will change, what reward that brings and whether it ends the stretch of life. Its only
teacher is what really happens, so it learns from every tick, rehearsing a few remembered moments each
tick. Its trust is how much better it predicts than assuming nothing changes.

Imagination uses it to plan: for a list of actions, a few choices ahead, scored by the critic; for
continuous bodies, whole courses of movement rehearsed in parallel (model-predictive path integral).
Its result only leans on what the cortex already wants, never replaces it.

### 3.8 Standing: who gets heard

Several voices advise action: the actor and habit, the striatum's worth, and imagination. A voice
other than the actor is heard only as far as dopamine has borne it out. Each time the body acts, the
voice has already promised how much better or worse that action was than the others; dopamine then
says how it really went. Its *skill* is the real surprise per unit promised, between none and all,
tracked with a slow running average. The striatum speaks at `say × skill × (worth − mean worth)`, and
imagination at `foresight × skill × trust × lean`. A voice that promises at random is not heard.

### 3.9 Choosing

The voices' preferences are summed into one output. While learning, a discrete action is sampled from
its softmax; otherwise the brain takes the largest. Continuous bodies send the output, saturating like a
muscle. The command sent is recorded for the felt-commands sense.

### 3.10 Drives (allostasis)

Where a body marks trailing channels as its own state, drive is the squared distance of each from its
setpoint, and a fall in drive is felt as reward, whether or not the world pays any. A learned sense of
life left can add a will to live; it is off by default (it cost performance where the body has no
state).

### 3.11 Sleep

The brain sleeps on its own at the next pause after a set number of waking ticks (2,000 in the
reference build), or wherever it is after twice that. A sleep has two parts:

1. **Dreams.** Remembered moments are lived again through the actor and critic with today's judgement,
   optionally threading backwards through the moments that led to each, as far as this self would
   still have acted that way. Each lesson is rewritten as it is now understood.
2. **The striatum's night** (3.6), as many batches as the waking span calls for.

### 3.12 Lasting

Everything a brain has become, from synapses and memories to its age and its sources of chance, can be
saved and woken. A brain lives one continuous life across saves.

## 4. One tick, in order

1. Prefix the senses with the felt commands (non-symbolic bodies).
2. Feel: world reward + drives' relief (+ the will to live, if enabled).
3. If this is a pause or the final moment: learn from the last moment, rest, and sleep if due. Stop.
4. Adapt the senses to their running scale; update working memory; measure novelty; let the forecast
   learn.
5. Learn from the last moment: dopamine, the actor and critic, each voice's standing, and store the
   moment in the hippocampus. Let the cerebellum learn. Sleep here if long overdue.
6. Intend: actor + habit + striatum's worth, then imagination's lean.
7. Choose, record the command sent, and note each voice's promise for the action chosen.

## 5. Settings

The reference build uses one set of values for every world: cortex hidden layers (128, 128); forecast
window of 4; habit strength 3; sleep after 2,000 waking ticks with 1,000 dreams; foresight 10; striatum
say 10 with 32 relived moments per moment lived; felt commands 4. Every value is in a frozen
configuration object, and every part has a lesion setting that switches it off, so each can be tested
for what it contributes.

## 6. What a faithful re-implementation must keep

- No backwards pass through forward weights, no stored optimiser state per synapse, no pretraining.
- No knowledge of any world inside the brain, and no adapters or features outside it.
- One configuration for every world.
- The test discipline of section 4 of `docs/EVALUATION.md`: held-out seeds, rules set before runs,
  held-back worlds.

Anything else, including the sizes, the neuron model, spiking versus rate coding, or the exact form of
the feedback learning, may change, as long as it is measured.
