# The BIB-3 Architecture

BIB-3 is a brain architecture, in the sense that the Transformer or the ResNet is an architecture: a
set of components, each defined by its equations, and a way of joining them. It is not a program and
not one set of numbers. Anyone may implement it in their own way, in another language, at another
size or in hardware, and the result is still a BIB-3.

This document defines it the way architectures are usually defined: one overview figure, each
component as equations over named hyperparameters, the order of operations as algorithms, a
comparison with backpropagation networks, and a table of models. Every equation was checked against
the reference implementation, `bib3/`.

## 1. Overview

A BIB-3 brain is built from one learning block, the **local-credit cortex** (§3). Several
**pathways** are made of it, and they are joined by **dopamine** (§4), **memory** (§5),
**standing** (§6) and **sleep** (§7). The brain meets a world only through a **socket**: at each
moment, senses and a reward go in and one action comes out.

```mermaid
flowchart LR
  W["World / body<br/>senses x, reward r,<br/>pause, learn"] --> S["Socket<br/>adapt senses,<br/>+ felt commands"]
  S --> WM["Working memory<br/>(fixed pool)"]
  S --> F["Forecast<br/>(cortex)"]
  F -- "surprise z" --> FE["Felt<br/>reward + drives + curiosity"]
  S --> A["Actor<br/>(cortex)"]
  S --> C["Critic<br/>(cortex)"]
  WM --> A & C & F
  FE --> DA(("Dopamine δ"))
  C --> DA
  DA --> A & C
  DA --> H["Hippocampus<br/>one-shot lessons"]
  DA --> ST["Standing<br/>(skill per voice)"]
  H -- "habit" --> I["Intention<br/>sum of voices"]
  A --> I
  Q["Striatum<br/>worth of actions"] -- "× skill" --> I
  IM["Imagination<br/>(cerebellum)"] -- "× skill × trust" --> I
  ST -.-> Q & IM
  I --> CH["Choose"] --> W
  H == "relived in sleep" ==> SL["Sleep<br/>dreams + striatum's night"]
  SL ==> A & C & Q & H
```
*Figure 1: BIB-3. Solid arrows run every moment; double arrows run only in sleep.*

**Architecture, model, implementation.**

| Level | What it is | Examples |
|---|---|---|
| Architecture | the components and equations in this document | BIB-3 |
| Model | the architecture given a body, a choice of components and values for its hyperparameters | BIB-3 Base (the model measured in the paper) |
| Implementation | code or hardware that runs a model | `bib3/` (Python and NumPy, the reference) |

Results are always reported for a model on an implementation, for example "BIB-3 Base, reference
implementation".

## 2. Notation

| Symbol | Meaning | BIB-3 Base |
|---|---|---|
| L, d | cortex hidden layers; width of each (all equal) | 2, 128 |
| x_t, r_t, a_t | senses, reward and action at moment t | |
| k | commands felt as a sense | 4 |
| d_m, ρ_max | working memory width; its longest hold | 256, 0.98 |
| γ, λ | discount; trace decay | 0.99, 0.8 |
| κ_a, κ_c | caution of actor and critic (bounds the step) | 3, 2 |
| ℓ | actor's leak towards indifference | 0.5 |
| τ | settling: moments for the core's plasticity to halve | 20,000 |
| c | curiosity at birth | 0.03 |
| d_k, β, f, R | key size; recall sharpness; familiarity certainty; rivals | 64, 30, 20, 32 |
| N_H | lasting memories kept | 131,072 |
| h | habit strength | 3 |
| T_s, N_d | waking moments before sleep; dreams per sleep | 2,000, 1,000 |
| σ, ρ_s, B, n_r | striatum's say; settling per batch; batch; replays per moment lived | 10, 0.005, 32, 32 |
| ψ, D | imagination's say; actions looked ahead | 10, 3 |
| ρ_v | how slowly standing follows its record | 0.999 (striatum 0.9995) |

All values are in one frozen configuration object, `BrainConfig` in `bib3/brain.py`, which is used
unchanged for every world.

## 3. The local-credit cortex

Every pathway (actor, critic, forecast, striatum, cerebellum) is an instance of this one block, with
its own inputs and outputs.

### 3.1 Forward

A residual stream of rate neurons. Input x, and an optional side input m (working memory) that
reaches only the output layer:

```
h_0 = x
h_1 = φ(W_1 h_0 + b_1)
h_l = h_{l-1} + L^(-1/2) · φ(W_l h_{l-1} + b_l)        l = 2 … L          (1)
y   = W_o [h_L ; m] + b_o
```

φ normalises across the layer, then applies a leaky threshold:

```
φ(a) = LeakyReLU_0.01( (a − mean(a)) / sqrt(var(a) + ε) )                  (2)
```

### 3.2 Credit without backpropagation

Given a signal s at the output (the direction the output should move), error descends through
**feedback weights B_l, separate from the forward weights W_l**:

```
u_L = B_L s
e_l = J_l(a_l)ᵀ · (g_l u_l),    g_l = L^(-1/2) for l ≥ 2,  g_1 = 1         (3)
u_{l-1} = u_l + B_{l-1} e_l       for l = L, …, 2
```

B_l carries error from layer l+1 down to layer l: it is the feedback partner of W_{l+1}, so B_L
partners the output weights W_o (W_{L+1}). This is the indexing used in (5) and in the reference
implementation (`feedback[i]` pairs with `weights[i+1]`). J_l is the Jacobian of φ at layer l. It needs only that layer's own activity, since its mean and
projection terms stay inside the layer. Each synapse's credit (its *tag*) is local:

```
T_l = e_l · h_{l-1}ᵀ          (post-synaptic error × pre-synaptic rate)    (4)
```

### 3.3 Learning in the feedback weights

Feedback weights start random and learn by two local rules (after Akrout et al. 2019):

```
ΔB_l = (ΔW_{l+1})ᵀ                             every change of the forward partner        (5a)
B_l ← (1 − q) B_l + (q / n) · ξᵀ (W_{l+1} ξ)   every n = 16 moments, noise ξ ~ N(0, I)    (5b)
q = 1 − (1 − max(μ / d, 1 / (t + 300)))^n,   μ = 0.384
```

B thus comes to agree with Wᵀ without either reading the other.

### 3.4 Gain control

Pathways that learn from batches (the striatum, and wide pathways that gather moments) divide each
neuron's teaching signal and each input by its own running scale:

```
P ← P + 0.001 (z² − P),     P̂ = P / (1 − 0.999^t),     ẑ = clip( z / (sqrt(P̂) + ε), −10, 10 )     (6)
```

P̂ is P corrected for the start of life (t counts the batches this neuron has met), and ε = 1e-8. The
scale is kept per neuron, not per synapse; a synapse stores nothing but its weight. This is a local,
per-neuron step normaliser, close in spirit to the factored second-moment estimates of Adafactor
(Shazeer and Stern 2018) or RMS normalisation, rather than per-weight optimiser state. Online pathways
are held steady by the bounded step (8c) instead.

## 4. Learning from dopamine

### 4.1 What is felt

```
felt_t = r_t / σ_R  +  10 · (drive_{t-1} − drive_t)  +  c · z_t / (1 + t/τ)        (7)
drive = Σ_i (1 − clip(v_i, 0, 1))²     over the channels v the body marks as its own state
z_t = clip( (miss_t − mean) / std, −3, 3 )     the forecast's surprise against its own history
```

σ_R is the running spread of the discounted return.

### 4.2 Dopamine, traces and the bounded step

The critic V and the actor y are cortices (§3) that read [x ; m]:

```
δ_t = felt_t + γ · V(x_t) − V(x_{t-1})        (γ·V = 0 if the moment was final)     (8a)
E ← γλ · E + T                                eligibility trace of each synapse     (8b)
η = 1 / max( κ · max(|δ| + |c_leak|, 1) · ‖E‖₁ , 1 )   bounded step (Elsayed et al. 2024)   (8c)
η_l = η / (1 + t/τ)                           every layer but the last settles      (8d)
ΔW = η_l · (δ E + c_leak T)                                                         (8e)
```

The critic's output signal is s = 1. The actor's is s = onehot(a) − π(y) for discrete actions, with
π = softmax. Its leak, c_leak = −ℓ · min(|δ|, 1) · y_a, draws the action just taken back towards
indifference while dopamine fires. Synapses also fade slightly with each step while learning is
active. Traces clear at each pause.

## 5. Memory

### 5.1 Working memory

A fixed recurrent pool, never trained and never cleared:

```
s_t = ρ ⊙ s_{t-1} + (1 − ρ) ⊙ tanh(U x_t + R s_{t-1}),   ρ_i evenly from 0 to ρ_max    (9)
m_t = sqrt((1 + ρ)/(1 − ρ)) ⊙ s_t
```

### 5.2 Hippocampus

One-shot memory recalled by similarity (after modern Hopfield networks). A moment's cue c is keyed by
a fixed random projection P:

```
k = Pc / ‖Pc‖          write (k, v) in one step; the oldest give way after N_H      (10)
recall(c):  among the R best matches μ_i = k_i · k,
            w = softmax(β (μ − max μ)),   v̂ = Σ w_i v_i,   familiarity = exp(−f (1 − max μ))
```

The brain keeps two kinds of store. The **forecast's** stores hold what came next after each recent
span of senses. The **lessons** hold what dopamine taught at each moment:

```
v_t = δ_t · s_t^actor           (a lesson is dopamine × the credit of the action taken)   (11)
habit(x) = v̂ · agreement · familiarity,    agreement = ‖Σ w_i v_i‖ / Σ w_i ‖v_i‖
```

The lessons store also keeps each whole moment, for sleep (§7).

### 5.3 Forecast

A cortex (§3) that predicts the next senses from a short window of recent senses, m, and its own
recall. The next input is its teacher: s = x_{t+1} − ŷ (as probabilities for categorical senses). Its
miss is the surprise behind curiosity in (7).

## 6. Standing: who gets heard

Several voices advise action. A voice whose advice is not itself made of dopamine is heard only as far
as dopamine has borne it out. When the body takes action a, voice j has promised
p_j = A_j · (onehot(a) − π(y)), and dopamine then says how it went:

```
K_j ← ρ_v K_j + (1 − ρ_v) p_j δ,    S_j ← ρ_v S_j + (1 − ρ_v) p_j²,
skill_j = clip(K_j / S_j, 0, 1)                                                   (12)
```

The brain's intention is the sum of its voices:

```
y = actor(x, m) + h · habit(x) + σ · skill_Q · (Q(x) − mean Q(x)) + ψ · skill_I · trust · lean(x)   (13)
```

Habit needs no standing, since by (11) its lessons are made of dopamine already. The striatum's worth
Q (§7.2) and imagination's lean must earn theirs. A voice that promises at random has skill 0 and is
not heard. While learning, the action is sampled from π(y); otherwise the largest is taken.
Continuous bodies send tanh(y).

Imagination uses the **cerebellum**, a cortex that predicts from [x ; command] how the senses will
change, what reward follows and whether the stretch of life ends. Its only teacher is what really
happens, and its *trust* is how much better it predicts than assuming nothing changes. Imagination
looks D actions ahead (or rehearses whole courses of movement, for continuous bodies), scores the
outcomes with the critic, and leans on what the actor already wants.

## 7. Sleep

The brain sleeps by itself at the first pause after T_s waking moments, or wherever it is after 2T_s.
A sleep has two parts.

### 7.1 Dreams

```
Algorithm 1  Dreams
for N_d dreams:
    choose a lasting memory, recent ones most often (age ∝ u², u ~ U(0, 1))
    relive it with today's critic:  δ' = felt_then + γ · (V(x_next) + λ · carried) − V(x)
    kinship κ = exp( min( log π_now(a|x) − log π_then(a|x), 0 ) )
    the critic learns from δ';  the actor learns from κ · δ'          (8b–8e; no trace is kept)
    rewrite the lesson as it is now understood:  v ← κ · δ' · s^actor
    optionally step back to the moment before, carrying κ · δ'
```

### 7.2 The striatum's night

The striatum is a cortex with one output per action, Q(x, ·). It learns only in sleep:

```
Algorithm 2  The striatum's night
judge ← a copy of Q, frozen for the night
for n_r · (waking moments) / B batches:
    draw B remembered moments (x, a, felt, x') from the lasting store
    target  y = felt + γ · Q_judge(x', argmax_a' Q(x', a'))     (no future after a final moment)
    signal  s_a = clip(y − Q(x, a), −1, 1) at the action taken; 0 elsewhere
    learn the batch, with gain control (6)
    settled ← settled + ρ_s · (quick − settled)          waking hears only the settled synapses
```

The striatum does not hear the felt commands: what an action is worth depends on where the body is,
not on what it just did. Remembered senses are stored raw and adapted to the senses' current scale
whenever they are relived.

## 8. One moment

```
Algorithm 3  tick(x, r, pause, learn)
1  x ← [last k commands ; x];   felt ← r + drive relief                 (7)
2  if pause: learn from the last moment, clear traces; sleep if due (§7); return
3  x ← adapt(x)        running mean and variance, updated only while learning
4  m ← working memory (9);  z ← the forecast's surprise;  the forecast learns (§5.3)
5  if learn:  δ (8a); actor and critic learn (8b–8e); each voice's standing (12);
              store the lesson (11); the cerebellum learns
6  y ← intention (13);   a ← choose(y);   record a for the felt commands
7  return a
```

The socket is a contract, not a function signature. At each moment the brain receives a vector of
senses, a reward (possibly none) and two flags, *pause* (what comes next does not follow from this)
and *learn*. It returns one action. Senses are declared only by size and kind (real or categorical),
and by which trailing channels, if any, are the body's own state. Actions are declared only by count
and kind (discrete, or continuous in [−1, 1]). Episodes are never announced.

## 9. Why this design

| | Backprop network (e.g. Transformer, DQN) | BIB-3 |
|---|---|---|
| Credit path | exact gradient through Wᵀ (weight transport) | separate feedback B, learned locally (3, 5) |
| State per synapse | optimiser moments (Adam keeps 2 per weight) | weight and eligibility trace only |
| When it learns | in a separate training phase | at every moment of life, and in sleep |
| One-shot use of an event | no: many gradient steps, or a context window | yes: lessons and recall (10, 11) |
| What drives learning | an external loss | what is felt: reward, drives, curiosity (7) |
| Who decides action | one network | voices weighed by standing earned from dopamine (12, 13) |
| Offline consolidation | a replay buffer, if one is added | sleep: dreams, and a judge frozen for the night (§7) |
| Task knowledge | task-specific heads, losses and features | none: one socket, anonymous numbers |

## 10. Models

Unlisted values equal BIB-3 Base, as in the Transformer paper's table of variations.

| Model | Body | L × d | Used in |
|---|---|---|---|
| **BIB-3 Base** | any, through the socket | 2 × 128 | every result in the paper |
| Cortex depth study | text; the cortex (§3) alone | L = 1, 2, 4, 8 (`lab/scaling.py`) | the depth study: local rule against backprop on the same network |

## 11. What makes a system BIB-3

As with other architectures, a system is named for its defining mechanisms, not for every detail of
the first model. A decoder-only GPT is still a Transformer; a ResNet with a different block is still
a ResNet.

**Defining mechanisms.** A system is a BIB-3 if it has all of these:
1. **Local credit:** a residual stream whose error descends through separate feedback weights that
   learn by local rules (3–5). There is no backward pass through the forward weights.
2. **Dopamine:** a reward-prediction error that turns eligibility traces into learning (8a, 8b, 8e).
   It may be given per moment or per stretch of action.
3. **One-shot memory:** recall by similarity with competition (10), whose voice is either made of
   dopamine (11) or heard through standing.
4. **Standing:** every voice not made of dopamine is weighed by its record with dopamine (12).
5. **Sleep:** the brain sleeps by itself and relives remembered moments, and something learns from
   them that does not learn the same way awake (§7).

And it keeps these boundaries:
- no optimiser statistics in any synapse (a synapse may keep its own traces, and fast and settled
  parts);
- no pretrained weights;
- no knowledge of any world inside the brain, and no adapters or features outside it;
- it learns throughout its life. A saved copy may be tested or served without freezing the brain.

**Model choices.** Everything else can be chosen per model and is still BIB-3, though each choice must
be measured: every value in §2; the number and width of layers; rate or spiking neurons; the exact
local rule for B; the memory's data structure; what learns in sleep; the bounded step (8c); curiosity
and drives (7); the striatum; imagination and the cerebellum; felt commands; the context store for
symbol streams; a shared core grown by several bodies at once; numeric precision; hardware.

Every component of the reference implementation has a lesion setting that switches it off, so each
can be tested for what it adds to a model.

## 12. Principles

BIB-3 implements the four principles of Organismic AI (`docs/CHARTER.md`): closed-loop allostasis
(drives and curiosity in (7)), continuous time (one stream of moments, Algorithm 3), local online
plasticity (§3–4), and sleep consolidation (§7). It adds two of its own: task-blindness (the socket)
and one brain for every body (one configuration, and a core that several bodies can share).
