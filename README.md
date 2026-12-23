# BIB-3

**A brain architecture for Organismic AI: one task-blind architecture whose models learn any kind of
world through local plasticity alone, with no backpropagation.**

BIB-3 is the third Biologically Inspired Brain (BIB) architecture from UnikAI Lab. One model of it,
with one configuration and no knowledge of any task, learns games, continuous control, a market, classification and language
through the same system, and every synapse learns only from what its own two neurons did and a
broadcast neuromodulator.

**BIB-3 is an architecture, the way the Transformer is.** It is a set of components, each defined by
its equations, and a way of joining them: one learning block (a residual cortex whose errors travel
through separate, locally learned feedback), joined by dopamine, one-shot memory, standing and sleep.
Anyone can implement it their own way, in another language, at another size or in hardware, and it is
still a BIB-3. The full definition is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

| Level | What it is | Here |
|---|---|---|
| Architecture | the components and their equations | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Model | the architecture with a body, chosen components and hyperparameter values | **BIB-3 Base**, the model behind every result below |
| Implementation | code or hardware that runs a model | `bib3/`, the reference implementation (Python and NumPy) |

## The breakthrough for Organismic AI

Organismic AI (OAI) is UnikAI Lab's paradigm for general intelligence: a living, self-preserving
system that acts from internal drives, runs in continuous time, learns throughout its life by local
plasticity, and consolidates in sleep. **BIB-3 is the first brain architecture to make OAI work.**

Every earlier BIB generation fell short of the paradigm. The lab's own post-mortem found that their
cortices were frozen random weights or their output never reached action. Their demonstrations
leaned on help from outside the architecture: external networks, hand-made features, hidden backprop or
hard-coded replies. BIB-3 was rebuilt from the charter up, and in it all four principles are real
and carry the results:

- **One task-blind brain architecture, many kinds of world.** The same model, unchanged, runs in fifteen worlds:
  seven games, three control tasks, a bandit, a market, classification, a survival world and
  Shakespeare text. Fourteen are scored (chess measures nothing yet). On three seeds it reaches at
  least 80% of the best specialist's level in 13 of the 14, and is level with or above the best
  specialist in seven, though several of those margins are within seed noise and one (Survival) is
  not a like-for-like comparison.
- **No backpropagation anywhere.** Every layer learns by local rules. A static scan of the code and a
  behavioural test of the feedback pathway guard against backprop entering the architecture.
- **Drives alone are enough.** In a held-back world it had never seen, with no external reward, the
  drive it feels on a body channel the world declares brought the body to perfect play on every seed.
- **Sleep does real work.** What each action is worth is learned only in sleep, by reliving memories.

This moves OAI from a proposal to a demonstrated paradigm.

## Why it matters for bio-inspired, backprop-free AI

A central open question in biologically inspired AI is whether learning without backprop, using only
local plasticity, can produce capable, general behaviour beyond supervised benchmarks. Most
backprop-free work studies one setting at a time: image classification for local learning rules, or a
single control task for three-factor reinforcement learning. BIB-3 offers evidence on the broader
question, for the field to examine and test:

1. **Breadth.** To our knowledge, few backprop-free systems have been evaluated on as wide a range as
   this: games, continuous control, prediction of text and series, classification and memory tasks,
   all with one model and one configuration.
2. **Competitiveness.** Against standard backprop specialists given the same environment steps (not the
   same compute), it matches DQN and PPO in most worlds and is ahead of both on every seed in Bandit and
   Freeway. With three seeds, most other margins are within noise (per-seed results in
   [docs/BENCHMARK.md](docs/BENCHMARK.md#head-to-head)).
3. **Depth without backprop.** Its local learning rule, with learned feedback, performs on par with
   backprop on the same network at depths 1 to 8 on text. This is what learned feedback of this family
   (Kolen-Pollack and weight mirrors) is expected to do, since it pulls the feedback towards the
   transpose of the forward weights; the result shows it holds in this setting.
4. **A whole brain architecture of local mechanisms working together.** These include:
   - a three-factor actor-critic;
   - action values learned only in sleep, with per-neuron gain control (a local step normaliser,
     close to Adafactor's) in place of per-synapse optimiser state;
   - one-shot hippocampal memory;
   - a learned forward model used for planning;
   - a rule that weighs each part's advice by how well dopamine has borne it out.
5. **Evidence that internal drives can stand in for reward.**
6. **A checkable record.** Rules were set before each test, benchmark seeds were never used to tune the
   model, worlds were held back, and every failed trial is published. The benchmark was run twice on
   the same seeds, before and after a later change to the implementation, and both runs are published.

Its limits are part of that evidence. The scale is small, it uses far more compute than the
specialists, the rivals were not tuned, three seeds leave most margins within noise, and it failed four
of six held-back worlds. In a continual-learning test through one body, it keeps old MNIST tasks only
when it stores nearly every example; with 200 per task it forgets far more than backprop replay. Through five MinAtar games in sequence it
keeps a late game that DQN loses, but earlier games stop it learning Freeway, which it plays well alone
([reports/continual.md](reports/continual.md)). All of this is set
out in [docs/OAI_AND_BIB-3.md](docs/OAI_AND_BIB-3.md) and the
[research note](papers/BIB-3_one_brain_many_worlds.md).

## Benchmark: one model against the specialists

One BIB-3 model, BIB-3 Base (one configuration, no task logic, no backprop), against standard specialists, each
trained afresh on each world with its usual recipe and the same environment steps. Mean final score on
held-out episodes over seeds 0-2; higher is better except text (bits per character). **Bold** is the best
agent in each world.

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

- BIB-3 is the only agent that ran on every world; each rival is a specialist for one kind.
- **Against DQN and PPO:** it matches them in most worlds and is ahead of both on every seed in Bandit
  and Freeway. With three seeds, most other gaps are within noise; seed-by-seed results are in
  [docs/BENCHMARK.md](docs/BENCHMARK.md#head-to-head).
- **Survival is not like for like:** the world pays no external reward, so the plain DQN and PPO here got
  no reward, while BIB-3 feels its own drive. It is left out of the head-to-head counts.
- **Behind:** the GRU and transformer on text, and SAC on Pendulum. On text, measured from the n-gram
  lookup to the GRU instead of from random guessing, BIB-3 covers about 43% of the gap.
- **Share of the best specialist** (random play 0, best rival 1): at least 0.8 in 13 of 14 scored worlds, with a mean of 1.08. The lowest is Seaquest at 0.69, where development seeds with more final games give about 1.19.
- **Chess:** every learner here, rivals included, played worse than random moves, most likely because
  the world penalises a repeated illegal pick on every move. It is not scored until that is fixed.
- **Seeds:** the benchmark was first run on seeds 0-2 with commit `0d4668d`; after a later change to the
  implementation it was run again on the same seeds for the table above. Both runs are published.

All agents get the same data, not the same compute: in these logs BIB-3 takes about 12 to 43 times DQN's
wall time per run. The rivals run standard CleanRL-style recipes, not tuned per world, see raw
observations while BIB-3 normalises its senses, and in the MinAtar games get about 2% of their usual
training budget. Details, caveats and raw runs: [docs/BENCHMARK.md](docs/BENCHMARK.md).

**Held-back worlds**, never seen during development and opened once, with the earlier commit `0d4668d`:
regulate 1.00 (no external reward; the only signal is the drive on a body channel the world declares),
duel 0.87, lattice 0.69, switchboard 0.58, lagged 0.09, ledger -0.03. Two of six passed at first contact
([docs/EVALUATION.md](docs/EVALUATION.md)).

## Documentation

| Read | For |
|---|---|
| [docs/OAI_AND_BIB-3.md](docs/OAI_AND_BIB-3.md) | What OAI is, what BIB-3 shows for it, and where it sits among backprop-free, bio-inspired approaches |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | **The architecture, defined**: every component as equations, the order of operations, and what makes a system BIB-3 |
| [docs/BENCHMARK.md](docs/BENCHMARK.md) | **The full benchmark: BIB-3 against every rival in every world** |
| [docs/EVALUATION.md](docs/EVALUATION.md) | How it is tested, the held-back worlds, and how to reproduce |
| [papers/arxiv/main.pdf](papers/arxiv/main.pdf) | **The paper** (arXiv format; source in `papers/arxiv/`) |
| [papers/BIB-3_one_brain_many_worlds.md](papers/BIB-3_one_brain_many_worlds.md) | The research note: results scored against the charter, including what is not yet met |
| [docs/CHARTER.md](docs/CHARTER.md) | The BIB charter every design decision is checked against |

## The four principles

BIB-3 is built on the four principles of Organismic AI, and treats them as a boundary no score
justifies crossing:

1. **Closed-loop allostasis.** It acts from inside: from drives on its own body's state, from the
   surprise of its own predictions, and from reward when the world gives any. In a held-back world with
   no external reward, its drives alone produced perfect play.
2. **Continuous time.** It lives one stream of moments and is never told when an episode begins.
3. **Local, online plasticity.** Each change is pre-synaptic activity × post-synaptic error ×
   neuromodulator, for its whole life. Errors travel through separate feedback synapses that learn to
   mirror the forward ones; nothing is carried back through the forward weights. A static scan of the
   implementation's code and a behavioural test of the feedback pathway guard against backprop entering it.
4. **Sleep consolidation.** It sleeps on its own and relives remembered moments. What each action is
   worth is learned only in sleep.

## What it is made of

**Defining mechanisms**, the ones that make a system BIB-3:
1. **Local credit:** a residual cortex whose error descends through separate feedback weights that learn
   by local rules. There is no weight transport and no backward pass.
2. **Dopamine:** a reward-prediction error that turns each synapse's eligibility trace into learning.
3. **One-shot memory:** a hippocampus that writes a moment in one step and recalls it by similarity.
4. **Standing:** a voice that advises action is heard only as far as dopamine has borne it out.
5. **Sleep:** the brain sleeps by itself and relives remembered moments.

**BIB-3 Base also uses** working memory, a forecast of every sense whose surprise drives curiosity,
drives, a bounded step, a striatum that learns the worth of actions only in sleep, a cerebellum used by
imagination to plan, and a felt sense of the commands it last sent. These are model choices: a BIB-3 may
leave them out or build them differently.

## Use the reference implementation

The reference implementation needs only NumPy (Python 3.12+).

```bash
pip install -e .            # the reference implementation
pip install -e ".[arena]"   # plus the test worlds and rivals (PyTorch, Gymnasium, MinAtar, python-chess)
```

```python
from bib3.easy import Symbols, Series, Agent

reader = Symbols("abcdefghijklmnopqrstuvwxyz .")  # any alphabet, or a list of tokens
reader.read("the cat sat on the mat. ")          # it learns as it reads, one symbol at a time
reader.odds()                                     # {symbol: chance} for what comes next
reader.write(40, start="the ")                    # it carries on in its own words

series = Series(3)                                # a stream of vectors of three real values
series.learn([0.1, 2.0, -1.0])
series.next()                                     # what it expects to see next

agent = Agent(senses=4, actions=2)                # or continuous=True for a vector of actions
action = agent.act(observation, reward)           # every moment, with the reward the last action earned
agent.end(observation, reward, final=True)        # when an episode ends, if it ever does
```

There are no epochs, batches or training loops: the brain learns from each moment as it lives it, and
sleeps on its own. Pass `learn=False` to use it without changing it. Several bodies made from one
`Mind()` share one cortical core. Every body has `save(path)` and `load(path)`.

```bash
python examples/read_text.py arena/data/tinyshakespeare.txt 200000
python examples/forecast_series.py
python examples/gym_agent.py CartPole-v1 50000    # needs gymnasium
```

It is slow: counting its sleep, a moment takes about 25-30 ms on narrow senses and about 70 ms on
wide ones such as MinAtar's 400-1,000 numbers, so 100,000 moments take one to two hours.

## Repository layout

| Path | Contents |
|---|---|
| `bib3/` | The reference implementation of the architecture |
| `arena/` | The test bench: worlds, rivals, the benchmark and the held-back worlds |
| `lab/` | Development tools: paired comparisons on development seeds, text scaling studies |
| `tests/` | Unit and behaviour tests, including the no-backprop and task-blindness guardrails |
| `reports/` | Every measurement and trial log (see `reports/README.md`) |
| `docs/`, `papers/` | The architecture, the paradigm, the evaluation and the research note |

```bash
python -m pytest -m "not slow"
```

## Status and limits

BIB-3 does not yet meet the charter's end state. On held-back worlds it failed four of six at first
contact, mostly where an exact quantity must be held over a long span; its benchmark rests on three
seeds that were used for two runs; the quality of text it
generates has not been evaluated; one model learns many worlds in sequence, but little carries from
one to the next; and when many tasks share one body, it keeps them only with a large memory and sleep,
forgetting far more than backprop replay at equal small memory, and earlier games can stop it learning a new one. Its scale is small next to modern machine learning, and it uses far more compute
than the specialists it is compared with. These are the open problems, set out in the research note.

## License and citing

BIB-3 is released under the Apache License 2.0 (`LICENSE`, `NOTICE`). If you use it or build on
the architecture, please cite it as in `CITATION.cff`. The tiny Shakespeare text in `arena/data/` is the public-domain corpus
distributed with Andrej Karpathy's char-rnn.
