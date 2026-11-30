# BIB-3

BIB-3 is one brain that learns any kind of world through the same system, in one
lifetime: games, control, text, memory tasks and planning. It never uses
backprop. Every synapse learns from what its own two neurons did, and the brain
is built on four principles: allostasis, continuous time, local plasticity and
sleep consolidation. It is the next generation of BIB, UnikAI's universal brain
architecture (see `../BIB_CHARTER.md`). Every claim about it must come from an
Arena report in `reports/`.

## Use it on your own data

The brain needs only NumPy.

```bash
pip install -e .            # the brain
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

To give one brain several bodies, make them from one `Mind()`: `mind.symbols(...)`,
`mind.series(...)`, `mind.agent(...)`. They share one cortical core. How much one
body's learning helps another is still small: in a lifetime test through nine worlds
(`reports/phase3_lifetime.jsonl`, an earlier brain) later worlds were learned about as
fast as by fresh brains, a little faster on some, and text and the chain world shared
nothing. Every body has `save(path)` and `load(path)`.

There are no epochs, batches or training loops: the brain learns from each
moment as it lives it, and sleeps on its own. Pass `learn=False` to use it
without changing it. Worked examples:

```bash
python examples/read_text.py arena/data/tinyshakespeare.txt 200000
python examples/forecast_series.py
python examples/gym_agent.py CartPole-v1 50000    # needs gymnasium
```

Two things to know. It is slow: counting its sleep, a moment takes about 25-30 ms
on narrow senses (Acrobot, Pong, the market) and about 70 ms on wide ones such as
MinAtar's 400-1,000 numbers, measured with four runs sharing one machine, so 100,000
moments take one to two hours. And on some
games it still needs more experience than a deep network that replays its past
many times over. See "Where it stands" below.

## How it works

| Part | File | What it does |
|---|---|---|
| Predictive cortex | `bib3/cortex/pc.py` | Deep residual stream. Errors flow down through separate feedback synapses that learn to mirror the forward ones (no weight transport, no backprop). |
| Basal ganglia | `bib3/basal_ganglia.py` | Actor and critic; dopamine gates eligibility traces. |
| Striatum | `bib3/striatum.py` | What each action is worth, learned only in sleep by reliving many remembered moments at once, judged by the self that fell asleep. |
| Standing | `bib3/standing.py` | A voice that advises action (imagination, the striatum) is heard only as far as dopamine has borne out its promises, so one that promises at random is not heard at all. |
| Gain control | `bib3/cortex/gain.py` | Each neuron scales what teaches it by how loud that has lately been, so one learning rate serves any world; the synapse itself keeps nothing but its weight. |
| Forecast | `bib3/forecast.py` | Predicts every sense, symbols as odds and real values as values. |
| Hippocampus | `bib3/hippocampus.py` | One-shot memory recalled by similarity, at several look-back lengths. |
| Working memory | `bib3/memory.py` | Neurons with many time constants hold the recent past. |
| Cerebellum and imagination | `bib3/cerebellum.py`, `bib3/imagination.py` | A forward model learned from experience, used to plan: a few choices ahead, or whole courses of movement when the body moves continuously. |
| Sleep | `bib3/brain.py` | Relives remembered moments offline to consolidate them. |
| Drives | `bib3/drives.py` | Allostasis: reward is felt from body state when there is one. |
| Lasting | `bib3/lasting.py` | Saves and wakes everything the brain has become. |

`tests/test_oai.py` checks that no part of `bib3/` computes backprop's
gradients, and `arena/guardrails.py` keeps the brain package blind to any
particular world.

## The Arena

- `arena/worlds/`: spirals, Pong, survival (no external reward), shifting bandit,
  Shakespeare text, CartPole, Acrobot, Pendulum (continuous movement), the five
  MinAtar games, chess against random moves, and a market stream. `generated.py` makes families of small
  worlds (reflexes, memory, maps, planning, prediction). Every world has train
  and eval splits and scrambled wiring, so nothing can be known in advance.
- `arena/baselines/`: random, lookup / n-gram, kNN episodic memory, DQN and PPO
  (CleanRL-style), SAC for continuous movement, GRU and transformer.
- `arena/benchmark.py`: the brain against the rivals on the general measure. In
  each world random play scores 0 and the best rival 1; the brain must reach 0.8
  everywhere.
- `arena/lifetime.py`: one brain through many worlds in one life, measuring
  forgetting and transfer.

```bash
python -m pytest -m "not slow"
python -m arena.benchmark run --agents bib3 dqn ppo random --seeds 0 1 2 --jobs 4
python -m arena.benchmark report
python -m arena.lifetime --seeds 820 821 822 --scale 0.5
```

## Where it stands

See `reports/stage4.md` for the latest benchmark table and its limits.
The research note `papers/BIB-3_one_brain_many_worlds.md` scores the brain against the BIB
charter, held-back worlds included, and says plainly what is not yet met.
