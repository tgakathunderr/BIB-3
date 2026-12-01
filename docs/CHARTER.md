# BIB Charter: What OAI and BIB Are

This is the shared definition every BIB design decision is checked against.
It follows the published paper at https://www.unikai.in/oai.
When the code or a README disagrees with this file, this file wins.

## Organismic AI (OAI)

OAI is the paradigm: AI built as a living, self-preserving dynamical system instead of a frozen next-token predictor.
The published paper defines four non-negotiable principles:

1. **Closed-loop allostasis.** Behaviour comes from internal drives such as energy, stress, and curiosity, not only from external prompts or rewards.
2. **Continuous time.** The system runs as an ongoing loop advanced by a timestep (Δt). It never stops between inputs.
3. **Local, online plasticity.** Learning happens in real time from local signals (pre × post × neuromodulator), throughout the system's whole life. There is no offline pretraining followed by frozen weights.
4. **Sleep consolidation.** Sleep is an active phase: replay and synaptic homeostasis let new learning happen without catastrophic forgetting.

## BIB (Biologically Inspired Brain)

**Mission:** BIB is meant to be the start of an AGI architecture. It is a complete brain and nervous system, not a text model or a single-skill network. It handles perception, action, memory, language, and planning together, as a human brain does. The long-term aim is that it matches the human brain in breadth: the most general architecture there is, able to work on anything, including complex tasks such as generating text.

BIB is the **architecture**, not a model. It is the brain design that implements OAI.

- A **brain** is one running instance of the BIB architecture, with its own weights, memories, and internal state, learning across its lifetime.
- BIB is **universal**: the same architecture connects to any domain (games, markets, language, robots) through one sensory/motor interface, with no task-specific logic inside or around it.
- The goal is general intelligence as an architectural property: a BIB brain can be trained in any domain and become truly good at it, the way one human brain can master chess, trading, and speech.
- **Superiority means generality.** BIB is not trying to beat each specialist by a small margin in its own benchmark. It is superior by being the most general: it functions well at a comparable level in everything, where each specialist works in only one kind of world. It must still work nicely and be usable everywhere, and never fall off in any domain.
- **Deep, not shallow.** BIB must not be a thin brain. Every mechanism must keep working as depth and size grow, and it must excel at complex tasks.

## The Universal Brain idea

Nature did not build separate algorithms for seeing, walking, talking, or playing games. It built one task-blind engine that sits in darkness, receives raw, anonymous streams of numbers, and works out the laws of whatever reality it is connected to by predicting, acting, and staying alive.

BIB follows the same idea:

- **Task-blind.** The brain is never told what the task is. Light, joint torques, text tokens, and sensor readings all arrive as anonymous numbers to be predicted and kept in balance.
- **One universal socket.** Every domain connects through the same `brain.plug()` interface. The socket passes raw numbers in and actions out, and nothing else.
- **Driven from inside.** Survival needs and the drive to reduce surprise are what push the brain to learn and act.
- **One brain, many worlds.** The same brain instance can be moved from a robot body to a flight simulator to a logic puzzle and learn each one from scratch, without task-specific code, engineered adapters, or backpropagation.

The roles inside the brain follow from this. The thalamus expands whatever numbers arrive, the hippocampus captures key moments in one shot, the prefrontal cortex plans by imagining outcomes, the basal ganglia choose and execute actions, and sleep consolidates what was learned without erasing older skills.

## Generality and capability, within OAI

General capability is the goal; the four OAI principles are the boundary, and no score justifies crossing it. There is no backpropagation in a BIB brain.
Inside that boundary, any mechanism is allowed if it measurably makes BIB brains more capable. Biological names and structures are kept only when they earn their place with results.
A mechanism that would break one of the four principles needs an explicit decision before it is adopted, and that decision is recorded here.

## What counts as progress

A claim about BIB is valid only if it holds under all of these conditions:

- **Held-out evaluation.** The brain is tested on inputs it never trained on.
- **Real environments.** Tasks are real games, markets, and text streams, not a handful of fixed inputs.
- **Honest baselines.** While the architecture is being built, results are measured against random and the best possible score. Once the whole brain exists, results are reported next to a lookup-table baseline and standard backprop models trained on the same data.
- **No task logic outside the brain.** Only the universal socket sits between the world and the brain. There are no heuristics, hints, precomputed features, or injected answers anywhere.

- **Matched budget.** Rival architectures get the same data, steps, and comparable size and compute, trained with their own best standard recipe.
- **Scaling curves.** Comparisons run at several budget sizes, and BIB's curve must keep rising as the budget grows.
- **Held-back worlds.** Generality is tested on reserve worlds nobody looks at during development, opened only at checkpoints.

## The end-state test

Across every world it is plugged into, including held-back worlds it has never seen:

- a BIB brain works well in all of them with no changes, reaching a high share of what the best specialist in each world reaches,
- it handles complex tasks, including generating coherent text, and keeps improving as it grows, and
- one brain instance learns many worlds in sequence, keeps its old skills, and still learns new ones as fast as a fresh brain.
