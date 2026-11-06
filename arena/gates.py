"""Pass/fail gates for each phase. Thresholds come from the build plan and were
written before the matching full run, so results cannot bend them."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from arena.guardrails import scan_package

Cells = Dict[Tuple[str, str], dict]
Curves = Dict[Tuple[str, str], List[Tuple[int, float]]]
Gate = Tuple[str, bool, str]

BRAIN = "bib3"
SOLVED_CARTPOLE = 475.0
MLP_MARGIN = 0.05
ACROBOT_FLOOR = -120.0  # one seed stuck at -500 is enough to miss this
TEXT_MARGIN = 1.10  # the plan's language gate: within 10% of the transformer
MEMORY_LESION_BITS = 0.1
FORGETTING_RATIO = 0.5  # the plan: at least 50% less forgetting than each rival
PLASTICITY_FLOOR = 0.9  # last world in the sequence vs a fresh brain, over random
SLEEP_LESION_RATIO = 0.8  # without sleep, forgetting must be at least 25% higher
GATED_WORLDS = ("spirals", "pong", "survival", "bandit", "cartpole")
BRAIN_PACKAGE = Path(__file__).resolve().parents[1] / "bib3"


def _mean(cells: Cells, seeds: int, world: str, agent: str) -> float:
    """Mean over seeds; nan (so the gate FAILS) if any seed is missing."""
    cell = cells.get((world, agent))
    return cell["final"].mean if cell and cell["final"].n == seeds else float("nan")


def phase0_gates(cells: Cells, errors: int, seeds: int) -> List[Gate]:
    def mean(world: str, agent: str) -> float:
        return _mean(cells, seeds, world, agent)

    gates = [("no crashed runs", errors == 0, f"{errors} errors")]
    for agent in ("dqn", "ppo"):
        v = mean("cartpole", agent)
        gates.append((f"{agent} solves CartPole (>=475)", v >= SOLVED_CARTPOLE, f"{v:.1f}"))
    t, ng = mean("text", "transformer"), mean("text", "lookup")
    gates.append(("transformer beats n-gram lookup on held-out text (bits/char)",
                  t < ng, f"{t:.3f} vs {ng:.3f}"))
    gates.append(("transformer <= 3.0 bits/char on held-out text", t <= 3.0, f"{t:.3f}"))
    for world in ("spirals", "pong", "bandit", "cartpole", "acrobot", "survival"):
        drive = world == "survival"  # no external reward: everyone gets the drive signal
        rivals = ["dqn+drive", "ppo+drive"] if drive else ["dqn", "ppo"]
        floor = "lookup+drive" if drive else "lookup"
        scores = [mean(world, a) for a in rivals]
        best = float("nan") if any(np.isnan(scores)) else max(scores)
        lk = mean(world, floor)
        gates.append((f"best backprop rival beats {floor} on held-out {world}",
                      best > lk, f"{best:.3f} vs {lk:.3f}"))
    return gates


def steps_to_solve(curve: List[Tuple[int, float]]) -> Optional[int]:
    """First checkpoint at which the mean-over-seeds score is solved."""
    return next((steps for steps, score in curve if score >= SOLVED_CARTPOLE), None)


def _lesion_breaks(cells: Cells, seeds: int, lesion: str) -> Gate:
    """A lesion breaks a world if it loses at least half of the brain's lead
    over random there. It must do so on most gated worlds."""
    broken = []
    for world in GATED_WORLDS:
        whole = _mean(cells, seeds, world, BRAIN)
        floor = _mean(cells, seeds, world, "random")
        hurt = _mean(cells, seeds, world, lesion)
        if hurt <= floor + 0.5 * (whole - floor):
            broken.append(world)
    ok = len(broken) > len(GATED_WORLDS) / 2
    return (f"lesion {lesion} breaks most gated worlds", ok,
            f"{len(broken)}/{len(GATED_WORLDS)}: {', '.join(broken) or 'none'}")


def _exploration_gates(cells: Cells, seeds: int) -> List[Gate]:
    whole = _mean(cells, seeds, "acrobot", BRAIN)
    gates = [(f"brain finds the Acrobot goal on every seed (mean >= {ACROBOT_FLOOR:.0f})",
              whole >= ACROBOT_FLOOR, f"{whole:.1f}")]
    for lesion in ("bib3_blind_curiosity", "bib3_no_curiosity"):
        hurt = _mean(cells, seeds, "acrobot", lesion)
        gates.append((f"brain beats {lesion} on Acrobot", whole > hurt,
                      f"{whole:.1f} vs {hurt:.1f}"))
    return gates


def _text_gates(cells: Cells, seeds: int) -> List[Gate]:
    """Bits per character, so lower is better."""
    whole = _mean(cells, seeds, "text", BRAIN)
    lookup = _mean(cells, seeds, "text", "lookup")
    transformer = _mean(cells, seeds, "text", "transformer")
    amnesic = _mean(cells, seeds, "text", "bib3_no_memory")
    return [("brain beats n-gram lookup on held-out text", whole < lookup,
             f"{whole:.3f} vs {lookup:.3f}"),
            ("brain within 10% of the transformer on held-out text",
             whole <= TEXT_MARGIN * transformer, f"{whole:.3f} vs {transformer:.3f}"),
            (f"memory lesion costs at least {MEMORY_LESION_BITS} bits on text",
             amnesic >= whole + MEMORY_LESION_BITS, f"{amnesic:.3f} vs {whole:.3f}")]


def phase2_gates(cells: Cells, seeds: int, forgetting: Dict[str, float],
                 last_world: Dict[str, float], parts: Tuple[str, ...]) -> List[Gate]:
    """Run after every Phase 1 gate, which must still hold. ``forgetting`` is the
    mean share lost in the sequence, nan if an agent learned nothing. ``last_world``
    is the sequence's final-stage survival score. A part's lesion gates apply only
    if it was built: a part is built only after a failing test showed the need."""
    gates: List[Gate] = []
    for world in ("pong", "bandit"):
        ours, dqn = cells[(world, BRAIN)]["auc"].mean, cells[(world, "dqn")]["auc"].mean
        gates.append((f"brain learns {world} earlier than DQN (AUC)", ours > dqn,
                      f"{ours:.3f} vs {dqn:.3f}"))
    ours = forgetting.get(BRAIN, float("nan"))
    for rival in ("dqn", "mlp"):
        theirs = forgetting.get(rival, float("nan"))
        gates.append((f"brain forgets at least 50% less than {rival}",
                      ours <= FORGETTING_RATIO * theirs, f"{ours:.3f} vs {theirs:.3f}"))
    fresh, floor = _mean(cells, seeds, "survival", BRAIN), _mean(cells, seeds, "survival", "random")
    late = last_world.get(BRAIN, float("nan"))
    gates.append(("last world learned as well as by a fresh brain",
                  late - floor >= PLASTICITY_FLOOR * (fresh - floor), f"{late:.1f} vs {fresh:.1f}"))
    if "hippocampus" in parts:
        lesion = "bib3_no_hippocampus"
        for world in ("pong", "bandit"):
            ours, hurt = cells[(world, BRAIN)]["auc"].mean, cells[(world, lesion)]["auc"].mean
            gates.append((f"hippocampus lesion slows early learning on {world}", ours > hurt,
                          f"{ours:.3f} vs {hurt:.3f}"))
        ours, hurt = _mean(cells, seeds, "spirals", BRAIN), _mean(cells, seeds, "spirals", lesion)
        gates.append(("hippocampus lesion hurts spirals", ours > hurt, f"{ours:.3f} vs {hurt:.3f}"))
    if "sleep" in parts:
        ours = forgetting.get(BRAIN, float("nan"))
        hurt = forgetting.get("bib3_no_sleep", float("nan"))
        gates.append(("sleep lesion raises forgetting", ours <= SLEEP_LESION_RATIO * hurt,
                      f"{ours:.3f} vs {hurt:.3f}"))
    return gates


def phase1_gates(cells: Cells, errors: int, seeds: int, curves: Curves) -> List[Gate]:
    def mean(world: str, agent: str) -> float:
        return _mean(cells, seeds, world, agent)

    brain = lambda world: mean(world, BRAIN)  # noqa: E731
    gates = [("no crashed runs", errors == 0, f"{errors} errors")]
    for world in ("spirals", "pong", "survival", "bandit"):
        suffix = "+drive" if world == "survival" else ""
        for rival in ("lookup", "knn_episodic"):
            r = mean(world, rival + suffix)
            gates.append((f"brain beats {rival}{suffix} on held-out {world}",
                          brain(world) > r, f"{brain(world):.3f} vs {r:.3f}"))
    m = mean("spirals", "mlp")
    gates.append((f"brain within {MLP_MARGIN} of MLP on spirals",
                  brain("spirals") >= m - MLP_MARGIN, f"{brain('spirals'):.3f} vs {m:.3f}"))
    gates.append(("brain solves CartPole (>=475)", brain("cartpole") >= SOLVED_CARTPOLE,
                  f"{brain('cartpole'):.1f}"))
    ours = steps_to_solve(curves.get(("cartpole", BRAIN), []))
    dqn = steps_to_solve(curves.get(("cartpole", "dqn"), []))
    fast = ours is not None and dqn is not None and ours <= 2 * dqn
    gates.append(("brain solves CartPole in <= 2x DQN's steps", fast, f"{ours} vs {dqn}"))
    survival = cells.get(("survival", BRAIN))
    rand = cells.get(("survival", "random"))
    clear = bool(survival and rand and survival["final"].mean - survival["final"].ci95
                 > rand["final"].mean + rand["final"].ci95)
    gates.append(("brain clearly beats random on survival with zero external reward", clear,
                  f"{brain('survival'):.1f} vs {mean('survival', 'random'):.1f}"))
    silent, floor = mean("spirals", "bib3_no_dopamine"), mean("spirals", "random")
    gates.append(("untrained brain (no dopamine) at chance on spirals",
                  abs(silent - floor) <= 0.1, f"{silent:.3f} vs {floor:.3f}"))
    gates.append(_lesion_breaks(cells, seeds, "bib3_no_dopamine"))
    gates.append(_lesion_breaks(cells, seeds, "bib3_frozen_cortex"))
    gates += _exploration_gates(cells, seeds) + _text_gates(cells, seeds)
    violations = scan_package(BRAIN_PACKAGE)
    gates.append(("guardrail scan of bib3/ clean", not violations, f"{len(violations)} violations"))
    return gates
