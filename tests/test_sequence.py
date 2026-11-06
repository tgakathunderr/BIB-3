"""One agent, many worlds: the harness behind the forgetting gates."""
import math

import pytest

from arena.sequence import forgetting_share, run_sequence


def _run(peaks, after):
    worlds = list(peaks)
    rows = [{w: peaks[w] for w in worlds[:i + 1]} for i in range(len(worlds) - 1)]
    return {"order": worlds, "scores": rows + [after]}


FLOORS = {"a": 0.0, "b": 0.0, "c": 0.0}
REFERENCE = {"a": 1.0, "b": 1.0, "c": 1.0}


def test_forgetting_is_the_share_of_the_lead_over_random_that_was_lost():
    run = _run({"a": 1.0, "b": 1.0, "c": 1.0}, {"a": 0.5, "b": 1.0, "c": 1.0})
    assert forgetting_share(run, FLOORS, REFERENCE) == pytest.approx(0.25)


def test_a_skill_never_learned_cannot_count_as_kept():
    run = _run({"a": 1.0, "b": 0.01, "c": 1.0}, {"a": 0.0, "b": 0.01, "c": 1.0})
    assert forgetting_share(run, FLOORS, REFERENCE) == pytest.approx(1.0)


def test_learning_nothing_gives_no_forgetting_score_rather_than_a_perfect_one():
    run = _run({"a": 0.0, "b": 0.0, "c": 1.0}, {"a": 0.0, "b": 0.0, "c": 1.0})
    assert math.isnan(forgetting_share(run, FLOORS, REFERENCE))


def test_getting_better_later_does_not_cancel_forgetting_elsewhere():
    run = _run({"a": 1.0, "b": 1.0, "c": 1.0}, {"a": 2.0, "b": 0.0, "c": 1.0})
    assert forgetting_share(run, FLOORS, REFERENCE) == pytest.approx(0.5)


@pytest.mark.parametrize("agent", ["bib3", "dqn", "mlp"])
def test_every_agent_runs_the_sequence_and_old_worlds_are_rescored(agent):
    run = run_sequence(agent, 0, quick=True, order=("spirals", "bandit"), scale=0.01)
    assert run["scores"][0].keys() == {"spirals"}
    assert run["scores"][1].keys() == {"spirals", "bandit"}
