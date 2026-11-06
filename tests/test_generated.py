"""Generated worlds must be real, varied and honest about their best score."""
import numpy as np
import pytest

from arena.loop import evaluate, run_episode
from arena.probes import run_probe
from arena.worlds.generated import FAMILIES, make_family


class Idle:
    """Does nothing useful, in whatever shape the body needs."""

    def __init__(self, world) -> None:
        self.world = world

    def act(self, obs, reward, learn):
        motor = self.world.motor
        return np.zeros(motor.size) if motor.kind == "continuous" else 0

    def end(self, obs, reward, terminal, learn) -> None:
        pass

    def predict(self):
        size = self.world.nerves.size
        return np.full(size, 1.0 / size)


@pytest.mark.parametrize("family", FAMILIES)
def test_best_play_beats_random_play(family):
    chance, best = make_family(family, 3, "eval", scrambled=False).reference()
    assert chance != best
    world = FAMILIES[family](3, "eval")
    lower_is_better = world.kind == "prediction"
    assert (best < chance) if lower_is_better else (best > chance)


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_runs_scrambled_through_the_episode_loop(family):
    world = make_family(family, 1, "eval")
    score, steps = run_episode(world, Idle(world), learn=False)
    assert steps > 0 and np.isfinite(score)


@pytest.mark.parametrize("family", FAMILIES)
def test_each_seed_is_a_new_world_but_splits_share_it(family):
    a, b = FAMILIES[family](1, "train"), FAMILIES[family](1, "eval")
    assert a.nerves == b.nerves and a.motor == b.motor
    shapes = {(FAMILIES[family](s, "train").nerves.size, FAMILIES[family](s, "train").motor.size)
              for s in range(12)}
    if family not in ("signal", "chain", "copy"):
        assert len(shapes) > 1


def test_reach_refuses_a_discrete_answer_so_failure_is_never_silent():
    world = make_family("reach", 0, "train")
    world.reset()
    with pytest.raises(TypeError):
        world.step(1)


class NoBody:
    def plug(self, nerves, motor, seed):
        raise NotImplementedError("no way to drive this body")


def test_a_body_the_brain_cannot_use_is_reported_not_hidden(monkeypatch):
    monkeypatch.setattr("arena.probes.BIB", NoBody)
    assert "cannot" in run_probe("reach", 0, budget=50)


def test_shifting_rule_reaches_the_eval_world():
    train, held_out = make_family("shifting", 0, "train"), make_family("shifting", 0, "eval")
    train.inner.shift = 2
    evaluate(train, held_out, Idle(held_out), 1)
    assert held_out.inner.shift == 2
