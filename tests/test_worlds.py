import math

import numpy as np
import pytest

from arena.baselines.common import RandomAgent
from arena.loop import evaluate, run_episode
from arena.worlds import WORLDS, make_world


@pytest.mark.parametrize("name", sorted(WORLDS))
def test_world_shapes_and_episode_ends(name):
    world = make_world(name, seed=0, split="train")
    obs = world.reset()
    assert obs.shape == (world.nerves.size,)
    assert obs.dtype == np.float32
    sock = RandomAgent().plug(world.nerves, world.motor, seed=0)
    _, steps = run_episode(world, sock, learn=True)
    assert steps >= 1
    score, _ = run_episode(world, sock, learn=False)  # scores are held-out only
    assert math.isfinite(score)


@pytest.mark.parametrize("name", sorted(WORLDS))
def test_scramble_is_a_bijection_and_split_independent(name):
    a = make_world(name, seed=3, split="train")
    b = make_world(name, seed=3, split="eval")
    assert sorted(a.obs_perm) == list(range(a.nerves.size))
    np.testing.assert_array_equal(a.obs_perm, b.obs_perm)  # same wiring on both splits
    if a.act_perm is not None:
        assert sorted(a.act_perm) == list(range(a.motor.size))


def test_scramble_keeps_interoception_at_the_end():
    world = make_world("survival", seed=5, split="train")
    k = world.nerves.intero
    assert set(world.obs_perm[-k:]) == set(range(world.nerves.size - k, world.nerves.size))


def test_train_and_eval_splits_differ():
    a = make_world("spirals", seed=1, split="train", scrambled=False)
    b = make_world("spirals", seed=1, split="eval", scrambled=False)
    xa = np.stack([a.reset() for _ in range(50)])
    xb = np.stack([b.reset() for _ in range(50)])
    assert not np.allclose(xa, xb)


def test_prediction_target_is_the_next_observation_after_scrambling():
    world = make_world("text", seed=2, split="train")
    world.reset()
    for _ in range(20):
        target = world.target()
        obs, _, _, _ = world.step(0)
        assert int(np.argmax(obs)) == target


def test_uniform_predictor_scores_log2_vocab():
    world = make_world("text", seed=0, split="eval")
    sock = RandomAgent().plug(world.nerves, world.motor, seed=0)
    bits, _ = run_episode(world, sock, learn=False)
    assert bits == pytest.approx(math.log2(world.nerves.size), rel=1e-6)


def test_survival_pays_no_external_reward_and_ends_by_starvation():
    world = make_world("survival", seed=0, split="train", scrambled=False)
    world.reset()
    total, done = 0.0, False
    for _ in range(1000):
        _, r, term, trunc = world.step(4)  # stand still
        total += r
        if term or trunc:
            done = term
            break
    assert total == 0.0
    assert done, "standing still must eventually starve the body"


def test_bandit_eval_follows_train_rules():
    train = make_world("bandit", seed=0, split="train")
    ev = make_world("bandit", seed=0, split="eval")
    sock = RandomAgent().plug(train.nerves, train.motor, seed=0)
    for _ in range(3100):  # past two rule switches
        run_episode(train, sock, learn=True)
    evaluate(train, ev, sock, episodes=1)
    np.testing.assert_array_equal(ev.inner.mapping, train.inner.mapping)
