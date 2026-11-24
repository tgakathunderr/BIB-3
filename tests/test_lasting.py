import numpy as np
import pytest

from arena.worlds import make_world
from arena.worlds.generated import make_family
from bib3 import BIB, BrainConfig
from bib3.lasting import kept, restore

SMALL = BrainConfig(sleep=40, dreams=20)


def _brain(world, seed=0):
    return BIB(SMALL).plug(world.nerves, world.motor, seed)


def _live(brain, world, episodes):
    """Live some episodes, and return everything the brain did and expected."""
    trail = []
    for _ in range(episodes):
        obs, reward, over = world.reset(), 0.0, False
        while not over:
            action = brain.act(obs, reward, learn=True)
            trail.append(np.concatenate([np.atleast_1d(action), brain.predict()]))
            obs, reward, terminal, over = world.step(action)
            over = over or terminal
        brain.end(obs, reward, terminal, learn=True)
    return np.array(trail)


@pytest.mark.parametrize("family", ["grid", "reach", "chain"])
def test_a_brain_saved_and_woken_again_carries_on_exactly_as_it_would_have(family, tmp_path):
    lived, twin = make_family(family, 820, "train"), make_family(family, 820, "train")
    brain = _brain(lived)
    _live(brain, lived, 3)
    _live(_brain(twin), twin, 3)  # the twin world is brought to the same point

    brain.save(tmp_path / "brain.npz")
    woken = _brain(twin)
    woken.load(tmp_path / "brain.npz")

    assert np.array_equal(_live(brain, lived, 3), _live(woken, twin, 3))


def test_a_brain_that_rehearses_its_movements_wakes_as_it_was(tmp_path):
    lived, twin = make_world("pendulum", 5, "train"), make_world("pendulum", 5, "train")
    brain = _brain(lived)
    _live(brain, lived, 2)
    _live(_brain(twin), twin, 2)
    assert brain.cerebellum.trust > 0 and brain.cerebellum.scale.peak > 0  # rehearsing has begun

    brain.save(tmp_path / "brain.npz")
    woken = _brain(twin)
    woken.load(tmp_path / "brain.npz")

    assert woken.cerebellum.scale.peak == brain.cerebellum.scale.peak
    assert np.array_equal(_live(brain, lived, 1), _live(woken, twin, 1))


def test_a_brain_saved_in_the_middle_of_things_wakes_and_goes_on(tmp_path):
    world = make_family("grid", 820, "train")
    brain = _brain(world)
    obs = world.reset()
    for _ in range(5):
        obs, reward, _, _ = world.step(brain.act(obs, 0.0, learn=True))

    brain.save(tmp_path / "brain.npz")
    woken = _brain(world, seed=1)
    woken.load(tmp_path / "brain.npz")

    assert np.array_equal(woken.actor.weights[0], brain.actor.weights[0])
    woken.act(obs, reward, learn=True)
    _live(woken, world, 1)


def test_waking_into_a_different_body_is_refused(tmp_path):
    grid, reach = make_family("grid", 820, "train"), make_family("reach", 820, "train")
    brain = _brain(grid)
    brain.save(tmp_path / "brain.npz")

    with pytest.raises(ValueError):
        _brain(reach).load(tmp_path / "brain.npz")


class _Part:
    def __init__(self):
        self.weights = [np.arange(3.0), np.ones((2, 2))]
        self.age, self.rate, self.rng = 7, 0.5, np.random.default_rng(3)
        self.read = lambda v: v


def test_everything_a_part_holds_is_kept_and_put_back():
    part, fresh = _Part(), _Part()
    part.weights[0][1], part.age, part.rate = 9.0, 8, 0.25
    part.rng.random(5)

    restore(fresh, kept(part))

    assert np.array_equal(fresh.weights[0], part.weights[0])
    assert (fresh.age, fresh.rate) == (8, 0.25) and isinstance(fresh.age, int)
    assert fresh.rng.random() == part.rng.random()
