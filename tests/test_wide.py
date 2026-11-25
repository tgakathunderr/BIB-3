"""Wide senses: the same brain, with synaptic change gathered over a few moments so it keeps up with life."""
import numpy as np
import pytest

from arena.protocol import MotorSpec, NerveSpec
from bib3 import BIB, BrainConfig
from bib3.cerebellum import Cerebellum, CerebellumConfig
from bib3.cortex.gain import GATHER, Replay
from bib3.cortex.pc import PredictiveCortex
from bib3.forecast import Forecast, ForecastConfig
from bib3.imagination import IMAGINED, Imagination
from bib3.motor import motor_for

LAMPS = 300


def _lamps(ticks, **cfg):
    """A cerebellum that has lived among many lamps, where each action lights its own."""
    model, rng = Cerebellum(LAMPS, 2, 0, CerebellumConfig(**cfg)), np.random.default_rng(0)
    for _ in range(ticks):
        x, a = rng.normal(size=LAMPS) * 0.1, int(rng.integers(2))
        after = x.copy()
        after[a] += 2.0
        model.learn(x, np.eye(2)[a], after, float(a), a == 1)
    return model


def test_a_wide_cerebellum_learns_what_each_action_leads_to():
    model = _lamps(1600)
    for a in range(2):
        ahead = model.imagine(np.zeros(LAMPS), np.eye(2)[a])
        assert ahead.senses.argmax() == a
        assert abs(ahead.reward - a) < 0.35 and abs(ahead.ending - a) < 0.35
    assert model.trust > 0.5


def test_a_wide_cerebellum_is_not_trusted_before_it_has_learned():
    assert _lamps(0).trust == 0.0


def test_a_wide_cerebellum_goes_over_old_moments_with_the_new_ones():
    model = _lamps(0)
    learned = []
    model.replays[0].learn = lambda seen, signals: learned.append(len(signals))
    for _ in range(16):
        model.learn(np.zeros(LAMPS), np.eye(2)[0], np.zeros(LAMPS), 0.0, False)
    assert learned == [40, 40]  # eight moments lived, and four rehearsed for each


def test_a_narrow_cerebellum_changes_with_every_moment():
    narrow, wide = Cerebellum(4, 2, 0, CerebellumConfig()), Cerebellum(LAMPS, 2, 0, CerebellumConfig())
    assert not narrow.wide and wide.wide
    before = narrow.cortex.weights[0].copy()
    narrow.learn(np.ones(4), np.eye(2)[0], np.zeros(4), 0.0, False)
    assert not np.array_equal(before, narrow.cortex.weights[0])


def test_moments_lived_one_by_one_are_learned_as_one_batch():
    one, batch = (PredictiveCortex(6, (16,), 3, np.random.default_rng(0)) for _ in range(2))
    rng = np.random.default_rng(1)
    xs, signals = rng.normal(size=(GATHER, 6)), rng.normal(size=(GATHER, 3))
    waiting = Replay(one, 0.01)
    for x, signal in zip(xs, signals):
        assert np.array_equal(one.weights[0], batch.weights[0])  # nothing changes until there are enough
        waiting.live(one.sweep(x), signal)
    Replay(batch, 0.01).learn(batch.sweeps(xs), signals)
    assert all(np.allclose(a, b) for a, b in zip(one.weights, batch.weights))


def test_a_woken_brain_does_not_learn_from_moments_lived_before_it_was_put_back(tmp_path):
    brain = BIB(BrainConfig()).plug(NerveSpec(LAMPS), MotorSpec(2), 0)
    brain.save(tmp_path / "born")
    for _ in range(5):
        brain.tick(np.ones(LAMPS), 0.0)
    assert brain.foresight.together.waiting
    brain.load(tmp_path / "born")
    assert not brain.foresight.together.waiting


def test_a_wide_forecast_never_runs_away():
    """Thousands of correlated synapses must not add up to a step that overshoots."""
    rng = np.random.default_rng(0)
    forecast = Forecast(LAMPS, 3, 0, ForecastConfig(), categorical=False)
    scene = 5.0 * np.sign(rng.normal(size=LAMPS))
    misses = []
    for _ in range(400):
        x = scene * (rng.random(LAMPS) < 0.9)
        misses.append(forecast.miss(x))
        forecast.sense(x, True)
    assert np.mean(misses[-50:]) < np.mean(misses[1:9])


def test_a_wide_forecast_learns_a_repeating_sequence():
    rng = np.random.default_rng(0)
    scenes = rng.normal(size=(3, LAMPS))
    forecast = Forecast(LAMPS, 2, 0, ForecastConfig(hidden=(64,)), categorical=False)
    misses = []
    for t in range(2400):  # it learns once every eight ticks
        misses.append(forecast.miss(scenes[t % 3]))
        forecast.sense(scenes[t % 3], True)
    assert np.mean(misses[-30:]) < 0.2 * np.mean(misses[3:33])


def test_a_wide_forecast_keeps_fewer_memories_because_each_takes_so_much_room():
    slots = [Forecast(size, 1, 0, ForecastConfig(), categorical=False).episodes[0].lasting.slots
             for size in (4, LAMPS)]
    assert slots == [131_072, 16_384]


class _Counting:
    """Stands in for a cerebellum, counting the scenes it is asked about."""

    trust, asked = 1.0, 0

    def fan(self, xs, commands):
        shape = commands.shape[:2]
        self.asked = max(self.asked, shape[0] * shape[1])
        return np.repeat(xs[:, None, :], shape[1], axis=1), np.zeros(shape), np.zeros(shape)


@pytest.mark.parametrize("actions", [2, 4, 6, 64])
def test_imagination_never_holds_more_futures_than_it_can(actions):
    model = _Counting()
    mind = Imagination(model, lambda x: 0.0, lambda xs, outs: outs, motor_for("discrete"), 0.99, 3, 0)
    mind._worth(np.zeros(3), np.zeros(actions), 3)
    assert actions <= model.asked <= max(IMAGINED, actions)
    if actions == 6:
        assert model.asked == 6 ** 3  # a few actions are still imagined three deep
