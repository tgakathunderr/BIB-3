"""The striatum: what each open action is worth, learned by going over remembered moments."""
import numpy as np
import pytest

from arena.protocol import MotorSpec, NerveSpec
from bib3 import BIB, BrainConfig
from bib3.cortex.gain import Gain, Replay
from bib3.cortex.pc import PredictiveCortex
from bib3.hippocampus import Hippocampus, HippocampusConfig
from bib3.striatum import Striatum, StriatumConfig

ROOMS = 5
LEFT, RIGHT = 0, 1


def _cortex(hidden=(16, 16), aside=3):
    return PredictiveCortex(6, hidden, 2, np.random.default_rng(0), aside=aside)


def _moments(n=7):
    rng = np.random.default_rng(1)
    return rng.normal(size=(n, 6)), rng.normal(size=(n, 3)), rng.normal(size=(n, 2))


# --- many moments at once --------------------------------------------------
def test_many_moments_swept_at_once_are_the_same_as_one_by_one():
    cortex = _cortex()
    xs, asides, _ = _moments()
    together = cortex.sweeps(xs, asides)
    for i, (x, aside) in enumerate(zip(xs, asides)):
        alone = cortex.sweep(x, aside)
        assert np.allclose(together.output[i], alone.output)
        assert np.allclose(together.reading[i], alone.reading)
        assert all(np.allclose(many[i], one) for many, one in zip(together.drives, alone.drives))


def test_credit_for_many_moments_at_once_is_the_same_as_one_by_one():
    cortex = _cortex()
    xs, asides, signals = _moments()
    together = cortex.credits(cortex.sweeps(xs, asides), signals)
    for i in range(len(xs)):
        alone = cortex.tags(cortex.sweep(xs[i], asides[i]), signals[i]).biases
        assert all(np.allclose(many[i], one) for many, one in zip(together, alone))


# --- gain control -----------------------------------------------------------
def test_gain_control_brings_every_neuron_to_a_common_size():
    gain, rng = Gain(3), np.random.default_rng(0)
    sizes = np.array([0.001, 1.0, 1000.0])
    for _ in range(300):
        out = gain(rng.normal(size=(32, 3)) * sizes)
    assert np.allclose(np.sqrt((out ** 2).mean(axis=0)), 1.0, atol=0.4)


def test_gain_control_leaves_a_silent_neuron_silent():
    gain = Gain(2)
    for _ in range(50):
        out = gain(np.array([[0.0, 1.0], [0.0, -1.0]]))
    assert np.all(out[:, 0] == 0.0) and np.all(np.isfinite(out))


def test_gain_control_saturates_when_something_is_far_louder_than_usual():
    gain = Gain(1)
    for _ in range(2000):
        gain(np.array([[1.0], [-1.0]]))
    assert gain(np.array([[1e9]]))[0, 0] <= 10.0


def test_replay_changes_synapses_as_much_for_faint_signals_as_for_strong_ones():
    def changed(size):
        cortex, (xs, asides, signals) = _cortex(), _moments()
        before = [w.copy() for w in cortex.weights]
        Replay(cortex, 0.01).learn(cortex.sweeps(xs, asides), size * signals)
        return [w - b for w, b in zip(cortex.weights, before)]
    assert all(np.allclose(faint, strong, rtol=1e-3) and np.abs(strong).max() > 0
               for faint, strong in zip(changed(0.001), changed(1000.0)))


def test_replay_learns_what_no_single_input_shows():
    cortex = PredictiveCortex(2, (32, 32), 1, np.random.default_rng(0))
    replay, rng = Replay(cortex, 0.003), np.random.default_rng(1)
    for _ in range(800):
        xs = rng.normal(size=(32, 2))
        seen = cortex.sweeps(xs)
        replay.learn(seen, np.sign(xs[:, :1] * xs[:, 1:]) - seen.output)
    xs = rng.normal(size=(500, 2))
    assert np.mean(np.sign(cortex.sweeps(xs).output) == np.sign(xs[:, :1] * xs[:, 1:])) > 0.9


# --- what actions are worth ---------------------------------------------------
def _corridor(brain_memory, walks=60, seed=0, lit=0.0):
    """Random walks in a corridor that ends well only at its right end. ``lit`` is how much
    brighter the senses were kept than they now look."""
    rng = np.random.default_rng(seed)
    for _ in range(walks):
        room, over = 0, False
        for _ in range(40):
            action = int(rng.integers(2))
            then = max(room - 1, 0) if action == LEFT else room + 1
            over = then == ROOMS - 1
            moment = np.concatenate([np.eye(ROOMS)[room] + lit, [1.0], np.zeros(2), [action],
                                     [float(over), float(over), float(over), 0.0]])
            brain_memory.store(np.append(np.eye(ROOMS)[room], 1.0), np.zeros(2), True, moment)
            room = then
            if over:
                break


def _memory(slots=4096):
    return Hippocampus(ROOMS + 1, 2, 0, HippocampusConfig(slots=slots), ROOMS + 1 + 2 + 1 + 4)


def test_dreams_teach_what_each_action_is_worth_whatever_the_body_was_doing():
    """The walks were random, so only their consequences can say that right is better."""
    memory, striatum = _memory(), Striatum(ROOMS, 2, 2, 0, StriatumConfig(rate=0.003), 0.9)
    _corridor(memory)
    for _ in range(20):
        striatum.sleep(memory, 500)
    for room in range(ROOMS - 1):
        worth = striatum.worth(np.eye(ROOMS)[room], np.zeros(2))
        assert worth[RIGHT] > worth[LEFT] + 0.02
        assert worth[RIGHT] == pytest.approx(0.9 ** (ROOMS - 2 - room), abs=0.15)


def test_remembered_senses_are_seen_as_the_senses_are_now_adapted():
    """A memory keeps the senses as they came in; how they look depends on what is usual now."""
    memory, striatum = _memory(), Striatum(ROOMS, 2, 2, 0, StriatumConfig(rate=0.003), 0.9)
    _corridor(memory, lit=3.0)
    for _ in range(20):
        striatum.sleep(memory, 500, lambda senses: senses - 3.0)
    for room in range(ROOMS - 1):
        worth = striatum.worth(np.eye(ROOMS)[room], np.zeros(2))
        assert worth[RIGHT] > worth[LEFT] + 0.02


def test_a_moment_whose_sequel_was_never_lived_teaches_nothing():
    """Time ran out: what would have followed is unknown, so it must not count as nothing."""
    memory, striatum = _memory(), Striatum(ROOMS, 2, 2, 0, StriatumConfig(), gamma=0.9)
    cut = np.concatenate([np.eye(ROOMS)[0], [1.0], np.zeros(2), [RIGHT], [1.0, 0.0, 1.0, 0.0]])
    for _ in range(64):
        memory.store(np.append(np.eye(ROOMS)[0], 1.0), np.zeros(2), True, cut)
    before = striatum.worth(np.eye(ROOMS)[0], np.zeros(2))
    striatum.sleep(memory, 500)
    assert np.array_equal(before, striatum.worth(np.eye(ROOMS)[0], np.zeros(2)))


def test_a_moment_that_ended_things_teaches_even_though_nothing_followed():
    memory, striatum = _memory(), Striatum(ROOMS, 2, 2, 0, StriatumConfig(rate=0.003), 0.9)
    end = np.concatenate([np.eye(ROOMS)[0], [1.0], np.zeros(2), [RIGHT], [1.0, 1.0, 1.0, 0.0]])
    for _ in range(64):
        memory.store(np.append(np.eye(ROOMS)[0], 1.0), np.zeros(2), True, end)
    for _ in range(6):
        striatum.sleep(memory, 500)
    assert striatum.worth(np.eye(ROOMS)[0], np.zeros(2))[RIGHT] == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("stored", [2, 5, 8, 9, 20])  # a few, some, exactly full, just wrapped, wrapped twice
def test_every_remembered_moment_but_the_newest_can_be_followed(stored):
    memory = _memory(slots=8)
    for i in range(stored):
        memory.store(np.append(np.eye(ROOMS)[0], 1.0), np.zeros(2), True, np.full(ROOMS + 8, float(i)))
    slots = memory.followed(np.random.default_rng(0), 500)
    when = memory.moments(slots)[:, 0]
    assert set(when) == set(range(max(0, stored - 8), stored - 1))
    assert np.array_equal(memory.moments((slots + 1) % 8)[:, 0], when + 1)


def test_an_empty_memory_teaches_nothing():
    striatum = Striatum(ROOMS, 2, 2, 0, StriatumConfig(), gamma=0.9)
    before = striatum.worth(np.eye(ROOMS)[0], np.zeros(2))
    striatum.sleep(_memory(), 500)
    assert np.array_equal(before, striatum.worth(np.eye(ROOMS)[0], np.zeros(2)))


def test_settled_synapses_follow_the_quick_ones_slowly_and_are_the_ones_that_speak():
    memory, striatum = _memory(), Striatum(ROOMS, 2, 2, 0, StriatumConfig(replays=1.0), gamma=0.9)
    _corridor(memory)
    born = [w.copy() for w in striatum.settled.weights]
    striatum.sleep(memory, 64)
    quick = sum(np.abs(w - b).sum() for w, b in zip(striatum.cortex.weights, born))
    settled = sum(np.abs(w - b).sum() for w, b in zip(striatum.settled.weights, born))
    assert 0 < settled < 0.05 * quick
    x, held = np.eye(ROOMS)[0], np.zeros(2)
    assert np.array_equal(striatum.worth(x, held), striatum.settled.sweep(x, held).output)


def test_the_judge_is_the_self_that_fell_asleep_and_holds_still_all_night():
    """Every moment leads to the same one, so within a night its worth must settle on what
    was thought of that moment before the night, and go no further."""
    memory, striatum = _memory(), Striatum(ROOMS, 2, 2, 0, StriatumConfig(rate=0.003), gamma=0.9)
    loop = np.concatenate([np.eye(ROOMS)[0], [1.0], np.zeros(2), [RIGHT], [1.0, 0.0, 0.0, 0.0]])
    for _ in range(64):
        memory.store(np.append(np.eye(ROOMS)[0], 1.0), np.zeros(2), True, loop)

    def worth():
        return striatum.cortex.sweep(np.eye(ROOMS)[0], np.zeros(2)).output
    for _ in range(3):
        before = worth()
        striatum.sleep(memory, 1_500)
        best = int(worth().argmax())
        assert best == RIGHT
        assert worth()[RIGHT] == pytest.approx(1.0 + 0.9 * before[RIGHT], abs=0.15)


def test_the_newest_moment_is_not_joined_to_the_oldest():
    """The memory is a ring, and what follows its last moment has not been lived yet."""
    memory = _memory(slots=8)
    for room in (0, 1, 2, 3, 0, 1, 2, 3, 0, 1):  # the ring has gone round
        moment = np.concatenate([np.eye(ROOMS)[room], [1.0], np.zeros(2), [RIGHT], [0.0, 0.0, 0.0, 0.0]])
        memory.store(np.append(np.eye(ROOMS)[room], 1.0), np.zeros(2), True, moment)
    slots = memory.followed(np.random.default_rng(0), 200)
    newest = (memory.lasting.count - 1) % 8
    assert newest not in slots
    here, then = memory.moments(slots), memory.moments((slots + 1) % 8)
    assert np.array_equal((here[:, :ROOMS].argmax(1) + 1) % 4, then[:, :ROOMS].argmax(1))


# --- in the brain ---------------------------------------------------------------
def _live(brain, ticks=600, seed=0):
    """A corridor lived by a whole brain, which is put back to its start at either end."""
    room, reward, reached = 0, 0.0, 0
    for _ in range(ticks):
        action = brain.tick(np.eye(ROOMS)[room], reward)
        room, reward = (max(room - 1, 0) if action == LEFT else room + 1), 0.0
        if room == ROOMS - 1:
            brain.tick(np.eye(ROOMS)[room], 1.0, pause=True, final=True)
            room, reached = 0, reached + 1
    return reached


def _brain(**kwargs):
    """A corridor brain, its senses the rooms alone, as the tests hand them to it."""
    return BIB(BrainConfig(**{"felt": 0, **kwargs})).plug(NerveSpec(ROOMS), MotorSpec(2), 0)


def test_values_dreamt_speak_to_what_the_brain_does():
    brain = _brain(sleep=100)
    _live(brain)
    x, held = brain.norm(np.eye(ROOMS)[1]), np.zeros(brain.held.size)
    worth = brain.striatum.worth(x, held)
    told = brain._intend(x, held).output
    silent = brain.actor.sweep(x, held).output + brain.habit * brain.lessons.advise(brain._cue(x))
    heard = brain.cfg.striatum.say * brain.striatum.standing.skill
    assert np.allclose(told - silent, heard * (worth - worth.mean()))
    assert worth[RIGHT] > worth[LEFT]


def test_values_are_heard_only_as_far_as_dopamine_bears_them_out():
    striatum, x, held = Striatum(ROOMS, 2, 2, 0, StriatumConfig(), gamma=0.9), np.eye(ROOMS)[0], np.zeros(2)
    assert not striatum.advice(x, held).any()  # nothing has been borne out yet
    push = np.array([1.0, -1.0])
    for _ in range(50):
        striatum.advice(x, held)
        striatum.standing.commit(push)
        striatum.standing.check(0.5 * striatum.standing.promised)
    worth = striatum.worth(x, held)
    assert np.allclose(striatum.advice(x, held), striatum.cfg.say * 0.5 * (worth - worth.mean()))
    for _ in range(50):
        striatum.standing.check(-striatum.standing.promised)
    assert not striatum.advice(x, held).any()


def test_worth_hears_where_the_body_is_not_what_it_just_did():
    brain = BIB(BrainConfig(felt=3, sleep=100)).plug(NerveSpec(ROOMS), MotorSpec(2), 0)
    assert brain.striatum.senses == ROOMS and brain.striatum.skip == 3 * 2
    _live(brain)
    x, held = brain.norm(np.r_[np.zeros(6), np.eye(ROOMS)[1]]), np.zeros(brain.held.size)
    other = x.copy()
    other[:6] = 1.0  # other commands last sent, same place
    told = brain._intend(x, held).output - brain._intend(other, held).output
    unheard = (brain.actor.sweep(x, held).output - brain.actor.sweep(other, held).output
               + brain.habit * (brain.lessons.advise(brain._cue(x)) - brain.lessons.advise(brain._cue(other))))
    assert np.allclose(told, unheard)  # worth adds the same to both


def test_a_striatum_lesion_learns_and_says_nothing():
    brain = _brain(sleep=100, striatum=StriatumConfig(say=0.0))
    _live(brain)
    assert brain.striatum is None


def test_a_body_that_moves_continuously_has_no_list_of_actions_to_value():
    brain = BIB(BrainConfig()).plug(NerveSpec(3), MotorSpec(1, "continuous"), 0)
    assert brain.striatum is None


@pytest.mark.parametrize("lesion", [{"sleep": 0}, {"habit": 0.0}])
def test_without_kept_moments_there_is_nothing_to_learn_values_from(lesion):
    assert _brain(**lesion).striatum is None


def test_values_survive_being_switched_off(tmp_path):
    brain, other = _brain(sleep=100), _brain(sleep=100)
    _live(brain)
    brain.save(tmp_path / "brain")
    other.load(tmp_path / "brain")
    x, held = np.eye(ROOMS)[2], np.zeros(brain.held.size)
    assert np.array_equal(brain.striatum.worth(x, held), other.striatum.worth(x, held))
