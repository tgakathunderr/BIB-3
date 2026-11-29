from pathlib import Path

import numpy as np
import pytest

from arena.gates import steps_to_solve
from arena.guardrails import scan_package
from arena.loop import prediction_episode, run_episode
from arena.protocol import MotorSpec, NerveSpec
from arena.worlds import make_world
from bib3 import BIB, BrainConfig
from bib3.basal_ganglia import GangliaConfig, Plasticity, RewardScale, policy
from bib3.cortex.pc import PredictiveCortex
from bib3.cerebellum import Cerebellum, CerebellumConfig, Imagined, Range
from bib3.curiosity import BlindNovelty, Novelty
from bib3.imagination import Imagination
from bib3.drives import GAIN, Drives
from arena.worlds.generated import make_family
from bib3.forecast import Forecast, ForecastConfig
from bib3.hippocampus import Hippocampus, HippocampusConfig
from bib3.memory import MemoryConfig, WorkingMemory
from bib3.motor import motor_for
from bib3.socket import SensoryNorm


def _weights(brain):
    return [w.copy() for w in brain.actor.weights + brain.critic.weights]


def _changed(before, brain):
    return [not np.array_equal(a, b) for a, b in zip(before, brain.actor.weights + brain.critic.weights)]


def _brain(world, cfg=BrainConfig(), seed=0):
    return BIB(cfg).plug(world.nerves, world.motor, seed)


def test_brain_package_passes_the_guardrails():
    assert scan_package(Path(__file__).resolve().parents[1] / "bib3") == []


@pytest.mark.parametrize("name", ["spirals", "pong", "survival", "bandit", "cartpole", "acrobot"])
def test_brain_plugs_into_every_control_world_unchanged(name):
    world = make_world(name, 0, "train")
    brain = _brain(world)
    before = _weights(brain)
    for _ in range(20):  # a bandit can pay nothing for several episodes
        run_episode(world, brain, learn=True)
    assert any(_changed(before, brain))


@pytest.mark.parametrize("nerves", [1, 2, 3, 4, 5, 6, 78])
def test_every_neuron_hears_an_input_at_birth_however_few_nerves(nerves):
    cortex = PredictiveCortex(nerves, (16,), 2, np.random.default_rng(0))
    assert (cortex.weights[0] != 0).any(axis=1).all()


@pytest.mark.parametrize("name", ["spirals", "pong", "survival", "bandit", "cartpole", "acrobot"])
def test_brain_is_born_with_an_empty_input_layer_in_every_world(name):
    brain = _brain(make_world(name, 0, "train"))
    assert not brain.actor.weights[0].any() and not brain.critic.weights[0].any()


def test_empty_input_layer_grows_wiring_from_experience():
    world = make_world("cartpole", 0, "train")
    brain = _brain(world)
    for _ in range(3):
        run_episode(world, brain, learn=True)
    assert brain.actor.weights[0].any() and brain.critic.weights[0].any()


@pytest.mark.parametrize("name", ["spirals", "cartpole", "pong"])
def test_frozen_cortex_lesion_keeps_random_wiring_so_it_is_not_blind(name):
    cfg = BrainConfig(ganglia=GangliaConfig(frozen_cortex=True))
    brain = _brain(make_world(name, 0, "train"), cfg)
    assert (brain.actor.weights[0] != 0).any(axis=1).all()
    assert (brain.critic.weights[0] != 0).any(axis=1).all()


def test_no_learning_when_learning_is_off():
    world = make_world("cartpole", 0, "eval")
    brain = _brain(world)
    before, norm_n = _weights(brain), brain.norm.n
    run_episode(world, brain, learn=False)
    assert not any(_changed(before, brain))
    assert brain.norm.n == norm_n


def test_no_dopamine_lesion_stops_all_synaptic_change():
    world = make_world("cartpole", 0, "train")
    brain = _brain(world, BrainConfig(ganglia=GangliaConfig(dopamine_gain=0.0)))
    before = _weights(brain)
    run_episode(world, brain, learn=True)
    assert not any(_changed(before, brain))


def test_frozen_cortex_lesion_only_changes_final_synapses():
    world = make_world("cartpole", 0, "train")
    brain = _brain(world, BrainConfig(ganglia=GangliaConfig(frozen_cortex=True)))
    before = _weights(brain)
    run_episode(world, brain, learn=True)
    assert _changed(before, brain) == [False, False, True, False, False, True]


def test_brain_learns_the_bandit_from_reward_alone():
    train, held_out = make_world("bandit", 0, "train"), make_world("bandit", 0, "eval")
    brain = _brain(train)
    for _ in range(1200):
        run_episode(train, brain, learn=True)
    held_out.sync_from(train)
    score = np.mean([run_episode(held_out, brain, learn=False)[0] for _ in range(400)])
    assert score > 0.6  # random scores 0.35, a perfect player 0.8


def test_drives_reward_relief_and_punish_decline():
    drives = Drives(intero=2)
    assert drives.feel(np.array([9.0, 0.5, 0.5])) == 0.0
    assert drives.feel(np.array([9.0, 0.6, 0.5])) == pytest.approx(GAIN * (0.25 - 0.16))
    assert drives.feel(np.array([9.0, 0.5, 0.5])) < 0.0


def test_a_body_without_vitals_feels_nothing():
    assert Drives(intero=0).feel(np.ones(3)) == 0.0


def test_sensory_norm_centres_and_scales_any_stream():
    rng = np.random.default_rng(0)
    norm = SensoryNorm(2)
    data = rng.normal([100.0, -3.0], [50.0, 0.01], size=(2000, 2))
    for x in data:
        norm.observe(x)
    out = np.array([norm(x) for x in data])
    assert np.allclose(out.mean(0), 0.0, atol=0.05) and np.allclose(out.std(0), 1.0, atol=0.05)


def test_reward_scale_gives_dopamine_a_common_size():
    small, large = RewardScale(0.9), RewardScale(0.9)
    rng = np.random.default_rng(0)
    rewards = rng.normal(size=500)
    a = [small(0.01 * r, False) for r in rewards]
    b = [large(100.0 * r, False) for r in rewards]
    assert np.allclose(a[100:], b[100:], rtol=1e-6)


def test_policy_is_a_distribution_even_for_huge_preferences():
    probs = policy(np.array([1000.0, 0.0, -1000.0]))
    assert probs.sum() == pytest.approx(1.0) and probs[0] == pytest.approx(1.0)


def test_steps_to_solve_reads_the_first_solved_checkpoint():
    assert steps_to_solve([(10, 100.0), (20, 480.0), (30, 300.0)]) == 20
    assert steps_to_solve([(10, 100.0)]) is None


def _synapse_change(age: int) -> list:
    cortex = PredictiveCortex(3, (8, 8), 2, np.random.default_rng(0))
    plastic = Plasticity(cortex, 0.8, 1.0, 2.0, False, settling=100.0)
    plastic.ticks = age
    plastic.cortex.core.ticks = age
    before = [w.copy() for w in cortex.weights]
    plastic.apply(cortex.sweep(np.array([1.0, -1.0, 0.5])), np.array([1.0, 0.0]), 0.5)
    return [float(np.abs(w - b).sum()) for w, b in zip(cortex.weights, before)]


def test_cortex_settles_with_age_while_final_synapses_stay_plastic():
    young, old = _synapse_change(0), _synapse_change(899)
    expected = (1 + 1 / 100) / (1 + 900 / 100)
    assert old[0] / young[0] == pytest.approx(expected)
    assert old[1] / young[1] == pytest.approx(expected)
    assert old[-1] == pytest.approx(young[-1])


def test_the_end_of_an_episode_does_not_make_the_cortex_young_again():
    cortex = PredictiveCortex(3, (8,), 2, np.random.default_rng(0))
    plastic = Plasticity(cortex, 0.8, 1.0, 2.0, False)
    plastic.apply(cortex.sweep(np.ones(3)), np.array([1.0, 0.0]), 0.5)
    plastic.reset()
    assert plastic.ticks == 1


def test_unfamiliar_input_is_more_novel_than_familiar_input():
    rng = np.random.default_rng(0)
    novelty = Novelty(0)
    for _ in range(300):
        familiar = novelty(float(rng.normal(1.0, 0.1)))
    assert novelty(3.0) > 1.0 > familiar


def test_blind_curiosity_ignores_what_the_brain_senses():
    a, b = BlindNovelty(0), BlindNovelty(0)
    assert a(np.zeros(4)) == b(np.ones(4))


def test_curiosity_fades_with_the_brains_age():
    world = make_world("cartpole", 0, "train")
    ganglia = _brain(world).ganglia
    young = ganglia.wonder(1.0)
    ganglia.actor.ticks = int(ganglia.cfg.settling)
    assert ganglia.wonder(1.0) == pytest.approx(young / 2)


def test_novelty_does_not_change_when_learning_is_off():
    world = make_world("cartpole", 0, "train")
    brain = _brain(world)
    brain.act(world.reset(), 0.0, False)
    assert brain.novelty.n == 0


def _stream(period: int, length: int, size: int = 6) -> list:
    return [np.eye(size)[i % period] for i in range(length)]


def test_forecast_learns_a_repeating_sequence():
    forecast = Forecast(6, 4, 0, ForecastConfig())
    for x in _stream(3, 4000):
        forecast.sense(x, learn=True)
    forecast.sense(np.eye(6)[1], learn=False)
    assert forecast.expected()[2] > 0.9


def _pattern_accuracy(memory: int) -> float:
    pattern = [0, 1, 0, 2]  # what follows 0 depends on what came before it
    forecast = Forecast(3, memory, 0, ForecastConfig(spans=(memory,)))
    for i in range(6000):
        forecast.sense(np.eye(3)[pattern[i % 4]], learn=True)
    hits = 0
    for i in range(400):
        hits += int(forecast.expected().argmax() == pattern[i % 4])
        forecast.sense(np.eye(3)[pattern[i % 4]], learn=False)
    return hits / 400


def test_forecast_needs_memory_when_one_symbol_is_not_enough():
    assert _pattern_accuracy(4) > 0.95
    assert _pattern_accuracy(1) < 0.8


def test_forecast_is_a_distribution_and_does_not_learn_when_off():
    forecast = Forecast(6, 4, 0, ForecastConfig())
    forecast.sense(np.eye(6)[0], learn=False)
    before = [w.copy() for w in forecast.cortex.weights]
    forecast.sense(np.eye(6)[1], learn=False)
    assert forecast.expected().sum() == pytest.approx(1.0)
    assert all(np.array_equal(a, b) for a, b in zip(before, forecast.cortex.weights))


def test_forecast_forgets_the_window_between_episodes():
    forecast = Forecast(6, 4, 0, ForecastConfig())
    forecast.sense(np.eye(6)[3], learn=False)
    forecast.rest()
    assert not forecast.window.any()


def test_every_kind_of_sense_is_forecast_in_its_own_units():
    world = make_family("signal", 0, "train")
    brain = _brain(world)
    brain.act(world.reset(), 0.0, True)
    assert brain.predict().shape == (world.nerves.size,)
    assert _brain(make_world("text", 0, "train")).predict is not None


def test_real_senses_become_predictable_with_experience():
    train, held_out = make_family("signal", 0, "train"), make_family("signal", 0, "eval")
    brain = _brain(train)
    before = run_episode(held_out, brain, learn=False)[0]
    for _ in range(40):
        run_episode(train, brain, learn=True)
    assert run_episode(held_out, brain, learn=False)[0] < before


def test_working_memory_outlasts_the_moment_and_the_episode():
    held = WorkingMemory(3, 0, MemoryConfig())
    first = held.sense(np.array([1.0, 0.0, 0.0])).copy()
    for _ in range(10):
        after = held.sense(np.zeros(3))
    other = WorkingMemory(3, 0, MemoryConfig())
    other.sense(np.array([0.0, 1.0, 0.0]))
    for _ in range(10):
        different = other.sense(np.zeros(3))
    assert np.abs(after - different).max() > 0.01
    assert np.abs(after[-32:]).mean() > 0.1 * np.abs(first[:32]).mean()
    assert first.shape == (256,)


def test_a_memory_lesion_leaves_the_brain_working():
    world = make_world("cartpole", 0, "train")
    brain = _brain(world, BrainConfig(held=MemoryConfig(width=0)))
    assert run_episode(world, brain, learn=True)[1] > 0


def test_brain_predicts_held_out_symbols_through_the_same_socket():
    train, held_out = make_world("text", 0, "train"), make_world("text", 0, "eval")
    brain = _brain(train)
    run_episode(train, brain, learn=True)
    bits, _ = run_episode(held_out, brain, learn=False)
    assert 0.0 < bits < 7.0


def test_forecast_steps_shrink_with_age_and_survive_episodes():
    forecast = Forecast(6, 2, 0, ForecastConfig())
    young = forecast.step_size()
    for x in _stream(3, 50):
        forecast.sense(x, learn=True)
    forecast.rest()
    assert forecast.ticks == 49
    assert forecast.step_size() < young


def _two_bodies(cfg: BrainConfig = BrainConfig()):
    bib = BIB(cfg)
    first, second = make_world("spirals", 0, "train"), make_world("pong", 0, "train")
    return bib.plug(first.nerves, first.motor, 0), bib.plug(second.nerves, second.motor, 0), second


def test_one_brain_shares_its_core_across_bodies_but_not_its_wiring():
    a, b, _ = _two_bodies()
    assert a.actor.weights[1] is b.actor.weights[1]
    assert a.critic.weights[1] is b.critic.weights[1]
    assert a.actor.weights[0].shape != b.actor.weights[0].shape


def test_learning_in_one_body_reaches_the_core_of_the_other():
    a, b, world = _two_bodies()
    before = a.actor.weights[1].copy()
    for _ in range(5):
        run_episode(world, b, learn=True)
    assert a.actor.weights[1] is b.actor.weights[1]
    assert not np.array_equal(before, a.actor.weights[1])


def test_core_age_carries_over_but_new_wiring_starts_young():
    a, b, world = _two_bodies()
    run_episode(world, b, learn=True)
    young = b.ganglia.actor.ticks
    assert young > 0 and a.ganglia.actor.ticks == 0
    assert a.actor.core.ticks == young


def test_separate_architectures_share_nothing():
    world = make_world("spirals", 0, "train")
    a = BIB().plug(world.nerves, world.motor, 0)
    b = BIB().plug(world.nerves, world.motor, 0)
    assert a.actor.weights[1] is not b.actor.weights[1]


def _hippocampus(slots: int = 64) -> Hippocampus:
    return Hippocampus(6, 3, 0, HippocampusConfig(slots=slots, recent=8))


def _lasting(memory: Hippocampus, cue: np.ndarray) -> np.ndarray:
    return memory.read(memory.lasting, memory.key(cue))[0]


def test_one_exposure_is_enough_to_recall_what_came_next():
    memory = _hippocampus()
    cues = np.random.default_rng(0).normal(size=(20, 6))
    for i, cue in enumerate(cues):
        memory.store(cue, np.eye(3)[i % 3], lasting=True)
    for i, cue in enumerate(cues):
        assert _lasting(memory, cue).argmax() == i % 3


def test_a_similar_moment_recalls_the_memory_it_resembles():
    memory = _hippocampus()
    rng = np.random.default_rng(1)
    cue, other = rng.normal(size=6), rng.normal(size=6)
    memory.store(cue, np.eye(3)[0], lasting=True)
    memory.store(other, np.eye(3)[1], lasting=True)
    assert _lasting(memory, cue + 0.05 * rng.normal(size=6)).argmax() == 0


def test_familiarity_says_whether_a_moment_has_been_seen():
    memory = _hippocampus()
    rng = np.random.default_rng(3)
    seen = rng.normal(size=6)
    memory.store(seen, np.eye(3)[0], lasting=True)
    familiar = memory.read(memory.lasting, memory.key(seen))[1]
    strange = memory.read(memory.lasting, memory.key(rng.normal(size=6)))[1]
    assert familiar > 0.9 > strange


def test_recent_memory_is_not_drowned_out_by_old_look_alikes():
    memory = _hippocampus()
    cue = np.ones(6)
    for _ in range(40):
        memory.store(cue, np.eye(3)[0], lasting=True)
    memory.rest()
    memory.store(cue, np.eye(3)[1], lasting=True)
    assert memory.read(memory.fresh, memory.key(cue))[0].argmax() == 1


def test_nothing_lived_with_learning_off_reaches_lasting_memory():
    memory = _hippocampus()
    cue = np.ones(6)
    memory.store(cue, np.eye(3)[2], lasting=False)
    assert memory.read(memory.fresh, memory.key(cue))[0].argmax() == 2
    memory.rest()
    assert not memory.recall(cue).any()


def test_oldest_memories_give_way_when_the_store_is_full():
    memory = _hippocampus(slots=2)
    rng = np.random.default_rng(2)
    first = rng.normal(size=6)
    memory.store(first, np.eye(3)[0], lasting=True)
    for _ in range(2):
        memory.store(rng.normal(size=6), np.eye(3)[1], lasting=True)
    assert _lasting(memory, first).argmax() == 1


def test_a_continuous_body_gets_a_vector_and_learns_to_aim():
    train, held_out = make_family("reach", 0, "train"), make_family("reach", 0, "eval")
    brain = _brain(train)
    assert brain.act(train.reset(), 0.0, True).shape == (train.motor.size,)
    brain.end(None, 0.0, True, True)
    before = np.mean([run_episode(held_out, brain, learn=False)[0] for _ in range(100)])
    for _ in range(3000):
        run_episode(train, brain, learn=True)
    after = np.mean([run_episode(held_out, brain, learn=False)[0] for _ in range(100)])
    assert after > before


def test_all_bodies_share_one_prediction_core():
    a, b, _ = _two_bodies()
    assert a.foresight.cortex.core is b.foresight.cortex.core


def test_a_forecast_miss_is_large_for_the_unexpected():
    forecast = Forecast(6, 2, 0, ForecastConfig())
    for x in _stream(2, 3000):
        forecast.sense(x, learn=True)
    forecast.sense(np.eye(6)[0], learn=False)
    assert forecast.miss(np.eye(6)[5]) > forecast.miss(np.eye(6)[1])


def test_memory_takes_room_only_as_it_fills_and_keeps_what_it_held():
    memory = Hippocampus(6, 3, 0, HippocampusConfig(slots=5000, recent=8))
    cues = np.random.default_rng(5).normal(size=(1500, 6))
    assert len(memory.lasting.keys) < 5000
    for i, cue in enumerate(cues):
        memory.store(cue, np.eye(3)[i % 3], lasting=True)
    assert 1500 <= len(memory.lasting.keys) <= 5000
    assert _lasting(memory, cues[3]).argmax() == 0
    assert _lasting(memory, cues[1400]).argmax() == 1400 % 3


def test_a_lesson_from_one_moment_guides_the_next_similar_one():
    world = make_world("spirals", 0, "train")
    brain = _brain(world)
    obs = world.reset()
    brain.act(obs, 0.0, True)
    brain.end(obs, 1.0, True, True)
    assert brain.lessons.lasting.count == 1
    plain = brain.actor.sweep(brain.cue[:-1], brain.working.reading).output
    assert not np.allclose(brain._intend(brain.cue[:-1], brain.working.reading).output, plain)


def test_a_lesson_lesion_stores_and_recalls_nothing():
    world = make_world("spirals", 0, "train")
    brain = _brain(world, BrainConfig(habit=0.0))
    run_episode(world, brain, learn=True)
    assert brain.lessons.lasting.count == 0


def test_no_lessons_are_kept_when_learning_is_off():
    world = make_world("spirals", 0, "train")
    brain = _brain(world)
    run_episode(world, brain, learn=False)
    assert brain.lessons.lasting.count == 0


def test_memories_that_disagree_give_quieter_advice_than_memories_that_agree():
    cue = np.ones(6)
    agreeing, split = _hippocampus(), _hippocampus()
    for i in range(8):
        agreeing.store(cue, np.array([1.0, 0.0, 0.0]), lasting=True)
        split.store(cue, np.array([1.0, 0.0, 0.0]) * (1 if i % 2 else -1), lasting=True)
    assert np.linalg.norm(agreeing.advise(cue)) > 0.9
    assert np.linalg.norm(split.advise(cue)) < 0.01


def _taught(cfg=BrainConfig(), learn=True):
    """A brain that has lived the same rewarded moment several times."""
    world = make_world("spirals", 0, "train")
    brain = _brain(world, cfg)
    obs = world.reset()
    for _ in range(8):
        brain.act(obs, 0.0, learn)
        brain.end(obs, 1.0, True, learn)
    return brain


def _napless():
    """A brain that keeps moments for sleep but has not yet slept."""
    return _taught(BrainConfig(sleep=10_000))


def test_sleep_teaches_the_critic_from_remembered_moments():
    brain = _napless()
    scene, held = brain.cue[:-1], brain.held
    before = brain.critic.sweep(scene, held).output[0]
    brain.sleep()
    assert brain.critic.sweep(scene, held).output[0] > before  # the moment was rewarded


def test_sleep_keeps_each_lesson_as_it_is_now_understood():
    brain = _napless()
    before = brain.lessons.lasting.values[:8].copy()
    brain.sleep()
    assert not np.allclose(brain.lessons.lasting.values[:8], before)


def _remembering_corridors(thread, length=12, walks=1):
    """A brain that remembers walking a corridor, rewarded only at its end."""
    brain = BIB(BrainConfig(dreams=length * walks, thread=thread, habit=0.0, felt=0)).plug(
        NerveSpec(size=length), MotorSpec(size=2), 0)
    for _ in range(walks):
        for room in range(length):
            cue, last = np.append(np.eye(length)[room], 1.0), float(room == length - 1)
            moment = np.concatenate([cue, np.zeros(brain.held.size), [0.0], [last, last, last, -10.0]])
            brain.lessons.store(cue, np.zeros(2), True, moment)
    return brain


def test_dreams_that_run_backwards_carry_a_reward_back_to_where_it_began():
    def surprises(thread):
        """How surprised each room's dream is, latest room first, when every room is worth nothing yet."""
        brain, felt_by_room = _remembering_corridors(thread), []
        brain.critic.sweep = lambda x, aside=None: type("Nothing", (), {"output": np.zeros(1)})()
        brain.ganglia.relive = lambda before, action, felt, after, terminal, kinship: (
            felt_by_room.append(felt + 0.99 * after) or felt_by_room[-1])
        slots = iter(range(11, -1, -1))
        brain.lessons.dream = lambda rng, vivid: (lambda i: (i, brain.lessons.moment(i)))(next(slots))
        brain.sleep()
        return felt_by_room
    alone, threaded = surprises(1), surprises(12)
    assert alone[0] == 1.0 and not any(alone[1:])  # each room alone knows only its own step
    assert threaded[0] == 1.0 and all(a > b > 0 for a, b in zip(threaded, threaded[1:]))
    assert threaded[11] == pytest.approx((0.99 * 0.8) ** 11)


def test_a_thread_of_dreams_goes_back_only_to_where_its_episode_began():
    brain = _remembering_corridors(thread=12, length=6, walks=2)
    visited = []
    brain.lessons.dream = lambda rng, vivid: (11, brain.lessons.moment(11))
    brain._dream = lambda slot, moment, came: visited.append(slot) or 1.0
    brain.sleep()
    assert visited[:6] == [11, 10, 9, 8, 7, 6] and len(visited) == 12
    assert 5 not in visited  # the episode before is another thread


def test_dreams_do_not_age_the_brain():
    brain = _napless()
    age = (brain.ganglia.actor.ticks, brain.actor.core.ticks)
    brain.sleep()
    assert (brain.ganglia.actor.ticks, brain.actor.core.ticks) == age


def test_a_moment_is_kept_as_sensed_and_relived_as_the_senses_now_see_it():
    """What is usual for the senses keeps changing, so a memory is kept as it came in and is
    seen again through the senses as they are now adapted, as any new sight would be."""
    world = make_world("spirals", 0, "train")
    brain = _brain(world, BrainConfig(sleep=10_000, felt=0))
    for _ in range(6):
        obs = np.asarray(world.reset(), dtype=np.float64)
        brain.act(obs, 0.0, True)
        brain.end(obs, 1.0, True, True)
    moment = brain.lessons.moment((brain.lessons.lasting.count - 1) % brain.lessons.lasting.slots)
    assert np.allclose(moment[:obs.size], obs, atol=1e-6)
    assert np.allclose(brain._relived(moment)[0], brain.norm(obs), atol=1e-5)


def test_the_body_feels_exactly_the_last_commands_it_sent():
    """A push may land some ticks after it is sent, so the last few are felt as they were."""
    world = make_world("pendulum", 0, "train")
    brain = _brain(world, BrainConfig(felt=3))
    assert brain.norm.mean.size == world.nerves.size + 3 * world.motor.size
    obs, sent = world.reset(), []
    for _ in range(4):
        action = brain.act(obs, 0.0, True)
        sent.append(np.asarray(brain.motor.command(brain.before[0].output, action)))
    assert np.allclose(brain.felt, np.concatenate(sent[-1:-4:-1]))


def test_what_was_sent_is_forgotten_when_a_stretch_of_life_ends():
    world = make_world("pendulum", 0, "train")
    brain = _brain(world, BrainConfig(felt=3))
    obs = world.reset()
    brain.act(obs, 0.0, True)
    brain.end(obs, 0.0, True, True)
    assert not brain.felt.any()


def test_body_state_is_still_read_from_the_end_of_the_senses_when_commands_are_felt():
    world = make_world("survival", 0, "train")
    brain = _brain(world, BrainConfig(felt=3))
    assert brain.drives.intero == world.nerves.intero


def test_reading_symbols_feels_no_commands():
    world = make_world("text", 0, "train")
    assert _brain(world, BrainConfig(felt=3)).felt.size == 0


def test_a_brain_that_never_sleeps_keeps_no_moments():
    assert _taught(BrainConfig(sleep=0)).lessons.lasting.scenes.shape[1] == 0


def test_the_brain_sleeps_once_it_has_been_awake_long_enough():
    assert _taught(BrainConfig(sleep=4)).slept >= 1


def test_a_sleep_lesion_never_sleeps():
    assert _taught(BrainConfig(sleep=0)).slept == 0


def test_the_brain_does_not_sleep_when_learning_is_off():
    assert _taught(BrainConfig(sleep=4), learn=False).slept == 0


def test_a_dream_teaches_the_actor_only_as_far_as_it_would_still_act_that_way():
    def moved(kinship):
        brain = _napless()
        x, held = brain.cue[:-1], brain.held
        before = brain.actor.sweep(x, held)
        brain.ganglia.relive((before, brain.critic.sweep(x, held)), 0, 5.0, 0.0, True, kinship)
        return np.linalg.norm(brain.actor.sweep(x, held).output - before.output)
    assert moved(1.0) > 0
    assert moved(0.0) == 0


@pytest.mark.parametrize("kind", ["discrete", "continuous"])
def test_an_action_is_likeliest_under_the_output_that_intends_it(kind):
    motor = motor_for(kind)
    near, far = np.array([2.0, 0.0, 0.0]), np.array([0.0, 2.0, 0.0])
    action = 0 if kind == "discrete" else near
    assert motor.likelihood(near, action) > motor.likelihood(far, action)


def _switches(ticks=3000):
    """A cerebellum that has lived in a world where each action lights its own lamp."""
    model, rng = Cerebellum(4, 2, 0, CerebellumConfig()), np.random.default_rng(0)
    for _ in range(ticks):
        x, a = rng.normal(size=4), int(rng.integers(2))
        after = x.copy()
        after[a] += 2.0
        model.learn(x, np.eye(2)[a], after, float(a), False)
    return model


def test_the_cerebellum_learns_what_each_action_leads_to():
    model, x = _switches(), np.zeros(4)
    for a in range(2):
        ahead = model.imagine(x, np.eye(2)[a])
        assert ahead.senses.argmax() == a
        assert abs(ahead.reward - a) < 0.3


def test_the_cerebellum_is_not_trusted_until_it_guesses_well():
    assert _switches(0).trust == 0
    assert _switches().trust > 0.5


class _Told:
    """Stands in for a cerebellum: the first action is rewarded, and trust is as given."""

    def __init__(self, trust=1.0):
        self.trust = trust

    def fan(self, xs, commands):
        got = [[self.imagine(x, c) for c in tried] for x, tried in zip(xs, commands)]
        return tuple(np.array([[pick(g) for g in row] for row in got])
                     for pick in (lambda g: g.senses, lambda g: g.reward, lambda g: g.ending))

    def imagine(self, x, command):
        return Imagined(x, float(command[0]), 0.0)


def _imagining(model, depth=2, proven=True):
    mind = Imagination(model, lambda x: 0.0, lambda xs, outs: outs, motor_for("discrete"),
                       0.99, depth, 0)
    if proven:  # dopamine has borne its advice out
        mind.lean(np.zeros(3), np.zeros(3))
        mind.standing.commit(np.array([1.0, 0.0, 0.0]))
        mind.standing.check(mind.standing.promised)
    return mind


def test_imagination_leans_towards_the_action_expected_to_pay():
    lean = _imagining(_Told()).lean(np.zeros(3), np.zeros(3))
    assert lean.argmax() == 0 and lean[1] < 0


def test_imagination_stays_silent_about_a_model_it_cannot_trust():
    assert not _imagining(_Told(trust=0.0)).lean(np.zeros(3), np.zeros(3)).any()


class _Hidden(_Told):
    """Reward waits only behind the second action, and only once the first has been taken."""

    def imagine(self, x, command):
        after = x.copy()
        after[0] += command[0]
        return Imagined(after, float(x[0] > 0 and command[1] > 0), 0.0)


def test_imagination_looks_further_than_one_action_ahead():
    assert not _imagining(_Hidden(), depth=1).lean(np.zeros(2), np.zeros(2)).any()
    assert _imagining(_Hidden(), depth=2).lean(np.zeros(2), np.zeros(2)).argmax() == 0


def test_imagination_asks_the_actor_only_about_scenes_it_will_act_in():
    asked = []

    def intent(scenes, wants):
        asked.extend(scenes)
        return wants

    motor = motor_for("continuous")
    mind = Imagination(_Told(), lambda x: 0.0, intent, motor, 0.99, 2, 0)
    mind.lean(np.zeros(3), np.zeros(1))
    assert len(asked) == len(motor.options(np.zeros(1), np.random.default_rng(0)))


def test_an_intended_movement_stays_within_reach_however_strong_the_drive():
    motor, rng = motor_for("continuous"), np.random.default_rng(0)
    drive = np.array([50.0, -50.0, 0.2])
    assert np.all(np.abs(motor.choose(drive, False, rng)) <= 1.0)
    assert motor.choose(drive, False, rng)[2] == pytest.approx(np.tanh(0.2))


def test_exploring_near_the_edge_of_reach_credits_no_direction_by_itself():
    motor, rng = motor_for("continuous"), np.random.default_rng(0)
    drive = np.array([1.5])
    credits = [motor.credit(drive, motor.choose(drive, True, rng))[0] for _ in range(20_000)]
    assert abs(np.mean(credits)) < 0.01 * np.std(credits)


def test_a_movement_credits_the_drive_towards_what_was_done():
    motor = motor_for("continuous")
    assert motor.credit(np.zeros(1), np.array([0.5]))[0] > 0
    assert motor.credit(np.zeros(1), np.array([-0.5]))[0] < 0


def test_a_saturated_drive_is_hardly_moved_by_what_was_done():
    motor = motor_for("continuous")
    free = abs(motor.credit(np.zeros(1), np.array([-0.5]))[0])
    held = abs(motor.credit(np.array([6.0]), np.array([0.5]))[0])
    assert held < 0.01 * free


class _Track(_Told):
    """A body on a line that each movement shifts; reward grows nearer the mark at 2."""

    def imagine(self, x, command):
        after = x + 0.5 * command
        return Imagined(after, -abs(float(after[0]) - 2.0), 0.0)


def _rehearsing(model=None):
    return Imagination(model or _Track(), lambda x: 0.0, lambda xs, outs: outs,
                       motor_for("continuous"), 0.99, 3, 0, course=10, paths=64, size=1)


def test_rehearsing_courses_of_movement_finds_the_way_to_a_distant_mark():
    mind = _rehearsing()
    for _ in range(5):
        planned = mind.rehearse(np.zeros(1), np.zeros(1))
    assert planned[0] > 0.5 and np.all(np.abs(mind.plan) <= 1.0)


def test_a_rested_mind_forgets_the_course_it_planned():
    mind = _rehearsing()
    mind.rehearse(np.zeros(1), np.zeros(1))
    mind.rest()
    assert mind.plan.shape == (10, 1) and not mind.plan.any()


def test_a_moving_brain_follows_a_rehearsed_course_as_far_as_its_cerebellum_is_trusted():
    world = make_world("pendulum", 0, "train")
    brain = _brain(world)
    brain.imagination.rehearse = lambda x, intended: np.array([0.8])
    brain.cerebellum = _Told(trust=0.5)
    acted = brain.actor.sweep(np.zeros(3), brain.working.reading)
    acted.output = np.zeros(1)
    planned = brain._plan(np.zeros(3), acted, True)
    assert np.tanh(planned.output[0]) == pytest.approx(0.4)


def test_a_movement_leans_towards_the_better_of_the_movements_tried():
    motor, out = motor_for("continuous"), np.zeros(2)
    options = [np.array([1.0, 0.0]), np.array([-1.0, 0.0])]
    assert motor.lean(out, options, np.array([1.0, 0.0]))[0] > 0


def test_the_cerebellum_learns_only_while_the_brain_learns():
    world = make_world("cartpole", 0, "train")
    learning, watching = _brain(world), _brain(world)
    run_episode(world, learning, learn=True)
    run_episode(world, watching, learn=False)
    assert learning.cerebellum.ticks > 0 and watching.cerebellum.ticks == 0


def test_a_foresight_lesion_imagines_nothing():
    world = make_world("cartpole", 0, "train")
    brain = _brain(world, BrainConfig(foresight=0.0))
    run_episode(world, brain, learn=True)
    assert brain.cerebellum.ticks == 0


def test_a_rare_reward_is_judged_at_its_own_size_rather_than_inflated():
    faint, rare = Range(1_000.0), Range(1_000.0)
    for tick in range(5_000):
        faint(0.01)
        rare(0.5 if tick % 50 == 0 else 0.0)
    assert faint.read(0.01) == pytest.approx(1.0)
    assert 0.9 < rare.read(0.5) < 1.2
    assert rare.felt(1.0) == pytest.approx(rare.peak)


def test_a_cerebellum_with_a_sense_of_scale_judges_faint_rewards_as_well_as_strong_ones():
    def judged(size):
        model = Cerebellum(4, 2, 0, CerebellumConfig(adaptive=1000.0))
        rng = np.random.default_rng(0)
        for _ in range(3000):
            x, a = rng.normal(size=4), int(rng.integers(2))
            after = x.copy()
            after[a] += 2.0
            model.learn(x, np.eye(2)[a], after, size * a, False)
        alone = [model.imagine(np.zeros(4), np.eye(2)[a]).reward for a in range(2)]
        fanned = model.fan(np.zeros((1, 4)), np.eye(2)[None])[1][0]
        assert np.allclose(alone, fanned)
        return np.array(alone) / size
    assert np.allclose(judged(0.01), judged(1.0), atol=0.05)


def test_rehearsal_teaches_the_cerebellum_more_from_the_same_experience():
    def missed(rehearsals):
        model = Cerebellum(4, 2, 0, CerebellumConfig(rehearsals=rehearsals))
        rng = np.random.default_rng(0)
        for _ in range(300):
            x, a = rng.normal(size=4), int(rng.integers(2))
            after = x.copy()
            after[a] += 2.0
            model.learn(x, np.eye(2)[a], after, float(a), False)
        return sum(abs(model.imagine(np.zeros(4), np.eye(2)[a]).senses[a] - 2.0) for a in range(2))
    assert missed(4) < missed(0)


def test_reward_is_judged_from_where_an_action_leads():
    model = _switches()
    lit = model.judge.sweep(np.concatenate([np.zeros(4), [0.0, 2.0, 0.0, 0.0]])).output[0]
    dark = model.judge.sweep(np.concatenate([np.zeros(4), [2.0, 0.0, 0.0, 0.0]])).output[0]
    assert lit > dark + 0.5


def test_imagination_stays_silent_until_dopamine_has_borne_it_out():
    assert not _imagining(_Told(), proven=False).lean(np.zeros(3), np.zeros(3)).any()


def test_imagination_loses_its_say_when_dopamine_keeps_proving_it_wrong():
    mind = _imagining(_Told())
    for _ in range(3000):
        mind.standing.commit(np.array([1.0, 0.0, 0.0]))
        mind.standing.check(-mind.standing.promised)
    assert mind.skill == 0


class _Patient(_Told):
    """The second action pays at once and ends things; the first pays more, one step later."""

    def imagine(self, x, command):
        after = x.copy()
        after[0] += command[0]
        if command[1] > 0:
            return Imagined(after, 1.0, 1.0)
        return Imagined(after, 1.5 * float(x[0] > 0), 0.0)


def test_imagination_prefers_a_reward_sooner_when_it_is_unsure_of_its_model():
    sure = _imagining(_Patient(trust=1.0)).lean(np.zeros(2), np.zeros(2))
    unsure = _imagining(_Patient(trust=0.5)).lean(np.zeros(2), np.zeros(2))
    assert sure.argmax() == 0  # worth waiting for when the future is certain
    assert unsure.argmax() == 1


def test_imagining_many_actions_at_once_matches_imagining_each_alone():
    model, rng = _switches(200), np.random.default_rng(1)
    xs, commands = rng.normal(size=(3, 4)), rng.normal(size=(3, 2, 2))
    senses, reward, ending = model.fan(xs, commands)
    for b in range(3):
        for k in range(2):
            alone = model.imagine(xs[b], commands[b, k])
            assert np.allclose(senses[b, k], alone.senses)
            assert np.isclose(reward[b, k], alone.reward) and np.isclose(ending[b, k], alone.ending)


def test_a_cortex_answers_many_inputs_as_it_answers_each_alone():
    cortex = PredictiveCortex(5, (8, 8), 3, np.random.default_rng(0))
    xs = np.random.default_rng(1).normal(size=(4, 5))
    assert np.allclose(cortex.many(xs), [cortex.sweep(x).output for x in xs])


def test_a_brain_whose_life_never_pauses_still_sleeps_in_the_end():
    world = make_family("grid", 820, "train")
    brain = _brain(world, BrainConfig(sleep=20, dreams=5))
    obs, reward = world.reset(), 0.0

    for tick in range(60):  # one unbroken stream: the brain is never told anything ended
        obs, reward, terminal, over = world.step(brain.act(obs, reward, learn=True))
        if terminal or over:
            obs = world.reset()

    assert brain.slept >= 1 and brain.awake < 40


def _told(brain, world, steps):
    """Live through the arena's two calls, and return what the brain did."""
    did, obs, reward = [], world.reset(), 0.0
    for _ in range(steps):
        did.append(brain.act(obs, reward, learn=True))
        obs, reward, terminal, over = world.step(did[-1])
        if terminal or over:
            brain.end(obs, reward, terminal, learn=True)
            obs, reward = world.reset(), 0.0
    return np.array(did)


def _ticked(brain, world, steps):
    """Live the same life through the one tick."""
    did, obs, reward = [], world.reset(), 0.0
    for _ in range(steps):
        did.append(brain.tick(obs, reward))
        obs, reward, terminal, over = world.step(did[-1])
        if terminal or over:
            assert brain.tick(obs, reward, pause=True, final=terminal) is None
            obs, reward = world.reset(), 0.0
    return np.array(did)


@pytest.mark.parametrize("family", ["grid", "reach"])
def test_a_life_of_ticks_is_the_same_life_as_one_of_episodes(family):
    one, other = make_family(family, 820, "train"), make_family(family, 820, "train")
    cfg = BrainConfig(sleep=40, dreams=10)
    assert np.array_equal(_told(_brain(one, cfg), one, 150), _ticked(_brain(other, cfg), other, 150))


def test_a_pause_closes_the_thought_in_flight():
    world = make_family("grid", 820, "train")
    brain = _brain(world)
    brain.tick(world.reset())
    assert brain.before is not None

    brain.tick(None, pause=True)

    assert brain.before is None


def test_predicting_one_stream_teaches_the_core_another_stream_uses():
    bib = BIB(BrainConfig(forecast=ForecastConfig(hidden=(64, 64))))  # a deep forecast has a core
    first, second = make_family("chain", 820, "train"), make_family("copy", 820, "train")
    a = bib.plug(first.nerves, first.motor, 0)
    b = bib.plug(second.nerves, second.motor, 0)
    core = a.foresight.cortex.core
    assert core is b.foresight.cortex.core and core.weights
    before = [w.copy() for w in core.weights]
    for _ in range(3):
        prediction_episode(second, b, learn=True)
    assert any(not np.array_equal(w, v) for w, v in zip(before, core.weights))


@pytest.mark.parametrize("name", ["spirals", "pong", "survival", "bandit", "text", "cartpole",
                                  "acrobot", "family:grid", "family:nesting", "family:chain",
                                  "family:signal", "family:needs", "family:reroute"])
def test_narrow_senses_keep_their_whole_history(name):
    world = (make_family(name.split(":")[1], 820, "train") if name.startswith("family:")
             else make_world(name, 0, "train"))
    brain = _brain(world)
    assert brain.foresight.spans == ForecastConfig().spans
    felt = 0 if world.nerves.kind == "categorical" else BrainConfig().felt * world.motor.size
    assert brain.foresight.seen == (world.nerves.size + felt) * BrainConfig().memory
    assert brain.cerebellum.gated


def test_very_wide_senses_are_kept_with_less_history_so_each_neuron_hears_a_bounded_few():
    world = make_world("seaquest", 0, "train")
    brain = _brain(world)
    assert brain.foresight.cortex.weights[0].shape[1] < 5 * world.nerves.size
    assert not brain.cerebellum.gated
    brain.act(world.reset(), 0.0, True)
    assert brain.act(world.step(0)[0], 0.0, True) in range(world.motor.size)
