"""Continual learning through one body: tasks, metrics, memory counts and fairness."""
import math

import numpy as np
import pytest

from arena import continual as cl
from arena import metrics
from arena.data import mnist
from arena.worlds import mnist_worlds as mw

TINY = cl.DigitPlan("split", 820, per_task=12, test_per_task=10)


# ---------------------------------------------------------------- metrics

R = [[0.9, 0.1, 0.1],
     [0.6, 0.8, 0.2],
     [0.5, 0.7, 0.9]]


def test_average_accuracy_is_the_mean_of_the_last_row():
    assert metrics.average_accuracy(R) == pytest.approx((0.5 + 0.7 + 0.9) / 3)


def test_backward_transfer_is_how_much_earlier_tasks_changed_by_the_end():
    assert metrics.backward_transfer(R) == pytest.approx(((0.5 - 0.9) + (0.7 - 0.8)) / 2)


def test_forward_transfer_compares_a_task_just_before_it_is_learned_with_a_newborn():
    before = [0.1, 0.1, 0.1]
    assert metrics.forward_transfer(R, before) == pytest.approx(((0.1 - 0.1) + (0.2 - 0.1)) / 2)


def test_kept_share_is_the_part_of_the_lead_over_the_floor_still_there():
    assert metrics.kept_shares(R, [0.1, 0.1, 0.1]) == pytest.approx([0.4 / 0.8, 0.6 / 0.7])


def test_metrics_refuse_a_matrix_that_is_not_square():
    with pytest.raises(ValueError):
        metrics.average_accuracy([[0.1, 0.2]])


def test_transfer_has_no_value_with_a_single_task():
    assert math.isnan(metrics.backward_transfer([[0.5]]))


# ---------------------------------------------------------------- tasks

def test_permutations_are_fixed_by_the_seed_and_differ_between_tasks():
    a, b = mw.tasks("permuted", 820), mw.tasks("permuted", 820)
    assert a[0].permutation is None
    for x, y in zip(a[1:], b[1:]):
        assert np.array_equal(x.permutation, y.permutation)
    assert not np.array_equal(a[1].permutation, a[2].permutation)
    assert not np.array_equal(a[1].permutation, mw.tasks("permuted", 821)[1].permutation)


def test_split_mnist_classes_partition_the_ten_digits():
    classes = [c for t in mw.tasks("split", 820) for c in t.classes]
    assert sorted(classes) == list(range(10))


def test_training_streams_never_touch_the_validation_images():
    task = mw.tasks("split", 820)[0]
    ids = mw.train_ids(task, 820, 0, 500)
    assert ids.max() < len(mnist.load("train")[1]) - mw.VALIDATION
    assert len(set(ids.tolist())) == 500


def test_a_digit_world_rewards_the_right_digit_only():
    task = mw.tasks("split", 820)[0]
    world = mw.DigitWorld(task, "test", mw.test_ids(task, 3))
    world.reset()
    label = world._label
    assert world.step(label)[1] == 1.0
    world.reset()
    assert world.step((world._label + 1) % 10)[1] == -1.0
    assert mw.accuracy(1.0) == 1.0 and mw.accuracy(-1.0) == 0.0


def test_a_bad_checksum_is_refused(tmp_path):
    name = "t10k-labels-idx1-ubyte.gz"
    (tmp_path / name).write_bytes(b"not mnist")
    with pytest.raises(mnist.ChecksumError):
        mnist.checked(name, tmp_path)


# ---------------------------------------------------------------- one body, fair memory

def test_every_task_goes_through_one_socket(monkeypatch):
    seen = []
    real = cl.run_episode

    def spy(world, sock, learn):
        seen.append(id(sock))
        return real(world, sock, learn)

    monkeypatch.setattr(cl, "run_episode", spy)
    cl.run_digits_socket("bib3base-mem200", TINY)
    assert len(set(seen)) == 1


def test_a_run_gives_a_square_matrix_and_a_memory_count_per_task():
    row = cl.run_digits_socket("bib3base-mem200", TINY)
    assert np.asarray(row["r"]).shape == (mw.TASKS, mw.TASKS)
    assert len(row["before"]) == mw.TASKS
    assert len(row["memory"]) == mw.TASKS
    assert row["label"].startswith("BIB-3 Base")


def test_capped_memory_never_holds_more_than_200_per_task():
    cfg = cl.bib_config("bib3base-mem200", mw.TASKS)
    assert cfg.lessons == cl.MEMORY_PER_TASK * mw.TASKS
    assert cfg.forecast.episodes.slots == cl.MEMORY_PER_TASK * mw.TASKS
    row = cl.run_digits_socket("bib3base-mem200", TINY)
    for k, held in enumerate(row["memory"], start=1):
        assert held["lessons"] <= cl.MEMORY_PER_TASK * mw.TASKS
        assert held["lessons"] <= TINY.per_task * k  # one lesson per image, at most


def test_no_memory_arm_keeps_nothing_and_never_sleeps():
    cfg = cl.bib_config("bib3base-nomem", mw.TASKS)
    assert cfg.habit == 0.0 and cfg.sleep == 0
    row = cl.run_digits_socket("bib3base-nomem", TINY)
    assert all(m["lessons"] <= 1 and m["sleeps"] == 0 for m in row["memory"])


def test_every_arm_sees_the_same_images_in_the_same_order_once():
    brain = cl.run_digits_socket("bib3base-nosleep", TINY)
    rival = cl.run_digits_rival("finetune", TINY, lr=0.01)
    assert brain["shown"] == rival["shown"]
    for shown in brain["shown"]:
        assert len(shown) == len(set(shown)) == TINY.per_task


def test_every_arm_is_labelled_for_the_model_not_the_architecture():
    for arm in cl.BIB_ARMS:
        assert cl.LABELS[arm].startswith("BIB-3 Base")
        assert arm.startswith("bib3base")


def test_rivals_give_a_matrix_and_replay_counts_what_it_keeps():
    row = cl.run_digits_rival("replay200", TINY, lr=0.01, memory=5)
    assert np.asarray(row["r"]).shape == (mw.TASKS, mw.TASKS)
    assert [m["images"] for m in row["memory"]] == [5 * k for k in range(1, mw.TASKS + 1)]
    joint = cl.run_digits_rival("joint", TINY, lr=0.01)
    assert len(joint["r"]) == 1


# ---------------------------------------------------------------- MinAtar through one body

def test_every_game_fits_one_body_of_1000_nerves_and_6_actions():
    from arena.worlds.minatar_worlds import SHARED_ORDER, SharedMinAtarWorld
    for game in SHARED_ORDER:
        world = SharedMinAtarWorld(game, 820, "train")
        obs = world.reset()
        assert obs.shape == (1000,)
        assert world.actions == list(range(6))
        assert world.step(5)[0].shape == (1000,)


@pytest.mark.slow
def test_a_short_minatar_run_gives_a_square_matrix():
    row = cl.run_minatar("bib3base", cl.GamePlan(820, steps=300, episodes=1))
    assert np.asarray(row["r"]).shape == (5, 5)


def test_a_game_plan_plays_every_game_in_order_unless_told_otherwise():
    from arena.worlds.minatar_worlds import SHARED_ORDER
    assert cl.GamePlan(820, steps=1, episodes=1).games == SHARED_ORDER


@pytest.mark.slow
def test_one_game_alone_through_the_shared_body_is_labelled_apart():
    row = cl.run_minatar("random", cl.GamePlan(820, steps=200, episodes=1, games=("freeway",)))
    assert row["bench"] == "minatar-alone"
    assert row["games"] == ["freeway"]
    assert np.asarray(row["r"]).shape == (1, 1)
