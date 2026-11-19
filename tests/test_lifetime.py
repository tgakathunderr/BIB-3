"""One brain, one lifetime, every kind of world: forgetting and transfer."""
import math

import pytest

from arena.lifetime import Stage, run_alone, run_lifetime, transfer_share

TINY = 0.002


def test_a_lifetime_rescores_every_earlier_world_after_each_new_one():
    order = (Stage("family", "reflex"), Stage("world", "bandit"), Stage("world", "text"))
    run = run_lifetime(820, order, scale=TINY)
    assert [list(row) for row in run["scores"]] == [
        ["family:reflex"], ["family:reflex", "world:bandit"],
        ["family:reflex", "world:bandit", "world:text"]]
    assert set(run["auc"]) == {"family:reflex", "world:bandit", "world:text"}


def test_a_world_alone_is_learned_by_a_newborn_brain_on_the_same_budget():
    alone = run_alone(820, Stage("family", "reflex"), scale=TINY)
    assert set(alone) == {"auc", "final"}


def test_family_scores_are_shares_from_random_to_best():
    run = run_lifetime(820, (Stage("family", "grid"),), scale=TINY)
    assert -1.5 < run["scores"][0]["family:grid"] < 1.5


def test_transfer_is_the_gain_in_learning_speed_as_a_share_of_the_lead_over_random():
    assert transfer_share(after=0.75, alone=0.5, floor=0.0, best=1.0) == pytest.approx(0.25)
    assert transfer_share(after=0.25, alone=0.5, floor=0.0, best=1.0) == pytest.approx(-0.25)


def test_transfer_has_no_score_where_there_is_no_room_to_measure_it():
    assert math.isnan(transfer_share(after=1.0, alone=1.0, floor=1.0, best=1.0))
