import pytest

from arena.benchmark import report, share, verdicts


def _row(agent, world, final):
    return {"agent": agent, "world": world, "seed": 0, "final": final}


def test_share_places_random_at_zero_and_the_best_rival_at_one():
    assert share(5.0, 0.0, 10.0, lower_is_better=False) == pytest.approx(0.5)
    assert share(3.0, 6.0, 2.0, lower_is_better=True) == pytest.approx(0.75)


def test_the_best_rival_is_the_highest_scorer_or_the_lowest_in_bits():
    rows = [_row("random", "pong", -1.0), _row("dqn", "pong", 5.0), _row("ppo", "pong", 9.0),
            _row("bib3", "pong", 7.0), _row("random", "text", 6.0), _row("gru", "text", 2.0),
            _row("transformer", "text", 1.5), _row("bib3", "text", 2.6)]
    got = {v["world"]: v for v in verdicts(rows)}
    assert got["pong"]["best"] == "ppo" and got["pong"]["share"] == pytest.approx(0.8)
    assert got["text"]["best"] == "transformer" and got["text"]["share"] == pytest.approx(3.4 / 4.5)


def test_report_marks_worlds_below_the_floor_and_the_smallest_share():
    rows = [_row("random", "pong", 0.0), _row("ppo", "pong", 10.0), _row("bib3", "pong", 5.0)]
    text = report(rows)
    assert "FAIL" in text and "smallest share): 0.50" in text


def test_a_world_where_no_rival_beats_random_is_left_out_of_the_floor():
    rows = [_row("random", "chess", -4.0), _row("ppo", "chess", -5.0), _row("bib3", "chess", -3.0),
            _row("random", "pong", 0.0), _row("ppo", "pong", 10.0), _row("bib3", "pong", 9.0)]
    text = report(rows)
    assert "no rival beat random" in text and "1 of 1" in text
