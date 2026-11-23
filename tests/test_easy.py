"""The brain on a developer's own data, through bib3.easy."""
import numpy as np
import pytest

from bib3.easy import Mind, Symbols, Series, Agent


def test_a_reader_learns_what_follows_each_symbol():
    reader = Symbols("abc")
    reader.read("abc" * 1500)
    reader.read("a", learn=False)
    odds = reader.odds()
    assert set(odds) == {"a", "b", "c"} and sum(odds.values()) == pytest.approx(1.0)
    assert max(odds, key=odds.get) == "b"


def test_a_reader_can_read_any_list_of_tokens():
    reader = Symbols(["the", "cat", "sat"])
    reader.read(["the", "cat", "sat"] * 300)
    reader.read(["the"], learn=False)
    assert reader.guess() == "cat"


def test_writing_continues_in_the_readers_own_symbols():
    reader = Symbols("ab ")
    reader.read("ab " * 200)
    written = reader.write(30, start="a")
    assert len(written) == 30 and set(written) <= {"a", "b", " "}


def test_a_symbol_outside_the_alphabet_is_refused_clearly():
    with pytest.raises(ValueError, match="not in the alphabet"):
        Symbols("ab").read("abz")


def test_a_series_learns_what_comes_next():
    series = Series(2)
    for i in range(3000):
        series.learn([1.0, 0.0] if i % 2 else [0.0, 1.0])
    series.learn([0.0, 1.0], learn=False)
    assert np.argmax(series.next()) == 0


def test_a_series_refuses_vectors_of_the_wrong_width():
    with pytest.raises(ValueError, match="2 values"):
        Series(2).learn([1.0, 2.0, 3.0])


def test_an_agent_learns_which_action_pays():
    agent, rng, reward, chosen = Agent(senses=2, actions=2), np.random.default_rng(0), 0.0, []
    for _ in range(3000):
        action = agent.act(rng.normal(size=2), reward)
        reward = 1.0 if action == 1 else 0.0
        chosen.append(action)
    assert np.mean(chosen[-500:]) > 0.6


def test_a_continuous_agent_returns_a_vector():
    agent = Agent(senses=3, actions=2, continuous=True)
    assert agent.act(np.zeros(3), 0.0).shape == (2,)
    agent.end(np.zeros(3), 1.0, final=True)


def test_everything_made_from_one_mind_shares_its_core():
    mind = Mind()
    first, second = mind.agent(senses=3, actions=2), mind.agent(senses=5, actions=4)
    assert first.body.actor.core is second.body.actor.core


def test_a_reader_can_be_saved_and_woken(tmp_path):
    reader = Symbols("abc")
    reader.read("abc" * 300)
    reader.save(tmp_path / "reader.npz")
    woken = Symbols("abc")
    woken.load(tmp_path / "reader.npz")
    reader.read("a", learn=False)
    woken.read("a", learn=False)
    assert reader.odds() == pytest.approx(woken.odds())
