import numpy as np

from bib3.drives import Vitality

WILL, GAMMA = 0.001, 0.99


def _lives(sense, lives=300, span=10):
    """Lives in which one sense runs down from full to empty, and then life ends."""
    for _ in range(lives):
        for left in range(span, 0, -1):
            sense.feel(np.array([left / span, 0.5]), False, True)
        sense.feel(None, True, True)
    return sense


def test_a_sense_that_runs_down_before_the_end_is_found_to_be_life_left():
    sense = _lives(Vitality(2, WILL, GAMMA, 0.3))
    full, empty = np.array([1.0, 0.5, 1.0]), np.array([0.1, 0.5, 1.0])
    assert sense.reading @ full > sense.reading @ empty + WILL


def test_being_restored_feels_good_at_once_and_the_end_coming_feels_bad():
    sense = _lives(Vitality(2, WILL, GAMMA, 0.3))
    sense.feel(np.array([0.2, 0.5]), False, False)
    restored = sense.feel(np.array([1.0, 0.5]), False, False)
    sense.rest()
    sense.feel(np.array([0.9, 0.5]), False, False)
    cut_short = sense.feel(None, True, False)
    assert restored > WILL and cut_short < 0.0


def test_without_a_will_to_live_nothing_is_felt():
    sense = Vitality(2, 0.0, GAMMA, 0.3)
    sense.feel(np.ones(2), False, True)
    assert sense.feel(np.ones(2), False, True) == 0.0 and sense.feel(None, True, True) == 0.0


def test_a_pause_is_not_an_end():
    sense = _lives(Vitality(2, WILL, GAMMA, 0.3))
    before = sense.reading.copy()
    sense.feel(np.array([1.0, 0.5]), False, True)
    assert sense.feel(None, False, True) == 0.0
    assert np.array_equal(sense.reading, before) or np.allclose(sense.reading, before, atol=1e-3)
