"""Rhythm: phase cells that keep a running count, each listening on its own beat."""
import numpy as np

from arena.protocol import MotorSpec, NerveSpec
from bib3 import BIB, BrainConfig
from bib3.rhythm import Rhythm, RhythmConfig

SYMBOLS, WORTH, BEAT = 5, np.array([3, 0, 4, 1, 2]), 4  # every 4th symbol is the running total


def _stream(rng, blocks=24):
    """Entries at random, and every BEAT-th symbol the running total of their worth, wrapped."""
    total, out = 0, []
    for _ in range(blocks):
        entries = rng.integers(SYMBOLS, size=BEAT - 1)
        total = (total + int(WORTH[entries].sum())) % SYMBOLS
        out += [*entries.tolist(), total]
    return out


def _lived(cfg=RhythmConfig(), episodes=1500, seed=0):
    rng, rhythm = np.random.default_rng(seed), Rhythm(SYMBOLS, seed, cfg)
    for _ in range(episodes):
        for symbol in _stream(rng):
            rhythm.sense(symbol, True)
        rhythm.rest()
    return rhythm


def test_a_running_total_kept_over_a_whole_stretch_of_life_is_foretold():
    rhythm, rng = _lived(), np.random.default_rng(99)
    named = tries = 0
    for _ in range(20):
        for t, symbol in enumerate(_stream(rng)):
            if t % BEAT == BEAT - 1:
                odds, heed = rhythm.expect()
                named += int(odds.argmax() == symbol)
                tries += 1
            rhythm.sense(symbol, False)
        rhythm.rest()
    assert named / tries > 0.9


def test_nothing_is_heeded_where_no_beat_foretells_anything():
    rng, rhythm = np.random.default_rng(1), Rhythm(SYMBOLS, 0, RhythmConfig())
    for _ in range(300):
        for symbol in rng.integers(SYMBOLS, size=96):
            rhythm.sense(int(symbol), True)
        rhythm.rest()
    assert rhythm.expect()[1] < 0.1


def test_what_it_expects_is_a_distribution():
    odds, heed = _lived(episodes=50).expect()
    assert odds.shape == (SYMBOLS,) and np.isclose(odds.sum(), 1.0) and 0.0 <= heed <= 1.0


def test_a_rhythm_lesion_heeds_nothing():
    rhythm = Rhythm(SYMBOLS, 0, RhythmConfig(longest=0))
    rhythm.sense(1, True)
    assert rhythm.expect()[1] == 0.0


def test_a_brain_reading_symbols_mixes_in_what_its_rhythm_expects():
    brain = BIB(BrainConfig()).plug(NerveSpec(size=SYMBOLS, kind="categorical"), MotorSpec(size=1), 0)
    assert brain.rhythm is not None
    brain.act(np.eye(SYMBOLS)[2], 0.0, True)
    assert np.isclose(brain.predict().sum(), 1.0)
    assert BIB(BrainConfig()).plug(NerveSpec(size=4), MotorSpec(size=2), 0).rhythm is None
