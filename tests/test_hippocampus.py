"""Lasting memory must stay quick to search as it fills, and still find what a
search of every memory would find."""
import numpy as np
import pytest

from bib3.hippocampus import Hippocampus, HippocampusConfig, Store
from bib3.lasting import load, save

SLOTS = 8_000


@pytest.fixture
def landmarks(monkeypatch):
    """The same machinery as a full-sized memory, at a size a test can fill quickly."""
    monkeypatch.setattr(Store, "DIRECT", 1_000)
    monkeypatch.setattr(Store, "LANDMARKS", 64)
    monkeypatch.setattr(Store, "VISITS", 6)
    monkeypatch.setattr(Store, "FILING", 500)


def _clustered(n: int, rng: np.random.Generator) -> np.ndarray:
    """Moments come in kinds, as they do in any world."""
    kinds = rng.normal(size=(50, 20))
    return kinds[rng.integers(0, 50, n)] + 0.5 * rng.normal(size=(n, 20))


def _filled(cues: np.ndarray) -> Hippocampus:
    memory = Hippocampus(cues.shape[1], 3, 0, HippocampusConfig(slots=SLOTS))
    for i, cue in enumerate(cues):
        memory.store(cue, np.full(3, float(i)), lasting=True)
    return memory


def _visit(memory: Hippocampus, cue: np.ndarray):
    return memory.lasting.nearest(memory.key(cue).astype(np.float32))


def test_a_small_memory_visits_every_memory():
    cues = np.random.default_rng(0).normal(size=(2_000, 20))
    slots, match = _visit(_filled(cues), cues[5])
    assert sorted(slots) == list(range(2_000))


def test_a_full_memory_visits_few_of_its_memories(landmarks):
    rng = np.random.default_rng(0)
    slots, _ = _visit(_filled(_clustered(SLOTS, rng)), rng.normal(size=20))
    assert len(slots) < 0.25 * SLOTS


def test_landmarks_find_what_a_search_of_every_memory_finds(landmarks):
    rng = np.random.default_rng(1)
    cues = _clustered(SLOTS + 1_000, rng)  # the oldest thousand have given way
    memory = _filled(cues)
    shared, best = [], []
    for cue in cues[rng.integers(1_000, len(cues), 200)] + 0.3 * rng.normal(size=(200, 20)):
        slots, match = _visit(memory, cue)
        every = memory.lasting.keys[:SLOTS] @ memory.key(cue).astype(np.float32)
        shared.append(len(set(slots[np.argsort(match)[-32:]]) & set(np.argsort(every)[-32:])) / 32)
        best.append(slots[match.argmax()] == every.argmax())
    assert np.mean(best) > 0.98
    assert np.mean(shared) > 0.9


def test_a_memory_written_since_the_last_filing_is_found_as_it_now_is(landmarks):
    rng = np.random.default_rng(2)
    cues = _clustered(SLOTS + 1_700, rng)
    memory = _filled(cues)
    for i in rng.integers(len(cues) - SLOTS, len(cues), 100):
        slots, match = _visit(memory, cues[i])
        assert len(set(slots)) == len(slots)
        assert memory.lasting.values[slots[match.argmax()]][0] == i


def test_a_woken_memory_searches_as_it_did_before_sleep(landmarks, tmp_path):
    rng = np.random.default_rng(3)
    cues = _clustered(3_000, rng)
    memory = _filled(cues)
    save(memory, tmp_path / "memory.npz")
    woken = Hippocampus(20, 3, 0, HippocampusConfig(slots=SLOTS))
    load(woken, tmp_path / "memory.npz")
    for cue in cues[:20]:
        before, after = _visit(memory, cue), _visit(woken, cue)
        assert np.array_equal(before[0], after[0]) and np.allclose(before[1], after[1])


def test_a_life_of_repeated_moments_still_recalls_them(landmarks):
    rng = np.random.default_rng(4)
    few = rng.normal(size=(5, 20))  # a world of only a handful of moments, lived again and again
    memory = _filled(few[rng.integers(0, 5, SLOTS + 600)])
    for cue in few:
        slots, match = _visit(memory, cue)
        assert len(slots) and match.max() == pytest.approx(1.0, abs=1e-5)


def test_dreams_favour_the_moments_that_taught_most():
    memory = Hippocampus(4, 2, 0, HippocampusConfig(slots=2_000), 3)
    rng = np.random.default_rng(0)
    for i in range(500):
        lesson = np.full(2, 5.0 if i == 300 else 0.01)
        memory.store(rng.normal(size=4), lesson, True, np.full(3, float(i)))

    def lived(vivid):
        dreamer = np.random.default_rng(1)
        return sum(memory.dream(dreamer, vivid)[1][0] == 300 for _ in range(2_000))
    assert lived(8) > 3 * lived(1)


def test_a_dream_lived_alone_is_drawn_by_recency():
    memory = Hippocampus(4, 2, 0, HippocampusConfig(slots=2_000), 3)
    rng = np.random.default_rng(0)
    for i in range(1_000):
        memory.store(rng.normal(size=4), np.full(2, 1.0), True, np.full(3, float(i)))
    dreamer = np.random.default_rng(2)
    ages = [999 - memory.dream(dreamer)[1][0] for _ in range(3_000)]
    assert np.median(ages) < 300


def test_memory_can_be_followed_back_to_what_came_before():
    memory = Hippocampus(4, 2, 0, HippocampusConfig(slots=6), 1)
    rng = np.random.default_rng(0)
    for i in range(9):  # the ring has gone round: moments 3 to 8 are kept
        memory.store(rng.normal(size=4), np.zeros(2), True, np.array([float(i)]))
    slot, seen = 8 % 6, []
    while slot is not None:
        seen.append(int(memory.moment(slot)[0]))
        slot = memory.earlier(slot)
    assert seen == [8, 7, 6, 5, 4, 3]
