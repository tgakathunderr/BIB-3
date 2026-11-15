import numpy as np

from bib3.context import Bound, Context, ContextConfig
from bib3.forecast import Forecast, ForecastConfig

KINDS = 3


def _nested(rng: np.random.Generator, length: int, deepest: int = 8) -> np.ndarray:
    """Symbols that open things and symbols that close them, properly nested."""
    waiting, out = [], []
    for _ in range(length):
        if len(waiting) == deepest or (waiting and rng.random() < 0.5):
            out.append(KINDS + waiting.pop())
        else:
            waiting.append(int(rng.integers(KINDS)))
            out.append(waiting[-1])
    return np.array(out)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_an_input_that_finishes_what_another_began_learns_to_undo_its_push():
    context = Context(2 * KINDS, seed=0, cfg=ContextConfig())
    for symbol in _nested(np.random.default_rng(0), 30_000):
        context.sense(np.eye(2 * KINDS)[symbol], learn=True)

    for kind in range(KINDS):
        assert _cosine(context.pushes[:, kind], context.pushes[:, KINDS + kind]) < -0.95
    assert abs(_cosine(context.pushes[:, 0], context.pushes[:, KINDS + 1])) < 0.5


def test_the_context_returns_to_where_it_was_once_what_began_is_finished():
    context = Context(2 * KINDS, seed=1, cfg=ContextConfig())
    symbols = np.eye(2 * KINDS)
    for symbol in _nested(np.random.default_rng(1), 30_000):
        context.sense(symbols[symbol], learn=True)

    before = context.sense(symbols[0], learn=False).copy()
    for symbol in (1, 2, KINDS + 2, KINDS + 1):
        after = context.sense(symbols[symbol], learn=False)

    assert np.linalg.norm(after - before) < 0.1


def test_a_context_that_is_not_learning_keeps_its_pushes():
    context = Context(4, seed=0, cfg=ContextConfig())
    pushes = context.pushes.copy()

    context.sense(np.eye(4)[1], learn=False)

    assert np.array_equal(context.pushes, pushes)


def test_returning_to_a_context_recalls_what_was_last_expected_there():
    cfg = ContextConfig(width=4)
    bound = Bound(3, cfg)
    here, elsewhere = np.array([1.0, 0, 0, 0]), np.array([0, 1.0, 0, 0])
    bound.bind(here, np.array([1.0, 0, 0]))
    bound.bind(elsewhere, np.array([0, 1.0, 0]))
    bound.bind(here, np.array([0, 0, 1.0]))

    recalled, familiar = bound.recall(here)

    assert np.allclose(recalled, [0, 0, 1.0]) and familiar == 1.0


def test_a_context_never_visited_feels_unfamiliar_and_recalls_almost_nothing():
    cfg = ContextConfig(width=4)
    bound = Bound(3, cfg)
    bound.bind(np.zeros(4), np.ones(3))

    recalled, familiar = bound.recall(np.array([3.0, 0, 0, 0]))

    assert familiar < 1e-6 and np.abs(recalled).max() < 1e-6


def test_an_empty_store_recalls_nothing():
    recalled, familiar = Bound(3, ContextConfig(width=4)).recall(np.zeros(4))

    assert not recalled.any() and familiar == 0.0


def _bits(forecast: Forecast, symbols: np.ndarray, size: int) -> float:
    missed = []
    for symbol in symbols:
        x = np.eye(size)[symbol]
        missed.append(forecast.miss(x))
        forecast.sense(x, learn=True)
    return float(np.mean(missed[-5_000:]) / np.log(2))


def test_a_sense_of_context_lets_the_forecast_follow_things_nested_inside_things():
    size, symbols = 2 * KINDS, _nested(np.random.default_rng(2), 40_000)
    without = Forecast(size, 4, 0, ForecastConfig(context=ContextConfig(width=0)))
    with_context = Forecast(size, 4, 0, ForecastConfig())

    assert _bits(with_context, symbols, size) < _bits(without, symbols, size) - 0.1
