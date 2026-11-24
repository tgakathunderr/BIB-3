"""The cortex must learn deeply from local signals alone."""
import numpy as np
import pytest

from bib3.cortex.pc import PredictiveCortex


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


def _train(cortex: PredictiveCortex, xs: np.ndarray, ys: np.ndarray, steps: int, rate: float) -> None:
    rng = np.random.default_rng(0)
    for i in rng.integers(0, len(xs), steps):
        activity = cortex.sweep(xs[i])
        tags = cortex.tags(activity, np.eye(2)[ys[i]] - _softmax(activity.output))
        cortex.adjust([rate * t for t in tags.weights], [rate * t for t in tags.biases],
                      [0.01 * rate] * len(tags.weights))


def _rings(n: int) -> tuple:
    rng = np.random.default_rng(1)
    ys = rng.integers(0, 2, n)
    angle = rng.uniform(0, 2 * np.pi, n)
    radius = 1.0 + ys + rng.normal(0, 0.1, n)
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], 1), ys


@pytest.mark.parametrize("layers", [1, 4, 8])
def test_cortex_learns_a_nonlinear_task_at_any_depth(layers):
    xs, ys = _rings(400)
    cortex = PredictiveCortex(2, (32,) * layers, 2, np.random.default_rng(0), sparsity=0.0)
    _train(cortex, xs, ys, 6000, 0.01)
    right = [cortex.sweep(x).output.argmax() == y for x, y in zip(xs, ys)]
    assert np.mean(right) > 0.9


def test_feedback_comes_to_resemble_the_forward_weights_it_never_reads():
    xs, ys = _rings(400)
    cortex = PredictiveCortex(2, (32, 32), 2, np.random.default_rng(0), sparsity=0.0)

    def alignment() -> float:
        forward, back = cortex.weights[-1].T.ravel(), cortex.feedback[-1].ravel()
        return float(forward @ back / (np.linalg.norm(forward) * np.linalg.norm(back)))

    before = alignment()
    _train(cortex, xs, ys, 3000, 0.01)
    assert alignment() > max(before, 0.5)


def test_stream_keeps_its_size_as_depth_grows():
    x = np.random.default_rng(3).normal(size=4)
    size = [np.linalg.norm(PredictiveCortex(4, (32,) * n, 2, np.random.default_rng(1)).sweep(x).rates[-1])
            for n in (2, 16)]
    assert size[1] < 2 * size[0]


def test_hidden_layers_must_share_a_width():
    with pytest.raises(ValueError):
        PredictiveCortex(4, (8, 6), 2, np.random.default_rng(0))


def test_sparse_start_leaves_most_synapses_silent():
    cortex = PredictiveCortex(50, (64,), 2, np.random.default_rng(2), sparsity=0.9)
    assert (cortex.weights[0] == 0).mean() == pytest.approx(0.9, abs=0.02)


def test_first_noise_bursts_cannot_blow_up_the_feedback():
    cortex = PredictiveCortex(4, (64, 64), 8, np.random.default_rng(0), sparsity=0.0)
    before = [np.linalg.norm(wire) for wire in cortex.feedback]
    x = np.random.default_rng(1).normal(size=4)
    for _ in range(40):
        activity = cortex.sweep(x)
        tags = cortex.tags(activity, np.ones(8))
        cortex.adjust([0.0 * t for t in tags.weights], [0.0 * t for t in tags.biases], [0.0] * 3)
    for wire, size in zip(cortex.feedback, before):
        assert np.linalg.norm(wire) < 1.5 * size


def _drift(cortex: PredictiveCortex, ticks: int, size: float, forget: float) -> None:
    """Forward synapses wander at random, as they do while learning anything."""
    rng = np.random.default_rng(5)
    for _ in range(ticks):
        changes = [size * rng.normal(size=w.shape) / np.sqrt(w.shape[1]) for w in cortex.weights]
        cortex.adjust(changes, [np.zeros(len(b)) for b in cortex.biases], [forget] * len(changes))


def _mirrored(cortex: PredictiveCortex) -> float:
    forward = cortex.weights[1][:, :cortex.feedback[0].shape[0]].T.ravel()
    back = cortex.feedback[0].ravel()
    return float(forward @ back / (np.linalg.norm(forward) * np.linalg.norm(back)))


def _grown(width: int) -> PredictiveCortex:
    cortex = PredictiveCortex(16, (width, width), 8, np.random.default_rng(0), sparsity=0.0)
    _drift(cortex, 4000, 0.01, 0.0)
    return cortex


def test_feedback_is_as_faithful_in_wide_layers_as_in_narrow_ones():
    narrow, wide = _mirrored(_grown(64)), _mirrored(_grown(256))
    assert min(narrow, wide) > 0.88
    assert abs(narrow - wide) < 0.03


def test_narrow_feedback_soon_mirrors_forward_weights_that_changed_unseen():
    cortex = _grown(64)
    cortex.weights[1][:] = np.random.default_rng(9).normal(size=cortex.weights[1].shape) / 8.0
    _drift(cortex, 800, 0.0, 0.0)
    assert _mirrored(cortex) > 0.85


def test_feedback_fades_as_its_forward_partner_fades():
    cortex = PredictiveCortex(16, (64, 64), 8, np.random.default_rng(0), sparsity=0.0)
    _drift(cortex, 4000, 0.0, 1e-3)
    forward = np.linalg.norm(cortex.weights[1])
    assert np.linalg.norm(cortex.feedback[0]) == pytest.approx(forward, rel=0.25)


def test_silent_inputs_are_skipped_without_changing_what_the_cortex_does():
    cortex = PredictiveCortex(400, (32,), 5, np.random.default_rng(0), sparsity=0.0)
    x = np.zeros(400)
    x[[3, 77, 210]] = [1.0, -2.0, 0.5]
    activity = cortex.sweep(x)
    assert np.allclose(activity.drives[0], cortex.weights[0] @ x + cortex.biases[0])
    signal = np.random.default_rng(1).normal(size=5)
    expected = cortex.weights[0] + 0.1 * cortex.tags(activity, signal).weights[0]
    cortex.learn(activity, signal, 0.1, 0.0)
    assert np.allclose(cortex.weights[0], expected)


def test_many_moments_at_once_give_what_one_at_a_time_gives():
    rng = np.random.default_rng(5)
    cortex = PredictiveCortex(6, (16, 16), 3, rng, aside=4)
    xs, held = rng.normal(size=(9, 6)), rng.normal(size=4)
    alone = np.array([cortex.sweep(x, held).output for x in xs])
    assert np.allclose(cortex.many(xs, held), alone)
