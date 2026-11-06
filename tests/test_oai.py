"""The OAI principles as tests. A design that fails one is rejected, however well it scores."""
import numpy as np

from bib3.cortex.pc import PredictiveCortex


def _credit_below_the_top(top_weights: np.ndarray) -> np.ndarray:
    """Tags of the first layer, given chosen forward weights in the last layer."""
    cortex = PredictiveCortex(4, (6, 6), 3, np.random.default_rng(0))
    x = np.array([1.0, -0.5, 0.25, 2.0])
    activity = cortex.sweep(x)
    weights = cortex.weights
    cortex.weights = [*weights[:-1], top_weights]
    return cortex.tags(activity, np.array([1.0, 0.0, -1.0])).weights[0]


def test_feedback_is_born_unrelated_to_the_forward_weights():
    """Starting feedback as an exact copy would be backprop by construction."""
    cortex = PredictiveCortex(4, (64, 64), 8, np.random.default_rng(0), sparsity=0.0)
    for forward, back in zip(cortex.weights[1:], cortex.feedback):
        f, b = forward.T.ravel(), back.ravel()
        assert abs(f @ b) / (np.linalg.norm(f) * np.linalg.norm(b)) < 0.1


def test_feedback_never_reads_the_forward_weights_above_a_layer():
    """No weight transport: activity is held fixed, so if changing the forward
    weights above a layer changes its credit, they were read backwards."""
    rng = np.random.default_rng(1)
    one, other = rng.normal(size=(3, 6)), rng.normal(size=(3, 6))
    assert np.array_equal(_credit_below_the_top(one), _credit_below_the_top(other))
