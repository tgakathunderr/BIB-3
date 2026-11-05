"""The cortex must get backprop-quality credit from purely local relaxation.
Torch appears here only as the reference; the brain itself never uses it."""
import numpy as np
import pytest
import torch

from bib3.cortex.pc import PredictiveCortex


def _reference(cortex: PredictiveCortex, x: np.ndarray, unit: int):
    """dQ[unit]/dW from autograd on the same weights and activation."""
    weights = [torch.tensor(w, requires_grad=True) for w in cortex.weights]
    biases = [torch.tensor(b, requires_grad=True) for b in cortex.biases]
    h = torch.tensor(x)
    for i, (w, b) in enumerate(zip(weights, biases)):
        h = w @ h + b
        if i < len(weights) - 1:
            h = (h - h.mean()) / torch.sqrt(h.var(unbiased=False) + cortex.NORM_EPS)
            h = torch.nn.functional.leaky_relu(h, cortex.LEAK)
    h[unit].backward()
    return [w.grad.numpy() for w in weights], [b.grad.numpy() for b in biases], h.detach().numpy()


@pytest.mark.parametrize("hidden", [(16,), (16, 12), (16, 12, 8)])
def test_local_relaxation_matches_backprop_reference(hidden):
    rng = np.random.default_rng(0)
    cortex = PredictiveCortex(5, hidden, 3, rng, sparsity=0.0)
    x = rng.normal(size=5)
    tags = cortex.tags(cortex.sweep(x), np.eye(3)[1])
    want_w, want_b, _ = _reference(cortex, x, 1)
    for got, want in zip(tags.weights + tags.biases, want_w + want_b):
        assert np.allclose(got, want, rtol=2e-3, atol=2e-4)


def test_relaxation_reaches_equilibrium():
    rng = np.random.default_rng(4)
    cortex = PredictiveCortex(5, (16, 12, 8), 3, rng, sparsity=0.0)
    activity = cortex.sweep(rng.normal(size=5))
    settled = cortex.tags(activity, np.eye(3)[2])
    cortex.SWEEPS = 6
    longer = cortex.tags(activity, np.eye(3)[2])
    for a, b in zip(settled.weights, longer.weights):
        assert np.allclose(a, b, rtol=1e-3, atol=1e-4)


def test_sweep_matches_reference_output():
    rng = np.random.default_rng(1)
    cortex = PredictiveCortex(4, (8, 8), 2, rng, sparsity=0.0)
    x = rng.normal(size=4)
    assert np.allclose(cortex.sweep(x).output, _reference(cortex, x, 0)[2])


def test_sparse_start_leaves_most_synapses_silent():
    cortex = PredictiveCortex(50, (64,), 2, np.random.default_rng(2), sparsity=0.9)
    assert (cortex.weights[0] == 0).mean() == pytest.approx(0.9, abs=0.02)
