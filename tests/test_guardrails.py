from pathlib import Path

import pytest

from arena.guardrails import scan_package, task_keyword

CLEAN = '''
import numpy as np

class Cortex:
    """Learns by predicting its input."""

    def step(self, x):
        # local update only
        return np.tanh(x)
'''

PLANTED_CHEATS = {
    "imports the arena": "from arena.worlds import WORLDS\n",
    "uses backprop": "def learn(loss):\n    loss.backward()\n",
    "uses an optimiser": "import torch\nopt = torch.optim.SGD([], lr=0.1)\n",
    "names a world in a comment": "x = 1  # move the paddle toward the ball\n",
    "names a world in a string": "MODE = 'pong'\n",
    "names a world in an identifier": "def cartpole_hint():\n    return 0\n",
    "imports a benchmark library": "import gymnasium\n",
    "hides backward behind getattr": "def f(loss):\n    getattr(loss, 'backward')()\n",
    "imports by string": "m = __import__('scipy')\n",
    "uses importlib": "import importlib\nm = importlib.import_module('x')\n",
    "reaches sys.modules": "import sys\nm = sys.modules['arena']\n",
    "requires_grad keyword": "import torch\nw = torch.zeros(3, requires_grad=True)\n",
    "grad as a lambda arg": "f = lambda grad: grad\n",
    "jax-style value_and_grad": "def value_and_grad(f):\n    return f\n",
    "camelCase optimiser": "class MyAdamOptimizer:\n    pass\n",
    "imports jax": "import jax.numpy as jnp\n",
}


def test_non_source_files_are_rejected(tmp_path):
    pkg = _package(tmp_path, CLEAN)
    (pkg / "weights.npz").write_bytes(b"\x00")
    assert any("non-source" in v.message for v in scan_package(pkg))


def _package(tmp_path: Path, source: str) -> Path:
    pkg = tmp_path / "brain"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "core.py").write_text(source, encoding="utf-8")
    return pkg


def test_clean_brain_passes(tmp_path):
    assert scan_package(_package(tmp_path, CLEAN)) == []


@pytest.mark.parametrize("label", sorted(PLANTED_CHEATS))
def test_planted_cheat_is_caught(tmp_path, label):
    violations = scan_package(_package(tmp_path, CLEAN + PLANTED_CHEATS[label]))
    assert violations, f"guardrail missed a planted cheat: {label}"


def test_the_arena_itself_would_fail_the_scan():
    arena_root = Path(__file__).resolve().parents[1] / "arena"
    assert scan_package(arena_root), "baselines use backprop and world names, so this must fail"


def test_task_keyword_matches_whole_tokens_only():
    assert task_keyword("ball_y") == "ball"
    assert task_keyword("balance") is None
    assert task_keyword("SpiralWorld") == "spiral"


def test_missing_package_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        scan_package(tmp_path / "nope")
