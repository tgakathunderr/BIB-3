"""Does the brain's local learning keep paying as the cortex grows wider and deeper?

Next-character prediction on tiny-Shakespeare, learned the way the brain's forecast
learns (its own feedback synapses, weight mirror, shrinking step), from B text streams
side by side: the summed tags of B moments become one matrix product, which is what
makes millions of characters affordable. At B=1 this is the brain's own per-moment rule.

"bp" is a reference only, never used in the brain: the same cortex with its feedback
synapses replaced by the true transposes before every step, which is backprop.

    python -m lab.scaling --chars 2000000 --jobs 4 --out phase3_scaling.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time

THREADS = os.environ.get("PROBE_THREADS", "2")
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = THREADS

from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from typing import List, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402

from arena.runner import REPORTS  # noqa: E402
from arena.worlds.text import EVAL_FRACTION, load_corpus  # noqa: E402
from bib3.basal_ganglia import FORGETTING  # noqa: E402
from bib3.cortex.pc import PredictiveCortex  # noqa: E402

MEMORY = 4  # characters seen at once, unless a run asks for more
RATE, SETTLING = 0.003, 50_000.0
TEST = 20_000  # held-out characters in the final score
GLANCE = 4_000  # held-out characters at each point on the curve
POINTS = 8  # points on the learning curve
MAX_SHRINK = 0.5
BORN_MIRROR = PredictiveCortex.MIRROR  # a worker may run several rules, so each sets its own


def soft(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def rates(c: PredictiveCortex, d: np.ndarray) -> np.ndarray:
    centred = d - d.mean(axis=1, keepdims=True)
    normed = centred / np.sqrt(centred.var(axis=1, keepdims=True) + c.NORM_EPS)
    return np.where(normed > 0, normed, c.LEAK * normed)


def rate_feedback(c: PredictiveCortex, d: np.ndarray, signal: np.ndarray) -> np.ndarray:
    """The local change in a layer's firing that a signal arriving from above asks for."""
    centred = d - d.mean(axis=1, keepdims=True)
    scale = np.sqrt(centred.var(axis=1, keepdims=True) + c.NORM_EPS)
    normed = centred / scale
    through = signal * np.where(normed > 0, 1.0, c.LEAK)
    return (through - through.mean(axis=1, keepdims=True)
            - normed * (through * normed).mean(axis=1, keepdims=True)) / scale


def forward(c: PredictiveCortex, x: np.ndarray):
    w, b = c.weights, c.biases
    rs, ds = [x], [x @ w[0].T + b[0]]
    rs.append(rates(c, ds[0]))
    for wi, bi in zip(w[1:-1], b[1:-1]):
        ds.append(rs[-1] @ wi.T + bi)
        rs.append(rs[-1] + c.gain * rates(c, ds[-1]))
    return rs, ds, rs[-1] @ w[-1].T + b[-1]


def alignment(c: PredictiveCortex) -> float:
    """How closely the feedback synapses have come to mirror the forward ones (cosine)."""
    shares = []
    for wire, above in zip(c.feedback, c.weights[1:]):
        mirror = above[:, :wire.shape[0]].T
        shares.append(float((wire * mirror).sum() / (np.linalg.norm(wire) * np.linalg.norm(mirror))))
    return round(float(np.mean(shares)), 4)


class Steady:
    """Each synapse keeps a running size of its own recent changes and steps in units
    of it, so rarely used synapses are not starved and busy ones do not overshoot.
    It needs nothing but the synapse's own history."""

    MEMORY = 0.99  # how slowly the running size forgets
    FLOOR = 1e-8

    def __init__(self, c: PredictiveCortex, rate: float) -> None:
        self.rate = rate
        self.sizes = [np.zeros_like(w) for w in c.weights] + [np.zeros_like(b) for b in c.biases]

    def __call__(self, changes: List[np.ndarray]) -> List[np.ndarray]:
        out = []
        for size, change in zip(self.sizes, changes):
            size *= self.MEMORY
            size += (1.0 - self.MEMORY) * change * change
            out.append(change / (np.sqrt(size) + self.FLOOR))
        return out


def learn(c: PredictiveCortex, x: np.ndarray, y: np.ndarray, step: float, exact: bool,
          steady: Optional[Steady] = None) -> None:
    if exact:  # the backprop reference: feedback made equal to the forward weights
        for wire, above in zip(c.feedback, c.weights[1:]):
            wire[:] = above[:, :wire.shape[0]].T
    rs, ds, out = forward(c, x)
    top = y - soft(out)
    wires = c.feedback
    stream = top @ wires[-1].T
    errors = [top]
    for i in range(len(ds) - 1, -1, -1):
        gain = c.gain if i else 1.0
        errors.insert(0, rate_feedback(c, ds[i], gain * stream))
        if i:
            stream = stream + errors[0] @ wires[i - 1].T
    shrink = min(FORGETTING * step * len(x), MAX_SHRINK)
    changes = [e.T @ r for e, r in zip(errors, rs)] + [e.sum(axis=0) for e in errors]
    if steady is not None:
        changes, step = steady(changes), step * steady.rate / RATE
    n = len(errors)
    c.adjust([step * g for g in changes[:n]], [step * g for g in changes[n:]], [shrink] * n)


def window(ids: np.ndarray, at: np.ndarray, vocab: int, memory: int) -> np.ndarray:
    x = np.zeros((len(at), vocab * memory))
    for j in range(memory):
        x[np.arange(len(at)), j * vocab + ids[at - j]] = 1.0
    return x


def bits(c: PredictiveCortex, ids: np.ndarray, cut: int, vocab: int, n: int,
         memory: int) -> float:
    at = np.arange(cut + memory, cut + memory + n)
    p = soft(forward(c, window(ids, at, vocab, memory))[2])
    return float(np.mean(-np.log2(np.maximum(p[np.arange(n), ids[at + 1]], 1e-12))))


def run(rule: str, width: int, depth: int, seed: int, chars: int, batch: int,
        memory: int = MEMORY) -> Tuple[float, List[float], float]:
    """``rule`` is "bp" or "brain", optionally "brain/<mirror share times width>", and optionally
    "+steady<rate>" for steps sized by each synapse's own recent changes."""
    rule, _, steadiness = rule.partition("+steady")
    parts = rule.split("/")
    PredictiveCortex.MIRROR = float(parts[1]) if len(parts) > 1 else BORN_MIRROR
    ids, vocab = load_corpus()
    cut = int(len(ids) * (1 - EVAL_FRACTION))
    rng = np.random.default_rng(seed)
    c = PredictiveCortex(vocab * memory, (width,) * depth, vocab, rng)
    steady = Steady(c, float(steadiness)) if steadiness else None
    at = rng.integers(memory, cut - 2, size=batch)
    eye = np.eye(vocab)
    seen, curve, mark = 0, [], chars // POINTS
    while seen < chars:
        learn(c, window(ids, at, vocab, memory), eye[ids[at + 1]], RATE / (1.0 + seen / SETTLING),
              parts[0] == "bp", steady)
        seen += batch
        at = at + 1
        spent = at >= cut - 2
        at[spent] = rng.integers(memory, cut - 2, size=int(spent.sum()))
        if seen >= mark * (len(curve) + 1):
            curve.append(round(bits(c, ids, cut, vocab, GLANCE, memory), 3))
    return bits(c, ids, cut, vocab, TEST, memory), curve, alignment(c)


def one(rule: str, width: int, depth: int, seed: int, chars: int, batch: int,
        memory: int = MEMORY) -> dict:
    t0 = time.time()
    score, curve, aligned = run(rule, width, depth, seed, chars, batch, memory)
    return {"rule": rule, "width": width, "depth": depth, "seed": seed, "chars": chars,
            "batch": batch, "memory": memory, "bits": round(score, 4), "curve": curve, "alignment": aligned,
            "seconds": int(time.time() - t0)}


def plan(widths: Sequence[int], depths: Sequence[int], seeds: Sequence[int], chars: int,
         batch: int, rules: Sequence[str] = ("brain", "bp"),
         memory: int = MEMORY) -> List[tuple]:
    """Widest and deepest first, so the slowest jobs do not finish last."""
    return [(r, w, d, s, chars, batch, memory) for w in sorted(widths, reverse=True)
            for d in sorted(depths, reverse=True) for s in seeds for r in rules]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chars", type=int, default=2_000_000)
    parser.add_argument("--widths", type=int, nargs="*", default=[512, 256])
    parser.add_argument("--depths", type=int, nargs="*", default=[8, 4, 2, 1])
    parser.add_argument("--seeds", type=int, nargs="*", default=[910, 911])
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rules", nargs="*", default=["brain", "bp"])
    parser.add_argument("--memory", type=int, default=MEMORY)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", default="phase3_scaling.jsonl")
    args = parser.parse_args()
    tasks = plan(args.widths, args.depths, args.seeds, args.chars, args.batch, args.rules, args.memory)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(one, *t): t for t in tasks}
        for done in as_completed(futures):
            try:
                row = done.result()
            except Exception as exc:  # one failed job must not lose the others' results
                row = {"failed": repr(exc), "task": [str(part) for part in futures[done]]}
            with (REPORTS / args.out).open("a", encoding="utf-8") as log:
                print(json.dumps(row), file=log, flush=True)


if __name__ == "__main__":
    main()
