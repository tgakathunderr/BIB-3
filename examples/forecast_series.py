"""Teach a brain to expect the next value of a series, here two noisy waves.

    python examples/forecast_series.py

Swap ``waves`` for rows of your own data (one vector per moment) to use it on
anything that changes over time.
"""
import numpy as np

from bib3.easy import Series


def waves(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n)
    return np.stack([np.sin(t / 8.0), np.cos(t / 13.0)], axis=1) + 0.05 * rng.normal(size=(n, 2))


def main() -> None:
    data = waves(20_000, np.random.default_rng(0))
    series = Series(2)
    misses = []
    for now, after in zip(data[:-1], data[1:]):
        series.learn(now)
        misses.append(float(np.mean((series.next() - after) ** 2)))
    for at in (100, 1_000, 5_000, 10_000, len(misses)):
        print(f"after {at:>5} moments, mean squared miss {np.mean(misses[at - 100:at]):.4f}")
    print("guessing 'no change' would miss by", round(float(np.mean(np.diff(data, axis=0) ** 2)), 4))


if __name__ == "__main__":
    main()
