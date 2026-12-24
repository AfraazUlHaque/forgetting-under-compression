"""Net recovery, bootstrap intervals and multiple-testing correction (numpy only).

All per-image arrays passed to these functions are aligned: element i of every array
refers to the same test image of the forgotten class X, so resampling is paired.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass
class Estimate:
    point: float
    lo: float
    hi: float
    p: float
    n_boot: int
    level: float

    def to_dict(self) -> dict:
        return asdict(self)


def net_recovery(u_r: np.ndarray, u_0: np.ndarray, t_r: np.ndarray, t_0: np.ndarray) -> float:
    """NR(r) = [mean u_r - mean u_0] - [mean t_r - mean t_0] (units of the inputs).

    u = unlearned model, t = reference (Retrained) model, r = merge rate, 0 = no merging.
    """
    return float((np.mean(u_r) - np.mean(u_0)) - (np.mean(t_r) - np.mean(t_0)))


def nr_difference(*arrays: np.ndarray) -> float:
    """NR of arm A minus NR of arm B; arrays = A's (u_r, u_0, t_r, t_0) then B's."""
    if len(arrays) != 8:
        raise ValueError("expected 8 arrays: four per arm")
    return net_recovery(*arrays[:4]) - net_recovery(*arrays[4:])


def two_sided_p(samples: np.ndarray, null: float = 0.0) -> float:
    """Bootstrap two-sided p-value for H0: statistic == null (add-one smoothed)."""
    s = np.asarray(samples)
    n = len(s)
    lower = (np.sum(s <= null) + 1) / (n + 1)
    upper = (np.sum(s >= null) + 1) / (n + 1)
    return float(min(1.0, 2 * min(lower, upper)))


def _summarise(point: float, samples: np.ndarray, level: float) -> Estimate:
    alpha = 1 - level
    lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return Estimate(point, float(lo), float(hi), two_sided_p(samples), len(samples), level)


def paired_bootstrap(
    arrays: Sequence[np.ndarray],
    stat: Callable[..., float],
    n_boot: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> Estimate:
    """Image-level bootstrap: resample image indices once per replicate, for all arrays."""
    arrays = [np.asarray(a, dtype=float) for a in arrays]
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("paired arrays must have equal length")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = np.array([stat(*(a[i] for a in arrays)) for i in idx])
    return _summarise(stat(*arrays), samples, level)


def hierarchical_bootstrap(
    units: Sequence[Sequence[np.ndarray]],
    stat: Callable[..., float],
    n_boot: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> Estimate:
    """Two-level bootstrap for the full study.

    Each unit is one (seed, forget class) experiment holding its paired per-image arrays.
    A replicate resamples units with replacement, then images within each chosen unit,
    and averages the per-unit statistic. Units, not images, are the replications.
    """
    units = [[np.asarray(a, dtype=float) for a in u] for u in units]
    rng = np.random.default_rng(seed)
    k = len(units)
    point = float(np.mean([stat(*u) for u in units]))
    samples = np.empty(n_boot)
    for b in range(n_boot):
        vals = []
        for j in rng.integers(0, k, size=k):
            u = units[j]
            i = rng.integers(0, len(u[0]), size=len(u[0]))
            vals.append(stat(*(a[i] for a in u)))
        samples[b] = np.mean(vals)
    return _summarise(point, samples, level)


def holm(pvals: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1), in input order."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()
