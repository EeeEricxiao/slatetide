"""Paired contrasts and time-block stability intervals from aggregate evidence."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .panel import BIN_MINUTES, BINS, DR, Panel

DRAW_COUNT = 20_000
SEED = 42_701
SCALES = (30, 5, 120)
PER = 10_000.0


def block_draws(minutes: int, *, reps: int = DRAW_COUNT, seed: int = SEED):
    """Multiplicity matrix with identical time draws across campaigns and arms."""
    if minutes <= 0 or minutes % BIN_MINUTES or BINS % (minutes // BIN_MINUTES):
        raise ValueError("block length must tile the horizon")
    k = BINS // (minutes // BIN_MINUTES)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, minutes])))
    counts = np.empty((reps, k), dtype=np.float64)
    for start in range(0, reps, 1024):
        dest = counts[start : start + 1024]
        ix = rng.integers(0, k, size=dest.shape, dtype=np.int32)
        ix += np.arange(len(dest), dtype=np.int32)[:, None] * k
        dest[:] = np.bincount(ix.ravel(), minlength=dest.size).reshape(dest.shape)
    return counts


def resample(panels: Sequence[Panel], draws: np.ndarray):
    """Return replicate means. Recompute the row denominator for each campaign."""
    k = draws.shape[1]
    width = BINS // k
    output = np.zeros((len(draws), len(panels[0].names)))
    for panel in panels:
        if panel.names != panels[0].names:
            raise ValueError("policy order differs across campaigns")
        table = np.column_stack((panel.counts, panel.stats[:, DR].T))
        grouped = table.reshape(k, width, -1).sum(axis=1)
        total = draws @ grouped
        if np.any(total[:, 0] <= 0):
            raise ValueError("resampled campaign has no observations")
        output += total[:, 1:] / total[:, :1]
    return output / len(panels)


def magnitude(v: np.ndarray, estimates: np.ndarray):
    """Evaluate a contrast using only its nonzero coefficients."""
    use = np.flatnonzero(v)
    return estimates[..., use] @ v[use]


def iid_se(panel: Panel, v: np.ndarray) -> float:
    """Naive standard error for independent observational units."""
    n = int(panel.counts.sum(dtype=np.int64))
    total = magnitude(v, panel.stats[:, DR].sum(axis=1))
    sse = v @ panel.gram @ v - total**2 / n
    return float(np.sqrt(max(0.0, sse) / (n * (n - 1))))


@dataclass(frozen=True)
class Contrast:
    label: str
    weights: dict[str, float]

    def vector(self, names):
        v = np.zeros(len(names))
        for name, weight in self.weights.items():
            v[names.index(name)] += weight
        return v


def contrast_stats(panels: Sequence[Panel], samples: np.ndarray, contrast: Contrast):
    """All differences are in clicks per 10,000 displayed positions."""
    v = contrast.vector(panels[0].names)
    means = np.stack([p.stats[:, DR].sum(axis=1) / p.counts.sum() for p in panels])
    by_campaign = magnitude(v, means) * PER
    draws = magnitude(v, samples) * PER
    interval = np.quantile(draws, [0.025, 0.975])
    naive = np.linalg.norm([iid_se(p, v) for p in panels]) * PER / len(panels)
    return {
        "contrast": contrast.label,
        "estimate": float(by_campaign.mean()),
        "low": float(interval[0]),
        "high": float(interval[1]),
        "block_se": float(draws.std(ddof=1)),
        "naive_se": float(naive),
        "by_campaign": by_campaign.tolist(),
    }
