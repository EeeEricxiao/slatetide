"""NumPy inference for the logged-data study. No raw feature strings or PyTorch needed."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCORERS = ("pooled", "additive", "neural", "collapsed", "aware")
BUDGETS = (0.25, 1.0, 3.0, 9.0, 31.0)
PRIMARY = 3.0
FLOOR = 0.05
MEMBERS = (103, 211, 509)


def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p) - np.log1p(-p)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -z))


def pooled(counts: np.ndarray, item: int, cell: int | None) -> np.ndarray:
    """Estimate per-item click probability with slot effects and partial pooling."""
    n, y = counts.sum(axis=1).astype(np.float64)
    if np.any(n.sum(axis=1) == 0):
        raise ValueError("each position needs training data")
    mean = y.sum() / n.sum()
    if not 0.0 < mean < 1.0:
        raise ValueError("expected both clicks and non-clicks")
    rates = (y.sum(axis=0) + item * mean) / (n.sum(axis=0) + item)
    multiplier = y.sum(axis=1) / n.sum(axis=1) / mean
    prior = np.clip(multiplier[:, None] * rates, 1e-8, 1 - 1e-8)
    if cell is None:
        return prior
    return (y + cell * prior) / (n + cell)


@dataclass(frozen=True)
class Center:
    """Training category frequencies. Each field uses 0 for unseen levels."""

    levels: np.ndarray
    frequency: np.ndarray

    @classmethod
    def fit(cls, features: np.ndarray, levels: np.ndarray, total: np.ndarray) -> Center:
        if total.sum() <= 0 or (features[total > 0] <= 0).any():
            raise ValueError("missing training support")
        freq = [
            np.bincount(f, weights=total, minlength=int(k) + 1)[1:] / total.sum()
            for f, k in zip(features.T, levels, strict=True)
        ]
        return cls(levels.copy(), np.concatenate(freq))

    def encode(self, features: np.ndarray) -> np.ndarray:
        if (
            features.ndim != 2
            or features.shape[1] != len(self.levels)
            or features.dtype.kind not in "iu"
            or (features < 0).any()
            or (features > self.levels).any()
        ):
            raise ValueError("invalid category matrix")
        parts = []
        start = 0
        for index, width in zip(features.T, self.levels, strict=True):
            end = start + int(width)
            one_hot = index[:, None] == np.arange(1, width + 1)
            parts.append(np.where(index[:, None] > 0, one_hot - self.frequency[start:end], 0.0))
            start = end
        return np.concatenate(parts, axis=1)


def predict(x: np.ndarray, offset: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
    """Average probabilities, allowing a single additive model as a special case."""
    if "gate" in params:
        encoded = np.tanh(x @ params["encoder"]) * (1.0 + np.tanh(x @ params["gate"]))
    else:
        encoded = x
    pref = encoded @ params["items"]
    shift = x @ params["bias"] + pref - pref.mean(axis=-1, keepdims=True)
    return sigmoid(offset + shift[:, :, None, :]).mean(axis=0)


@dataclass(frozen=True)
class Catalog:
    center: Center
    pooled: np.ndarray
    collapsed: np.ndarray
    params: dict[str, dict[str, np.ndarray]]

    def scores(self, features: np.ndarray) -> dict[str, np.ndarray]:
        x = self.center.encode(features)
        common = (len(x), *self.pooled.shape)
        values = {"pooled": np.broadcast_to(self.pooled, common)}
        for name, params in self.params.items():
            values[name] = predict(x, logit(self.pooled), params)
        values["collapsed"] = np.broadcast_to(self.collapsed, common)
        return {name: values[name] for name in SCORERS}

    def save(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            path,
            levels=self.center.levels,
            frequency=self.center.frequency,
            pooled=self.pooled,
            collapsed=self.collapsed,
            **{
                f"{name}_{key}": a
                for name, state in self.params.items()
                for key, a in state.items()
            },
        )

    @classmethod
    def load(cls, path: Path) -> Catalog:
        with np.load(path, allow_pickle=False) as f:
            fields = ("encoder", "gate", "items", "bias")
            params = {
                name: {
                    key: f[f"{name}_{key}"]
                    for key in fields
                    if name != "additive" or key in ("items", "bias")
                }
                for name in ("neural", "additive", "aware")
            }
            center = Center(f["levels"], f["frequency"])
            return cls(center, f["pooled"], f["collapsed"], params)
