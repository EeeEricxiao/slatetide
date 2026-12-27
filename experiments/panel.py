"""Five-minute sufficient statistics for paired, synchronized time resampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from slatetide.ope import Replay

from .data import END, SECOND, TEST_START

BIN_MINUTES = 5
BIN_US = BIN_MINUTES * 60 * SECOND
BINS = (END - TEST_START) // BIN_US
DIRECT, IPS, DR, MASS, MASS2, MAXIMUM = range(6)
METRICS = 6


class Builder:
    """Accumulate one population. Each column has the same events in the same order."""

    def __init__(self, us: np.ndarray, observed: np.ndarray):
        if len(us) == 0 or np.any((us < TEST_START) | (us >= END)):
            raise ValueError("time outside the test interval or no events")
        self.bin = (us - TEST_START) // BIN_US
        self.observed = observed
        if self.observed.shape != self.bin.shape:
            raise ValueError("expected one reward per unit")
        self.names = []
        self.stats = []
        self.contributions = []

    def _sum(self, values=None):
        return np.bincount(self.bin, weights=values, minlength=BINS)

    def add(self, name: str, replay: Replay, *, width: int = 1) -> None:
        if name in self.names:
            raise ValueError("duplicate column")
        if width not in (1, 3) or len(replay.ratio) != len(self.bin) * width:
            raise ValueError("misaligned population")
        if width == 1:
            if not np.array_equal(replay.reward, self.observed):
                raise ValueError("changed outcome order")
            w, w2, peak = replay.ratio, replay.ratio**2, replay.ratio
            direct, ips, dr = replay.direct, replay.ips, replay.dr
        else:
            # Use the mean slot contribution per triple for time resampling
            # and paired differences. Preserve slot-level weight moments.
            def reduce_slots(v):
                return v.reshape(-1, width).mean(axis=1)

            if not np.array_equal(reduce_slots(replay.reward), self.observed):
                raise ValueError("changed page order")
            w = reduce_slots(replay.ratio)
            w2 = reduce_slots(replay.ratio**2)
            peak = replay.ratio.reshape(-1, width).max(axis=1)
            direct, ips, dr = map(reduce_slots, (replay.direct, replay.ips, replay.dr))

        acc = np.empty((METRICS, BINS))
        for i, values in enumerate((direct, ips, dr, w, w2)):
            acc[i] = self._sum(values)
        acc[MAXIMUM].fill(0.0)
        np.maximum.at(acc[MAXIMUM], self.bin, peak)
        self.names.append(name)
        self.stats.append(acc)
        self.contributions.append(dr)

    def finish(self) -> Panel:
        scores = np.stack(self.contributions)
        return Panel(
            tuple(self.names),
            self._sum().astype(np.int64, copy=False),
            self._sum(self.observed),
            np.stack(self.stats),
            scores @ scores.T,
        )


@dataclass(frozen=True)
class Panel:
    names: tuple[str, ...]
    counts: np.ndarray
    rewards: np.ndarray
    stats: np.ndarray
    gram: np.ndarray

    def validate(self) -> None:
        p = len(self.names)
        if not p or p != len(set(self.names)):
            raise ValueError("expected unique label names")
        if self.stats.shape != (p, METRICS, BINS) or self.gram.shape != (p, p):
            raise ValueError("invalid statistics array")
        if self.counts.shape != (BINS,) or self.rewards.shape != (BINS,):
            raise ValueError("invalid population array")
        if not all(
            np.isfinite(x).all() for x in (self.counts, self.rewards, self.stats, self.gram)
        ):
            raise ValueError("nonfinite statistics")
        if (
            self.counts.dtype.kind not in "iu"
            or self.counts.min() < 0
            or self.counts.sum() < 2
            or self.rewards.min() < 0
            or np.any(self.rewards > self.counts)
        ):
            raise ValueError("invalid counts or clicks")
        if np.min(self.stats[:, [DIRECT, IPS, MASS, MASS2, MAXIMUM]]) < 0:
            raise ValueError("negative nonnegative moment")
        if np.any(self.stats[:, MASS] ** 2 > self.stats[:, MASS2] * self.counts + 1e-6):
            raise ValueError("invalid weight second moment")
        if np.any(self.stats[:, MASS2] > self.stats[:, MAXIMUM] * self.stats[:, MASS] + 1e-6):
            raise ValueError("impossible weight maximum")
        np.testing.assert_allclose(self.gram, self.gram.T, atol=1e-12)
        if np.linalg.eigvalsh(self.gram).min() < -1e-8:
            raise ValueError("Gram matrix is not positive semidefinite")
        totals = self.stats[:, DR].sum(axis=-1)
        if np.any(totals**2 > self.gram.diagonal() * self.counts.sum() + 1e-6):
            raise ValueError("invalid reward second moment")

    def save(self, path: Path):
        self.validate()
        path.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            path,
            names=np.asarray(self.names),
            counts=self.counts,
            rewards=self.rewards,
            stats=self.stats,
            gram=self.gram,
        )

    @classmethod
    def load(cls, path: Path) -> Panel:
        with np.load(path, allow_pickle=False) as f:
            p = cls(
                tuple(f["names"].tolist()), f["counts"], f["rewards"], f["stats"], f["gram"]
            )
        p.validate()
        return p

    def summary(self, name: str):
        values = self.stats[self.names.index(name)]
        dm, ips, dr, w, sq, _ = values.sum(axis=1)
        n = self.counts.sum()
        return {
            "units": int(n),
            "logged": float(self.rewards.sum() / n),
            "dm": float(dm / n),
            "ips": float(ips / n),
            "dr": float(dr / n),
            "snips": float(ips / w),
            "weight_mean": float(w / n),
            "ess_fraction": float(w**2 / (n * sq)),
            "peak": float(values[MAXIMUM].max()),
        }
