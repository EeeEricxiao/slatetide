"""Chronological preprocessing of the pinned OBD files. No pandas dependency."""

from __future__ import annotations

import argparse
import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .fetch import CAMPAIGNS, SOURCE, checked

ITEMS = {"all": 80, "men": 34, "women": 46}
ROWS = {"all": 1_374_327, "men": 452_949, "women": 864_585}
ORIGIN = dt.datetime(2019, 11, 24, tzinfo=dt.UTC)
SECOND = 1_000_000
DAY = 86400 * SECOND
GUARD = 600 * SECOND
TRAIN_END = 4 * DAY - GUARD
VAL_START = 4 * DAY
VAL_END = 5 * DAY - GUARD
TEST_START = 5 * DAY
END = 7 * DAY


@dataclass(frozen=True)
class Events:
    """Array positions align across fields. All slots and items are zero-based."""

    us: np.ndarray
    context: np.ndarray
    profile: np.ndarray
    slot: np.ndarray
    item: np.ndarray
    y: np.ndarray

    def __len__(self):
        return len(self.us)

    def take(self, ix) -> Events:
        return Events(
            self.us[ix],
            self.context[ix],
            self.profile[ix],
            self.slot[ix],
            self.item[ix],
            self.y[ix],
        )

    def interval(self, start: int, end: int) -> Events:
        left, right = np.searchsorted(self.us, [start, end])
        return self.take(slice(left, right))

    def counts(self, contexts: int, items: int) -> np.ndarray:
        """Return impressions and clicks indexed by context, slot, item."""
        key = (self.context.astype(np.int64) * 3 + self.slot) * items + self.item
        shape = (contexts, 3, items)
        size = int(np.prod(shape))
        return np.stack(
            [
                np.bincount(key, minlength=size).reshape(shape).astype(np.int64, copy=False),
                np.bincount(key[self.y == 1], minlength=size)
                .reshape(shape)
                .astype(np.int64, copy=False),
            ]
        )

    def grouped(self, gap_ms: int) -> np.ndarray:
        """Return row indices in left, middle, right order, sorted by first timestamp.

        Within complete-feature equality groups, split on adjacent gaps strictly
        greater than the specified value. Reject an ambiguous connected component
        in its entirety. No access to clicks during candidate linkage.
        """
        if gap_ms < 0:
            raise ValueError("gap must be nonnegative")
        if not len(self):
            return np.empty((0, 3), dtype=np.int64)
        ix = np.argsort(self.profile, kind="stable")
        split = (np.diff(self.profile[ix]) != 0) | (np.diff(self.us[ix]) > gap_ms * 1000)
        heads = np.flatnonzero(np.r_[True, split])
        sizes = np.diff(np.r_[heads, len(ix)])
        runs = ix[heads[sizes == 3, None] + np.arange(3)]
        complete = (np.sort(self.slot[runs], axis=1) == np.arange(3)).all(axis=1)
        distinct = (np.diff(np.sort(self.item[runs], axis=1), axis=1) != 0).all(axis=1)
        runs = runs[complete & distinct]
        runs = runs[np.argsort(runs[:, 0], kind="stable")]
        return np.take_along_axis(runs, self.slot[runs].argsort(axis=1), axis=1)


@dataclass(frozen=True)
class Log:
    events: Events
    features: np.ndarray
    levels: np.ndarray
    n_items: int


def _header(items: int) -> str:
    return ",".join(
        [
            "",
            "timestamp",
            "item_id",
            "position",
            "click",
            "propensity_score",
            *(f"user_feature_{j}" for j in range(4)),
            *(f"user-item_affinity_{j}" for j in range(items)),
        ]
    )


def _microseconds(value: str) -> int:
    stamp = dt.datetime.fromisoformat(value)
    if stamp.utcoffset() != dt.timedelta(0):
        raise ValueError("expected a UTC timestamp")
    elapsed = stamp - ORIGIN
    return elapsed.days * DAY + elapsed.seconds * SECOND + elapsed.microseconds


def read(data: Path, campaign: str, *, test: bool = False) -> Log:
    """Read development data, stopping before test outcomes unless requested.

    The CSVs are immutable and digest checked. Their fields are unquoted ASCII.
    The last split field holds the entire affinity vector for equality tests.
    """
    path = checked(data, campaign)
    n, k = ROWS[campaign], ITEMS[campaign]
    us = np.empty(n, np.int64)
    ci = np.empty(n, np.int32)
    groups = np.empty(n, np.int32)
    slot = np.empty(n, np.int8)
    item = np.empty(n, np.int16)
    y = np.empty(n, np.int8)
    codebooks: list[dict[str, int]] = [{} for _ in range(4)]
    contexts: dict[tuple, int] = {}
    profiles: dict[tuple, int] = {}
    used = 0
    with path.open(encoding="ascii") as file:
        if file.readline().rstrip() != _header(k):
            raise ValueError("unexpected column order")
        for row, line in enumerate(file):
            fields = line.rstrip().split(",", 10)
            stamp = _microseconds(fields[1])
            if not test and stamp >= VAL_END:
                break
            if row >= n or int(fields[0]) != row or not 0 <= stamp < END:
                raise ValueError(f"bad row or date at {row}")
            if row and stamp < us[row - 1]:
                raise ValueError(f"order reversed at {row}")
            a, j, reward = map(int, fields[2:5])
            if not (0 <= a < k and 1 <= j <= 3 and reward in (0, 1)):
                raise ValueError(f"bad item, slot or click at {row}")
            if float(fields[5]) != 1.0 / k:
                raise ValueError(f"unexpected propensity at {row}")
            raw = fields[6:10]
            if stamp < TRAIN_END:
                encoded = tuple(
                    book.setdefault(key, len(book) + 1)
                    for book, key in zip(codebooks, raw, strict=True)
                )
            else:
                encoded = tuple(
                    book.get(key, 0) for book, key in zip(codebooks, raw, strict=True)
                )
            ci[row] = contexts.setdefault(encoded, len(contexts))
            # Only the linkage diagnostic needs complete feature equality.
            if stamp >= TEST_START:
                groups[row] = profiles.setdefault(tuple(fields[6:]), len(profiles))
            else:
                groups[row] = row
            us[row], slot[row], item[row], y[row] = stamp, j - 1, a, reward
            used += 1
    if test and used != n:
        raise ValueError("missing source rows")
    if not used or us[used - 1] < VAL_START:
        raise ValueError("incomplete development interval")
    levels = np.array([len(book) for book in codebooks], dtype=np.int32)
    features = np.array(list(contexts), dtype=np.int32)
    events = Events(us, ci, groups, slot, item, y).take(slice(0, used))
    return Log(events, features, levels, k)


@dataclass(frozen=True)
class Development:
    campaign: str
    features: np.ndarray
    levels: np.ndarray
    halves: np.ndarray
    validation: np.ndarray

    @property
    def train(self) -> np.ndarray:
        return self.halves.sum(axis=0)

    def save(self, cache: Path) -> None:
        cache.mkdir(exist_ok=True, parents=True)
        path = cache / f"development-{self.campaign}.npz"
        np.savez_compressed(
            path,
            features=self.features,
            levels=self.levels,
            halves=self.halves,
            validation=self.validation,
            source=SOURCE["files"][self.campaign]["sha256"],
            split=[2 * DAY, TRAIN_END, VAL_START, VAL_END],
        )

    @classmethod
    def load(cls, cache: Path, name: str) -> Development:
        with np.load(cache / f"development-{name}.npz", allow_pickle=False) as f:
            if str(f["source"]) != SOURCE["files"][name]["sha256"] or not np.array_equal(
                f["split"], [2 * DAY, TRAIN_END, VAL_START, VAL_END]
            ):
                raise ValueError("cache belongs to another experiment")
            return cls(name, f["features"], f["levels"], f["halves"], f["validation"])


def aggregate(log: Log, campaign: str) -> Development:
    def counts(start, end):
        return log.events.interval(start, end).counts(len(log.features), log.n_items)

    return Development(
        campaign,
        log.features,
        log.levels,
        np.stack([counts(0, 2 * DAY), counts(2 * DAY, TRAIN_END)]),
        counts(VAL_START, VAL_END),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--campaigns", choices=CAMPAIGNS, nargs="+", default=CAMPAIGNS)
    args = parser.parse_args()
    for name in args.campaigns:
        dev = aggregate(read(args.data, name), name)
        dev.save(args.cache)
        train, valid = (c.sum(axis=(1, 2, 3)) for c in (dev.train, dev.validation))
        print(
            name,
            "levels",
            dev.levels,
            "cells",
            len(dev.features),
            "train",
            train,
            "validation",
            valid,
            flush=True,
        )


if __name__ == "__main__":
    main()
