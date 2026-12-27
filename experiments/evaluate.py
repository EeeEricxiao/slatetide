"""Evaluate frozen OBD predictors and emit aggregate statistics, without model training."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from slatetide import Policy, solve
from slatetide.ope import joint_replay, slot_replay

from .data import END, TEST_START, TRAIN_END, Events, read
from .fetch import CAMPAIGNS, ROOT, SOURCE
from .gibbs import Gibbs, match
from .model import BUDGETS, FLOOR, PRIMARY, SCORERS, Catalog, Center
from .panel import Builder

LAW_NAMES = ("uniform", *SCORERS, "gibbs")
WINDOWS = (10, 50, 100, 500)
LAGS = (1, 2, 3, 5, 10, 20, 40, 60, 120, 240, 480, 960)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def key(name, budget):
    return "uniform" if name == "uniform" else f"{name}@{budget:g}"


def slot_scores(marginals, nuisance, log: Events):
    return slot_replay(
        marginals,
        nuisance,
        context=log.context,
        slot=log.slot,
        item=log.item,
        reward=log.y,
        propensity=1.0 / marginals.shape[-1],
    )


@dataclass
class Linked:
    rows: Events
    contexts: np.ndarray
    slates: np.ndarray
    clicks: np.ndarray
    panel: Builder
    stats: dict

    @classmethod
    def create(cls, events: Events, n: int, window: int) -> Linked:
        ix = events.grouped(window)
        if len(ix) < max(LAGS) + 1:
            raise ValueError("insufficient retained triples for the declared lag analysis")
        contexts = events.context[ix[:, 0]]
        if not np.all(events.context[ix] == contexts[:, None]):
            raise ValueError("inconsistent page context")
        slates = events.item[ix].astype(np.int32)
        clicks = events.y[ix]
        codes = slates @ np.array([n * n, n, 1])
        stamp = events.us[ix]
        length = np.ptp(stamp, axis=1)
        counts = np.bincount(codes)
        stats = {
            "pages": len(ix),
            "clicks": int(clicks.sum()),
            "row_retention": len(ix) * 3 / len(events),
            "click_retention": float(clicks.sum() / events.y.sum()),
            "duration_us_p50_p95_max": np.quantile(length, [0.5, 0.95, 1.0]).tolist(),
            "observed_triples": int(np.count_nonzero(counts)),
            "top_frequency": int(counts.max()),
            "independent_uniform_repeat": 1 / (n * (n - 1) * (n - 2)),
            "lag_match": {
                str(lag): float(np.mean(codes[lag:] == codes[:-lag])) for lag in LAGS
            },
        }
        panel = Builder(stamp.min(axis=1), clicks.mean(axis=1))
        return cls(events.take(ix.ravel()), contexts, slates, clicks, panel, stats)

    def add(self, name, policy, nuisance, ratios) -> None:
        m = policy.marginals
        self.panel.add(f"{name}/slot", slot_scores(m, nuisance, self.rows), width=3)
        joint = joint_replay(
            m,
            nuisance,
            context=self.contexts,
            actions=self.slates,
            ratio=ratios,
            reward=self.clicks,
        )
        self.panel.add(f"{name}/joint", joint)


def linked_scores(name, policy, nuisance, groups):
    # One ragged query per policy, even though windows are different populations.
    size = [len(g.contexts) for g in groups.values()]
    actions = np.concatenate([g.slates for g in groups.values()])
    ix = np.concatenate([g.contexts for g in groups.values()])
    ratios = policy.ratio(actions, context=ix)
    for group, values in zip(
        groups.values(), np.split(ratios, np.cumsum(size)[:-1]), strict=True
    ):
        group.add(name, policy, nuisance, values)


def geometry(policy: Policy | Gibbs, freq, nuisance):
    """Condition on the empirical (context, position) mixture, averaging squares first."""
    n = nuisance.shape[2]
    rows = freq.sum(axis=1)
    m = policy.marginals
    d = policy.divergence
    per_slot = n * np.sum((m - 1.0 / n) ** 2, axis=-1)
    joint = float(rows @ d)
    marginal = float(np.sum(freq * per_slot))
    if marginal > joint + 1e-9:
        raise ArithmeticError("marginal divergence exceeds joint divergence")
    result = {
        "chi2": joint,
        "chi2_min": float(d.min()),
        "chi2_max": float(d.max()),
        "population_joint_ess": 1.0 / (1.0 + joint),
        "population_slot_ess": 1.0 / (1.0 + marginal),
        "max_joint_ratio": float(policy.peak.max()),
        "max_slot_ratio": float(n * m.max()),
        "interference_vs_uniform": float(np.sqrt(max(joint - marginal, 0))),
        "neural_dm": float(np.sum(freq[:, :, None] * m * nuisance)),
    }
    if isinstance(policy, Policy):
        result["active_fraction"] = float(rows @ (policy.active / policy.slates))
        result["maxima_share"] = float(rows @ (policy.mode == "maxima"))
    return result


def pair_geometry(a: Policy, b: Policy, freq):
    n = a.items
    joint = a.squared_distance(b)
    slot = n * ((a.marginals - b.marginals) ** 2).sum(axis=2)
    rest = joint[:, None] - slot
    if np.min(rest) < -1e-9:
        raise ArithmeticError("conditional projection increased contrast norm")
    pooled = np.sum(freq * rest, axis=0)
    return {
        "joint_rms": float(np.sqrt(freq.sum(axis=1) @ joint)),
        "slot_rms": float(np.sqrt(np.sum(freq * slot))),
        "interference_rms": float(np.sqrt(max(float(pooled.sum()), 0.0))),
        "interference_by_slot": np.sqrt(np.maximum(pooled, 0.0) / freq.sum(axis=0)).tolist(),
    }


def verify_weights(locked: Path, name: str) -> tuple[Path, str]:
    """Link the data revision, fitted archive and exact selection record."""
    selection = (locked / "selection.json").read_bytes()
    spec = json.loads(selection)
    path = locked / "weights" / f"{name}.npz"
    if spec["source"] != SOURCE["revision"] or sha256(path) != spec["models"][name]["sha256"]:
        raise ValueError(f"parameter lock mismatch for {name}")
    return path, hashlib.sha256(selection).hexdigest()


def campaign(data: Path, locked: Path, out: Path, name: str) -> None:
    path, lock_digest = verify_weights(locked, name)
    model = Catalog.load(path)
    log = read(data, name, test=True)
    train = log.events.interval(0, TRAIN_END)
    count = np.bincount(train.context, minlength=len(log.features))
    center = Center.fit(log.features, log.levels, count)
    np.testing.assert_array_equal(center.levels, model.center.levels)
    np.testing.assert_allclose(center.frequency, model.center.frequency, rtol=0.0, atol=1e-14)
    test = log.events.interval(TEST_START, END)
    active, ix = np.unique(test.context, return_inverse=True)
    events = replace(test, context=ix.astype(np.int32))
    features = log.features[active]
    if not np.array_equal(features[events.context], log.features[test.context]):
        raise ValueError("lost test contexts")
    scores = model.scores(features)
    h = scores["neural"]
    n = log.n_items
    freq = np.bincount(3 * events.context + events.slot, minlength=3 * len(h)).reshape(
        -1, 3
    ) / len(events)
    groups = {w: Linked.create(events, n, w) for w in WINDOWS}
    report = {
        "campaign": name,
        "selection_sha256": lock_digest,
        "items": n,
        "contexts": len(h),
        "rows": len(events),
        "clicks": int(events.y.sum()),
        "unknown_rows": int(np.sum((features == 0).any(axis=1)[events.context])),
        "groups": {str(w): g.stats for w, g in groups.items()},
        "policies": {},
        "contrasts": {},
    }
    rows = Builder(events.us, events.y)
    print(f"Scoring {name}, {len(events):,} rows", flush=True)

    def record(label, policy, budget):
        meta = geometry(policy, freq, h)
        replay = slot_scores(policy.marginals, h, events)
        np.testing.assert_allclose(meta["neural_dm"], replay.direct.mean(), atol=1e-14)
        rows.add(key(label, budget), replay)
        report["policies"][key(label, budget)] = meta
        if budget in (0.0, PRIMARY):
            linked_scores(label, policy, h, groups)

    record("uniform", solve(h, 0.0, floor=FLOOR), 0.0)
    for budget in BUDGETS:
        print(f"  {name} budget {budget:g}", flush=True)
        policies = {label: solve(x, budget, floor=FLOOR) for label, x in scores.items()}
        for label, policy in policies.items():
            record(label, policy, budget)
        neural = policies["neural"]
        control = match(neural)
        advantage = np.sum((neural.marginals - control.marginals) * h, axis=(1, 2))
        if np.min(advantage) < -1e-10:
            raise ArithmeticError("Gibbs beat the constrained model-score optimum")
        record("gibbs", control, budget)
        if budget == PRIMARY:
            for label in ("pooled", "additive", "collapsed", "aware"):
                report["contrasts"][f"neural-{label}"] = pair_geometry(
                    neural, policies[label], freq
                )

    destination = out / name
    rows.finish().save(destination / "rows.npz")
    for w, group in groups.items():
        group.panel.finish().save(destination / f"links-{w}.npz")
    write_json(destination / "diagnostics.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lock", type=Path, default=ROOT / "study")
    parser.add_argument("--campaigns", choices=CAMPAIGNS, nargs="+", default=CAMPAIGNS)
    args = parser.parse_args()
    for name in args.campaigns:
        if (args.output / name / "diagnostics.json").exists():
            parser.error(f"use a fresh output directory for {name}")
        campaign(args.data, args.lock, args.output, name)


if __name__ == "__main__":
    main()
