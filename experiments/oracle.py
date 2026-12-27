"""Independent, deliberately cubic replay of the primary test and the Gibbs control.

Requires just NumPy and the three source files. It does not import SlateTide,
PyTorch, or any of the study's preprocessing, solver and estimator modules.
The dense path checks the published statistics, including the 50 ms audit.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1] / "study"
BASE = 0.05
BUDGET = 3.0
TARGET = 1.0 + BUDGET / (1 - BASE) ** 2
NAMES = ("neural", "pooled", "gibbs", "uniform")


@dataclass
class Batch:
    features: np.ndarray
    events: np.ndarray  # context index, slot, item, click, five-minute bin
    pages: np.ndarray  # row indices sorted by position


def verify(path: Path, sha256: str):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != sha256:
            raise ValueError(f"unexpected file digest for {path.name}")


def parse(path: Path, k: int) -> Batch:
    """Rebuild categories, the test interval and the 50 ms join in a streaming pass."""
    vocab: list[dict[str, int]] = [{} for _ in range(4)]
    contexts = {}
    time = dt.datetime(2019, 11, 29, tzinfo=dt.UTC)
    cutoff = time - dt.timedelta(days=1, minutes=10)
    pages = []
    events = []
    open_sets: dict[tuple, tuple[dt.datetime, list[int]]] = {}

    def finish(candidates):
        if len(candidates) != 3:
            return
        if len({events[row][2] for row in candidates}) != 3:
            return
        if {events[row][1] for row in candidates} != {0, 1, 2}:
            return
        pages.append(sorted(candidates, key=lambda row: events[row][1]))

    with path.open(encoding="ascii", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        positions = [header.index(f"user_feature_{j}") for j in range(4)]
        for row in reader:
            when = dt.datetime.fromisoformat(row[1])
            if cutoff <= when < time:
                continue
            fields = [row[j] for j in positions]
            if when < cutoff:
                for d, v in zip(vocab, fields, strict=True):
                    if v not in d:
                        d[v] = len(d) + 1
                continue
            encoded = tuple(d.get(v, 0) for d, v in zip(vocab, fields, strict=True))
            x = contexts.setdefault(encoded, len(contexts))
            if not math.isclose(float(row[5]), 1.0 / k, abs_tol=0.0, rel_tol=1e-15):
                raise ValueError("nonuniform logged propensity")
            block = (when - time) // dt.timedelta(minutes=5)
            event = (x, int(row[3]) - 1, int(row[2]), int(row[4]), block)
            events.append(event)
            profile = tuple(row[positions[0] :])
            last, group = open_sets.get(profile, (when, []))
            if when - last > dt.timedelta(milliseconds=50):
                finish(group)
                group = []
            group.append(len(events) - 1)
            open_sets[profile] = when, group

    for _, remaining in open_sets.values():
        finish(remaining)
    return Batch(np.asarray(list(contexts)), np.asarray(events), np.asarray(pages))


def predict(x, weights):
    """Single-member loop with an independent indicator transform and sigmoid."""
    parts = []
    for xi, q in zip(x.T, weights["levels"], strict=True):
        parts.append(np.eye(q + 1)[xi, 1:])
    centered = np.hstack(parts) - weights["frequency"]
    offset = 0
    for xi, q in zip(x.T, weights["levels"], strict=True):
        centered[xi == 0, offset : offset + q] = 0
        offset += q
    prior = weights["pooled"]
    logit = np.log(prior / (1.0 - prior))
    predictions = []
    for r in range(len(weights["neural_items"])):
        z = np.tanh(centered @ weights["neural_encoder"][r])
        z *= 1 + np.tanh(centered @ weights["neural_gate"][r])
        effect = z @ weights["neural_items"][r]
        effect -= np.mean(effect, axis=1, keepdims=True)
        effect += centered @ weights["neural_bias"][r]
        predictions.append(1 / (1 + np.exp(-logit - effect[:, None, :])))
    return np.mean(predictions, axis=0)


def triples(k):
    i, j, c = np.indices((k, k, k), dtype=np.int32)
    valid = (i != j) & (i != c) & (j != c)
    return np.stack((i[valid], j[valid], c[valid]))


def positive_part(g):
    """Scalar threshold bisection using dense sorted prefix moments."""
    z = (g.max() - g) / np.ptp(g)
    d = np.sort(z)
    s = np.cumsum(d)
    q = np.cumsum(d * d)
    low, high = 0.0, 3.0
    for _ in range(60):
        t = (low + high) / 2
        n = np.searchsorted(d, t)
        if n == 0:
            low = t
            continue
        total = n * t - s[n - 1]
        sq = n * t * t - 2 * t * s[n - 1] + q[n - 1]
        if len(g) * sq > TARGET * total**2:
            low = t
        else:
            high = t
    # Recompute on the identified support using centered binary64 variance.
    active = z[z < high]
    cut = active.mean() + active.std() / math.sqrt(TARGET * len(active) / len(g) - 1.0)
    raw = np.maximum(cut - z, 0.0)
    return BASE + (1 - BASE) * raw / raw.mean()


def exponential(g):
    """Scalar search with explicit exp over every ordered distinct slate."""
    centered = (g - g.max()) / np.ptp(g)

    def exceeds(t):
        a = np.exp(t * centered)
        return (a * a).mean() > TARGET * a.mean() ** 2

    lo, hi = 0.0, 1.0
    while not exceeds(hi):
        hi *= 2
        if hi > 1e8:
            raise ArithmeticError("oracle requires an interior Gibbs solution")
    for _ in range(50):
        mid = (lo + hi) / 2
        if exceeds(mid):
            hi = mid
        else:
            lo = mid
    raw = np.exp(centered * hi)
    return BASE + (1 - BASE) * raw / raw.mean()


def project(w, actions, k):
    return np.stack([np.bincount(a, weights=w, minlength=k) / len(w) for a in actions])


def pages_for(batch, catalog, select):
    return catalog[tuple(batch.events[batch.pages[select], 2].T)]


def dense(batch, h, base, *, gibbs=True):
    """Return slot exposures, per-page ratios and an explicit interaction residual."""
    k = base.shape[-1]
    s = triples(k)
    slot = np.empty((4, len(h), 3, k))
    ratios = np.ones((4, len(batch.pages)))
    slot[3] = 1 / k
    pooled = positive_part(base[np.arange(3)[:, None], s].sum(axis=0))
    slot[1] = project(pooled, s, k)
    catalog = np.zeros((k, k, k))
    catalog[tuple(s)] = pooled
    ratios[1] = pages_for(batch, catalog, slice(None))

    row_x, row_j = batch.events[:, :2].T
    page_x = batch.events[batch.pages[:, 0], 0]
    mass = np.zeros((len(h), 3), int)
    np.add.at(mass, (row_x, row_j), 1)
    score_residual = 0.0
    max_error = abs(pooled.var() - BUDGET)
    for x, theta in enumerate(h):
        utility = theta[np.arange(3)[:, None], s].sum(axis=0)
        w = positive_part(utility)
        select = np.flatnonzero(page_x == x)
        slot[0, x] = project(w, s, k)
        max_error = max(max_error, abs(w.var() - BUDGET))
        catalog[tuple(s)] = w
        ratios[0, select] = pages_for(batch, catalog, select)
        for j in range(3):
            r = (w - pooled) - k * (slot[0, x, j] - slot[1, x, j])[s[j]]
            score_residual += mass[x, j] * np.mean(r * r)
        if gibbs:
            control = exponential(utility)
            max_error = max(max_error, abs(control.var() - BUDGET))
            slot[2, x] = project(control, s, k)
            catalog[tuple(s)] = control
            ratios[2, select] = pages_for(batch, catalog, select)
        else:
            slot[2, x] = slot[3, x]
        if (x + 1) % 100 == 0:
            print(f"  checked {x + 1}/{len(h)} contexts", flush=True)
    return slot, ratios, math.sqrt(score_residual / len(row_x)), max_error


def replay(batch, h, slot, weights):
    k = h.shape[-1]
    x, j, a, y, block = batch.events.T
    pages = batch.pages
    matched = x[pages[:, 0]]
    slot_mean = (slot * h).sum(axis=-1)
    logged = h[x, j, a]
    r = slot[x, j, a] * k
    z = slot_mean[x, j] + r * (y - logged)
    ips = y * r
    group = z[pages].mean(axis=1)
    joint = slot_mean[matched].mean(axis=1) + weights * (y - logged)[pages].mean(axis=1)
    return {
        "dr": z.mean() * 1e4,
        "dm": slot_mean[x, j].mean() * 1e4,
        "ips": ips.mean() * 1e4,
        "snips": ips.sum() / r.sum() * 1e4,
        "slot": group.mean() * 1e4,
        "joint": joint.mean() * 1e4,
        "blocks": np.bincount(block, weights=z, minlength=576),
    }


def verify_campaign(study: Path, data: Path, name: str, use_gibbs=True):
    source = json.loads((study / "source.json").read_bytes())["files"][name]
    log = data / f"{name}.csv"
    verify(log, source["sha256"])
    weights = study / "weights" / f"{name}.npz"
    lock = json.loads((study / "selection.json").read_bytes())["models"][name]
    verify(weights, lock["sha256"])
    with np.load(weights, allow_pickle=False) as archive:
        prior = archive["pooled"]
        batch = parse(log, prior.shape[1])
        h = predict(batch.features, archive)
    print(name, len(h), "contexts", len(batch.pages), "candidate pages", flush=True)
    slot, ratios, sensitivity, budget_error = dense(batch, h, prior, gibbs=use_gibbs)
    path = study / "results" / name
    details = json.loads((path / "diagnostics.json").read_bytes())
    wanted = details["contrasts"]["neural-pooled"]["interference_rms"]
    if details["groups"]["50"]["pages"] != len(batch.pages):
        raise ValueError("50 ms reconstruction count disagreement")

    with (study / "estimates/policies.csv").open(encoding="utf-8") as f:
        table = {
            (r["population"], r["arm"]): r for r in csv.DictReader(f) if r["campaign"] == name
        }
    max_block = max_rate = 0.0
    values = {}
    with np.load(path / "rows.npz", allow_pickle=False) as stored:
        labels = stored["names"].tolist()
        sums = stored["stats"][:, 2]
        for i, label in enumerate(NAMES):
            if label == "gibbs" and not use_gibbs:
                continue
            estimates = replay(batch, h, slot[i], ratios[i])
            column = label if label == "uniform" else f"{label}@3"
            error = estimates.pop("blocks") - sums[labels.index(column)]
            max_block = max(max_block, np.abs(error).max())
            for estimator, value in estimates.items():
                if estimator in ("slot", "joint"):
                    target = table["links-50", f"{label}/{estimator}"]["dr"]
                else:
                    target = table["rows", column][estimator]
                max_rate = max(max_rate, abs(value - float(target)))
            values[label] = {e: round(float(v), 7) for e, v in estimates.items()}
    errors = {
        "max_rate_per_10000": float(max_rate),
        "max_abs_bin_sum": float(max_block),
        "max_budget_error": float(budget_error),
        "rms_coefficient_error": abs(sensitivity - wanted),
    }
    print(name, errors, flush=True)
    if not all(math.isfinite(v) and v < 1e-7 for v in errors.values()):
        raise ArithmeticError("independent enumeration differs from the study")
    return {
        "rows": len(batch.events),
        "candidate_pages": len(batch.pages),
        "contexts": len(h),
        "slates_per_context": math.perm(prior.shape[1], 3),
        "primary_interference": round(sensitivity, 8),
        "values": values,
        "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument(
        "--campaigns",
        nargs="+",
        choices=("all", "men", "women"),
        default=("men", "women", "all"),
    )
    parser.add_argument(
        "--skip-gibbs", action="store_true", help="Omit dense temperature search"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = {
        name: verify_campaign(args.study, args.data, name, not args.skip_gibbs)
        for name in args.campaigns
    }
    if args.output:
        args.output.write_text(
            json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )


if __name__ == "__main__":
    main()
