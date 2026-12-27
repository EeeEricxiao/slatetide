"""Recompute study estimates from five-minute aggregates. No training or raw logs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .evaluate import LAW_NAMES, WINDOWS, key, verify_weights, write_json
from .fetch import CAMPAIGNS, ROOT
from .inference import (
    DRAW_COUNT,
    PER,
    SCALES,
    SEED,
    Contrast,
    block_draws,
    contrast_stats,
    resample,
)
from .model import BUDGETS, PRIMARY
from .panel import IPS, MASS, MAXIMUM, Panel

POPS = ("rows", *(f"links-{w}" for w in WINDOWS))
ESTIMANDS = ("logged", "dm", "ips", "snips", "dr")
PRIMARY_NAME = "neural@3-pooled@3"


def labels(pop: str) -> tuple[str, ...]:
    if pop == "rows":
        return ("uniform", *(key(name, b) for b in BUDGETS for name in LAW_NAMES[1:]))
    return tuple(f"{name}/{unit}" for name in LAW_NAMES for unit in ("slot", "joint"))


def comparisons(pop: str) -> list[Contrast]:
    def pair(a, b):
        return Contrast(f"{a}-{b}", {a: 1.0, b: -1.0})

    result = []
    if pop == "rows":
        for b in BUDGETS:
            for name in LAW_NAMES[1:]:
                result.append(pair(key(name, b), "uniform"))
                if name != "neural":
                    result.append(pair(key("neural", b), key(name, b)))
        return result
    for name in LAW_NAMES[1:]:
        for unit in ("slot", "joint"):
            result.append(pair(f"{name}/{unit}", f"uniform/{unit}"))
            if name != "neural":
                result.append(pair(f"neural/{unit}", f"{name}/{unit}"))
        result.append(pair(f"{name}/joint", f"{name}/slot"))
    result.append(
        Contrast(
            "primary-shift",
            {
                "neural/joint": 1.0,
                "pooled/joint": -1.0,
                "neural/slot": -1.0,
                "pooled/slot": 1.0,
            },
        )
    )
    return result


def load(root: Path, lock: Path):
    panels: dict[str, list[Panel]] = {pop: [] for pop in POPS}
    reports = []
    for name in CAMPAIGNS:
        path = root / name
        d = json.loads((path / "diagnostics.json").read_bytes())
        _, lock_digest = verify_weights(lock, name)
        if d["campaign"] != name or d["selection_sha256"] != lock_digest:
            raise ValueError(f"incorrect lock for {name}")
        if set(d["policies"]) != set(labels("rows")):
            raise ValueError("different policy grid")
        if set(d["groups"]) != set(map(str, WINDOWS)):
            raise ValueError("different linkage windows")
        for pop in POPS:
            p = Panel.load(path / f"{pop}.npz")
            if p.names != labels(pop):
                raise ValueError(f"unexpected policy order in {pop}")
            if pop == "rows":
                counts = (d["rows"], d["clicks"])
                for arm, geometry in d["policies"].items():
                    np.testing.assert_allclose(
                        geometry["neural_dm"], p.summary(arm)["dm"], atol=1e-13, rtol=0
                    )
                    b = float(arm.split("@")[1]) if "@" in arm else 0
                    if not 0 <= geometry["chi2_min"] <= geometry["chi2_max"] <= b + 1e-8:
                        raise ValueError("violated joint budget")
                uniform = (0,)
            else:
                g = d["groups"][pop.split("-")[1]]
                counts = (g["pages"], g["clicks"] / 3)
                np.testing.assert_allclose(
                    [g["row_retention"], g["click_retention"]],
                    [3 * g["pages"] / d["rows"], g["clicks"] / d["clicks"]],
                    rtol=0,
                    atol=1e-12,
                )
                np.testing.assert_allclose(p.stats[0], p.stats[1], rtol=1e-12, atol=1e-10)
                uniform = (0, 1)
            for j in uniform:
                np.testing.assert_allclose(p.stats[j, MASS], p.counts, atol=1e-10, rtol=0)
                np.testing.assert_allclose(p.stats[j, IPS], p.rewards, atol=1e-10, rtol=0)
                np.testing.assert_allclose(p.stats[j, MAXIMUM].max(), 1.0, atol=1e-14)
            np.testing.assert_allclose(
                [p.counts.sum(), p.rewards.sum()], counts, atol=1e-8, rtol=0
            )
            panels[pop].append(p)
        reports.append(d)
    return panels, reports


def estimates(panels):
    for pop, group in panels.items():
        for arm in group[0].names:
            per_campaign = []
            for name, p in zip(CAMPAIGNS, group, strict=True):
                row = p.summary(arm)
                row.update({k: PER * row[k] for k in ESTIMANDS})
                per_campaign.append(row)
                yield {"population": pop, "arm": arm, "campaign": name, **row}
            avg = {k: float(np.mean([r[k] for r in per_campaign])) for k in per_campaign[0]}
            avg["units"] = sum(r["units"] for r in per_campaign)
            avg["peak"] = max(r["peak"] for r in per_campaign)
            yield {"population": pop, "arm": arm, "campaign": "macro", **avg}


def intervals(panels):
    for minutes in SCALES:
        weights = block_draws(minutes)
        for pop, group in panels.items():
            samples = resample(group, weights)
            for contrast in comparisons(pop):
                row = contrast_stats(group, samples, contrast)
                row.update(dict(zip(CAMPAIGNS, row.pop("by_campaign"), strict=True)))
                yield {"population": pop, "minutes": minutes, **row}


def sensitivity(reports, intervals):
    primary = {
        r["contrast"]: r["estimate"]
        for r in intervals
        if r["population"] == "rows" and r["minutes"] == 30
    }
    for name in LAW_NAMES[1:]:
        arm = key(name, PRIMARY)
        pairs = [f"{arm}-uniform"]
        if name in ("pooled", "additive", "collapsed", "aware"):
            pairs.append(f"neural@3-{arm}")
        for pair in pairs:
            if pair.endswith("-uniform"):
                coef = [d["policies"][arm]["interference_vs_uniform"] for d in reports]
            else:
                coef = [d["contrasts"][f"neural-{name}"]["interference_rms"] for d in reports]
            norm = float(np.sqrt(np.mean(np.square(coef))))
            value = primary[pair]
            yield {
                "contrast": pair,
                "estimate": value,
                "coefficient": norm,
                "break_even_rms": abs(value) / norm if norm else None,
                **dict(zip(CAMPAIGNS, coef, strict=True)),
            }


def linkage(reports):
    for w in WINDOWS:
        for name, d in zip(CAMPAIGNS, reports, strict=True):
            g = d["groups"][str(w)]
            yield {
                "window_ms": w,
                "campaign": name,
                "pages": g["pages"],
                "clicks": g["clicks"],
                "row_retention": g["row_retention"],
                "click_retention": g["click_retention"],
                "dropped_click_rate": PER
                * (d["clicks"] - g["clicks"])
                / (d["rows"] - 3 * g["pages"]),
                "kept_click_rate": PER * g["clicks"] / (3 * g["pages"]),
                "lag_one": g["lag_match"]["1"],
                "iid_reference": g["independent_uniform_repeat"],
            }


def compact(value):
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [compact(v) for v in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("nonfinite metric")
        return round(value, 9)
    return value


def write_rows(path, entries):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)


def derive(root, lock):
    panels, reports = load(root, lock)
    pairs = list(intervals(panels))
    coefficients = list(sensitivity(reports, pairs))
    primary = [r for r in pairs if r["contrast"] == PRIMARY_NAME and r["population"] == "rows"]
    match = next(r for r in coefficients if r["contrast"] == PRIMARY_NAME)
    summary = {
        "rows": sum(r["rows"] for r in reports),
        "clicks": sum(r["clicks"] for r in reports),
        "seed": SEED,
        "draws": DRAW_COUNT,
        "unit": "clicks per 10000 displayed items",
        "primary": primary,
        "primary_sensitivity": match,
        "pages_50ms": sum(r["groups"]["50"]["pages"] for r in reports),
        "clicks_50ms": sum(r["groups"]["50"]["clicks"] for r in reports),
    }
    return compact(
        {
            "summary": summary,
            "policies": list(estimates(panels)),
            "contrasts": pairs,
            "sensitivity": coefficients,
            "linkage": list(linkage(reports)),
        }
    )


def check_table(path, rows):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if list(rows[0]) != reader.fieldnames:
            raise ValueError(f"unexpected fields in {path}")
        for i, (actual, expected) in enumerate(zip(reader, rows, strict=True)):
            for k, val in expected.items():
                if isinstance(val, float):
                    if not math.isclose(float(actual[k]), val, abs_tol=2e-9, rel_tol=1e-10):
                        raise ValueError(f"changed number at {path}, row {i}, field {k}")
                elif actual[k] != (str(val) if val is not None else ""):
                    raise ValueError(f"unexpected value at {path}, row {i}, field {k}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "study/results")
    parser.add_argument("--lock", type=Path, default=ROOT / "study")
    parser.add_argument("--output", type=Path, default=ROOT / "study/estimates")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    tables = derive(args.input, args.lock)
    summary = tables.pop("summary")
    path = args.output / "summary.json"
    if args.check:
        if summary != json.loads(path.read_bytes()):
            raise ValueError("summary changed")
    else:
        write_json(path, summary)
    for k, v in tables.items():
        (check_table if args.check else write_rows)(args.output / f"{k}.csv", v)
        print(k, len(v))
    print(summary["primary"][0])


if __name__ == "__main__":
    main()
