"""Compare a fresh refit and a locked-weight replay to published evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.evaluate import sha256, write_json
from experiments.fetch import CAMPAIGNS, ROOT
from experiments.report import POPS, derive

STUDY = ROOT / "study"


def compare(a, b, path="root"):
    if type(a) is not type(b):
        raise ValueError(f"type mismatch at {path}")
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(f"changed fields at {path}")
        return max((compare(v, b[k], f"{path}/{k}") for k, v in a.items()), default=0.0)
    if isinstance(a, list):
        return max(
            (compare(x, y, f"{path}/{i}") for i, (x, y) in enumerate(zip(a, b, strict=True))),
            default=0.0,
        )
    if isinstance(a, float):
        if not abs(a - b) <= 2e-9 + 1e-10 * abs(a):
            raise ValueError(f"changed value at {path}")
        return abs(a - b)
    if a != b:
        raise ValueError(f"mismatch at {path}")
    return 0.0


def archive(ref, path):
    diffs = {}
    with np.load(ref, allow_pickle=False) as old, np.load(path, allow_pickle=False) as new:
        if sorted(old.files) != sorted(new.files):
            raise ValueError("changed archive fields")
        for k in old.files:
            a, b = old[k], new[k]
            if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
                raise ValueError(f"changed array metadata for {k}")
            if a.dtype.kind == "f":
                np.testing.assert_allclose(
                    a, b, atol=1e-10, rtol=2e-10, equal_nan=False, err_msg=k
                )
                diffs[k] = float(np.max(np.abs(a - b)))
            else:
                np.testing.assert_array_equal(a, b, err_msg=k)
    return diffs


def fit_check(fit):
    frozen, new = (json.loads((p / "selection.json").read_bytes()) for p in (STUDY, fit))
    changes = {}
    for c in CAMPAIGNS:
        original, repeat = (p / f"weights/{c}.npz" for p in (STUDY, fit))
        for path, record in [(original, frozen), (repeat, new)]:
            if sha256(path) != record["models"][c].pop("sha256"):
                raise ValueError(f"digest mismatch for {path}")
        changes[c] = dict(
            byte_identical=sha256(original) == sha256(repeat),
            max_abs_by_tensor=archive(original, repeat),
        )
    return dict(weights=changes, max_abs_grid_and_validation=compare(frozen, new))


def replay_check(out):
    original = STUDY / "results"
    campaigns = {}
    for c in CAMPAIGNS:
        stats = {}
        a, b = (
            json.loads((root / c / "diagnostics.json").read_bytes()) for root in (original, out)
        )
        for label in POPS:
            path = Path(c) / f"{label}.npz"
            stats[label] = archive(original / path, out / path)
        campaigns[c] = dict(panel_max_abs=stats, diagnostics_max_abs=compare(a, b))
    error = compare(derive(original, STUDY), derive(out, STUDY))
    return dict(campaigns=campaigns, report_max_abs_rounded_to_9_places=error)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", type=Path, required=True, help="fresh training output folder")
    p.add_argument(
        "--results", type=Path, required=True, help="fresh evaluation using the frozen weights"
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.fit.resolve() == STUDY or args.results.resolve() == STUDY / "results":
        p.error("supply two independent reproduction paths")
    result = {"refit": fit_check(args.fit), "frozen_replay": replay_check(args.results)}
    print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True))
    if args.output:
        write_json(args.output, result)
