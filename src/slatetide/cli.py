"""Solve a CSV catalog, replay lab exports and compare same-budget policies."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from . import __version__, solve
from .policy import Float

SCORES = ("score1", "score2", "score3")
PROBS = ("prob1", "prob2", "prob3", "appearance")
Catalog = dict[str, dict[str, str]]


def catalog(path: str) -> Catalog:
    """Read one catalog. Preserve input order, except for complete 0-based ranges."""
    result = {}
    with ExitStack() as files:
        f = (
            sys.stdin
            if path == "-"
            else files.enter_context(Path(path).open(encoding="utf-8-sig", newline=""))
        )
        reader = csv.DictReader(f, strict=True)
        names = list(reader.fieldnames or ())
        if names:
            names[0] = names[0].removeprefix("\ufeff")
            reader.fieldnames = names
        if len(set(names)) != len(names) or not {"item", *SCORES} <= set(names):
            raise ValueError("expected unique headers including item,score1,score2,score3")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"wrong field count on line {reader.line_num}")
            label = row["item"].strip()
            if not label or label in result:
                raise ValueError(f"empty or duplicate item on line {reader.line_num}")
            result[label] = row
    if not 3 <= len(result) <= 32768:
        raise ValueError("a catalog needs 3 to 32768 items")
    # The lab sorts rows by exposure for presentation. Restore its original order
    # so that a fixed sequence of quantiles reproduces the same draws.
    labels = [str(i) for i in range(len(result))]
    if set(labels) == result.keys():
        return {k: result[k] for k in labels}
    return result


def columns(data: Catalog, labels: Sequence[str], fields: Sequence[str]) -> Float:
    try:
        a = np.array([[float(data[i][k]) for i in labels] for k in fields])
    except (KeyError, ValueError) as e:
        raise ValueError("expected numeric columns " + ", ".join(fields)) from e
    if not np.isfinite(a).all():
        raise ValueError("all values must be finite")
    return a


def setting(data: Catalog, key: str, override: float | None, default: float) -> float:
    if override is not None:
        return override
    if key not in next(iter(data.values())):
        return default
    values = {float(row[key]) for row in data.values()}
    if len(values) != 1:
        raise ValueError(f"expected a single {key} across the catalog")
    return values.pop()


def decide(args: argparse.Namespace) -> dict[str, object]:
    if args.compare == args.csv == "-":
        raise ValueError("only one catalog can use standard input")
    if args.draws < 0 or args.seed < 0:
        raise ValueError("draw count and seed must be nonnegative")
    data = catalog(args.csv)
    names = list(data)
    scores = columns(data, names, SCORES)
    b = setting(data, "budget", args.budget, 3.0)
    f = setting(data, "floor", args.floor, 0.05)
    p = solve(scores, b, floor=f)
    m = p.marginals
    chance = m.sum(axis=0)
    result: dict[str, object] = dict(
        version=__version__,
        budget=b,
        floor=f,
        mode=str(p.mode),
        slates=p.slates,
        above_floor=int(p.active) if f < 1 else 0,
        divergence=float(p.divergence),
        ess_fraction=float(p.ess_fraction),
        peak_ratio=float(p.peak),
        expected_sum=float(p.objective),
        items=[
            dict(item=name, marginal=m[:, i].tolist(), appearance=float(chance[i]))
            for i, name in enumerate(names)
        ],
    )
    if args.check:
        supplied = columns(data, names, PROBS)
        deviation = float(np.max(np.abs(supplied - np.vstack((m, chance)))))
        if deviation > 1e-9:
            raise ValueError(
                f"export mismatch, largest absolute probability error {deviation:g}"
            )
        result["max_probability_error"] = deviation
    if args.draws:
        indices = p.sample(args.draws, rng=args.seed)
        probabilities = p.ratio(indices) / p.slates
        result["seed"] = args.seed
        result["draws"] = [
            dict(slate=[names[i] for i in selection], probability=float(prob))
            for selection, prob in zip(indices, probabilities, strict=True)
        ]
    if args.compare:
        other = catalog(args.compare)
        if data.keys() != other.keys():
            raise ValueError("both catalogs must contain the same item labels")
        q = solve(columns(other, names, SCORES), b, floor=f)
        # Hold the utility scale fixed. The optimized score advantage says
        # nothing about realized clicks or which predictor is more accurate.
        bound = p.interference(q)
        result["comparison"] = dict(
            reference_sum_on_input_scores=float(np.sum(q.marginals * scores)),
            input_score_gap=float(np.sum((m - q.marginals) * scores)),
            total_variation_per_slot=(0.5 * np.abs(m - q.marginals).sum(axis=1)).tolist(),
            residual_per_slot=bound.tolist(),
            rms_interference_coefficient=float(np.sqrt(np.mean(bound**2))),
        )
    return result


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="slatetide", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(required=True)
    cmd = sub.add_parser(
        "solve",
        help="optimize a three-slot policy and print JSON",
        description="Read item,score1,score2,score3 columns. Print a JSON decision. "
        "Optional budget and floor columns supply defaults for the entire catalog.",
    )
    cmd.add_argument("csv", help="UTF-8 CSV path, or - for standard input")
    cmd.add_argument(
        "--budget", type=float, help="override joint chi-square budget (default 3)"
    )
    cmd.add_argument("--floor", type=float, help="override uniform mixture (default 0.05)")
    cmd.add_argument(
        "--check",
        action="store_true",
        help="check prob1,prob2,prob3,appearance against the solution within 1e-9",
    )
    cmd.add_argument(
        "--draws", type=int, default=0, help="number of independent draws to include"
    )
    cmd.add_argument("--seed", type=int, default=0, help="sample seed (default 0, repeatable)")
    cmd.add_argument(
        "--compare",
        metavar="CSV",
        help="second score table with the same items, evaluated at the first catalog's budget and floor",
    )
    args = p.parse_args(argv)
    try:
        with np.errstate(over="raise", invalid="raise"):
            result = decide(args)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, csv.Error, ArithmeticError) as exc:
        cmd.error(str(exc))
