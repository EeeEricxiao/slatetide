"""Collect the native benchmark or check its trial-level evidence. Standard library only."""

from __future__ import annotations

import argparse
import csv
import io
import math
import statistics
import subprocess
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "study/benchmark"
SIZES = (16, 32, 64, 80, 128, 256, 512, 1024, 2048)
TASKS = ("policy", "pullback", "draw", "distance", "dense")
TRIALS = 9
COLUMNS = [
    "items",
    "budget",
    "trial",
    "task",
    "slates",
    "active",
    "passes",
    "workspace",
    "calls",
    "us",
    "cell_error",
]


def settings():
    for n in SIZES:
        for b in [0.25, 3, 31] if n in (80, 256) else [3]:
            yield n, b, TASKS if n <= 256 else TASKS[:-1]


def parse(raw: str):
    reader = csv.DictReader(io.StringIO(raw))
    if reader.fieldnames != COLUMNS:
        raise ValueError("unknown benchmark schema")
    events = {}
    for row in reader:
        key = (int(row["items"]), float(row["budget"]), int(row["trial"]), row["task"])
        if key in events or row.keys() != set(COLUMNS):
            raise ValueError(f"invalid sample {key}")
        events[key] = row
    expected = {
        (n, b, i, t) for n, b, tasks in settings() for i in range(TRIALS) for t in tasks
    }
    if events.keys() != expected:
        raise ValueError(f"unexpected or missing cells {events.keys() ^ expected}")
    return events


def summarize(raw: str):
    events = parse(raw)
    out = io.StringIO()
    fields = [
        "items",
        "budget",
        "slates",
        "task",
        "trials",
        "workspace",
        "min_us",
        "median_us",
        "max_us",
        "paired_dense_over_policy",
        "max_dense_error",
    ]
    writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for n, b, tasks in settings():
        m = n * (n - 1) * (n - 2)
        timings = {task: [] for task in tasks}
        scratch = {
            "policy": 200 * n,
            "pullback": 200 * n,
            "draw": 200 * n,
            "distance": 480 * n,
            "dense": 8 * m,
        }
        errors = []
        for i in range(TRIALS):
            info = set()
            for task in tasks:
                row = events[n, b, i, task]
                elapsed = float(row["us"])
                err = float(row["cell_error"])
                if not (
                    int(row["slates"]) == m
                    and 1 <= int(row["active"]) <= m
                    and 1 <= int(row["passes"]) <= 129
                    and int(row["calls"]) >= 1
                    and int(row["workspace"]) == scratch[task]
                    and math.isfinite(elapsed)
                    and elapsed > 0
                    and 0 <= err < 1e-9
                ):
                    raise ValueError(f"invalid {n}/{b}/{i}/{task}")
                info.add((row["active"], row["passes"], err))
                timings[task].append(elapsed)
            if len(info) != 1:
                raise ValueError("inconsistent within-trial metadata")
            errors.append(err)
        for name, values in timings.items():
            ratio = None
            if name == "policy" and "dense" in tasks:
                ratio = statistics.median(
                    d / s for d, s in zip(timings["dense"], values, strict=True)
                )
            writer.writerow(
                {
                    "items": n,
                    "budget": b,
                    "slates": m,
                    "task": name,
                    "trials": len(values),
                    "workspace": scratch[name],
                    "min_us": min(values),
                    "median_us": statistics.median(values),
                    "max_us": max(values),
                    "paired_dense_over_policy": round(ratio, 5) if ratio is not None else "",
                    "max_dense_error": max(errors) if "dense" in tasks else "",
                }
            )
    return out.getvalue()


def collect(destination: Path, raw: str):
    summary = summarize(raw)
    destination.mkdir(parents=True, exist_ok=True)
    for file, text in (("trials.csv", raw), ("summary.csv", summary)):
        (destination / file).write_text(text, encoding="utf-8", newline="\n")


def verify(path: Path):
    raw = (path / "trials.csv").read_text("utf-8")
    summary = summarize(raw)
    if (path / "summary.csv").read_bytes() != summary.encode():
        raise ValueError(f"summary differs in {path}")
    print(
        path.name,
        len(raw.splitlines()) - 1,
        "timings,",
        len(summary.splitlines()) - 1,
        "summaries",
    )


def policy_table(summary: str):
    """Render the budget-3 columns in the benchmark note directly from the CSV."""
    cells = {
        (int(row["items"]), row["task"]): row
        for row in csv.DictReader(io.StringIO(summary))
        if float(row["budget"]) == 3
    }
    rows = [
        "| Items | Legal slates | Policy, ms | Dense, ms | Median paired dense / policy | Draw, µs | Policy workspace |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for n in SIZES:
        plan = cells[n, "policy"]
        dense = paired = "—"
        if (n, "dense") in cells:
            dense = f"{Decimal(cells[n, 'dense']['median_us']) / 1000:.3f}"
            paired = f"{Decimal(plan['paired_dense_over_policy']):.2f}×"
        rows.append(
            f"| {n:,} | {int(plan['slates']):,} | {Decimal(plan['median_us']) / 1000:.3f} "
            f"| {dense} | {paired} | {Decimal(cells[n, 'draw']['median_us']):.2f} "
            f"| {int(plan['workspace']) / 1024:g} KiB |"
        )
    return "\n".join(rows)


def verify_study():
    note = (ROOT / "README.md").read_text("utf-8")
    seen = None
    for name in ("shared", "idle"):
        path = ROOT / name
        verify(path)
        table = policy_table((path / "summary.csv").read_text("utf-8"))
        if note.count(table) != 1:
            raise ValueError(f"benchmark table differs for {name}")
        trials = parse((path / "trials.csv").read_text("utf-8"))
        fixed = {k: (e["active"], e["passes"], e["cell_error"]) for k, e in trials.items()}
        if seen is not None and seen != fixed:
            raise ValueError("numerical results changed between benchmark runs")
        seen = fixed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--binary", type=Path, help="compiled native/bench.c executable")
    source.add_argument("--input", type=Path, help="CSV captured from the executable")
    p.add_argument("--output", type=Path, help="directory for raw and summary CSVs")
    args = p.parse_args()
    if args.binary or args.input:
        if not args.output:
            p.error("--output is required with --binary or --input")
        raw = (
            subprocess.check_output([args.binary.resolve()], text=True, encoding="ascii")
            if args.binary
            else args.input.read_text("ascii")
        )
        collect(args.output, raw)
        verify(args.output)
    elif args.output:
        verify(args.output)
    else:
        verify_study()
