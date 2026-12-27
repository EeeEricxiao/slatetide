"""Cross-language audit using the installed extension, JavaScript and the WebAssembly build."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from experiments.evaluate import sha256, write_json
from experiments.fetch import CAMPAIGNS, ROOT
from experiments.model import SCORERS, Catalog
from slatetide import solve

from .parameters import models


def vector(rng, x, budget, floor):
    x = np.asarray(x, dtype=np.float64)
    p = solve(x, budget, floor=floor)
    u = rng.random((32, 3))
    actions = p.icdf(u)
    h = rng.normal(size=x.shape)
    return p, {
        "scores": x.ravel().tolist(),
        "budget": budget,
        "floor": floor,
        "stats": [
            int(p.passes),
            int(p.active),
            float(p.divergence),
            float(p.peak),
            float(p.objective),
        ],
        "uniforms": u.tolist(),
        "actions": actions.tolist(),
        "ratio": p.ratio(actions).tolist(),
        "m": p.marginals.ravel().tolist(),
        "h": h.ravel().tolist(),
        "gradient": p.pullback(h).ravel().tolist(),
    }


def cases():
    rng = np.random.default_rng(223309)
    pairs = []
    for n in (3, 4, 5, 6, 9, 16, 34, 46, 80, 97, 136):
        for b, f in [(0.0, 0.0), (0.35, 0.05), (3.0, 0.05), (15.0, 0.8), (1e8, 0.15)]:
            a, va = vector(rng, rng.normal(size=(3, n)), b, f)
            c, vc = vector(rng, rng.integers(-3, 4, size=(3, n)), b * 0.7, 0.0)
            pairs.append([va, vc, float(a.squared_distance(c))])
    e = 2.0**-36
    for x, b, f in (
        ([[5, -1, -1, -1], [5, -1, 1, -1], [5, 1 - e, 0, 1]], 19.25, 0.0),
        ([[5, e, -1], [5, 0, 1], [5, -1, 1]], 1.0, 0.0),
        ([[9, 9, 0, 0], [7, 7, 0, 1], [9, 8, 1, -1]], 3.4294999999999995, 0.05),
    ):
        a, va = vector(rng, x, b, f)
        c, vc = vector(rng, -np.asarray(x), 3.0, 0.05)
        pairs.append([va, vc, float(a.squared_distance(c))])
    predictions = []
    for name in CAMPAIGNS:
        model = Catalog.load(ROOT / f"study/weights/{name}.npz")
        # Synthetic probes of anonymous category inputs, independent of any log row.
        probes = np.vstack(
            [
                np.zeros(4, dtype=np.int32),
                model.center.levels,
                rng.integers(model.center.levels + 1, size=(14, 4)),
            ]
        )
        scores = model.scores(probes)
        for ctx, levels in enumerate(probes):
            for label in SCORERS:
                _, expected = vector(rng, scores[label][ctx], 3.0, 0.05)
                predictions.append([name, levels.tolist(), label, expected])
    return {"pairs": pairs, "predictions": predictions, "models": models()}


def check(wasm: Path):
    child = subprocess.run(
        ["node", "tools/match.mjs", wasm.resolve()],
        cwd=ROOT,
        input=json.dumps(cases(), allow_nan=False),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    report = json.loads(child.stdout)
    return {"wasm_sha256": sha256(wasm), "bytes": wasm.stat().st_size, **report}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wasm", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = check(args.wasm)
    print(report)
    if args.output:
        write_json(args.output, report)
