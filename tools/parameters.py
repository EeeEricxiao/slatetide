"""Read verified, aggregated model parameters for in-browser inference."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.evaluate import sha256
from experiments.fetch import CAMPAIGNS, ROOT
from experiments.model import Catalog


def pack(catalog: Catalog):
    out = {
        "items": catalog.pooled.shape[1],
        "levels": catalog.center.levels.tolist(),
        "frequency": catalog.center.frequency.tolist(),
        "pooled": catalog.pooled.ravel().tolist(),
        "collapsed": catalog.collapsed.ravel().tolist(),
    }
    for name, params in catalog.params.items():
        out[name] = {
            "rank": params["items"].shape[1],
            **{k: a.reshape(len(a), -1).tolist() for k, a in params.items()},
        }
    return out


def models(study: Path = ROOT / "study"):
    selection = json.loads((study / "selection.json").read_bytes())["models"]
    output = {}
    for name in CAMPAIGNS:
        path = study / "weights" / f"{name}.npz"
        if sha256(path) != selection[name]["sha256"]:
            raise ValueError(f"unexpected {name} model parameters")
        output[name] = pack(Catalog.load(path))
    return output
