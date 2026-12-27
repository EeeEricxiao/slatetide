"""Run the fixed development grid. Consumes development aggregates only."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from slatetide import solve
from slatetide.torch import exposure

from .data import Development
from .fetch import CAMPAIGNS, ROOT, SOURCE
from .model import FLOOR, MEMBERS, PRIMARY, Catalog, Center, logit, pooled, predict

STEPS = (32, 96, 224)
TUNE = (4, 12, 24)
ITEMS = (250, 2000, 8000)
CELLS = (1000, 5000, None)
LINEAR = (8, 32, 128)
RANKED = ((8, 2), (8, 8), (8, 24), (2, 8), (16, 8))
TRUST = (1, 8)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64, device="cpu")


def nll(counts, probs) -> float:
    n, y = counts
    return float(-(y * np.log(probs) + (n - y) * np.log1p(-probs)).sum() / n.sum())


def pseudo(counts: np.ndarray, estimate: np.ndarray) -> np.ndarray:
    """Marginal DR pseudo-totals. Dot with slot probabilities then divide by row count."""
    n, y = counts
    k = n.shape[-1]
    return n.sum(axis=-1, keepdims=True) * estimate + k * (y - n * estimate)


def relative_dr(counts: np.ndarray, estimate: np.ndarray, predictions: np.ndarray) -> float:
    p = solve(predictions, PRIMARY, floor=FLOOR)
    value = np.sum((p.marginals - 1 / p.items) * pseudo(counts, estimate))
    return float(value * 10_000 / counts[0].sum())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, allow_nan=False, indent=2, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


class Scorer(nn.Module):
    def __init__(self, input_size: int, k: int, rank: int):
        super().__init__()
        seeds = MEMBERS if rank else MEMBERS[:1]
        self.rank = rank
        self.bias = nn.Parameter(tensor(np.zeros((len(seeds), input_size, 1))))
        if not rank:
            self.items = nn.Parameter(tensor(np.zeros((1, input_size, k))))
            return
        generators = [torch.Generator(device="cpu").manual_seed(seed) for seed in seeds]

        def weight(rows, columns):
            w = torch.stack(
                [
                    torch.randn(rows, columns, generator=g, dtype=torch.float64)
                    for g in generators
                ]
            )
            return nn.Parameter(0.1 * w)

        self.encoder = weight(input_size, rank)
        self.gate = weight(input_size, rank)
        self.items = weight(rank, k)

    def forward(self, x, offset):
        code = x
        if self.rank:
            code = torch.tanh(x @ self.encoder) * (1 + torch.tanh(x @ self.gate))
        pref = code @ self.items
        shift = x @ self.bias + pref - pref.mean(dim=-1, keepdim=True)
        return offset + shift[:, :, None, :]

    def predict(self, x, offset):
        return torch.sigmoid(self(x, offset)).mean(dim=0)

    def penalty(self, lam):
        return 0.5 * sum(
            (8 if name == "bias" else lam) * w.square().sum()
            for name, w in self.named_parameters()
        )

    def snapshot(self):
        return {name: p.detach().numpy().copy() for name, p in self.named_parameters()}


@dataclass
class Problem:
    dev: Development
    center: Center
    x: np.ndarray
    base: np.ndarray
    prior: dict

    @classmethod
    def create(cls, d, prior):
        total = d.train[0].sum(axis=(1, 2))
        center = Center.fit(d.features, d.levels, total)
        return cls(d, center, center.encode(d.features), pooled(d.train, **prior), prior)

    def fit(self, rank, lam):
        net = Scorer(self.x.shape[-1], self.base.shape[-1], rank)
        opt = torch.optim.Adam(net.parameters(), lr=0.03, foreach=False)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS[-1])
        x, offset = tensor(self.x), tensor(logit(self.base))
        n, y = tensor(self.dev.train)
        for step in range(1, STEPS[-1] + 1):
            opt.zero_grad(set_to_none=True)
            z = net(x, offset)
            loss = (n * F.softplus(z) - y * z).sum() + net.penalty(lam)
            loss.backward()
            opt.step()
            schedule.step()
            if step in STEPS:
                values = net.snapshot()
                yhat = predict(self.x, offset.numpy(), values)
                with torch.no_grad():
                    check = net.predict(x, offset).numpy()
                np.testing.assert_allclose(yhat, check, atol=2e-14, rtol=1e-12)
                yield step, values, yhat, float(loss.detach())

    def improve(self, warm, penalty):
        rank = warm["items"].shape[1]
        net = Scorer(self.x.shape[-1], self.base.shape[-1], rank)
        net.load_state_dict({name: tensor(v) for name, v in warm.items()})
        x = tensor(self.x)
        offset = tensor(logit(self.base))
        halves = self.dev.halves
        target = tensor(
            sum(pseudo(halves[j], pooled(halves[1 - j], **self.prior)) for j in (0, 1))
            / self.dev.train[1].sum()
        )
        freq = self.dev.train[0].sum(axis=-1, keepdims=True)
        weights = tensor(freq / (freq.sum() * self.base.shape[-1]))
        opt = torch.optim.Adam(net.parameters(), lr=0.012, foreach=False)
        with torch.no_grad():
            teacher = torch.logit(net.predict(x, offset))
        keep = torch.nonzero(weights.sum(dim=(1, 2)) > 0).flatten()
        for step in range(1, TUNE[-1] + 1):
            opt.zero_grad(set_to_none=True)
            probs = net.predict(x, offset)
            m = exposure(probs[keep], PRIMARY, floor=FLOOR)
            relative = ((m - 1 / m.shape[-1]) * target[keep]).sum()
            distance = (weights * (torch.logit(probs) - teacher).square()).sum()
            loss = penalty * distance - relative
            loss.backward()
            opt.step()
            if step in TUNE:
                values = net.snapshot()
                yhat = predict(self.x, offset.numpy(), values)
                yield step, values, yhat, float(loss.detach())


def choose(results, metrics, *, maximize=False):
    rows = []
    for key, entries in results.items():
        if tuple(entries) != CAMPAIGNS:
            raise ValueError("incomplete campaign grid")
        mean = float(np.mean([entry[0] for entry in entries.values()]))
        row = {
            "config": dict(zip(metrics, key, strict=True)),
            "mean": mean,
            "by_campaign": {name: entry[0] for name, entry in entries.items()},
        }
        if entries["all"][1] is not None:
            row["training_objective_before_step"] = {
                name: entry[1] for name, entry in entries.items()
            }
        rows.append(row)
    if not all(np.isfinite(row["mean"]) for row in rows):
        raise ArithmeticError("nonfinite model metric")
    winner = (max if maximize else min)(rows, key=lambda row: row["mean"])
    config = tuple(winner["config"][name] for name in metrics)
    print("Selected", winner["config"], winner["mean"], flush=True)
    return {
        "metric": "validation_relative_dr_per_10000" if maximize else "validation_nll_per_row",
        "selected": winner["config"],
        "grid": rows,
    }, {name: values[2] for name, values in results[config].items()}


def grid(devs, output: Path):
    report = {
        "source": SOURCE["revision"],
        "seeds": MEMBERS,
        "rows_and_clicks": {
            name: {
                part: counts.sum(axis=(1, 2, 3)).tolist()
                for part, counts in (("train", d.train), ("validation", d.validation))
            }
            for name, d in devs.items()
        },
    }
    results = {}
    for item, cell in itertools.product(ITEMS, CELLS):
        results[item, cell] = {
            name: (nll(d.validation, pooled(d.train, item, cell)), None, None)
            for name, d in devs.items()
        }
    report["pooled"], _ = choose(results, ["item", "cell"])
    problems = {
        name: Problem.create(d, report["pooled"]["selected"]) for name, d in devs.items()
    }
    states = {}
    for model, configs in [("additive", [(0, lam) for lam in LINEAR]), ("neural", RANKED)]:
        results = {}
        for rank, lam in configs:
            print("Fitting", model, "rank", rank, "penalty", lam, flush=True)
            for name, problem in problems.items():
                for step, params, yhat, objective in problem.fit(rank, lam):
                    score = nll(problem.dev.validation, yhat)
                    results.setdefault((rank, lam, step), {})[name] = score, objective, params
        report[model], states[model] = choose(results, ["rank", "penalty", "steps"])

    results = {}
    nuisance = {
        name: predict(p.x, logit(p.base), states["neural"][name])
        for name, p in problems.items()
    }
    for lam in TRUST:
        for name, problem in problems.items():
            print("Tuning", name, "penalty", lam, flush=True)
            for step, params, yhat, objective in problem.improve(states["neural"][name], lam):
                value = relative_dr(problem.dev.validation, nuisance[name], yhat)
                results.setdefault((lam, step), {})[name] = value, objective, params
    report["aware"], states["aware"] = choose(results, ["penalty", "steps"], maximize=True)
    report["models"] = {}
    for name, p in problems.items():
        freq = p.dev.train[0].sum(axis=(1, 2))
        collapsed = np.average(nuisance[name], weights=freq, axis=0)
        model = Catalog(
            p.center, p.base, collapsed, {mode: params[name] for mode, params in states.items()}
        )
        path = output / "weights" / f"{name}.npz"
        model.save(path)
        check = Catalog.load(path).scores(p.dev.features)
        validation = {}
        for label, scores in model.scores(p.dev.features).items():
            np.testing.assert_array_equal(check[label], scores)
            validation[label] = {
                "nll": nll(p.dev.validation, scores),
                "relative_dr_per_10000": relative_dr(p.dev.validation, nuisance[name], scores),
            }
        report["models"][name] = {
            "sha256": digest(path),
            "parameters": {k: sum(x.size for x in v.values()) for k, v in model.params.items()},
            "offset_cells": int(model.pooled.size),
            "validation": validation,
        }
    write(output / "selection.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if (args.output / "selection.json").exists() or args.output.resolve() == ROOT / "study":
        parser.error("choose a new output folder to preserve fitted evidence")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    devs = {name: Development.load(args.cache, name) for name in CAMPAIGNS}
    grid(devs, args.output)


if __name__ == "__main__":
    main()
