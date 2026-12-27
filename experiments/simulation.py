"""Known-truth audit of interference and temporal dependence, separate from OBD."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from slatetide import solve

from .evaluate import write_json
from .fetch import ROOT
from .report import check_table, compact, write_rows

CONTEXTS, ITEMS = 6, 9
SCENARIOS = ("additive", "competition", "aligned")
REGIMES = ("independent", "repeated", "shared")
SEED = 13097
TRIALS = 2000
CLUSTERS = 768
WIDTH = 16
SHARED = 0.2
Z = 1.959963984540054


def at_action(a, actions):
    return a[:, np.arange(3), actions]


def conditional(a, actions):
    """Condition on context, position and item, averaging the other two items."""
    result = np.empty((len(a), 3, ITEMS))
    for j in range(3):
        for i in range(ITEMS):
            result[:, j, i] = a[:, actions[:, j] == i, j].mean(axis=1)
    return result


@dataclass(frozen=True)
class Population:
    actions: np.ndarray
    prediction: np.ndarray
    baseline: np.ndarray
    direct: np.ndarray
    marginal: np.ndarray
    joint: np.ndarray
    coefficient: float

    @classmethod
    def create(cls) -> Population:
        rng = np.random.default_rng(SEED)
        k = ITEMS
        actions = np.array(list(itertools.permutations(range(k), 3)))
        features = rng.normal(size=(CONTEXTS, 4))
        keys = rng.normal(size=(k, 4))
        g = np.tanh((features @ keys.T)[:, None, :] / 2)
        g = g + rng.normal(size=(1, 3, k)) * 0.25
        truth = 0.19 + 0.012 * g
        pred = truth + 0.006 * rng.normal(size=truth.shape)
        a = solve(pred, budget=3)
        b = solve(np.broadcast_to(pred.mean(axis=0), pred.shape), budget=3)
        s = np.broadcast_to(actions, (len(features), *actions.shape))
        dm = ((a.marginals - b.marginals) * pred).sum(axis=2).mean(axis=1)
        joint = a.ratio(s) - b.ratio(s)
        slot = k * at_action(a.marginals - b.marginals, actions)
        delta = joint[:, :, None] - slot
        rms = np.sqrt(np.mean(delta**2))
        np.testing.assert_allclose(conditional(delta, actions), 0.0, atol=1e-13)
        np.testing.assert_allclose(np.sqrt(np.mean(a.interference(b) ** 2)), rms, atol=1e-12)
        return cls(
            actions,
            at_action(pred, actions),
            at_action(truth, actions),
            dm,
            slot,
            joint,
            float(rms),
        )

    def rewards(self, scenario: str):
        if scenario == "additive":
            return self.baseline
        if scenario == "competition":
            category = self.actions % 3
            count = (category[:, :, None] == category[:, None, :]).sum(axis=2) - 1
            return self.baseline * np.exp(-0.65 * count)
        if scenario != "aligned":
            raise ValueError("unknown reward setting")
        # Reverse the sign of the additive contrast without moving any
        # conditional per-item click probability under the logging law.
        gap = self.joint[:, :, None] - self.marginal
        target = np.mean(self.marginal * self.baseline)
        y = self.baseline - (2 * target / self.coefficient**2) * gap
        if not 0 < y.min() < y.max() < 1:
            raise ArithmeticError("invalid click mean")
        return y


@dataclass(frozen=True)
class World:
    click: np.ndarray  # (states, slots)
    intercept: np.ndarray  # (states, estimators)
    slope: np.ndarray  # (states, estimators, slots)
    targets: np.ndarray  # slot, joint
    outer_var: np.ndarray  # between states
    inner_var: np.ndarray  # conditional click noise
    diagnostic: dict

    @classmethod
    def create(cls, pop: Population, scenario: str) -> World:
        p = pop.rewards(scenario)
        slot_target = np.mean(pop.marginal * p)
        joint_target = np.mean(pop.joint * p.mean(axis=2))
        residual = p - at_action(conditional(p, pop.actions), pop.actions)
        rms = float(np.sqrt(np.mean(residual**2)))
        bound = pop.coefficient * rms
        error = abs(slot_target - joint_target)
        if error > bound + 1e-12:
            raise ArithmeticError("interaction bound violated")
        if scenario in ("aligned", "additive"):
            np.testing.assert_allclose(error, bound, atol=1e-13)
            np.testing.assert_allclose(
                at_action(conditional(p, pop.actions), pop.actions), pop.baseline, atol=1e-13
            )

        joint = np.broadcast_to(pop.joint[..., None], pop.marginal.shape)
        slope = np.stack((pop.marginal, joint), axis=2) / 3
        intercept = pop.direct[:, None, None] - (slope * pop.prediction[:, :, None, :]).sum(
            axis=3
        )
        mu = intercept + (slope * p[:, :, None, :]).sum(axis=3)
        variance = (slope**2 * (p * (1 - p))[:, :, None, :]).sum(axis=3)
        targets = np.array([slot_target, joint_target])
        np.testing.assert_allclose(mu.mean(axis=(0, 1)), targets, atol=1e-13)
        return cls(
            p.reshape(-1, 3),
            intercept.reshape(-1, 2),
            slope.reshape(-1, 2, 3),
            targets,
            mu.var(axis=(0, 1)),
            variance.mean(axis=(0, 1)),
            {
                "click_min": float(p.min()),
                "click_max": float(p.max()),
                "slot": float(slot_target),
                "joint": float(joint_target),
                "contrast_residual_norm": pop.coefficient,
                "mean_reward_residual_norm": rms,
                "absolute_gap": float(error),
                "bound": bound,
            },
        )

    def exact_sd(self, regime, clusters, width):
        if regime == "independent":
            return np.sqrt((self.outer_var + self.inner_var) / (clusters * width))
        rho = SHARED if regime == "shared" else 0.0
        within = self.inner_var * (rho + (1 - rho) / width)
        return np.sqrt((self.outer_var + within) / clusters)


def experiment(world, regime, *, trials=TRIALS, clusters=CLUSTERS, width=WIDTH):
    """Use common random numbers across reward worlds within each regime."""
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([SEED, REGIMES.index(regime)]))
    )
    binary = (np.arange(8)[:, None] >> np.arange(3)) & 1
    scores = world.intercept[:, None, :] + binary @ world.slope.transpose(0, 2, 1)
    scores = scores.reshape(-1, 2)
    values = np.empty((trials, 3, 2))
    for start in range(0, trials, 32):
        out = values[start : start + 32]
        shape = (len(out), clusters)
        n = width if regime == "independent" else 1
        state = rng.integers(len(world.click), size=(*shape, n))
        thresholds = rng.random((*shape, width, 3))
        if regime == "shared":
            shared = rng.random(shape) < SHARED
            thresholds[shared] = thresholds[shared][:, :1, :]
        clicked = thresholds < world.click[state]
        code = clicked[..., 0] + 2 * clicked[..., 1] + 4 * clicked[..., 2]
        trial = scores[8 * state + code]
        means = trial.mean(axis=2)
        out[:, 0] = means.mean(axis=1)
        out[:, 1] = trial.std(axis=(1, 2), ddof=1) / math.sqrt(width * clusters)
        out[:, 2] = means.std(axis=1, ddof=1) / math.sqrt(clusters)
    sd = world.exact_sd(regime, clusters, width)
    for col, kind in enumerate(("slot", "joint")):
        mu, naive, grouped = values[:, :, col].T
        target = world.targets[col]
        truth = world.targets[1]
        yield {
            "regime": regime,
            "estimator": kind,
            "target": float(target),
            "joint_target": float(truth),
            "average": float(mu.mean()),
            "bias_vs_joint": float(mu.mean() - truth),
            "rmse_vs_joint": float(np.sqrt(np.mean((mu - truth) ** 2))),
            "exact_sd": float(sd[col]),
            "empirical_sd": float(mu.std(ddof=1)),
            "mean_naive_se": float(naive.mean()),
            "mean_cluster_se": float(grouped.mean()),
            "naive_coverage": float(np.mean(abs(mu - target) <= Z * naive)),
            "cluster_coverage": float(np.mean(abs(mu - target) <= Z * grouped)),
            "joint_coverage": float(np.mean(abs(mu - truth) <= Z * grouped)),
        }


def run():
    population = Population.create()
    info = {
        "contexts": CONTEXTS,
        "items": ITEMS,
        "slates": len(population.actions),
        "seed": SEED,
        "trials": TRIALS,
        "clusters": CLUSTERS,
        "cluster_size": WIDTH,
        "shared_probability": SHARED,
    }
    rows = []
    for scenario in SCENARIOS:
        world = World.create(population, scenario)
        info[scenario] = world.diagnostic
        for regime in REGIMES:
            print(scenario, regime, flush=True)
            for result in experiment(world, regime):
                rows.append({"world": scenario, **result})
    return compact(info), compact(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "study/simulation")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    info, rows = run()
    spec = args.output / "worlds.json"
    table = args.output / "performance.csv"
    if args.check:
        if json.loads(spec.read_bytes()) != info:
            raise ValueError("world definitions differ")
        check_table(table, rows)
    else:
        write_json(spec, info)
        write_rows(table, rows)


if __name__ == "__main__":
    main()
