import numpy as np
import pytest
from numpy.testing import assert_allclose
from oracle import triples

from experiments.data import TEST_START
from experiments.panel import Builder, Panel
from slatetide import solve
from slatetide.ope import joint_replay, slot_replay


def outcomes(policy, s, reward, h):
    rows = np.zeros(len(s), dtype=int)
    ratio = policy.ratio(s, context=rows)
    slot = slot_replay(
        policy.marginals,
        h,
        context=rows.repeat(3),
        slot=np.tile(np.arange(3), len(s)),
        item=s.ravel(),
        reward=reward.ravel(),
        propensity=1 / policy.items,
    )
    joint = joint_replay(
        policy.marginals,
        h,
        context=rows,
        actions=s,
        reward=reward,
        ratio=ratio,
    )
    return slot, joint


def test_two_estimands_on_known_population_and_tight_bound():
    g = np.random.default_rng(833)
    h = g.uniform(0.1, 0.5, (1, 3, 7))
    s = triples(7)
    a = solve(h, 3)
    b = solve(g.random(h.shape), 3)
    da = (a.ratio(s[None]) - b.ratio(s[None]))[0]
    dx = (a.marginals - b.marginals)[0, np.arange(3), s] * 7
    r = h[0, np.arange(3), s]
    for epsilon in (0.0, 0.005):
        # An adverse mean reward aligned with the unobserved interaction direction.
        change = -epsilon * (da[:, None] - dx)
        y = r + change
        assert np.all((y >= 0) & (y <= 1))
        contrast = []
        for p in [a, b]:
            w = p.ratio(s[None])[0]
            slot, joint = outcomes(p, s, y, h * 0.3)
            target = np.mean(w * y.mean(axis=1))
            assert_allclose(joint.dr.mean(), target)
            assert_allclose(joint.ips.mean(), target)
            np.testing.assert_allclose(slot.dr.mean(), slot.ips.mean())
            contrast.append(joint.dr.mean() - slot.dr.mean())
        residual = np.sqrt((a.interference(b) ** 2).mean())
        rms = np.sqrt((change**2).mean())
        assert_allclose(contrast[0] - contrast[1], -rms * residual, atol=1e-14)


def test_panel_aggregates_match_independent_means(tmp_path):
    g = np.random.default_rng(221)
    h = g.uniform(0.1, 0.5, (1, 3, 8))
    s = triples(8)
    p = solve(h, 3)
    y = g.integers(0, 2, size=s.shape)
    slot, joint = outcomes(p, s, y, h)
    us = TEST_START + np.arange(len(s), dtype=np.int64) * 120_000_000
    build = Builder(us, y.mean(axis=1))
    build.add("m", slot, width=3)
    build.add("q", joint)
    panel = build.finish()
    path = tmp_path / "panel.npz"
    panel.save(path)
    loaded = Panel.load(path)
    for name, value in [("m", slot), ("q", joint)]:
        summary = loaded.summary(name)
        for k, v in value.summary().items():
            assert_allclose(summary[k], v, atol=1e-14)
    v = np.array([1.0, -1.0])
    delta = slot.dr.reshape(-1, 3).mean(axis=1) - joint.dr
    assert_allclose(v @ loaded.gram @ v, delta @ delta)
    loaded.stats[0, 4] = 0
    with pytest.raises(ValueError, match="second moment"):
        loaded.validate()


def test_missing_support_and_invalid_inputs():
    p = solve(np.eye(3)[None], 100, floor=0)
    m = p.marginals
    fields = {"slot": [0], "item": [2], "context": [0], "propensity": 1 / 3, "reward": [1]}
    summary = slot_replay(m, m, **fields).summary()
    assert summary["snips"] is None and summary["ess_fraction"] == 0
    for key, bad in [
        ("slot", [3]),
        ("context", [1]),
        ("item", [-1]),
        ("propensity", [0]),
        ("reward", [np.nan]),
        ("propensity", [np.inf]),
        ("propensity", 1.05),
    ]:
        with pytest.raises(ValueError):
            slot_replay(m, m, **{**fields, key: bad})
    for invalid in [m * 2, m * np.nan, np.array([[[1, 0, 0]] * 3])]:
        with pytest.raises(ValueError):
            slot_replay(invalid, m, **fields)
    with pytest.raises(ValueError, match="distinct"):
        joint_replay(m, m, context=[0], actions=[[1, 2, 1]], ratio=[1], reward=[[0, 0, 1]])


@pytest.mark.parametrize("scale", [1e-300, 1e-180, 1.0, 1e180, 1.5e308])
def test_normalized_estimates_are_invariant_to_extreme_weight_scales(scale):
    m = solve(np.eye(3)[None], 0.0).marginals
    log = joint_replay(
        m,
        np.zeros_like(m),
        context=[0, 0, 0],
        actions=[[0, 1, 2], [1, 2, 0], [2, 1, 0]],
        reward=[[1] * 3, [1] * 3, [0] * 3],
        ratio=[scale, scale * 0.5, scale * 0.5],
    )
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        stats = log.summary()
    assert_allclose(stats["snips"], 0.75)
    assert_allclose(stats["ess_fraction"], 8 / 9)
    assert_allclose(stats["weight_mean"] / scale, 2 / 3)
    assert_allclose(stats["dr"] / scale, 0.5)
    assert_allclose(stats["ips"] / scale, 0.5)
    assert stats["peak"] == scale
