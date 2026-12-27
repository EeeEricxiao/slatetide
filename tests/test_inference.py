import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from experiments.data import TEST_START
from experiments.inference import Contrast, block_draws, contrast_stats, iid_se, resample
from experiments.panel import BIN_US, BINS, Builder
from slatetide.ope import Replay


def sample(seed):
    rng = np.random.default_rng(seed)
    bins = np.repeat(np.arange(BINS, dtype=np.int64), rng.integers(1, 9, BINS))
    y = rng.binomial(1, 0.4, len(bins))
    builder = Builder(TEST_START + BIN_US * bins, y)
    columns = []
    for name in ("a", "b"):
        r = Replay(
            rng.random(len(bins)),
            rng.random(len(bins)),
            y,
            rng.uniform(0, 2, len(bins)),
        )
        builder.add(name, r)
        columns.append(r.dr)
    return builder.finish(), np.stack(columns, axis=1), bins


@pytest.mark.parametrize("duration", [5, 30, 120])
def test_paired_block_reweighting_matches_literal_resampling(duration):
    records = [sample(j) for j in (7, 5, 3)]
    panels = [e[0] for e in records]
    draws = block_draws(duration, reps=17)
    assert_array_equal(draws.sum(axis=1), 48 * 60 / duration)
    assert_array_equal(draws, block_draws(duration, reps=18)[:17])
    expected = []
    for counts in draws.astype(int):
        values = []
        for _, scores, bins in records:
            multiplicities = counts[bins // (duration // 5)]
            values.append(np.repeat(scores, multiplicities, axis=0).mean(axis=0))
        expected.append(np.mean(values, axis=0))
    means = resample(panels, draws)
    assert_allclose(means, expected, atol=1e-14)
    contrast = Contrast("a-b", {"a": 1, "b": -1})
    stats = contrast_stats(panels, means, contrast)
    by_campaign = []
    for p, scores, _ in records:
        delta = scores[:, 0] - scores[:, 1]
        by_campaign.append(delta.mean() * 10_000)
        se = iid_se(p, contrast.vector(p.names))
        assert_allclose(se, delta.std(ddof=1) / np.sqrt(len(delta)))
    assert_allclose(stats["by_campaign"], by_campaign)
    assert_allclose(stats["estimate"], np.mean(by_campaign))
    assert_allclose(
        [stats["low"], stats["high"]],
        np.quantile((means[:, 0] - means[:, 1]) * 1e4, [0.025, 0.975]),
    )


@pytest.mark.parametrize("duration", [0, -1, 7, 25])
def test_inexact_block_rejected(duration):
    with pytest.raises(ValueError):
        block_draws(duration, reps=2)


def test_large_count_variance_avoids_int32_product():
    p, scores, _ = sample(922)
    factor = 121
    expanded = type(p)(
        p.names,
        p.counts.astype(np.int32) * factor,
        p.rewards * factor,
        p.stats * factor,
        p.gram * factor,
    )
    rows = np.repeat(scores[:, 0] - scores[:, 1], factor)
    expected = np.std(rows, ddof=1) / np.sqrt(len(rows))
    with np.errstate(over="raise"):
        assert_allclose(iid_se(expanded, np.array([1.0, -1.0])), expected)
