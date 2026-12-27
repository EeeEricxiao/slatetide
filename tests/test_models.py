from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from experiments.model import Catalog, Center, logit, pooled, predict


def fixture():
    rng = np.random.default_rng(759)
    keys = np.array([[1, 1], [1, 2], [2, 1], [3, 2], [1, 0]])
    n = rng.integers(10, 1000, size=(5, 3, 6))
    n[-1] = 0
    y = rng.binomial(n, 0.01)
    counts = np.stack([n, y])
    center = Center.fit(keys, np.array([3, 2]), n.sum(axis=(1, 2)))
    return keys, counts, center


def test_centering_and_unseen_category():
    keys, counts, center = fixture()
    x = center.encode(keys)
    assert_allclose(np.average(x, axis=0, weights=counts[0].sum(axis=(1, 2))), 0, atol=1e-15)
    assert_array_equal(x[-1, 3:], 0)
    assert_array_equal(x[-1, :3], x[0, :3])
    with pytest.raises(ValueError):
        center.encode(np.array([[3, 4]]))
    with pytest.raises(ValueError):
        center.encode(keys.astype(float))


def test_pooled_estimator():
    _, counts, _ = fixture()
    raw, prior = counts.sum(axis=1), pooled(counts, 1000, None)
    q = pooled(counts, 1000, 500)
    lo = np.minimum(prior, raw[1] / raw[0])
    hi = np.maximum(prior, raw[1] / raw[0])
    assert np.all((lo <= q) & (q <= hi))
    with pytest.raises(ValueError):
        pooled(np.zeros_like(counts), 1000, 500)


def test_pseudo_totals_equal_literal_event_sum():
    training = pytest.importorskip("experiments.train")
    # Nonuniform event counts. Include unobserved pairs for each context.
    rng = np.random.default_rng(100)
    n = np.zeros((4, 3, 8), int)
    h = rng.random(n.shape)
    m = rng.random(n.shape)
    m /= m.sum(axis=-1, keepdims=True)
    y = n.copy()
    total = 0.0
    for _ in range(50):
        x, j, a = (rng.integers(k) for k in n.shape)
        r = rng.integers(2)
        n[x, j, a] += 1
        y[x, j, a] += r
        total += m[x, j] @ h[x, j] + 8 * m[x, j, a] * (r - h[x, j, a])
    psi = training.pseudo(np.stack([n, y]), h)
    assert_allclose(total, (psi * m).sum())


@pytest.mark.parametrize("rank", [0, 2, 8])
def test_training_independent_inference(rank, tmp_path):
    training = pytest.importorskip("experiments.train")
    keys, counts, center = fixture()
    x = center.encode(keys)
    q = pooled(counts, 250, 5000)
    net = training.Scorer(x.shape[1], q.shape[1], rank)
    params = net.snapshot()
    p = predict(x, logit(q), params)
    ref = net.predict(training.tensor(x), training.tensor(logit(q)))
    assert_allclose(p, ref.detach().numpy(), atol=1e-14)
    if rank:
        lin = training.Scorer(x.shape[1], q.shape[1], 0)
        model = Catalog(
            center,
            q,
            p.mean(axis=0),
            {"additive": lin.snapshot(), "neural": params, "aware": params},
        )
        path = tmp_path / "model.npz"
        model.save(path)
        loaded = Catalog.load(path).scores(keys)
        assert_allclose(loaded["pooled"][0], q)
        assert_allclose(loaded["additive"], loaded["pooled"])
        assert_allclose(loaded["neural"], p)
        assert_allclose(loaded["collapsed"][0], loaded["collapsed"][-1])
