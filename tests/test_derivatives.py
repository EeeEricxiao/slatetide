import numpy as np
import pytest
from numpy.testing import assert_allclose
from oracle import project, triples

from slatetide import solve


@pytest.mark.parametrize("n", [3, 6, 13])
@pytest.mark.parametrize("b", [0.0, 1e-5, 0.25, 3, 9, 1e6])
def test_pullback_matches_explicit_dense_projector(n, b):
    rng = np.random.default_rng(112 + n)
    x = rng.normal(size=(3, n))
    h = rng.normal(size=(3, n))
    p = solve(x, b)
    out = p.pullback(h)
    if p.mode != "interior":
        assert_allclose(out, 0)
        return
    s = triples(n)
    q = p.ratio(s) / p.slates
    support = q > p.floor / p.slates
    j = s[support]
    g = x[np.arange(3), j].sum(axis=1)
    t = h[np.arange(3), j].sum(axis=1)
    # Independent orthogonal projection via QR in full slate space.
    basis, _ = np.linalg.qr(np.column_stack([np.ones_like(g), g]))
    residual = t - basis @ (basis.T @ t)
    scale = np.linalg.norm(q[support] - q[support].mean()) / np.linalg.norm(g - g.mean())
    expected = project(residual * scale, j, n)
    assert_allclose(out, expected, atol=1e-12, rtol=1e-8)


@pytest.mark.parametrize("b", [0.05, 0.4, 2.5, 6.0, 20.0])
def test_batched_finite_differences_and_envelope(b):
    rng = np.random.default_rng(773)
    x = rng.normal(size=(3, 3, 17))
    u = rng.normal(size=x.shape)
    h = rng.normal(size=x.shape)
    p = solve(x, b)
    grad = p.pullback(h)
    assert_allclose(grad.sum(axis=-1), 0, atol=1e-12)
    assert_allclose(p.pullback(x), 0, atol=1e-12)
    assert_allclose((grad * u).sum(), (h * p.pullback(u)).sum(), atol=1e-12)
    assert np.all((grad * h).sum(axis=(-2, -1)) >= -1e-12)
    dx = 2e-6
    plus, minus = (solve(x + sign * dx * u, b) for sign in [1, -1])
    observed = ((plus.marginals - minus.marginals) * h).sum(axis=(-2, -1)) / (2 * dx)
    expected = (grad * u).sum(axis=(-2, -1))
    assert_allclose(expected, observed, atol=1e-8)
    value = (plus.objective - minus.objective) / (2 * dx)
    assert_allclose(value, (p.marginals * u).sum(axis=(-2, -1)), atol=1e-8)


def test_torch_layer():
    torch = pytest.importorskip("torch")
    from slatetide.torch import exposure

    rng = torch.Generator().manual_seed(74)
    x = torch.randn((2, 6, 3), generator=rng, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda u: exposure(u.transpose(-1, -2), budget=2), x)
    scores = x.float().transpose(-1, -2)
    p = exposure(scores, 3, floor=0.0)
    (vjp,) = torch.autograd.grad((p * scores).sum(), scores)
    torch.testing.assert_close(vjp, p)
    with pytest.raises(TypeError):
        exposure(scores.half(), 2)
    with pytest.raises(TypeError):
        exposure(scores, torch.tensor(1.0))
