import pytest
import torch

from model.tuneable.rounding import softround, softround_overfit_penalty

TS = [0.05, 0.3, 1.0]
# both functions build their T constants with torch.tensor(...) in float32, so exact identities hold to ~1e-7
TOL = 1e-6


def ds_dx(x: torch.Tensor, T: float) -> torch.Tensor:
    """True derivative of softround by autograd."""
    x = x.clone().requires_grad_()
    (d,) = torch.autograd.grad(softround(x, T).sum(), x)
    return d


@pytest.mark.parametrize("T", TS)
def test_softround_fixes_integers_and_half_integers(T):
    n = torch.arange(-3, 4, dtype=torch.float64)
    torch.testing.assert_close(softround(n, T), n, atol=TOL, rtol=0)
    torch.testing.assert_close(softround(n + 0.5, T), n + 0.5, atol=TOL, rtol=0)


@pytest.mark.parametrize("T", TS)
def test_softround_is_increasing_and_continuous(T):
    x = torch.linspace(-2.0, 2.0, 4001, dtype=torch.float64)
    steps = softround(x, T).diff()
    assert (steps > 0).all()
    assert steps.max() < 10.0 * (x[1] - x[0])  # no jump at the integers; ds/dx <= 10 for T >= 0.05


def test_softround_approaches_round_at_small_T():
    x = torch.linspace(-2.0, 2.0, 4001, dtype=torch.float64)
    x = x[(x - torch.round(x)).abs() < 0.45]  # drop points within 0.05 of a half-integer, where rounding switches
    assert (softround(x, 0.01) - torch.round(x)).abs().max() < 1e-3


@pytest.mark.parametrize("T", TS)
def test_penalty_equals_true_derivative_at_half_integers(T):
    x = torch.arange(-3, 4, dtype=torch.float64) + 0.5
    torch.testing.assert_close(softround_overfit_penalty(x, T), ds_dx(x, T), atol=0, rtol=TOL)


@pytest.mark.parametrize("T", TS)
def test_penalty_is_at_least_true_derivative(T):
    x = torch.linspace(-2.0, 2.0, 4001, dtype=torch.float64)  # |sin(pi d)| / pi <= |d|, so sech^2 is larger
    assert (softround_overfit_penalty(x, T) >= ds_dx(x, T) * (1 - TOL)).all()


@pytest.mark.parametrize("T", TS)
def test_penalty_gradient_is_smooth_at_integers(T):
    h = 1e-4
    n = torch.arange(-2, 3, dtype=torch.float64)
    left, right = (ds_dx(n, T) - ds_dx(n - h, T)) / h, (ds_dx(n + h, T) - ds_dx(n, T)) / h  # one-sided slopes of ds/dx
    assert (left < 0).all() and (right > 0).all()  # ds/dx has a kink at the integers
    x = n.clone().requires_grad_()
    (g,) = torch.autograd.grad(softround_overfit_penalty(x, T).sum(), x)
    torch.testing.assert_close(g, torch.zeros_like(g), atol=1e-9, rtol=0)  # smooth minimum, slope 0


@pytest.mark.parametrize("T", TS)
def test_penalty_is_periodic_and_finite(T):
    x = torch.linspace(-300.0, 300.0, 6001, dtype=torch.float64)
    p = softround_overfit_penalty(x, T)
    assert torch.isfinite(p).all()
    torch.testing.assert_close(softround_overfit_penalty(x + 1, T), p, atol=1e-9, rtol=1e-9)
