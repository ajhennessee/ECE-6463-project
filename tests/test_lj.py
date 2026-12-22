"""golden/lj.py: analytic values, numerical gradient, Newton's third law."""

import numpy as np
import pytest

from golden.lj import lj_force, lj_potential

R_MIN = 2.0 ** (1.0 / 6.0)  # minimum of V(r) for sigma = 1


def test_zero_force_at_potential_minimum():
    f = lj_force(np.array([R_MIN, 0.0, 0.0]))
    np.testing.assert_allclose(f, 0.0, atol=1e-12)
    assert lj_potential(np.array([R_MIN, 0.0, 0.0])) == pytest.approx(-1.0)


def test_repulsive_inside_minimum_even_though_potential_negative():
    # V < 0 here, but r is still inside the minimum.
    d = np.array([1.05, 0.0, 0.0])
    assert lj_potential(d) < 0
    assert lj_force(d)[0] > 0


def test_attractive_beyond_minimum():
    d = np.array([1.5, 0.0, 0.0])
    assert lj_force(d)[0] < 0


@pytest.mark.parametrize("eps,sigma", [(1.0, 1.0), (0.7, 1.3)])
def test_force_is_minus_gradient(eps, sigma):
    rng = np.random.default_rng(0)
    h = 1e-6
    for _ in range(20):
        d = rng.uniform(-2.0, 2.0, 3)
        d *= rng.uniform(0.9, 2.5) * sigma / np.linalg.norm(d)
        grad = np.empty(3)
        for a in range(3):
            e = np.zeros(3)
            e[a] = h
            grad[a] = (lj_potential(d + e, eps, sigma) - lj_potential(d - e, eps, sigma)) / (2 * h)
        np.testing.assert_allclose(lj_force(d, eps, sigma), -grad, rtol=1e-6, atol=1e-6)


def test_newtons_third_law():
    rng = np.random.default_rng(1)
    d = rng.uniform(-2.0, 2.0, (50, 3))
    np.testing.assert_allclose(lj_force(d), -lj_force(-d), rtol=0, atol=0)


def test_hand_computed_case():
    # d = (1, 1, 0): r^2 = 2, (s/r)^6 = 1/8, (s/r)^12 = 1/64
    # V = 4 (1/64 - 1/8) = -0.4375
    # F = 24 (2/64 - 1/8) / 2 * d = -1.125 * d
    d = np.array([1.0, 1.0, 0.0])
    assert lj_potential(d) == pytest.approx(-0.4375, abs=1e-15)
    np.testing.assert_allclose(lj_force(d), [-1.125, -1.125, 0.0], atol=1e-15)


def test_vectorized_shapes():
    d = np.random.default_rng(2).uniform(1.0, 2.0, (4, 5, 3))
    assert lj_potential(d).shape == (4, 5)
    assert lj_force(d).shape == (4, 5, 3)
    # Vectorized result equals the per-pair result.
    np.testing.assert_allclose(lj_force(d)[2, 3], lj_force(d[2, 3]))
    assert lj_potential(np.array([1.0, 1.0, 0.0])).shape == ()
