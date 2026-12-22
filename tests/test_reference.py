"""Float64 reference forces (golden/reference.py)."""

import numpy as np
import pytest

from golden.lj import lj_force, lj_potential
from golden.md import fcc_lattice
from golden.reference import brute_force_forces, cell_list_forces, potential_at_cutoff


@pytest.fixture(scope="module")
def liquidish():
    """Jittered fcc, N=500, rho=0.8 (nc=3)."""
    rng = np.random.default_rng(10)
    pos, L = fcc_lattice(5, 0.8)
    return pos + rng.uniform(-0.15, 0.15, pos.shape), L


def test_cell_list_equals_brute_force(liquidish):
    pos, L = liquidish
    F1, pe1 = brute_force_forces(pos, L, 2.5)
    F2, pe2 = cell_list_forces(pos, L, 2.5)
    np.testing.assert_allclose(F2, F1, rtol=0, atol=1e-10)
    np.testing.assert_allclose(pe2, pe1, rtol=0, atol=1e-10)


def test_cell_list_equals_brute_force_many_cells():
    # Sparse random system with nc = 6: many empty cells.
    rng = np.random.default_rng(11)
    L = 15.0
    pos = rng.uniform(0, L, (200, 3))
    keep = [0]
    for k in range(1, len(pos)):  # drop atoms closer than 0.8 to keep forces sane
        d = pos[keep] - pos[k]
        d -= L * np.round(d / L)
        if np.min(np.linalg.norm(d, axis=1)) > 0.8:
            keep.append(k)
    pos = pos[keep]
    F1, pe1 = brute_force_forces(pos, L, 2.5)
    F2, pe2 = cell_list_forces(pos, L, 2.5)
    np.testing.assert_allclose(F2, F1, rtol=0, atol=1e-10)
    np.testing.assert_allclose(pe2, pe1, rtol=0, atol=1e-10)


def test_total_force_is_zero(liquidish):
    pos, L = liquidish
    F, _ = cell_list_forces(pos, L, 2.5)
    rms = np.sqrt(np.mean(np.sum(F**2, axis=1)))
    assert np.max(np.abs(F.sum(axis=0))) < 1e-10 * rms * len(pos)


def test_minimum_image_across_boundary():
    L, rc = 8.0, 2.5
    pos = np.array([[0.2, 4.0, 4.0], [L - 0.9, 4.0, 4.0]])  # true separation 1.1 through x = 0
    d = np.array([1.1, 0.0, 0.0])  # r_0 - r_1 (minimum image)
    for fn in (brute_force_forces, cell_list_forces):
        F, pe = fn(pos, L, rc)
        np.testing.assert_allclose(F[0], lj_force(d), atol=1e-12)
        np.testing.assert_allclose(F[1], -lj_force(d), atol=1e-12)
        expected_pe = 0.5 * (lj_potential(d) - potential_at_cutoff(rc))
        np.testing.assert_allclose(pe, [expected_pe, expected_pe], atol=1e-12)


def test_cutoff_and_shift():
    L, rc = 10.0, 2.5
    # Pair just inside and a pair just outside the cutoff.
    pos = np.array([[1.0, 1.0, 1.0], [1.0 + rc - 1e-9, 1.0, 1.0], [6.0, 6.0, 6.0], [6.0 + rc + 1e-9, 6.0, 6.0]])
    F, pe = brute_force_forces(pos, L, rc)
    assert abs(F[0, 0]) > 0 and np.all(F[2:] == 0)
    # The shifted pair energy goes to ~0 at the cutoff.
    np.testing.assert_allclose(pe[:2], 0.0, atol=1e-8)
