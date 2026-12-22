"""Kernel model (golden/kernel_model.py) against the float64 reference."""

import math

import numpy as np
import pytest

from golden import kernel_model as km
from golden.md import fcc_lattice
from golden.reference import brute_force_forces


def force_error(F, F_ref):
    rms = np.sqrt(np.mean(np.sum(F_ref**2, axis=1)))
    return np.max(np.abs(F - F_ref)) / rms


@pytest.fixture(scope="module")
def fcc500():
    rng = np.random.default_rng(20)
    pos, L = fcc_lattice(5, 0.8)
    return pos + rng.uniform(-0.1, 0.1, pos.shape), L


def test_matches_float64_reference(fcc500):
    pos, L = fcc500
    F_ref, pe_ref = brute_force_forces(pos, L, 2.5)
    r = km.kernel_forces(pos, L, 2.5)
    assert r.out.dtype == np.float32
    assert force_error(r.F, F_ref) < 1e-4
    assert abs(r.pe.sum() - pe_ref.sum()) / abs(pe_ref.sum()) < 1e-5
    np.testing.assert_allclose(r.pe, pe_ref, atol=1e-4)


def test_matches_reference_sparse_many_cells():
    rng = np.random.default_rng(21)
    L = 24.0  # nc = 8, mostly empty cells
    pos = rng.uniform(0, L, (120, 3))
    d = pos[:, None] - pos[None]
    d -= L * np.round(d / L)
    r = np.linalg.norm(d, axis=-1) + np.eye(len(pos)) * 99
    pos = pos[np.min(r, axis=1) > 0.9]  # drop atoms in very close pairs (both partners)
    F_ref, _ = brute_force_forces(pos, L, 2.5)
    res = km.kernel_forces(pos, L, 2.5)
    assert res.cl.nc == 8
    assert force_error(res.F, F_ref) < 1e-4


def test_kernel_params():
    L, rc = 8.55, 2.5
    p = km.kernel_params(L, rc, 1.0, 1.0)
    for key in ("scale", "rc2", "sigma2", "eps", "ecut"):
        assert isinstance(p[key], np.float32)
    assert p["thr"] == math.ceil((rc / L * 2**17 + math.sqrt(3)) ** 2)
    assert p["thr"] < 2**32
    # The worst case, L = 3 rc, still fits the uint32 register.
    assert km.kernel_params(3 * rc, rc)["thr"] < 2**32
    assert p["ecut"] == np.float32(4 * (2.5**-12 - 2.5**-6))


def test_quantization_clamp_and_range():
    L = 8.0
    x = np.array([0.0, np.nextafter(L, 0), L, -1e-300, -0.5, 3 * L + 0.25])
    q = km.quantize_positions(x, L)
    assert q.dtype == np.uint32
    assert q[0] == 0 and q[2] == 0  # x = L is the same point as 0
    assert q[1] == 2**32 - 1  # clamped, not wrapped to 0
    # A tiny negative x has frac(x/L) == 1.0 after rounding: clamped as well.
    assert q[3] == 2**32 - 1
    assert q[4] == np.uint32(0.9375 * 2**32)  # -0.5 wraps to 7.5 = 15/16 of the box
    assert q[5] == np.uint32(2**27)  # 0.25 / 8 = 1/32 of the box


def test_wraparound_is_minimum_image():
    L = 8.0
    xi, xj = 0.1, L - 0.1  # true minimum-image separation x_i - x_j = +0.2
    qi, qj = km.quantize_positions(np.array([xi, xj]), L)
    p = km.kernel_params(L, 2.5)
    dq = km.min_image_dq(qi, qj)
    assert float(dq) * float(p["scale"]) == pytest.approx(0.2, abs=1e-8)
    assert float(km.min_image_dq(qj, qi)) * float(p["scale"]) == pytest.approx(-0.2, abs=1e-8)
    # Ordinary (non-wrapping) separation still works.
    q = km.quantize_positions(np.array([5.0, 3.0]), L)
    assert float(km.min_image_dq(q[0], q[1])) * float(p["scale"]) == pytest.approx(2.0, abs=1e-8)


def test_boundary_pair_force():
    L = 8.0
    pos = np.array([[0.4, 0.3, 0.2], [L - 0.5, L - 0.4, L - 0.3]])
    F_ref, pe_ref = brute_force_forces(pos, L, 2.5)
    r = km.kernel_forces(pos, L, 2.5)
    np.testing.assert_allclose(r.F, F_ref, rtol=1e-5)
    np.testing.assert_allclose(r.pe, pe_ref, rtol=1e-5)
    assert np.all(r.stats["exact_passes"] == 1)


@pytest.mark.parametrize("L", [7.5, 8.55, 17.1, 40.0])
def test_coarse_filter_never_rejects_a_true_neighbor(L):
    rc = 2.5
    p = km.kernel_params(L, rc)
    rng = np.random.default_rng(int(L * 100))
    m = 200_000
    # Half uniform inside rc, half in a thin shell around it, all directions.
    direction = rng.normal(size=(m, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    radius = np.concatenate([rng.uniform(0, rc, m // 2), rc + rng.uniform(-1e-3, 1e-3, m - m // 2)])
    # Diagonal directions, where the sqrt(3) margin is tightest.
    direction[:1000] = np.sign(rng.normal(size=(1000, 3))) / math.sqrt(3)
    d = direction * radius[:, None]

    qi = rng.integers(0, 2**32, size=(m, 3), dtype=np.uint64).astype(np.uint32)
    dq_wanted = np.round(d / L * 2**32).astype(np.int64)
    qj = ((qi.astype(np.int64) - dq_wanted) % 2**32).astype(np.uint32)
    dq = [km.min_image_dq(qi[:, a], qj[:, a]) for a in range(3)]

    passed = km.coarse_filter(*dq, p["thr"])
    _, _, _, _, valid_f32 = km.force_calc(*dq, p)  # the exact float32 check
    r64 = np.sqrt(sum(dq[a].astype(np.float64) ** 2 for a in range(3))) * (L / 2**32)

    assert not np.any(valid_f32 & ~passed), "filter rejected a pair force_calc would accept"
    assert not np.any((r64 < rc) & ~passed), "filter rejected a pair inside rc"
    # and it is not trivially passing everything
    assert np.any(~passed)


def test_invalid_pairs_contribute_exact_zero():
    p = km.kernel_params(10.0, 2.5)
    dq = np.array([int(3.0 / float(p["scale"]))], dtype=np.int32)  # r = 3 > rc
    z = np.zeros(1, dtype=np.int32)
    fx, fy, fz, pe, valid = km.force_calc(dq, z, z, p)
    assert not valid[0]
    assert fx[0] == 0 and fy[0] == 0 and fz[0] == 0 and pe[0] == 0


def test_float32_math_stays_float32():
    p = km.kernel_params(10.0, 2.5)
    dq = np.array([int(1.1 / float(p["scale"]))], dtype=np.int32)
    z = np.zeros(1, dtype=np.int32)
    for arr in km.force_calc(dq, z, z, p)[:4]:
        assert arr.dtype == np.float32


def test_accumulation_order_independence(fcc500):
    pos, L = fcc500
    r = km.kernel_forces(pos, L, 2.5)
    i_idx, j_idx, _ = km.candidate_pairs(r.posq[:, 3], r.cl.cell_start, r.cl.nc)
    dq = [km.min_image_dq(r.posq[i_idx, a], r.posq[j_idx, a]) for a in range(3)]
    fx, fy, fz, pe, _ = km.force_calc(*dq, r.params)

    n = len(r.out)
    a = km.accumulate(i_idx, n, fx, fy, fz, pe)
    perm = np.random.default_rng(22).permutation(len(i_idx))
    b = km.accumulate(i_idx[perm], n, fx[perm], fy[perm], fz[perm], pe[perm])
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))  # bit-identical
    # ...and equal to the full kernel (filter only removes zero contributions).
    assert np.array_equal(a.view(np.uint32), r.out.view(np.uint32))


def test_stats_are_consistent(fcc500):
    pos, L = fcc500
    s = km.kernel_forces(pos, L, 2.5).stats
    n = len(pos)
    assert s["cell_sizes"].shape == (n, 27)
    assert np.array_equal(s["candidates"], s["cell_sizes"].sum(axis=1) - 1)
    assert np.all(s["exact_passes"] <= s["filter_passes"])
    assert np.all(s["filter_passes"] <= s["candidates"])
