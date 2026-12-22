"""Cell list (golden/cells.py) against brute force."""

import numpy as np
import pytest

from golden.cells import (
    build_cell_list,
    choose_nc,
    counting_sort_reference,
    neighbor_offsets,
    wrap_positions,
    xyz_from_cellcode,
)
from golden.reference import minimum_image


def random_config(n=300, L=9.0, seed=0):
    rng = np.random.default_rng(seed)
    # Include unwrapped coordinates (outside [0, L)) to exercise wrapping.
    return rng.uniform(-L, 2 * L, (n, 3)), L


def test_choose_nc():
    assert choose_nc(8.55, 2.5) == 3
    assert choose_nc(17.1, 2.5) == 6
    assert choose_nc(100.0, 2.5) == 8  # capped at MAX_NC
    with pytest.raises(ValueError):
        choose_nc(7.0, 2.5)  # floor(2.8) = 2 < 3


def test_wrap_positions_in_box():
    pos, L = random_config()
    w = wrap_positions(pos, L)
    assert np.all(w >= 0) and np.all(w <= L)
    np.testing.assert_allclose(minimum_image(w - pos, L), 0.0, atol=1e-12)


def test_neighbor_offsets_order():
    off = neighbor_offsets()
    assert off.shape == (27, 3)
    assert tuple(off[0]) == (-1, -1, -1)
    assert tuple(off[13]) == (0, 0, 0)
    assert tuple(off[1]) == (0, -1, -1)  # x varies fastest
    assert len({tuple(o) for o in off}) == 27


def test_cell_start_invariants_and_permutation():
    pos, L = random_config()
    cl = build_cell_list(pos, L, 2.5)
    n, ncell = len(pos), cl.nc**3
    cs = cl.cell_start
    assert len(cs) == ncell + 1 and cs[0] == 0 and cs[-1] == n
    assert np.all(np.diff(cs) >= 0)
    # order is a permutation of 0..N-1
    assert np.array_equal(np.sort(cl.order), np.arange(n))
    # every atom sits inside the slot range of its own cell
    for c in range(ncell):
        assert np.all(cl.cell_index[cs[c]:cs[c + 1]] == c)
    # cellcode decodes to the same cell coordinates
    assert np.array_equal(xyz_from_cellcode(cl.cellcode), cl.cell_xyz)
    # sorted positions really are the (wrapped) original positions
    np.testing.assert_allclose(cl.pos_sorted, wrap_positions(pos, cl.L)[cl.order])


def test_sort_is_stable_and_matches_counting_sort():
    pos, L = random_config()
    cl = build_cell_list(pos, L, 2.5)
    # Stable: within each cell the original ids are increasing.
    for c in range(cl.nc**3):
        ids = cl.order[cl.cell_start[c]:cl.cell_start[c + 1]]
        assert np.all(np.diff(ids) > 0)
    # Identical to the explicit counting sort.
    cell_index_orig = np.empty_like(cl.cell_index)
    cell_index_orig[cl.order] = cl.cell_index
    order_ref, cs_ref = counting_sort_reference(cell_index_orig, cl.nc**3)
    assert np.array_equal(order_ref, cl.order)
    assert np.array_equal(cs_ref, cl.cell_start)


def test_cell_clamp_at_box_edge():
    L = 9.0
    pos = np.array([[np.nextafter(L, 0), 0.0, 0.0], [-1e-17, 0.0, 0.0], [0.0, 0.0, 0.0]])
    cl = build_cell_list(pos, L, 2.5)
    assert np.all(cl.cell_xyz < cl.nc) and np.all(cl.cell_xyz >= 0)


@pytest.mark.parametrize("L", [7.6, 9.0, 13.0, 25.0])
def test_27_cells_find_exactly_the_brute_force_neighbors(L):
    rc = 2.5
    pos, _ = random_config(n=250, L=L, seed=int(L * 10))
    cl = build_cell_list(pos, L, rc)
    p, cs, nc = cl.pos_sorted, cl.cell_start, cl.nc

    # Brute force neighbor sets (sorted slots).
    d = minimum_image(p[:, None, :] - p[None, :, :], L)
    r2 = np.sum(d * d, axis=-1)
    np.fill_diagonal(r2, np.inf)
    brute = [set(np.nonzero(row < rc * rc)[0]) for row in r2]

    for s in range(len(p)):
        cx, cy, cz = cl.cell_xyz[s]
        candidates = []
        for ox, oy, oz in neighbor_offsets():
            c = ((cx + ox) % nc) + nc * (((cy + oy) % nc) + nc * ((cz + oz) % nc))
            candidates.extend(range(cs[c], cs[c + 1]))
        # nc >= 3 => the 27 cells are distinct => no atom visited twice
        assert len(candidates) == len(set(candidates))
        found = {j for j in candidates if j != s and r2[s, j] < rc * rc}
        assert found == brute[s]
