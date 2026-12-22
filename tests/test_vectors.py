"""Test-vector files round trip (golden/vectors.py)."""

import numpy as np

from golden.kernel_model import kernel_forces
from golden.md import fcc_lattice
from golden.reference import brute_force_forces
from golden.vectors import PARAM_KEYS, read_vectors, write_vectors


def test_round_trip(tmp_path):
    rng = np.random.default_rng(30)
    pos, L = fcc_lattice(5, 0.8)
    pos += rng.uniform(-0.1, 0.1, pos.shape)
    r = kernel_forces(pos, L, 2.5)
    F, pe = brute_force_forces(pos, L, 2.5)
    order = r.cl.order
    ref = np.column_stack([F[order], pe[order]])
    params = dict(r.params, n=len(pos), nc=r.cl.nc)

    write_vectors(tmp_path / "case", params, r.posq, r.cl.cell_start, order, r.out, ref)
    v = read_vectors(tmp_path / "case")

    keys = [line.split()[0] for line in (tmp_path / "case" / "params.txt").read_text().splitlines()]
    assert keys == PARAM_KEYS
    assert v["n"] == 500 and v["nc"] == 3 and v["thr"] == r.params["thr"]
    assert v["L"] == L and v["rc"] == 2.5
    for key in ("scale", "rc2", "sigma2", "eps", "ecut"):
        assert v[key] == r.params[key] and v[key].dtype == np.float32  # exact float32 bits

    assert np.array_equal(v["posq"], r.posq) and v["posq"].dtype == np.uint32
    assert np.array_equal(v["cell_start"], r.cl.cell_start)
    assert np.array_equal(v["order"], order)
    assert np.array_equal(v["model_force"].view(np.uint32), r.out.view(np.uint32))
    assert np.array_equal(v["ref_force"], ref) and v["ref_force"].dtype == np.float64

    # Raw little-endian, no header: file sizes are exactly N * row bytes.
    assert (tmp_path / "case" / "posq.bin").stat().st_size == 500 * 16
    assert (tmp_path / "case" / "ref_force.bin").stat().st_size == 500 * 32
