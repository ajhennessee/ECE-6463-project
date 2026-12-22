"""Generate the test vectors vectors/<case>/ (format: golden/vectors.py).

    uv run python scripts/gen_vectors.py [case ...] [--out DIR]

Cases, all with rc = 2.5, eps = sigma = 1 and fixed seeds:
    fcc500     jittered fcc lattice, rho = 0.8, nc = 3
    liquid500  fcc500 melted and equilibrated at T ~ 1.0
    fcc4000    jittered fcc lattice, rho = 0.8, nc = 6
    dilute     256 random atoms, nc = 8, most cells empty
    boundary2  2 atoms interacting only through the box corner
"""

import argparse
import functools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from golden.kernel_model import kernel_forces  # noqa: E402
from golden.md import fcc_lattice, maxwell_boltzmann, temperature, velocity_verlet  # noqa: E402
from golden.reference import brute_force_forces, minimum_image  # noqa: E402
from golden.vectors import write_vectors  # noqa: E402

RC = 2.5
CASES = ["fcc500", "liquid500", "fcc4000", "dilute", "boundary2"]


def jittered_fcc(m, rho, seed, jitter=0.1):
    """fcc lattice with every coordinate displaced uniformly in [-jitter, jitter]."""
    rng = np.random.default_rng(seed)
    pos, L = fcc_lattice(m, rho)
    return pos + rng.uniform(-jitter, jitter, pos.shape), L


@functools.lru_cache(maxsize=None)
def equilibrated_liquid(seed=2, dt=0.005, hot_steps=200, cool_steps=200):
    """Melt fcc500 at T = 1.5, then equilibrate at T = 1.0. Returns (pos, vel, L)."""
    pos, L = jittered_fcc(5, 0.8, seed=seed)
    rng = np.random.default_rng(seed)
    vel = maxwell_boltzmann(len(pos), 1.5, rng)

    def forces(p):
        return brute_force_forces(p, L, RC)

    run = velocity_verlet(pos, vel, L, forces, dt, hot_steps, thermostat_T=1.5)
    run = velocity_verlet(run.pos, run.vel, L, forces, dt, cool_steps, thermostat_T=1.0)
    return run.pos, run.vel, L


def random_nonoverlapping(n, L, min_dist, seed):
    """Random positions with no pair closer than min_dist."""
    rng = np.random.default_rng(seed)
    pos = np.empty((0, 3))
    while len(pos) < n:
        trial = rng.uniform(0.0, L, 3)
        if len(pos) == 0 or np.min(np.linalg.norm(minimum_image(pos - trial, L), axis=1)) >= min_dist:
            pos = np.vstack([pos, trial])
    return pos


def make_case(name):
    """Return dict(pos, L, rc, eps, sigma, vel); vel is None for the static cases."""
    vel = None
    if name == "fcc500":
        pos, L = jittered_fcc(5, 0.8, seed=1)
    elif name == "liquid500":
        pos, vel, L = equilibrated_liquid()
    elif name == "fcc4000":
        pos, L = jittered_fcc(10, 0.8, seed=3)
    elif name == "dilute":
        L = 30.0
        pos = random_nonoverlapping(256, L, 0.9, seed=4)
    elif name == "boundary2":
        L = 8.0
        # d = (0.9, 0.7, 0.5) through the corner.
        pos = np.array([[0.4, 0.3, 0.2], [L - 0.5, L - 0.4, L - 0.3]])
    else:
        raise ValueError(f"unknown case {name!r}; choose from {CASES}")
    return {"pos": pos, "L": float(L), "rc": RC, "eps": 1.0, "sigma": 1.0, "vel": vel}


def generate(name, out_dir):
    """Write vectors/<name>/ and print a summary line."""
    c = make_case(name)
    r = kernel_forces(c["pos"], c["L"], c["rc"], c["eps"], c["sigma"])
    F_ref, pe_ref = brute_force_forces(c["pos"], c["L"], c["rc"], c["eps"], c["sigma"])

    order = r.cl.order
    ref_sorted = np.column_stack([F_ref[order], pe_ref[order]])  # float64 (N, 4)
    params = dict(r.params, n=len(order), nc=r.cl.nc)
    write_vectors(Path(out_dir) / name, params, r.posq, r.cl.cell_start, order, r.out, ref_sorted)

    rms = np.sqrt(np.mean(np.sum(F_ref**2, axis=1)))
    err = np.max(np.abs(r.F - F_ref)) / rms
    print(
        f"{name:10s} N={len(order):5d} L={c['L']:7.3f} nc={r.cl.nc} "
        f"rms|F|={rms:9.4f} max|dF|/rms|F|={err:.2e} "
        f"PE/atom={pe_ref.sum() / len(order):8.4f}"
        + (f" T={temperature(c['vel']):.3f}" if c["vel"] is not None else "")
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="*", default=CASES, help="cases to generate (default: all)")
    ap.add_argument("--out", default=str(ROOT / "vectors"), help="output root directory")
    args = ap.parse_args()
    for name in args.cases:
        generate(name, args.out)


if __name__ == "__main__":
    main()
