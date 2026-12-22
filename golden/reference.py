"""Float64 reference forces and per-atom potential energy, built on golden/lj.py.

    F_i  = sum_j lj_force(d_ij)
    PE_i = 1/2 sum_j [V(r_ij) - V(rc)]        over j != i with r_ij < rc

brute_force_forces (all pairs) is the ground truth; cell_list_forces is the O(N)
version. Both return (F, pe) in original atom order.
"""

import numpy as np

from golden.cells import build_cell_list, neighbor_offsets
from golden.lj import lj_force, lj_potential


def minimum_image(d, L):
    """Separation to the nearest periodic image."""
    return d - L * np.round(d / L)


def potential_at_cutoff(rc, epsilon=1.0, sigma=1.0):
    """V(rc), subtracted so the potential is zero at the cutoff."""
    return float(lj_potential(np.array([rc, 0.0, 0.0]), epsilon, sigma))


def _pair_terms(d, mask, rc, epsilon, sigma, shift):
    """Forces and pair energies for separations d; entries outside mask are zero."""
    f = np.zeros(d.shape, dtype=np.float64)
    e = np.zeros(d.shape[:-1], dtype=np.float64)
    if np.any(mask):
        d_in = d[mask]
        f[mask] = lj_force(d_in, epsilon, sigma)
        e[mask] = lj_potential(d_in, epsilon, sigma)
        if shift:
            e[mask] -= potential_at_cutoff(rc, epsilon, sigma)
    return f, e


def brute_force_forces(pos, L, rc, epsilon=1.0, sigma=1.0, shift=True, chunk=256):
    """All-pairs forces, chunk rows at a time to bound memory. Needs rc < L/2."""
    if not rc < L / 2:
        raise ValueError(f"minimum image needs rc < L/2 (rc={rc}, L={L})")
    pos = np.asarray(pos, dtype=np.float64)
    n = len(pos)
    F = np.zeros((n, 3))
    pe = np.zeros(n)
    rc2 = rc * rc
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        d = minimum_image(pos[start:stop, None, :] - pos[None, :, :], L)
        r2 = np.sum(d * d, axis=-1)
        mask = r2 < rc2
        rows = np.arange(stop - start)
        mask[rows, rows + start] = False  # no self pairs
        f, e = _pair_terms(d, mask, rc, epsilon, sigma, shift)
        F[start:stop] = f.sum(axis=1)
        pe[start:stop] = 0.5 * e.sum(axis=1)
    return F, pe


def cell_list_forces(pos, L, rc, epsilon=1.0, sigma=1.0, shift=True):
    """Same result as brute_force_forces, using the 27 neighbor cells."""
    cl = build_cell_list(pos, L, rc)
    nc, cs, p = cl.nc, cl.cell_start, cl.pos_sorted
    n = len(p)
    F_sorted = np.zeros((n, 3))
    pe_sorted = np.zeros(n)
    offsets = neighbor_offsets()
    rc2 = rc * rc

    for cz in range(nc):
        for cy in range(nc):
            for cx in range(nc):
                c = cx + nc * (cy + nc * cz)
                home = np.arange(cs[c], cs[c + 1])
                if len(home) == 0:
                    continue
                nbr_cells = [
                    ((cx + ox) % nc) + nc * (((cy + oy) % nc) + nc * ((cz + oz) % nc))
                    for ox, oy, oz in offsets
                ]
                nbrs = np.concatenate([np.arange(cs[k], cs[k + 1]) for k in nbr_cells])

                d = minimum_image(p[home, None, :] - p[None, nbrs, :], L)
                r2 = np.sum(d * d, axis=-1)
                mask = (r2 < rc2) & (home[:, None] != nbrs[None, :])
                f, e = _pair_terms(d, mask, rc, epsilon, sigma, shift)
                F_sorted[home] = f.sum(axis=1)
                pe_sorted[home] = 0.5 * e.sum(axis=1)

    F = np.empty_like(F_sorted)
    pe = np.empty_like(pe_sorted)
    F[cl.order] = F_sorted
    pe[cl.order] = pe_sorted
    return F, pe
