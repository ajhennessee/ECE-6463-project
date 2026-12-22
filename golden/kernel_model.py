"""Bit-accurate Python model of the HLS kernel. C simulation must match it bit for bit.

Every float constant is wrapped in np.float32, because a bare Python float could
promote the math to float64. Pair forces act on atom i, with d = r_i - r_j.
Arrays are in cell-sorted order: slot s holds original atom order[s].

    cell_fetch + cand_gen -> candidate_jobs, candidate_pairs
    filter_bank           -> coarse_filter
    force_calc            -> force_calc, lj_float32
    accumulate            -> accumulate

Cycle counts are estimated in golden/perf_model.py from the returned statistics.
"""

import math
from collections import namedtuple

import numpy as np

from golden.cells import build_cell_list, neighbor_offsets, xyz_from_cellcode

# Same values as hls/lj_kernel.h.
FILTER_SHIFT = 15
ACC_FRAC_BITS = 24

F32 = np.float32


# ---- Control-register values ----
def kernel_params(L, rc, eps=1.0, sigma=1.0, filter_shift=FILTER_SHIFT):
    """Register values for box L and cutoff rc, rounded to float32 once, here.

    thr is the coarse-filter threshold ceil((rc/L * 2**(32-shift) + sqrt(3))**2).
    L, rc and filter_shift are included for convenience; they are not registers."""
    # Cutoff in filter units of L / 2**(32 - filter_shift).
    rc_in_u = rc / L * 2.0 ** (32 - filter_shift)
    thr = int(math.ceil((rc_in_u + math.sqrt(3.0)) ** 2))
    x = (sigma * sigma) / (rc * rc)  # (sigma/rc)^2
    return {
        "scale": F32(L / 2.0**32),
        "rc2": F32(rc * rc),
        "thr": thr,
        "sigma2": F32(sigma * sigma),
        "eps": F32(eps),
        "ecut": F32(4.0 * eps * (x**6 - x**3)),
        "L": float(L),
        "rc": float(rc),
        "filter_shift": filter_shift,
    }


# ---- fixed-point positions ----
def quantize_positions(pos, L):
    """Fraction of the box as uint32: floor(frac(x / L) * 2**32).

    The clamp handles frac == 1.0, which float64 rounding can produce."""
    f = np.asarray(pos, dtype=np.float64) / L
    f = f - np.floor(f)
    q = np.floor(f * 2.0**32)
    q = np.minimum(q, 2.0**32 - 1)
    return q.astype(np.uint32)


def make_posq(cl):
    """The posq buffer: uint32 (N, 4) = (xq, yq, zq, cellcode), sorted order."""
    posq = np.empty((len(cl.order), 4), dtype=np.uint32)
    posq[:, :3] = quantize_positions(cl.pos_sorted, cl.L)
    posq[:, 3] = cl.cellcode
    return posq


def min_image_dq(qi, qj):
    """Wrapping int32(qi - qj): the minimum-image separation in units of L / 2**32."""
    with np.errstate(over="ignore"):
        diff = np.subtract(np.asarray(qi, dtype=np.uint32), np.asarray(qj, dtype=np.uint32))
    return np.asarray(diff, dtype=np.uint32).view(np.int32)


# ---- cell_fetch + cand_gen ----
def candidate_jobs(cellcode, cell_start, nc):
    """The 27 jobs per home atom: (begin, size), each int64 (N, 27).

    size includes atom i itself in its home cell; cand_gen masks that lane."""
    cs = np.asarray(cell_start, dtype=np.int64)
    xyz = xyz_from_cellcode(cellcode)  # (N, 3)
    begin = np.empty((len(xyz), 27), dtype=np.int64)
    size = np.empty((len(xyz), 27), dtype=np.int64)
    for k, (ox, oy, oz) in enumerate(neighbor_offsets()):
        c = ((xyz[:, 0] + ox) % nc) + nc * (((xyz[:, 1] + oy) % nc) + nc * ((xyz[:, 2] + oz) % nc))
        begin[:, k] = cs[c]
        size[:, k] = cs[c + 1] - cs[c]
    return begin, size


def candidate_pairs(cellcode, cell_start, nc):
    """All candidate pairs (i_idx, j_idx) without self pairs, plus the job sizes."""
    begin, size = candidate_jobs(cellcode, cell_start, nc)
    n = len(begin)
    counts = size.ravel()  # candidates per job, jobs in (i, k) order
    total = int(counts.sum())
    # Job of each candidate, and its position within the job.
    job_of = np.repeat(np.arange(n * 27), counts)
    job_first = np.cumsum(counts) - counts
    pos_in_job = np.arange(total) - job_first[job_of]
    i_idx = job_of // 27
    j_idx = begin.ravel()[job_of] + pos_in_job
    keep = j_idx != i_idx  # cand_gen marks the self lane invalid
    return i_idx[keep], j_idx[keep], size


# ---- filter_bank ----
def coarse_filter(dqx, dqy, dqz, thr, filter_shift=FILTER_SHIFT):
    """Integer distance test: True = the pair goes on to force_calc.

    The sqrt(3) margin in thr covers the truncation, so no true neighbor is lost."""
    r2s = np.zeros(np.shape(dqx), dtype=np.int64)
    for dq in (dqx, dqy, dqz):
        ds = (np.asarray(dq, dtype=np.int32) >> filter_shift).astype(np.int64)
        r2s += ds * ds
    return r2s <= thr


# ---- force_calc ----
def lj_float32(dx, dy, dz, rc2, sigma2, eps, ecut):
    """LJ force and shifted energy in float32, in the kernel's operation order.

    Returns (fx, fy, fz, pe, valid); pairs with r2 >= rc2 give exactly zero."""
    dx, dy, dz = (np.asarray(a, dtype=np.float32) for a in (dx, dy, dz))
    rc2, sigma2, eps, ecut = F32(rc2), F32(sigma2), F32(eps), F32(ecut)

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        r2 = (dx * dx + dy * dy) + dz * dz
        valid = r2 < rc2
        inv_r2 = F32(1.0) / r2
        s = sigma2 * inv_r2
        sr6 = (s * s) * s
        sr12 = sr6 * sr6
        c24 = F32(24.0) * eps
        c4 = F32(4.0) * eps
        coef = (c24 * ((F32(2.0) * sr12) - sr6)) * inv_r2
        fx = coef * dx
        fy = coef * dy
        fz = coef * dz
        pe = (c4 * (sr12 - sr6)) - ecut

    zero = F32(0.0)
    fx = np.where(valid, fx, zero)
    fy = np.where(valid, fy, zero)
    fz = np.where(valid, fz, zero)
    pe = np.where(valid, pe, zero)
    return fx, fy, fz, pe, valid


def force_calc(dqx, dqy, dqz, params):
    """Convert int32 separations to float32 and apply lj_float32."""
    scale = F32(params["scale"])
    dx = np.asarray(dqx, dtype=np.int32).astype(np.float32) * scale
    dy = np.asarray(dqy, dtype=np.int32).astype(np.float32) * scale
    dz = np.asarray(dqz, dtype=np.int32).astype(np.float32) * scale
    return lj_float32(dx, dy, dz, params["rc2"], params["sigma2"], params["eps"], params["ecut"])


# ---- accumulate ----
def to_fixed(v, frac_bits=ACC_FRAC_BITS):
    """int64(trunc(v * 2**frac_bits)); the scaling itself is exact."""
    scaled = np.asarray(v, dtype=np.float32) * F32(2.0**frac_bits)
    return scaled.astype(np.int64)


def accumulate(i_idx, n, fx, fy, fz, pe, frac_bits=ACC_FRAC_BITS):
    """Per-atom int64 sums, returned as float32 (n, 4) = (Fx, Fy, Fz, PE).

    The extra factor 1/2 on PE shares each pair energy between its two atoms."""
    acc = np.zeros((n, 4), dtype=np.int64)
    contrib = np.stack([to_fixed(a, frac_bits) for a in (fx, fy, fz, pe)], axis=1)
    np.add.at(acc, np.asarray(i_idx), contrib)

    out = np.empty((n, 4), dtype=np.float32)
    out[:, :3] = acc[:, :3].astype(np.float32) * F32(2.0**-frac_bits)
    out[:, 3] = acc[:, 3].astype(np.float32) * F32(2.0 ** -(frac_bits + 1))
    return out


# ---- Whole kernel ----
def run_kernel(posq, cell_start, nc, params, acc_frac_bits=ACC_FRAC_BITS):
    """One kernel call on the exact DDR inputs. Returns (out, stats).

    out:   float32 (N, 4), the contents of the force buffer.
    stats: per-atom counts for the cycle model: cell_sizes (N, 27), candidates,
           filter_passes (tokens into merge) and exact_passes (true neighbors)."""
    posq = np.asarray(posq, dtype=np.uint32)
    n = len(posq)
    filter_shift = params.get("filter_shift", FILTER_SHIFT)

    i_idx, j_idx, cell_sizes = candidate_pairs(posq[:, 3], cell_start, nc)

    dq = [min_image_dq(posq[i_idx, a], posq[j_idx, a]) for a in range(3)]
    passed = coarse_filter(dq[0], dq[1], dq[2], params["thr"], filter_shift)

    i_pass = i_idx[passed]
    fx, fy, fz, pe, valid = force_calc(dq[0][passed], dq[1][passed], dq[2][passed], params)

    out = accumulate(i_pass, n, fx, fy, fz, pe, acc_frac_bits)

    stats = {
        "cell_sizes": cell_sizes,
        "candidates": np.bincount(i_idx, minlength=n),
        "filter_passes": np.bincount(i_pass, minlength=n),
        "exact_passes": np.bincount(i_pass[valid], minlength=n),
    }
    return out, stats


KernelResult = namedtuple(
    "KernelResult",
    ["out", "F", "pe", "cl", "posq", "params", "stats"],
)


def kernel_forces(
    pos,
    L,
    rc,
    eps=1.0,
    sigma=1.0,
    filter_shift=FILTER_SHIFT,
    acc_frac_bits=ACC_FRAC_BITS,
):
    """CPU and kernel flow for raw positions: cell list, quantize, run kernel.

    F and pe are in original atom order; out and posq are in sorted order."""
    cl = build_cell_list(pos, L, rc)
    params = kernel_params(L, rc, eps, sigma, filter_shift)
    posq = make_posq(cl)
    out, stats = run_kernel(posq, cl.cell_start, cl.nc, params, acc_frac_bits)

    F = np.empty((len(out), 3))
    pe = np.empty(len(out))
    F[cl.order] = out[:, :3]
    pe[cl.order] = out[:, 3]
    return KernelResult(out, F, pe, cl, posq, params, stats)


def make_kernel_force_fn(L, rc, eps=1.0, sigma=1.0, **kwargs):
    """Return forces(pos) -> (F, pe) for golden.md.velocity_verlet."""

    def forces(pos):
        r = kernel_forces(pos, L, rc, eps, sigma, **kwargs)
        return r.F, r.pe

    return forces


# ---- baseline for scripts/sweep_precision.py ----
def plain_float32_forces(pos, L, rc, eps=1.0, sigma=1.0):
    """Float32 positions and sums, no fixed point: the baseline of the precision study."""
    cl = build_cell_list(pos, L, rc)
    n = len(cl.order)
    p = cl.pos_sorted.astype(np.float32)
    L32 = F32(L)
    i_idx, j_idx, _ = candidate_pairs(cl.cellcode, cl.cell_start, cl.nc)

    d = p[i_idx] - p[j_idx]
    d = d - L32 * np.round(d / L32)
    x = (sigma * sigma) / (rc * rc)
    fx, fy, fz, pe, _ = lj_float32(
        d[:, 0], d[:, 1], d[:, 2], F32(rc * rc), F32(sigma * sigma), F32(eps),
        F32(4.0 * eps * (x**6 - x**3)),
    )

    acc = np.zeros((n, 4), dtype=np.float32)
    np.add.at(acc, i_idx, np.stack([fx, fy, fz, pe], axis=1))
    acc[:, 3] *= F32(0.5)

    F = np.empty((n, 3))
    pe_out = np.empty(n)
    F[cl.order] = acc[:, :3]
    pe_out[cl.order] = acc[:, 3]
    return F, pe_out
