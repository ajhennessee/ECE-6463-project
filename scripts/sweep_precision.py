"""Precision study. Every error is relative to float64 forces with the same rc.

    uv run python scripts/sweep_precision.py

1. Kernel model and plain float32 against float64.
2. Error of the rc = 2.5 cutoff itself, for comparison.
3. Accumulator fraction bits.
4. Coarse-filter resolution.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gen_vectors import make_case  # noqa: E402

from golden.kernel_model import kernel_forces, plain_float32_forces  # noqa: E402
from golden.reference import brute_force_forces  # noqa: E402

CASES = ["fcc500", "liquid500", "fcc4000", "dilute"]


def errors(F, pe, F_ref, pe_ref):
    rms = np.sqrt(np.mean(np.sum(F_ref**2, axis=1)))
    f_err = np.max(np.abs(F - F_ref)) / rms
    pe_err = abs(np.sum(pe) - np.sum(pe_ref)) / abs(np.sum(pe_ref))
    return f_err, pe_err


def main():
    cases = {name: make_case(name) for name in CASES}
    refs = {
        name: brute_force_forces(c["pos"], c["L"], c["rc"], c["eps"], c["sigma"])
        for name, c in cases.items()
    }

    print("## 1. Arithmetic error vs float64 reference (same rc = 2.5)\n")
    print("| case | N | kernel_model max dF / rms F | kernel_model rel. PE err | plain float32 max dF / rms F | plain float32 rel. PE err |")
    print("|---|---|---|---|---|---|")
    for name, c in cases.items():
        F_ref, pe_ref = refs[name]
        r = kernel_forces(c["pos"], c["L"], c["rc"], c["eps"], c["sigma"])
        Fp, pep = plain_float32_forces(c["pos"], c["L"], c["rc"], c["eps"], c["sigma"])
        k_f, k_pe = errors(r.F, r.pe, F_ref, pe_ref)
        p_f, p_pe = errors(Fp, pep, F_ref, pe_ref)
        print(f"| {name} | {len(c['pos'])} | {k_f:.2e} | {k_pe:.2e} | {p_f:.2e} | {p_pe:.2e} |")
    print()

    c = cases["liquid500"]
    rc_long = c["L"] / 2 - 0.01
    print(f"## 2. Cutoff error on liquid500 (L = {c['L']:.3f}): rc = 2.5 vs rc = {rc_long:.3f}, both float64\n")
    print("| quantity | value |")
    print("|---|---|")
    F_long, pe_long = brute_force_forces(c["pos"], c["L"], rc_long)
    F_long_u, pe_long_u = brute_force_forces(c["pos"], c["L"], rc_long, shift=False)
    F_25, pe_25 = refs["liquid500"]
    _, pe_25_u = brute_force_forces(c["pos"], c["L"], 2.5, shift=False)
    f_err, pe_err = errors(F_25, pe_25, F_long, pe_long)
    print(f"| max dF / rms F (rc=2.5 vs long) | {f_err:.2e} |")
    print(f"| rel. total PE err, shifted potentials | {pe_err:.2e} |")
    print(f"| rel. total PE err, unshifted (truncated) | {abs(pe_25_u.sum() - pe_long_u.sum()) / abs(pe_long_u.sum()):.2e} |")
    print(f"| PE/atom: shifted rc=2.5 / unshifted rc=2.5 / unshifted long | "
          f"{pe_25.sum() / 500:.4f} / {pe_25_u.sum() / 500:.4f} / {pe_long_u.sum() / 500:.4f} |")
    print()

    print("## 3. Accumulator fractional bits (ACC_FRAC_BITS), kernel_model vs float64\n")
    bits_list = [16, 20, 24, 28]
    print("| case | " + " | ".join(f"{b} bits: dF / PE" for b in bits_list) + " |")
    print("|---" * (len(bits_list) + 1) + "|")
    for name in ["liquid500", "fcc4000"]:
        c = cases[name]
        F_ref, pe_ref = refs[name]
        row = []
        for bits in bits_list:
            r = kernel_forces(c["pos"], c["L"], c["rc"], acc_frac_bits=bits)
            f_err, pe_err = errors(r.F, r.pe, F_ref, pe_ref)
            row.append(f"{f_err:.1e} / {pe_err:.1e}")
        print(f"| {name} | " + " | ".join(row) + " |")
    print()

    print("## 4. Coarse filter resolution (FILTER_SHIFT), fcc4000\n")
    c = cases["fcc4000"]
    base = kernel_forces(c["pos"], c["L"], c["rc"])
    print("| FILTER_SHIFT | unit L/2^k | thr | thr fits uint32 | filter operand bits | coarse passes/atom | extra pairs/atom | extra / exact | output bit-identical to shift 15 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for shift in [11, 13, 15, 17, 19, 21]:
        r = kernel_forces(c["pos"], c["L"], c["rc"], filter_shift=shift)
        fp = r.stats["filter_passes"].mean()
        ep = r.stats["exact_passes"].mean()
        thr = r.params["thr"]
        same = np.array_equal(r.out.view(np.uint32), base.out.view(np.uint32))
        print(f"| {shift} | 2^{32 - shift} | {thr} | {thr < 2**32} | {32 - shift} | {fp:.3f} | "
              f"{fp - ep:.3f} | {(fp - ep) / ep:.2e} | {same} |")
    print()


if __name__ == "__main__":
    main()
