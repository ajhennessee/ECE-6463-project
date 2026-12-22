"""On-board validation, timing and MD demo. Not yet run on a board.

    sudo python3 host/run_board.py --bit hw/overlay/lj.bit [--md-steps 200]

1. Every vectors/<case>/ against the kernel model and the float64 reference.
2. Time of one force call, split into CPU and IP, against CPU-only numpy.
3. NVE energy drift with hardware forces against float64 forces.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from golden.cells import build_cell_list  # noqa: E402
from golden.kernel_model import make_posq  # noqa: E402
from golden.md import energy_drift, fcc_lattice, maxwell_boltzmann, velocity_verlet  # noqa: E402
from golden.reference import cell_list_forces  # noqa: E402
from golden.vectors import read_vectors  # noqa: E402
from host.lj_accel import LJAccelerator  # noqa: E402


def check_vectors(acc, vec_root):
    """Return True if every case is within tolerance."""
    all_ok = True
    print("| case | n | nc | words != model | max dF / rms F | rel. PE error | IP ms | result |")
    print("|---|---|---|---|---|---|---|---|")
    for d in sorted(p for p in Path(vec_root).iterdir() if (p / "params.txt").exists()):
        v = read_vectors(d)
        acc.set_box(v["L"], v["rc"])
        out = acc.run_sorted(v["posq"], v["cell_start"], v["nc"])
        model, ref = v["model_force"], v["ref_force"]

        differ = int(np.sum(out.view(np.uint32) != model.view(np.uint32)))
        rms = np.sqrt(np.mean(ref[:, :3] ** 2))
        f_err = np.max(np.abs(out[:, :3] - ref[:, :3])) / rms
        pe_ref = ref[:, 3].sum()
        pe_err = abs(out[:, 3].astype(np.float64).sum() - pe_ref) / abs(pe_ref)
        ok = f_err < 1e-4 and pe_err < 1e-5
        all_ok &= ok
        print(f"| {d.name} | {v['n']} | {v['nc']} | {differ} | {f_err:.2e} | {pe_err:.2e} | "
              f"{acc.last_ip_seconds * 1e3:.3f} | {'PASS' if ok else 'FAIL'} |")
    print()
    return all_ok


def time_breakdown(acc, pos, L, rc, repeats=5):
    """Median CPU and IP time of one force call."""
    acc.set_box(L, rc)
    t = {"cell list + quantize (CPU)": [], "IP (start -> done)": [],
         "total accelerated call": [], "CPU-only numpy cell list": []}
    for _ in range(repeats):
        t0 = time.perf_counter()
        cl = build_cell_list(pos, L, rc)
        posq = make_posq(cl)
        t["cell list + quantize (CPU)"].append(time.perf_counter() - t0)
        acc.run_sorted(posq, cl.cell_start, cl.nc)
        t["IP (start -> done)"].append(acc.last_ip_seconds)

        t0 = time.perf_counter()
        acc.forces(pos)
        t["total accelerated call"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        cell_list_forces(pos, L, rc)
        t["CPU-only numpy cell list"].append(time.perf_counter() - t0)

    med = {k: float(np.median(v)) for k, v in t.items()}
    print(f"Timing, N={len(pos)} (median of {repeats}):\n")
    print("| part | ms |")
    print("|---|---|")
    for k, v in med.items():
        print(f"| {k} | {v * 1e3:.2f} |")
    print(f"\nSpeedup over CPU-only numpy: whole call "
          f"{med['CPU-only numpy cell list'] / med['total accelerated call']:.1f}x, "
          f"IP alone {med['CPU-only numpy cell list'] / med['IP (start -> done)']:.1f}x\n")


def md_demo(acc, steps, dt=0.005, m=5, rho=0.8, T=1.0, rc=2.5, seed=0):
    """NVE run with hardware and float64 forces from the same start."""
    pos, L = fcc_lattice(m, rho)
    vel = maxwell_boltzmann(len(pos), T, np.random.default_rng(seed))
    acc.set_box(L, rc)
    runs = {"float64 (CPU)": lambda p: cell_list_forces(p, L, rc), "FPGA": acc.forces}
    print(f"MD: N={len(pos)}, {steps} steps, dt={dt}\n")
    print("| forces | drift slope (E/atom per t) | max dev. of E/atom | wall s |")
    print("|---|---|---|---|")
    for name, fn in runs.items():
        t0 = time.perf_counter()
        r = velocity_verlet(pos, vel, L, fn, dt, steps)
        d = energy_drift(r.etot, dt, len(pos))
        print(f"| {name} | {d['slope_per_atom']:.2e} | {d['max_dev_per_atom']:.2e} | "
              f"{time.perf_counter() - t0:.1f} |")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bit", default=str(ROOT / "hw/overlay/lj.bit"))
    ap.add_argument("--vectors", default=str(ROOT / "vectors"))
    ap.add_argument("--md-steps", type=int, default=200)
    args = ap.parse_args()

    pos, L = fcc_lattice(10, 0.8)                                  # 4000 atoms
    pos = pos + np.random.default_rng(1).normal(scale=0.05, size=pos.shape)

    acc = LJAccelerator(args.bit, L=L, rc=2.5)
    try:
        ok = check_vectors(acc, args.vectors)
        time_breakdown(acc, pos, L, 2.5)
        md_demo(acc, args.md_steps)
    finally:
        acc.close()

    print("ALL VECTOR CASES PASSED" if ok else "SOME VECTOR CASES FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
