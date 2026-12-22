"""NVE molecular dynamics with float64 forces and with kernel-model forces.

    uv run python scripts/run_md.py [--steps 2000] [--dt 0.005]

Both runs start from liquid500. The shifted potential's force jumps at rc, so even
float64 drifts slightly; compare the two drifts, not the (chaotic) trajectories.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gen_vectors import make_case  # noqa: E402

from golden.kernel_model import make_kernel_force_fn  # noqa: E402
from golden.md import energy_drift, temperature, velocity_verlet  # noqa: E402
from golden.reference import brute_force_forces  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--dt", type=float, default=0.005)
    args = ap.parse_args()

    c = make_case("liquid500")
    L, rc, n = c["L"], c["rc"], len(c["pos"])
    print(f"liquid500: N={n}, L={L:.3f}, rc={rc}, T0={temperature(c['vel']):.3f}, "
          f"dt={args.dt}, steps={args.steps} (t = {args.steps * args.dt:g})\n")

    force_fns = {
        "float64 reference": lambda p: brute_force_forces(p, L, rc),
        "kernel_model": make_kernel_force_fn(L, rc),
    }
    runs = {}
    print("| forces | E0/atom | drift slope (E/atom per unit t) | max dev. of E/atom | std(E)/atom | final T |")
    print("|---|---|---|---|---|---|")
    for label, fn in force_fns.items():
        run = velocity_verlet(c["pos"], c["vel"], L, fn, args.dt, args.steps)
        d = energy_drift(run.etot, args.dt, n)
        runs[label] = run
        print(f"| {label} | {run.etot[0] / n:.6f} | {d['slope_per_atom']:.2e} | {d['max_dev_per_atom']:.2e} | "
              f"{np.std(run.etot / n):.2e} | {temperature(run.vel):.3f} |")

    a, b = runs.values()
    print(f"\nLargest difference in E/atom between the runs: {np.max(np.abs(a.etot - b.etot)) / n:.2e}")


if __name__ == "__main__":
    main()
