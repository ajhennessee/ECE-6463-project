"""Cycle model against the number of filter lanes NF. Prints Markdown tables.

    uv run python scripts/sweep_perf.py [--clock-mhz 100]
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gen_vectors import make_case  # noqa: E402

from golden import perf_model as pm  # noqa: E402
from golden.kernel_model import kernel_forces  # noqa: E402

NF_VALUES = [1, 2, 4, 8, 16, 32]
COLUMNS = ["load", "cell_fetch", "cand_gen", "merge", "force_calc", "store"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clock-mhz", type=float, default=100.0)
    args = ap.parse_args()

    for name in ["fcc500", "liquid500", "fcc4000"]:
        c = make_case(name)
        r = kernel_forces(c["pos"], c["L"], c["rc"])
        cand, passes, exact = (r.stats[k].mean() for k in ("candidates", "filter_passes", "exact_passes"))
        print(f"## {name}: N={len(r.out)}, nc={r.cl.nc}\n")
        print(f"Per atom: {cand:.1f} candidates, {passes:.2f} pass the coarse filter "
              f"({100 * passes / cand:.1f}%), {exact:.2f} are inside rc.\n")
        print("| NF | " + " | ".join(COLUMNS) + f" | bottleneck | total cycles | ms at {args.clock_mhz:g} MHz |")
        print("|---" * (len(COLUMNS) + 4) + "|")
        for nf in NF_VALUES:
            cy = pm.stage_cycles(r.stats, nf, r.cl.nc)
            print(f"| {nf} | " + " | ".join(f"{cy[k]:,}" for k in COLUMNS) +
                  f" | {cy['bottleneck']} | {cy['total']:,} | {pm.time_ms(cy['total'], args.clock_mhz):.3f} |")
        print()


if __name__ == "__main__":
    main()
