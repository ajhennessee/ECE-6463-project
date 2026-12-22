"""Cycle model of the dataflow pipeline, from the statistics of run_kernel.

load must finish before the other stages start, because they read its buffers.
After that the slowest stage sets the pace:

    total = load + max(stage totals) + fill latency
"""

import numpy as np

STREAM_STAGES = ["cell_fetch", "cand_gen", "filter_bank", "merge", "force_calc", "accumulate", "store"]

BURST_LATENCY = 64  # assumed DDR read latency, cycles
FILL_LATENCY = 150  # assumed pipeline depth, cycles

# Extra merge cycles per atom, beyond one per token: refilling the head registers after
# an end token, and single-lane tails. Calibrated on one co-simulation (fcc500, NF=16).
MERGE_STALL = 2.34


def per_atom_cycles(stats, nf):
    """Cycles each streaming stage spends on each atom, as (N,) arrays."""
    sizes = stats["cell_sizes"]  # (N, 27)
    tokens = stats["filter_passes"] + 1  # pairs + end token
    n = len(tokens)
    bundles = np.maximum(1, -(-sizes // nf)).sum(axis=1) + 1  # an empty cell costs a cycle
    return {
        "cell_fetch": np.full(n, 28),
        "cand_gen": bundles,
        "filter_bank": bundles,
        "merge": tokens + MERGE_STALL,
        "force_calc": tokens,
        "accumulate": tokens,
        "store": np.ones(n),
    }


def stage_cycles(stats, nf, nc):
    """Total cycles per stage, plus "bottleneck" and "total", for one call."""
    per_atom = per_atom_cycles(stats, nf)
    n = len(stats["filter_passes"])
    cs_beats = -(-(nc**3 + 1) // 4)
    result = {"load": n + 4 * cs_beats + BURST_LATENCY}
    for stage in STREAM_STAGES:
        result[stage] = int(round(per_atom[stage].sum()))
    bottleneck = max(STREAM_STAGES, key=lambda s: result[s])
    result["bottleneck"] = bottleneck
    result["total"] = result["load"] + result[bottleneck] + FILL_LATENCY
    return result


def time_ms(cycles, clock_mhz=100.0):
    return cycles / (clock_mhz * 1e3)
