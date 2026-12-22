# IP design

Source: [lj_kernel.cpp](../hls/lj_kernel.cpp). NF is the number of filter lanes, 16 by default.

## Architecture

```mermaid
flowchart TD
    DDRI[(DDR: posq, cell_start)] -->|m_axi gmem0| L[1 load]
    L -->|cell codes, cell table| CF[2 cell_fetch]
    L -->|positions, NF banks| CG[3 cand_gen]
    CF -->|job_t| CG
    CG -->|bundle_t: NF candidates| FB[4 filter_bank: NF lanes]
    FB -->|NF FIFOs of pair_t| M[5 merge]
    M -->|pair_t| FC[6 force_calc]
    FC -->|contrib_t| A[7 accumulate]
    A -->|force_t| S[8 store]
    S -->|m_axi gmem1| DDRO[(DDR: force)]
```

About 500 candidates per atom must be tested, but only about 52 (10%) are within the cutoff
([cycle_model.md](../results/cycle_model.md)). A distance test is cheap (3 DSPs) and a force is
expensive (61 DSPs). So NF cheap tests run in parallel and feed one force pipeline.

## Tasks

The eight functions run concurrently under `#pragma HLS DATAFLOW`. All main loops reach II = 1, except
`load_cs`, which is II = 4 by design ([csynth_nf16.rpt](../results/csynth_nf16.rpt)).

| # | Task | Work per cycle | Cycles per atom | DSP |
|---|---|---|---|---|
| 1 | load | one atom, or one table entry | 1 | 6 |
| 2 | cell_fetch | one neighbor cell | 28 (27 cells + end) | 1 |
| 3 | cand_gen | NF candidates | sum over cells of max(1, ceil(n/NF)), + 1 | 0 |
| 4 | filter_bank | NF distance tests | same as cand_gen | 3·NF |
| 5 | merge | one passing pair | passing pairs + 1, plus stalls | 0 |
| 6 | force_calc | one force and energy | passing pairs + 1 | 61 |
| 7 | accumulate | one addition per component | passing pairs + 1 | 0 |
| 8 | store | one atom | 1 | 0 |

The tasks are split where the rate changes: per cell, per NF candidates, per passing pair, per atom.
FIFOs let each run at its own rate.

**What sets the throughput.** `load` hands its arrays over through ping-pong buffers, so it must finish
before tasks 2–8 start. Those then overlap, and the slowest sets the pace:

    cycles ≈ load + slowest task + pipeline latency

For 500 atoms and NF = 16 the cycle model gives load 592 cycles and merge 27,664, the slowest task. `load`
therefore costs about 2% of the call. Co-simulation measured 28,407 cycles in total. At NF = 8 the slowest
task is cand_gen (37,500 cycles), and 38,248 were measured. Reports:
[NF = 16](../results/cosim_fcc500_nf16.rpt), [NF = 8](../results/cosim_fcc500_nf8.rpt).

Successive calls do not overlap: two back-to-back calls started 28,421 cycles apart in co-simulation. An MD
run cannot overlap them anyway, because the next positions depend on the current forces.

## Inside the tasks

- **Partitioning.** `px`, `py`, `pz` are split cyclically into NF banks. Any NF consecutive slots
  fall in different banks, so all are read in one cycle. Lane b always reads bank b; the candidates arrive
  rotated, which does not matter because sums do not depend on order. This avoids an NF-to-NF crossbar.
- **Prefetch.** The next home atom is read in the end-job cycle, when the banks are idle. Each
  bank then needs only one read port.
- **Unrolling.** The per-lane loops in cand_gen, filter_bank and merge are fully unrolled. The report
  lists their `UNROLL` pragmas as "not implemented" only because the enclosing `PIPELINE` already unrolls them.
- **Integer filter.** Each lane squares 17-bit separations. The threshold is widened by the truncation error,
  so no true neighbor is lost. force_calc sets the few extra pairs (0.02%,
  [precision.md](../results/precision.md)) to zero.
- **merge.** One head register per lane; a bit trick (`x & ~(x − 1)`) picks the next lane without a
  long priority chain. All NF end messages are consumed in one cycle. An emptied head is refilled one
  cycle later, which costs a few cycles per atom.
- **force_calc.** 79 pipeline stages, a new pair every cycle. No value feeds back.
- **accumulate.** 64-bit integers with 24 fraction bits. An integer add finishes in one cycle; a
  pipelined float add would not, and would prevent II = 1. Results are also independent of pair order,
  which makes a bit-exact comparison possible.

## Memory and buffering

| Storage | Size | Implementation |
|---|---|---|
| `px, py, pz` | 4096 × 32 bits each, NF banks | block RAM, ping-pong |
| `cc` cell codes; `cs` cell table | 4096 × 32; 516 × 16 bits | block RAM, ping-pong |
| `jobs` | depth 32 | shift register (SRL); holds one atom's 28 jobs |
| `bundles` | depth 4 | SRL |
| `lanes[NF]` | depth 32 each | SRL; absorbs bursts of passing pairs |
| `merged`, `contribs`, `results` | depth 16 each | SRL |

Each position is read from DDR once per call and reused about 500 times on chip. Reads and writes use
bursts of up to 64 beats, inferred for all three buffers. The Zynq HP port is 64 bits wide, so on the board
each 128-bit beat will take two bus cycles. That is not included in the simulated cycle counts.

**No deadlock in merge.** Every lane receives its end message for atom i before any message of atom
i + 1. merge can therefore always drain a full lane, or has all NF ends and moves on.

## Tradeoffs

| Choice | Gain | Cost |
|---|---|---|
| NF = 16, not 8 | 26% fewer cycles (28,407 against 38,248) | 24 DSPs, 6,490 LUTs, 48 BRAM18 (HLS estimates) |
| NF = 16, not 32 | same modeled speed, as merge and force_calc limit both | – |
| Every pair computed twice | no write conflicts; results stream out in order | twice the pair work |
| Fixed-point positions | nearest image by plain subtraction; cheap filter | CPU converts positions each step |
| FIFOs in SRLs | saves block RAM | more LUTs |

## Fixes after the first synthesis

The first synthesized version missed the clock and did not fit at NF = 16
([csynth_first_version.rpt](../results/csynth_first_version.rpt)).

| NF = 16, HLS estimates | First | Final | Main change |
|---|---|---|---|
| Clock | 30 MHz | 137 MHz | merge arbiter rewritten; cand_gen counts bundles in advance |
| BRAM18 (280 available) | 340 | 126 | wide, shallow FIFOs moved to SRLs |
| DSP | 140 | 116 | accumulator scaling done in the exponent bits |
| load_pos, store II | 2 | 1 | ports changed from structs to 128-bit words, which enables bursts |
