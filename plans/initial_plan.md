# Project Proposal: FPGA Accelerator for Lennard-Jones Molecular Dynamics

> **Original plan, lightly edited for clarity. Its numbers are planning estimates.** For the design as
> built, see [docs/design.md](../docs/design.md); for measured results, see
> [docs/verification.md](../docs/verification.md).

| Planned | Outcome |
|---|---|
| Eight-stage dataflow IP, 100 MHz | Built; timing met after place and route (IP alone) |
| Choose NF from a synthesis sweep | NF = 16 |
| 2.2 ms per 4000-atom step at NF = 16 | 2.26 ms in the updated model |
| Python models, C simulation, co-simulation | Done |
| Board run, speedup over the ARM CPU | Not done |
| Stretch goals | Not started |


* **Repository:** https://github.com/ajhennessee/ECE-9463-project
* **Team:** Andrew Hennessee
* **Target:** Pynq-Z2 (Zynq-7020, `xc7z020clg400-1`), Vitis HLS + Vivado + PYNQ, 100 MHz PL clock

## 1. IP definition

### 1.1 What it computes
Molecular dynamics (MD) advances N atoms through time. The expensive step at every timestep
is computing the force on every atom. This IP computes, for N ≤ 4096 identical atoms in a cubic
periodic box of side L, the Lennard-Jones (LJ) force and potential energy on each atom.

For a pair (i, j) with separation vector **d** = **r**ᵢ − **r**ⱼ (minimum image) and r² = **d**·**d**:

$$V(r) = 4\varepsilon\left[\left(\tfrac{\sigma}{r}\right)^{12} - \left(\tfrac{\sigma}{r}\right)^{6}\right],\qquad
\mathbf{F}_{i\leftarrow j} = -\frac{dV}{dr}\frac{\mathbf d}{r} = \frac{24\varepsilon}{r^2}\left[2\left(\tfrac{\sigma}{r}\right)^{12} - \left(\tfrac{\sigma}{r}\right)^{6}\right]\mathbf d$$

$$\mathbf F_i = \sum_{j\ne i,\; r_{ij}<r_c} \mathbf F_{i\leftarrow j},\qquad PE_i = \tfrac12 \sum_{j\ne i,\; r_{ij}<r_c}\big[V(r_{ij}) - V(r_c)\big]$$

* The force needs only r² (one reciprocal, no square root).
* **Cutoff** r_c = 2.5σ. Beyond it, the force is < 2% of its peak, and forces from distant atoms largely
  cancel by symmetry. The cutoff makes the cost O(N) instead of O(N²).
* **Cell lists.** The box is divided into nc³ cells of side ≥ r_c, so the neighbors of an atom lie in its own
  cell or one of the 26 cells around it. At density ρ = 0.8, an atom has ~500 candidates in its 27 cells.
  Only ~52 (10%) are within r_c.

**Inputs** (DDR): atom positions (sorted by cell) and the cell start table. **Outputs** (DDR): (Fx, Fy, Fz, PE)
per atom. **Parameters** (registers): N, nc, box scale, r_c², σ², ε, V(r_c).

**Hardware/software partition.** The ARM CPU runs the velocity-Verlet integrator, builds the cell list
(an O(N) counting sort), and calls the IP once per timestep. The IP does the O(N × 500) pair work.

### 1.2 Why hardware
* **The work is large and regular.** For N = 4000 there are ~2·10⁶ candidate pairs per timestep, each needing
  a distance test. The ~2·10⁵ pairs that pass each need ~20 floating-point operations (one divide). This
  pair work dominates the run time, and every pair runs the same fixed formula with no data-dependent
  control flow besides the cutoff test.
* **The work splits naturally into a cheap stage and an expensive one.** Distance filtering is cheap; force evaluation is
  expensive and only 10% of pairs need it. Hardware can match the ratio: many cheap filter lanes
  feed one fully pipelined force unit at one pair per clock. A CPU pays for every candidate in
  sequence.
* **Data reuse fits on chip.** All positions (4096 × 16 B = 64 KB) fit in BRAM, so each position is read from DDR once
  per timestep and reused ~500 times from on-chip memory. The design is compute-bound: ~0.1 ms of I/O
  against ~2–3 ms of compute.
* **Custom number formats are cheap in hardware.** Positions are 32-bit fixed point (wrapping subtraction gives the
  periodic minimum image for free), the filter is small integer math (3 DSPs per lane), and accumulation is
  int64 fixed point (no floating-point add hazard, and results do not depend on summation order).

## 2. Architecture

### 2.1 System level
```
 ARM (PS): velocity Verlet, cell list ──AXI4-Lite (M_AXI_GP0)──► lj_forces control registers
                │                                                     │
                ▼                                                     ▼
              DDR ◄──── S_AXI_HP0 (64-bit) ◄── SmartConnect ◄── m_axi gmem0 (read)  posq, cell_start
                                                              ◄── m_axi gmem1 (write) force
```
The CPU flushes its cache before starting the IP and invalidates it after `ap_done`, because HP0 is not cache-coherent.

### 2.2 IP sub-modules (one `DATAFLOW` region, all loops pipelined at II = 1)

| # | Module | Function | Rate / cost |
|---|---|---|---|
| 1 | **load** | Burst-read positions and the cell table from DDR into BRAM (positions split into NF banks) | 1 atom/cycle |
| 2 | **cell_fetch** | For each home atom, compute the 27 neighbor cells (periodic wrap) and look up each cell's atom range | 28 jobs/atom |
| 3 | **cand_gen** | Expand each atom range into bundles of NF candidate neighbors read in parallel from the BRAM banks | NF candidates/cycle |
| 4 | **filter_bank** | NF integer lanes: minimum-image separation, coarse r² < r_c² test (conservative) | ~3 DSP/lane |
| 5 | **merge** | Round-robin collection of the passing pairs from NF lane FIFOs into one stream | 1 pair/cycle |
| 6 | **force_calc** | float32 LJ force and energy for one pair, exact cutoff check | 1 pair/cycle, ~60 DSP |
| 7 | **accumulate** | Per-atom int64 fixed-point sums; output when the atom is complete | 1 pair/cycle |
| 8 | **store** | Stream finished forces back to DDR while computation continues | 1 atom/cycle |

Once load has filled the on-chip arrays, all the other stages overlap. store writes atom i's force as soon
as it is final; every pair is computed from both sides, so there are no write conflicts. NF is the main design parameter: with a 10% pass
rate, NF ≈ 16 keeps the force pipeline busy. A cycle model predicts 3.0 ms per N = 4000 timestep at NF = 8 and
2.2 ms at NF = 16.

### 2.3 Interfaces

| Interface | Type | Contents |
|---|---|---|
| `s_axi_control` | AXI4-Lite slave | `ap_start/ap_done/ap_idle`; `n`, `nc`, `scale`, `rc2`, `thr`, `sigma2`, `eps`, `ecut`; DDR addresses of `posq`, `cell_start`, `force` |
| `m_axi_gmem0` | AXI4 master, read, 128-bit, bursts | `posq`: N × (x, y, z, cell) uint32, i.e. one 16 B beat per atom; `cell_start`: nc³+1 int32 |
| `m_axi_gmem1` | AXI4 master, write, 128-bit, bursts | `force`: N × (Fx, Fy, Fz, PE) float32 |
| Internal | `hls::stream` FIFOs, BRAM ping-pong buffers | jobs, candidate bundles, NF lane FIFOs, pairs, contributions, results |

The final data formats and register map are in [docs/interface.md](../docs/interface.md).

## 3. Verification and evaluation plan
1. **Golden model** (Python, float64): LJ math against analytic values and the numerical gradient; cell-list
   forces against O(N²) brute force.
2. **Bit-accurate Python model** of the kernel (fixed-point positions, float32 force, int64 sums). Error versus
   float64 is ~5·10⁻⁶ of the rms force, about 1000 times smaller than the error from the cutoff itself.
3. **HLS C-simulation**, bit-identical to (2) on 5 test cases (fcc lattice, liquid, 4000 atoms, dilute with
   empty cells, periodic-boundary pair).
4. **C/RTL co-simulation** for function and cycle counts. **Synthesis sweep over NF** for II, latency and
   BRAM/DSP/LUT usage.
5. **On board**: same vectors on the Pynq-Z2, time breakdown (CPU cell list vs. IP), speedup over the ARM
   CPU, and an MD run whose energy conservation matches float64.

## 4. Stretch goals
* Build the cell list on the IP (counting sort in hardware).
* Run velocity Verlet on the IP, so positions stay on chip across timesteps.
* Use a table lookup with interpolation for the force instead of the formula (DSPs vs. BRAM tradeoff).
