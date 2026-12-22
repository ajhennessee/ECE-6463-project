# Verification and evaluation

Every number is measured unless marked *model*. Commands are in [reproduce.md](reproduce.md).

## Method

| Level | Checked against | Status |
|---|---|---|
| 1. Python reference, float64 | Analytic LJ values, numerical gradient, brute force over all pairs | pass, [pytest.txt](../results/pytest.txt) |
| 2. Python kernel model, same number formats as the IP | Level 1, within tolerance | pass, [pytest.txt](../results/pytest.txt) |
| 3. HLS C simulation | Level 2, bit-exact; level 1, within tolerance | pass, [csim.txt](../results/csim.txt) |
| 4. RTL co-simulation | Same testbench checks, on the generated Verilog | pass on fcc500, [NF = 16](../results/cosim_fcc500_nf16_checks.txt) and [NF = 8](../results/cosim_fcc500_nf8_checks.txt); on fcc4000, [NF = 16](../results/cosim_fcc4000_nf16_checks.txt) |
| 5. Host driver | A simulated IP with the real register names | pass, [pytest.txt](../results/pytest.txt) |
| 6. Pynq-Z2 board | – | **not done** |

The [testbench](../hls/tb_lj_kernel.cpp) fails unless:

- exactly N records are written and nothing after them;
- a second call gives identical output, so no state leaks between calls;
- force error is below 10⁻⁴ of the rms force, and energy error below 10⁻⁵, against float64.

It also reports whether the output is bit-exact with level 2; `make test` fails if it is not.

| Case | Atoms | What it exercises |
|---|---|---|
| fcc500 | 500 | Regular crystal, 3 cells per side (minimum) |
| liquid500 | 500 | Disordered positions from an MD run |
| fcc4000 | 4000 | Near the maximum size |
| dilute | 256 | 8 cells per side (maximum), mostly empty cells |
| boundary2 | 2 | One pair, interacting only through the box corner |

All 5 cases are bit-exact at NF = 1, 2, 4, 8 and 16: 25 of 25 runs. The Vitis C simulation of fcc500 also
passes at NF = 4, 8 and 16.

**Co-simulation** checks what C simulation cannot: FIFO depths, deadlock and cycle counts. fcc500 passed
at NF = 8 and 16, with all 2000 output words bit-exact and no deadlock. The NF = 16 run makes two
back-to-back calls and also confirms the count of 500 records and identical second output. The NF = 8 run and
the fcc4000 run (all 16,000 words bit-exact) made one call each, with an earlier testbench that lacked those
two checks.

**Accuracy.** The largest force error is about 5·10⁻⁶ of the rms force, while cutting off at 2.5σ
itself causes 5·10⁻³ ([precision.md](../results/precision.md)). Over 2000 MD steps the kernel model
conserves energy as well as float64 ([md_energy.md](../results/md_energy.md)).

## Performance

RTL co-simulation at 100 MHz. The memory is the simulator's, not real DDR.

| Case | NF | Cycles per call | Time | Calls per second | Cycle model | Report |
|---|---|---|---|---|---|---|
| fcc500 | 8 | 38,248 | 0.382 ms | 2,615 | 38,242 | [cosim](../results/cosim_fcc500_nf8.rpt) |
| fcc500 | 16 | 28,407 | 0.284 ms | 3,518 | 28,406 (calibrated) | [cosim](../results/cosim_fcc500_nf16.rpt) |
| fcc4000 | 16 | 225,467 | 2.255 ms | 443 | 225,629 | [cosim](../results/cosim_fcc4000_nf16.rpt) |

**Period per job: 28,421 cycles** at NF = 16, measured start to start over two back-to-back calls. That is
3,518 calls per second. Calls do not overlap, so the period is about equal to the latency (28,407 cycles for
the first call, 28,359 for the second).

- At NF = 16 the force pipeline receives a message in 93% of all cycles (26,494 of 28,407), so it is
  nearly saturated.
- Latency figures inside the csynth reports come from assumed loop counts. They are not run times.
- The [cycle model](../golden/perf_model.py) has one fitted constant: 2.34 extra merge cycles per atom,
  taken from the NF = 16 run above. Before that it predicted 27,236 (4% low). The likely cause is the
  one-cycle refill of merge's head registers; this was not traced in the waveform. The NF = 8 match does not
  depend on the constant. The fcc4000 run was not used for the fit, and the model is within 0.1% of it.

For the other lane counts at 4000 atoms the model gives, at 100 MHz ([cycle_model.md](../results/cycle_model.md)):

| fcc4000, *model* | NF = 4 | NF = 8 | NF = 16 | NF = 32 |
|---|---|---|---|---|
| ms per call | 5.52 | 3.04 | 2.26 | 2.26 |

## Resources and clock

HLS estimates of the final kernel, 10 ns target, Vitis 2026.1:

| NF | BRAM18 (280) | DSP (220) | FF (106,400) | LUT (53,200) | Est. clock | Report |
|---|---|---|---|---|---|---|
| 4 | 78 (27%) | 80 (36%) | 17,655 (16%) | 24,133 (45%) | 137 MHz | [csynth](../results/csynth_nf4.rpt) |
| 8 | 78 (27%) | 92 (41%) | 21,092 (19%) | 27,383 (51%) | 137 MHz | [csynth](../results/csynth_nf8.rpt) |
| 16 | 126 (45%) | 116 (52%) | 27,767 (26%) | 33,873 (63%) | 137 MHz | [csynth](../results/csynth_nf16.rpt) |

After Vivado place and route, NF = 16:

| BRAM18 | DSP | FF | LUT | Period | Setup slack | Hold slack |
|---|---|---|---|---|---|---|
| 70 (25%) | 117 (53%) | 19,242 (18%) | 18,348 (34%) | 9.629 ns | +0.371 ns | +0.036 ns |

Reports: [summary](../results/impl_nf16_summary.rpt),
[utilization](../results/impl_nf16_utilization.rpt), [timing](../results/impl_nf16_timing.rpt).

This is the IP alone, without the processor system and interconnect. The slack is small, so the design is a
100 MHz design; the 137 MHz HLS estimate is not reachable as routed. The critical path runs from a
lane FIFO into merge's head registers.

## Goals

These come from the [initial plan](../plans/initial_plan.md), which set no percentage budget for
resources, only the device.

| Goal | Result | Met |
|---|---|---|
| 100 MHz clock | Routed at 9.629 ns | yes, IP alone |
| Fits the Pynq-Z2 (xc7z020) | At most 53% of any resource | yes, IP alone |
| One pair per clock in the force unit | II = 1; busy in 93% of cycles at 500 atoms, 94% at 4000 | yes |
| 2.2 ms per 4000-atom step at NF = 16; 3.0 ms at NF = 8 (planning model) | 2.255 ms in co-simulation; 3.04 ms, *model* | no, 2.5% slower at NF = 16; about 1% at NF = 8 |
| Bit-exact with the Python model; correct on the board | Bit-exact in C simulation and RTL; no board run | partly |

A comparison with the ARM CPU was planned and needs the board, so no speedup is claimed.
