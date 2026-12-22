# FPGA Accelerator for Lennard-Jones Molecular Dynamics

ECE 6463 (Advanced Hardware Design) final project. An HLS IP for the Zynq-7020 (Pynq-Z2) that
computes the force on every atom for one molecular-dynamics timestep. The ARM CPU integrates the
motion and calls the IP once per timestep.

| Page | Contents |
|---|---|
| [docs/interface.md](docs/interface.md) | What the IP computes; DDR buffers, registers, internal messages |
| [docs/design.md](docs/design.md) | The eight pipelined tasks, parallelism, memory, tradeoffs |
| [docs/verification.md](docs/verification.md) | Tests, co-simulation, performance and resources against goals |
| [docs/reproduce.md](docs/reproduce.md) | Commands for every result |
| [plans/initial_plan.md](plans/initial_plan.md) | Project proposal, and how it turned out |

## Results

Default configuration: 16 filter lanes, 100 MHz clock.

| | Result | Evidence |
|---|---|---|
| Function | C simulation bit-exact with the Python model, 5 cases, 5 lane counts | [csim.txt](results/csim.txt) |
| RTL | Co-simulation passes, bit-exact, 500 and 4000 atoms | [500](results/cosim_fcc500_nf16_checks.txt), [4000](results/cosim_fcc4000_nf16_checks.txt) |
| Speed, 500 atoms | One call every 28,421 cycles: 0.284 ms at 100 MHz, 3,518 calls/s | [cosim report](results/cosim_fcc500_nf16.rpt) |
| Speed, 4000 atoms | 225,467 cycles per call: 2.255 ms at 100 MHz | [cosim report](results/cosim_fcc4000_nf16.rpt) |
| Timing | 100 MHz met after place and route, slack 0.371 ns | [timing](results/impl_nf16_timing.rpt) |
| Area after routing | 34% LUT, 18% FF, 53% DSP, 25% block RAM | [utilization](results/impl_nf16_utilization.rpt) |

Place and route covers the IP alone, without the processor system. The IP has **not** been run on a
board: the overlay script and board script in `hw/` and `host/` are untested on hardware.

## Quick start

No Xilinx tools needed; requires [uv](https://docs.astral.sh/uv/), make and a C++ compiler.

```bash
make test
```

This generates the test vectors, runs the HLS C++ for 1, 2, 4, 8 and 16 lanes against them, and runs
the Python tests.

## Layout

| Path | Contents |
|---|---|
| [hls/](hls/) | Kernel, testbench, Vitis scripts |
| [golden/](golden/) | Float64 reference, bit-accurate kernel model, cycle model |
| [tests/](tests/) | pytest suite |
| [scripts/](scripts/) | Test vectors and studies |
| [host/](host/), [hw/](hw/) | PYNQ driver and board script; Vivado block-design script |
| [results/](results/) | Reports and tables quoted in the docs |
