# Reproducing the results

## Laptop, no Xilinx tools

Needs [uv](https://docs.astral.sh/uv/) (installs Python and NumPy from `uv.lock`), make, and clang++ or g++.

```bash
make test
```

| Target | Does | Output |
|---|---|---|
| `make vectors` | generates the five test cases with fixed seeds | `vectors/` |
| `make csim` | C simulation at NF = 1, 2, 4, 8, 16 | terminal; saved copy in [csim.txt](../results/csim.txt) |
| `make pytest` | Python tests | terminal; saved copy in [pytest.txt](../results/pytest.txt) |
| `make studies` | cycle model, precision, energy conservation | [results/](../results/) `*.md` |

## Vitis HLS

Used: Vitis 2026.1. Put the repository in a path without spaces and run `make vectors` first (or copy
`vectors/` from another machine).

```bash
make synth
```

```bash
make cosim
```

`make synth` synthesizes NF = 4, 8 and 16 into `hls/nf_sweep.csv`. `make cosim` runs fcc500 at NF = 16.
Any other combination uses [run_hls.tcl](../hls/run_hls.tcl) directly, for example place and route:

```bash
cd hls && LJ_NF=16 LJ_STEPS=csynth,impl vitis-run --mode hls --tcl run_hls.tcl
```

or co-simulation of the 4000-atom case:

```bash
cd hls && LJ_NF=16 LJ_STEPS=csynth,cosim LJ_CASE=../vectors/fcc4000 vitis-run --mode hls --tcl run_hls.tcl
```

Reports appear under `hls/lj_prj/sol_nf<NF>/`: `syn/report/csynth.rpt`, `sim/report/lj_forces_cosim.rpt`,
`impl/report/verilog/export_impl.rpt`. Those in [results/](../results/) are copies; host names and command
lines were removed from the Vivado ones.

## Board (scripts written, not yet run)

```bash
cd hls && LJ_STEPS=csynth,export vitis-run --mode hls --tcl run_hls.tcl
```

```bash
vivado -mode batch -source hw/build_overlay.tcl -tclargs hls/lj_prj/sol_nf16/impl/ip
```

Copy the repository, with `vectors/` and `hw/overlay/`, to the Pynq-Z2 and run:

```bash
sudo python3 host/run_board.py --bit hw/overlay/lj.bit
```
