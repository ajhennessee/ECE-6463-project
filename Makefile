# make test     vectors, C simulation at NF = 1 2 4 8 16, pytest (laptop, no Vitis)
# make synth    HLS synthesis at NF = 4 8 16 -> hls/nf_sweep.csv   (needs Vitis)
# make cosim    RTL co-simulation of fcc500 at NF = 16             (needs Vitis)
# make studies  regenerate the model tables in results/
.PHONY: test vectors csim pytest synth cosim studies clean

HLS ?= vitis-run --mode hls --tcl

test: csim pytest

vectors:
	uv run python scripts/gen_vectors.py

csim: vectors
	$(MAKE) -C hls sweep

pytest:
	uv run pytest -q

synth:
	cd hls && ./sweep_nf.sh 4 8 16

cosim:
	cd hls && LJ_NF=16 LJ_STEPS=csynth,cosim $(HLS) run_hls.tcl

studies:
	uv run python scripts/sweep_perf.py > results/cycle_model.md
	uv run python scripts/sweep_precision.py > results/precision.md
	uv run python scripts/run_md.py --steps 2000 > results/md_energy.md

clean:
	$(MAKE) -C hls clean
	rm -rf vectors
