# Local C simulation of the HLS kernel with clang++/g++ (no Vitis needed).
#   make             build for NF=16 and run every vectors/<case>/
#   make NF=8        another lane count
#   make sweep       NF = 1 2 4 8 16
# A run fails unless every case passes and is bit-exact with the Python model.
#
# -Ishim supplies minimal hls_stream.h/ap_int.h stand-ins; Vitis uses the real ones.
# -ffp-contract=off forbids fused multiply-add, which the Python model does not use.
CXX      ?= clang++
NF       ?= 16
VECTORS  ?= ../vectors
SWEEP_NF ?= 1 2 4 8 16

CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -Wno-unused-label -ffp-contract=off -Ishim -I.
SRCS     := lj_kernel.cpp tb_lj_kernel.cpp
HDRS     := lj_kernel.h shim/hls_stream.h shim/ap_int.h

BUILD := build
TB    := $(BUILD)/tb_NF$(NF)
CASES := $(sort $(patsubst %/params.txt,%,$(wildcard $(VECTORS)/*/params.txt)))

.PHONY: all build run sweep clean

all: run

build: $(TB)

$(TB): $(SRCS) $(HDRS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -DNF=$(NF) $(SRCS) -o $@

run: $(TB)
	@if [ -z "$(CASES)" ]; then echo "No test vectors found under $(VECTORS)/*/params.txt"; \
	  echo "Generate them with: uv run python scripts/gen_vectors.py"; exit 1; fi
	@fail=0; for d in $(CASES); do \
	  o=$$(./$(TB) $$d) || fail=1; echo "$$o"; echo; \
	  case "$$o" in *"bit-exact vs model_force.bin"*) ;; *) echo "NOT BIT-EXACT: $$d"; fail=1;; esac; done; \
	if [ $$fail -ne 0 ]; then echo "*** NF=$(NF): SOME CASES FAILED ***"; exit 1; \
	else echo "*** NF=$(NF): all cases passed ***"; fi

sweep:
	@fail=0; for nf in $(SWEEP_NF); do \
	  $(MAKE) --no-print-directory run NF=$$nf VECTORS=$(VECTORS) || fail=1; done; \
	exit $$fail

clean:
	rm -rf $(BUILD)
