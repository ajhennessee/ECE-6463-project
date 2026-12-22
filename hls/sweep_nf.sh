#!/usr/bin/env bash
# Synthesize lj_forces for several NF values and collect the results in nf_sweep.csv.
#   ./sweep_nf.sh            NF = 4 8 16
#   ./sweep_nf.sh 1 2 32     chosen values
# Uses vitis-run or vitis_hls, whichever is on the PATH; set HLS_CMD to override.
set -euo pipefail
cd "$(dirname "$0")"

NFS=("$@")
[ ${#NFS[@]} -eq 0 ] && NFS=(4 8 16)
PROJECT=${PROJECT:-lj_prj}
OUT=${OUT:-nf_sweep.csv}
if [ -z "${HLS_CMD:-}" ]; then
    if command -v vitis-run >/dev/null; then HLS_CMD="vitis-run --mode hls --tcl"
    elif command -v vitis_hls >/dev/null; then HLS_CMD="vitis_hls -f"
    else echo "Neither vitis-run nor vitis_hls found; source settings64.sh first." >&2; exit 1; fi
fi

# First value of tag $2 in XML file $1, or NA.
xml_val() { local v; v=$(grep -o "<$2>[^<]*</$2>" "$1" | head -1 | sed -E 's/<[^>]+>//g'); echo "${v:-NA}"; }

fail=0
echo "NF,est_clock_ns,max_loop_II,BRAM_18K,DSP,FF,LUT" > "$OUT"
for nf in "${NFS[@]}"; do
    sol="sol_nf${nf}"
    log="${PROJECT}_${sol}.log"
    echo "=== NF=${nf} ==="
    if ! LJ_NF=$nf LJ_STEPS=csynth LJ_PROJECT=$PROJECT LJ_SOLUTION=$sol \
         $HLS_CMD run_hls.tcl > "$log" 2>&1 </dev/null; then
        echo "synthesis failed, see $log"; echo "$nf,FAILED" >> "$OUT"; fail=1; continue
    fi
    rpt="${PROJECT}/${sol}/syn/report"
    x="${rpt}/csynth.xml"
    # load_cs is II=4 by design; every other loop should reach 1.
    maxii=$(grep -E "Final II" "$log" | grep -v load_cs | sed -E 's/.*Final II = ([0-9]+).*/\1/' | sort -n | tail -1)
    echo "$nf,$(xml_val "$x" EstimatedClockPeriod),${maxii:-NA},$(xml_val "$x" BRAM_18K),$(xml_val "$x" DSP),$(xml_val "$x" FF),$(xml_val "$x" LUT)" >> "$OUT"
    tail -1 "$OUT"
done
echo "Wrote $OUT (xc7z020 has 280 BRAM_18K, 220 DSP, 106400 FF, 53200 LUT)"
exit $fail
