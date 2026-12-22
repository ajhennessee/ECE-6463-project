# Vitis HLS flow for lj_forces (Pynq-Z2, 100 MHz).
#
#   LJ_NF=16 LJ_STEPS=csim,csynth vitis-run --mode hls --tcl run_hls.tcl    (2024.2+)
#   vitis_hls -f run_hls.tcl -tclargs NF=16 STEPS=csim,csynth               (older)
#
# Options, as LJ_<KEY> environment variables or KEY=VALUE arguments:
#   NF        filter lanes, power of 2         default 16
#   STEPS     csim,csynth,cosim,impl,export    default csim,csynth,export
#             cosim, impl and export need csynth in the same run
#   CASE      test-vector directory            default ../vectors/fcc500
#   PROJECT   project directory                default lj_prj
#   SOLUTION  solution name                    default sol_nf<NF>
#   PART      FPGA part                        default xc7z020clg400-1
#   PERIOD    clock period, ns                 default 10

set here [file normalize [file dirname [info script]]]

array set cfg [list \
    NF       16 \
    STEPS    csim,csynth,export \
    CASE     [file join $here .. vectors fcc500] \
    PROJECT  lj_prj \
    SOLUTION "" \
    PART     xc7z020clg400-1 \
    PERIOD   10 ]
foreach key [array names cfg] {
    if {[info exists ::env(LJ_$key)]} { set cfg($key) $::env(LJ_$key) }
}
# vitis-run passes its own command line through argv, so skip anything that is not ours.
foreach arg $argv {
    if {[regexp {^([A-Za-z_]+)=(.*)$} $arg -> k v] && [info exists cfg([string toupper $k])]} {
        set cfg([string toupper $k]) $v
    }
}
if {$cfg(SOLUTION) eq ""} { set cfg(SOLUTION) "sol_nf$cfg(NF)" }
set steps [split $cfg(STEPS) ","]
set case_dir [file normalize $cfg(CASE)]
puts "INFO: lj_forces HLS run: [array get cfg]"

if {[string first " " "$here$case_dir"] >= 0} {
    puts "ERROR: Vitis splits options at spaces; move the repository to a path without spaces."
    exit 1
}
if {([lsearch $steps csim] >= 0 || [lsearch $steps cosim] >= 0) && ![file isdirectory $case_dir]} {
    puts "ERROR: test vectors '$case_dir' not found; run scripts/gen_vectors.py first."
    exit 1
}

open_project $cfg(PROJECT)
set_top lj_forces
# -ffp-contract=off: no fused multiply-add in C simulation, to match the Python model.
add_files [file join $here lj_kernel.cpp] -cflags "-DNF=$cfg(NF)" -csimflags "-ffp-contract=off"
add_files -tb [file join $here tb_lj_kernel.cpp] \
    -cflags "-DNF=$cfg(NF)" -csimflags "-ffp-contract=off"

open_solution -reset $cfg(SOLUTION) -flow_target vivado
set_part $cfg(PART)
create_clock -period $cfg(PERIOD) -name default

if {[lsearch $steps csim]   >= 0} { csim_design -argv $case_dir }
if {[lsearch $steps csynth] >= 0} { csynth_design }
if {[lsearch $steps cosim]  >= 0} { cosim_design -argv $case_dir -trace_level none }
# Vivado synthesis, place and route of the IP alone: real resources and timing.
if {[lsearch $steps impl]   >= 0} { export_design -flow impl -rtl verilog -format ip_catalog }
if {[lsearch $steps export] >= 0} {
    export_design -format ip_catalog -description "Lennard-Jones force accelerator (NF=$cfg(NF))" \
        -vendor "ece9463" -library "hls" -version "1.0"
}
exit
