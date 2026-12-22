# Build the PYNQ overlay (lj.bit + lj.hwh) for a Pynq-Z2. Not yet run.
#
#   vivado -mode batch -source hw/build_overlay.tcl -tclargs <exported-ip-dir>
#   e.g. hls/lj_prj/sol_nf16/impl/ip, from hls/run_hls.tcl with STEPS=csynth,export
#
#   PS M_AXI_GP0 --> lj_forces s_axi_control
#   lj_forces m_axi_gmem0 (read), m_axi_gmem1 (write) --> SmartConnect --> S_AXI_HP0 --> DDR
#
# Output, in hw/overlay/: lj.bit, lj.hwh, utilization.rpt, timing.rpt

set ip_repo [lindex $argv 0]
if {$ip_repo eq ""} {
    puts "ERROR: pass the exported HLS IP directory with -tclargs"
    exit 1
}

set part      xc7z020clg400-1
set proj_dir  [file normalize ./hw/build]
set out_dir   [file normalize ./hw/overlay]
set clk_mhz   100

create_project lj_overlay $proj_dir -part $part -force

# The board preset sets DDR timing and MIO pins; PS7 defaults may not match the board.
if {[llength [get_board_parts -quiet tul.com.tw:pynq-z2:part0:*]] > 0} {
    set_property board_part [lindex [get_board_parts tul.com.tw:pynq-z2:part0:*] end] [current_project]
    set use_board_preset 1
} else {
    puts "WARNING: Pynq-Z2 board files not found; using PS7 defaults."
    set use_board_preset 0
}

set_property ip_repo_paths [file normalize $ip_repo] [current_project]
update_ip_catalog

create_bd_design "lj"

# --- Zynq processing system ---
set ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 ps7]
if {$use_board_preset} {
    apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
        -config {make_external "FIXED_IO, DDR" apply_board_preset "1"} $ps7
} else {
    apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
        -config {make_external "FIXED_IO, DDR" apply_board_preset "0"} $ps7
}
# 64-bit HP0 port and PL clock.
set_property -dict [list \
    CONFIG.PCW_USE_S_AXI_HP0 {1} \
    CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $clk_mhz \
] $ps7

# --- The accelerator ---
# VLNV from export_design in hls/run_hls.tcl.
set lj [create_bd_cell -type ip -vlnv ece6463:hls:lj_forces:1.0 lj_forces_0]

# Control: GP0 -> AXI-Lite.
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Master "/ps7/M_AXI_GP0" Clk "Auto"} [get_bd_intf_pins $lj/s_axi_control]

# Data: both masters -> SmartConnect (128 to 64 bits) -> HP0.
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Slave "/ps7/S_AXI_HP0" Clk "Auto"} [get_bd_intf_pins $lj/m_axi_gmem0]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Slave "/ps7/S_AXI_HP0" Clk "Auto"} [get_bd_intf_pins $lj/m_axi_gmem1]

assign_bd_address
validate_bd_design
save_bd_design

# --- Synthesize, implement, write bitstream ---
set bd_file [get_files lj.bd]
make_wrapper -files $bd_file -top
add_files -norecurse [file join $proj_dir lj_overlay.gen sources_1 bd lj hdl lj_wrapper.v]
set_property top lj_wrapper [current_fileset]

launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1

# --- Collect the PYNQ overlay files ---
file mkdir $out_dir
set bit [glob [file join $proj_dir lj_overlay.runs impl_1 *.bit]]
set hwh [glob [file join $proj_dir lj_overlay.gen sources_1 bd lj hw_handoff lj.hwh]]
file copy -force $bit [file join $out_dir lj.bit]
file copy -force $hwh [file join $out_dir lj.hwh]

open_run impl_1
report_utilization -file [file join $out_dir utilization.rpt]
report_timing_summary -file [file join $out_dir timing.rpt]

puts "Overlay written to $out_dir"
