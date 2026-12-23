# Copy this script into the extracted generated bundle.
# vivado -mode batch -source port_xilinx.tcl -tclargs EXACT_PART BOARD.xdc
# Use correct board-specific clock / switch / LED pin mapping, not Basys3 XDC.
if {$argc != 2} {error "Provide exact target part and reviewed board XDC"}
set part [lindex $argv 0];set xdc [file normalize [lindex $argv 1]]
if {![file exists $xdc]} {error "Missing board XDC"}
cd [file normalize [file dirname [info script]]]
file mkdir build_port
read_verilog [list nst_int8_requant.v nst_cnn_snn_engine.v nst_basys3_cnn_snn.v]
read_xdc $xdc
synth_design -top nst_basys3_cnn_snn -part $part
report_utilization -file build_port/synth_utilization.rpt
opt_design
place_design
route_design
report_timing_summary -file build_port/timing.rpt
report_utilization -file build_port/utilization.rpt
write_checkpoint -force build_port/routed.dcp
# No auto bitstream generation. Review pin constraints, timing, DRC and fit.
