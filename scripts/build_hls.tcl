# Vitis HLS Build & IP Export Script for AMD Kria KR260 (xck26-sfvc784-2LV-c)
# Builds the runtime-writable weight quadrotor_hls AXI4-Lite IP core.
#
# Usage from repository root:
#   vitis_hls -f scripts/build_hls.tcl
#
# Optional environment variables:
#   RUN_COSIM=1 vitis_hls -f scripts/build_hls.tcl    # Also run C/RTL co-simulation
#   CLK_PERIOD=5.0 vitis_hls -f scripts/build_hls.tcl # Synthesize at 200 MHz (default: 10.0 ns = 100 MHz)

set proj_name  "quadrotor_hls_proj"
set sol_name   "solution1"
set top_func   "quadrotor_hls"
set fpga_part  "xck26-sfvc784-2LV-c"

set clk_period 10.0
if {[info exists ::env(CLK_PERIOD)] && $::env(CLK_PERIOD) ne ""} {
    set clk_period $::env(CLK_PERIOD)
}

set run_cosim 0
if {[info exists ::env(RUN_COSIM)] && $::env(RUN_COSIM) eq "1"} {
    set run_cosim 1
}

puts "============================================================"
puts " Vitis HLS Build: $top_func (Runtime-Writable Weights)"
puts " Target Part:     $fpga_part (AMD Kria KR260)"
puts " Clock Period:    ${clk_period} ns"
puts " Run C/RTL Cosim: $run_cosim"
puts "============================================================"

# Create / reset project inside build_hls/ (keeps repo root clean)
file mkdir build_hls
cd build_hls

open_project -reset $proj_name
set_top $top_func

# Design files (weights.h is NOT synthesized; weights are uploaded at runtime over AXI4-Lite)
add_files ../deployment/fpga/quadrotor_hls.cpp
add_files ../deployment/fpga/quadrotor_hls.h

# Testbench (loads weights.h into kernel over the runtime weight interface)
add_files -tb ../deployment/fpga/tb_quadrotor_hls.cpp
add_files -tb ../deployment/weights.h

open_solution -reset $sol_name -flow_target vivado
set_part $fpga_part
create_clock -period $clk_period -name default

# Step 1: C Simulation (bit-exact functional check + runtime reload check)
puts ">>> Running C Simulation (csim_design)..."
csim_design -clean

# Step 2: C Synthesis (C++ -> RTL + latency & resource report)
puts ">>> Running C Synthesis (csynth_design)..."
csynth_design

# Step 3: Optional C/RTL Co-Simulation (verifies generated Verilog matches C++)
if {$run_cosim} {
    puts ">>> Running C/RTL Co-Simulation (cosim_design)..."
    cosim_design -rtl verilog
}

# Step 4: Export AXI4-Lite IP core for Vivado Block Design
puts ">>> Exporting IP core (export_design)..."
export_design -format ip_catalog \
    -description "Quadrotor DRL 16-64-64-4 Q8.8 Policy Inference IP (Runtime-Writable Weights)" \
    -vendor "itb.stei" \
    -library "uav_drl" \
    -version "1.0"

# Copy generated register offset header into deployment/fpga/ for kria_client.c
set hw_hdr_candidates [glob -nocomplain \
    "${proj_name}/${sol_name}/impl/misc/drivers/${top_func}_v1_0/src/x${top_func}_hw.h" \
    "${proj_name}/${sol_name}/impl/ip/drivers/${top_func}_v1_0/src/x${top_func}_hw.h"]
if {[llength $hw_hdr_candidates] > 0} {
    set hw_hdr [lindex $hw_hdr_candidates 0]
    file copy -force $hw_hdr ../deployment/fpga/xquadrotor_hls_hw.h
    puts ">>> Copied register map header to deployment/fpga/xquadrotor_hls_hw.h"
} else {
    puts "\[WARN\] Could not auto-locate x${top_func}_hw.h; copy it manually into deployment/fpga/."
}

puts "============================================================"
puts " \[OK\] Done! Check reports at:"
puts "   build_hls/${proj_name}/${sol_name}/syn/report/quadrotor_hls_csynth.rpt"
puts "   build_hls/${proj_name}/${sol_name}/impl/ip/ (Vivado IP repo)"
puts "   deployment/fpga/xquadrotor_hls_hw.h (PS register offsets)"
puts "============================================================"

close_project
exit
