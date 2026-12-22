# Vivado Batch Block Design & Bitstream Build Script for AMD Kria KR260
# Integrates the exported Vitis HLS IP (quadrotor_hls) with the Zynq UltraScale+
# MPSoC PS over AXI4-Lite (M_AXI_HPM0_FPD) and generates .bit + .xsa.
#
# Prerequisite:
#   Run `vitis_hls -f scripts/build_hls.tcl` first so build_hls/.../impl/ip exists.
#
# Usage from repository root:
#   vivado -mode batch -source scripts/build_vivado.tcl
#
# Optional environment variables:
#   JOBS=8        vivado -mode batch -source scripts/build_vivado.tcl
#   CLK_MHZ=100   vivado -mode batch -source scripts/build_vivado.tcl

set proj_name  "quadrotor_vivado_proj"
set bd_name    "system"
set fpga_part  "xck26-sfvc784-2LV-c"
set ip_repo    [file normalize "build_hls/quadrotor_hls_proj/solution1/impl/ip"]
set base_addr  "0xA0000000"
set addr_range "64K"
set clk_mhz    100
set num_jobs   4

if {[info exists ::env(JOBS)] && $::env(JOBS) ne ""} {
    set num_jobs $::env(JOBS)
}
if {[info exists ::env(CLK_MHZ)] && $::env(CLK_MHZ) ne ""} {
    set clk_mhz $::env(CLK_MHZ)
}

if {![file isdirectory $ip_repo]} {
    puts "\[ERROR\] HLS IP repo not found at: $ip_repo"
    puts "        Run: vitis_hls -f scripts/build_hls.tcl"
    exit 1
}

puts "============================================================"
puts " Vivado Build:    $proj_name ($fpga_part)"
puts " HLS IP Repo:     $ip_repo"
puts " AXI Base Addr:   $base_addr ($addr_range)"
puts " PL Clock:        ${clk_mhz} MHz"
puts " Jobs:            $num_jobs"
puts "============================================================"

file mkdir build_vivado
cd build_vivado

create_project -force $proj_name ./$proj_name -part $fpga_part

# Use KR260 board preset if board files are installed locally
set kr260_boards [get_board_parts -quiet *kr260*]
if {[llength $kr260_boards] > 0} {
    set board_part [lindex $kr260_boards 0]
    puts ">>> Applying KR260 board part: $board_part"
    set_property board_part $board_part [current_project]
} else {
    puts "\[WARN\] KR260 board files not found; continuing with part $fpga_part only."
}

# Register Vitis HLS exported IP repository
set_property ip_repo_paths [list $ip_repo] [current_project]
update_ip_catalog

# Create Block Design
create_bd_design $bd_name

# 1. Zynq UltraScale+ MPSoC Processing System
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:* zynq_ultra_ps_e_0]
if {[llength $kr260_boards] > 0} {
    apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
        -config {apply_board_preset "1"} $ps
}

set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH {32} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $clk_mhz \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__NUM_F2P0__INTR__INPUTS {0} \
] $ps

# 2. Quadrotor DRL HLS AXI4-Lite Accelerator IP
set hls_ip [create_bd_cell -type ip -vlnv itb.stei:uav_drl:quadrotor_hls:1.0 quadrotor_hls_0]

# 3. Connect AXI4-Lite interface, clock, and reset via automation
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config { \
        Clk_master {Auto} \
        Clk_slave  {Auto} \
        Clk_xbar   {Auto} \
        Master     {/zynq_ultra_ps_e_0/M_AXI_HPM0_FPD} \
        Slave      {/quadrotor_hls_0/s_axi_control} \
        ddr_seg    {Auto} \
        intc_ip    {New AXI Interconnect} \
        master_apm {0} \
    } [get_bd_intf_pins quadrotor_hls_0/s_axi_control]

# Ensure deterministic AXI base address matching deployment/fpga/firmware/uav_drl.dtsi
set seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] *quadrotor_hls*]
if {[llength $seg] > 0} {
    set_property offset $base_addr $seg
    set_property range  $addr_range $seg
    puts ">>> Assigned AXI4-Lite address: $base_addr (range $addr_range)"
} else {
    puts "\[WARN\] Could not auto-locate quadrotor_hls address segment; verify in Address Editor."
}

validate_bd_design
save_bd_design

# Generate HDL wrapper and set as top
make_wrapper -files [get_files ./${proj_name}/${proj_name}.srcs/sources_1/bd/${bd_name}/${bd_name}.bd] -top
add_files -norecurse ./${proj_name}/${proj_name}.gen/sources_1/bd/${bd_name}/hdl/${bd_name}_wrapper.v
set_property top ${bd_name}_wrapper [current_fileset]
update_compile_order -fileset sources_1

# Run Synthesis, Implementation, and Bitstream Generation
puts ">>> Launching implementation and write_bitstream (-jobs $num_jobs)..."
launch_runs impl_1 -to_step write_bitstream -jobs $num_jobs
wait_on_run impl_1

set impl_status [get_property STATUS [get_runs impl_1]]
if {$impl_status ne "write_bitstream Complete!"} {
    puts "\[ERROR\] Vivado implementation failed: $impl_status"
    exit 1
}

# Copy .bit and export .xsa to predictable paths for scripts/package_kria_fw.sh
set bit_src "./${proj_name}/${proj_name}.runs/impl_1/${bd_name}_wrapper.bit"
file copy -force $bit_src ./uav_drl.bit
write_hw_platform -fixed -include_bit -force -file ./uav_drl.xsa

puts "============================================================"
puts " \[OK\] Vivado build complete!"
puts "   Bitstream: build_vivado/uav_drl.bit"
puts "   XSA:       build_vivado/uav_drl.xsa"
puts " Next step:"
puts "   ./scripts/package_kria_fw.sh build_vivado/uav_drl.bit"
puts "============================================================"

exit
