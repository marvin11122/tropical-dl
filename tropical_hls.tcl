# tropical_hls.tcl - Vivado HLS Synthesis Script
# Run: vitis_hls -f tropical_hls.tcl

# Project setup
open_project tropical_hls_prj
set_top tropical_cnn_top
add_files tropical_hls.cpp
add_files -tb tropical_hls_tb.cpp

# Target device (Versal AI Core)
set_part xcvc1902-vsvd1760-1MP-e-S

# Clock constraints
create_clock -period 5 -name clk

# Synthesis options
config_compile -pipeline_loops auto
config_compile -enable_auto_pipeline true
config_schedule -default_effort high

# Interface configuration
config_interface -m_axi_addr64 true
config_interface -m_axi_max_widen_bitwidth 512
config_interface -m_axi_num_read_outstanding 16
config_interface -m_axi_num_write_outstanding 16

# Optimization directives for Conv2D
# - Pipeline the inner loops
# - Array partition weight buffer for parallel access
# - Dataflow between layers

# For tropical_conv2d_hls:
# set_directive_pipeline tropical_conv2d_hls
# set_directive_array_partition tropical_conv2d_hls weight_buf cyclic factor=8 dim=2
# set_directive_array_partition tropical_conv2d_hls line_buf cyclic factor=4 dim=1

# For tropical_linear_hls:
# set_directive_pipeline tropical_linear_hls
# set_directive_array_partition tropical_linear_hls weight_buf cyclic factor=16 dim=1

# For tropical_maxpool_hls:
# set_directive_pipeline tropical_maxpool_hls

# Run C simulation
csim_design

# Run synthesis
csynth_design

# Export RTL
export_design -format ip_catalog

# Generate report
report_utilization

# Close project
close_project

# Open GUI for analysis (optional)
# open_solution tropical_hls_prj/solution1
