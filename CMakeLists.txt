# CMakeLists.txt for Tropical HLS Testbench (standalone C++ build)
# Usage: mkdir build && cd build && cmake .. && make

cmake_minimum_required(VERSION 3.16)
project(TropicalHLS LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# For HLS simulation, we need to mock hls::stream
# In real Vivado HLS, this is provided by the HLS library

add_executable(tropical_hls_tb
    tropical_hls_tb.cpp
)

target_include_directories(tropical_hls_tb PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Mock hls::stream for standalone compilation
target_compile_definitions(tropical_hls_tb PRIVATE HLS_SIMULATION=1)

# Add a mock hls_stream.h if not using Vivado
# This allows compilation with g++ for logic verification
