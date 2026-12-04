#!/bin/bash
# Test script for multi-GPU NCCL training
# Run with: mpirun -np 2 ./test_nccl.sh

set -e

echo "========================================"
echo "Tropical Multi-GPU NCCL Test"
echo "========================================"

# Check if NCCL is available
if ! pkg-config --exists nccl; then
    echo "NCCL not found, skipping multi-GPU test"
    exit 0
fi

# Check GPU count
gpu_count=$(nvidia-smi -L | wc -l)
if [ "$gpu_count" -lt 2 ]; then
    echo "Less than 2 GPUs available, skipping multi-GPU test"
    exit 0
fi

echo "Found $gpu_count GPUs"

# Compile
nvcc -std=c++17 -I/usr/include -L/usr/lib/x86_64-linux-gnu \
    -lmpi -lnccl tropical_nccl.cu -o tropical_nccl

# Run with 2 processes
mpirun -np 2 ./tropical_nccl

echo "========================================"
echo "Multi-GPU test completed"
echo "========================================"
