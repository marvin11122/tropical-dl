# Tropical Deep Learning - Reproducible Docker Environment
# =======================================================
# Build: docker build -t tropical-dl .
# Run:   docker run --gpus all -it tropical-dl

FROM nvidia/cuda:12.2-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    wget \
    build-essential \
    cmake \
    python3 \
    python3-pip \
    python3-venv \
    libopenmpi-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Lean 4 via elan
RUN curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh -s -- -y
ENV PATH="/root/.elan/bin:${PATH}"
RUN elan toolchain install leanprover/lean4:v4.11.0
RUN elan default leanprover/lean4:v4.11.0

# Python dependencies
COPY pyproject.toml /tmp/
RUN pip install --no-cache-dir --upgrade pip setuptools wheel
RUN pip install --no-cache-dir -e /tmp/.

# Install tropical-dl in development mode
WORKDIR /workspace
COPY . /workspace/tropical-dl
RUN pip install --no-cache-dir -e /workspace/tropical-dl

# Build Lean 4 formalization
WORKDIR /workspace/tropical-dl
RUN lake build

# Build CUDA kernels
RUN nvcc -O3 -arch=sm_61 -std=c++17 tropical_int8.cu -o tropical_int8
RUN nvcc -O3 -arch=sm_61 -std=c++17 tropical_mnist.cu -o tropical_mnist
RUN nvcc -O3 -arch=sm_61 -std=c++17 omni_ai.cu -o omni_ai

# Default command
CMD ["/bin/bash"]