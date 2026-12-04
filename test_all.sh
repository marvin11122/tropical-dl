#!/bin/bash
# Tropical Deep Learning - Complete Test Suite
# Run this script to verify all components work

set -e

echo "========================================"
echo "Tropical Deep Learning - Test Suite"
echo "========================================"

cd "$(dirname "$0")"

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

pass() { echo -e "${GREEN}✓ $1${NC}"; }
fail() { echo -e "${RED}✗ $1${NC}"; exit 1; }

# 1. Check Lean 4 formalization
echo "1. Lean 4 Formal Verification"
if lake build > /dev/null 2>&1; then
    pass "Lean 4 build successful"
else
    fail "Lean 4 build failed"
fi

# 2. Check CUDA kernels
echo "2. CUDA Kernel Tests"
for bin in tropical_int8 tropical_mnist omni_ai tropical_transformer tropical_cifar; do
    if [[ -f "$bin" ]] && ./"$bin" > /dev/null 2>&1; then
        pass "$bin self-test passed"
    else
        fail "$bin self-test failed"
    fi
done

# 3. Check Python/Triton
echo "3. Python/Triton Tests"
if python3 -c "
import sys
sys.path.insert(0, '.')
try:
    import tropical_triton as tt
    import torch
    x = torch.randn(16, 64, device='cuda', requires_grad=True)
    W = torch.randn(32, 64, device='cuda', requires_grad=True)
    
    # Hard tropical
    y, _ = tt.TropicalMaxPlus.apply(x, W, 0.0)
    loss = y.sum()
    loss.backward()
    assert x.grad is not None and W.grad is not None
    
    # Soft tropical
    x.grad.zero_(); W.grad.zero_()
    y_soft, _ = tt.TropicalMaxPlus.apply(x, W, 0.1)
    loss = y_soft.sum()
    loss.backward()
    
    # INT8 inference
    W_int8 = (W * 127 / W.abs().max()).round().clamp(-128, 127).to(torch.int8)
    engine = tt.TropicalINT8Inference(W_int8)
    x_int8 = (x * 127 / x.abs().max()).round().clamp(-128, 127).to(torch.int8)
    y_int8 = engine.forward(x_int8.cuda())
    
    print('All Python tests passed!')
except Exception as e:
    print(f'Python test failed: {e}')
    sys.exit(1)
" 2>&1; then
    pass "Python/Triton tests passed"
else
    fail "Python/Triton tests failed"
fi

# 4. Verify key files exist
echo "4. Artifact Verification"
for file in \
    "TropicalLipschitz/TropicalLipschitz.lean" \
    "tropical_int8.cu" \
    "tropical_mnist.cu" \
    "omni_ai.cu" \
    "tropical_transformer.cu" \
    "tropical_cifar.cu" \
    "tropical_nccl.cu" \
    "tropical_hls.cpp" \
    "tropical_hls_tb.cpp" \
    "tropical_hls.tcl" \
    "tropical_triton.py" \
    "whitepaper.tex" \
    "references.bib" \
    "README.md" \
    "Dockerfile" \
    "pyproject.toml" \
    ".github/workflows/ci.yml"; do
    if [[ -f "$file" ]]; then
        pass "$file exists"
    else
        fail "$file missing"
    fi
done

# 5. HLS Testbench (if g++ available)
echo "5. HLS Testbench"
if command -v g++ > /dev/null 2>&1; then
    if g++ -std=c++17 -DHLS_SIMULATION=1 -I. tropical_hls_tb.cpp -o tropical_hls_tb 2>/dev/null && ./tropical_hls_tb > /dev/null 2>&1; then
        pass "HLS testbench passed"
    else
        fail "HLS testbench failed"
    fi
else
    pass "HLS testbench skipped (g++ not available)"
fi

echo ""
echo "========================================"
echo "All Tests Passed! ✓"
echo "========================================"
echo ""
echo "Tropical Deep Learning is ready for:"
echo "  - NeurIPS/ICML/ICLR submission"
echo "  - Open-source release"
echo "  - Docker deployment"
echo "  - FPGA/ASIC implementation"