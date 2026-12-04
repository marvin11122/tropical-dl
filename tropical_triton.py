#!/usr/bin/env python3
"""
Tropical (Max-Plus) Layers for PyTorch via Triton
Zero-multiplication inference using max-plus algebra
"""

import torch
import triton
import triton.language as tl

# ============================================================================
# Triton Kernel: Max-Plus Forward (τ = 0, hard tropical)
# ============================================================================
@triton.jit
def tropical_max_plus_fwd_kernel(
    x_ptr,      # [B, IN] input
    W_ptr,      # [OUT, IN] weights
    y_ptr,      # [B, OUT] output
    argmax_ptr, # [B, OUT] argmax indices (optional)
    B, IN, OUT,
    BLOCK_SIZE: tl.constexpr,
):
    """Max-plus forward: y[b, o] = max_k (x[b, k] + W[o, k])"""
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    
    # Each program handles multiple (b, o) pairs
    for idx in range(pid, B * OUT, num_programs):
        b = idx // OUT
        o = idx % OUT
        
        max_val = -1e30
        max_idx = 0
        
        # Loop over input dimension in blocks
        for k_start in range(0, IN, BLOCK_SIZE):
            k_end = tl.minimum(k_start + BLOCK_SIZE, IN)
            k_offsets = k_start + tl.arange(0, BLOCK_SIZE)
            mask = k_offsets < IN
            
            # Load x[b, k] and W[o, k]
            x_vals = tl.load(x_ptr + b * IN + k_offsets, mask=mask, other=-1e30)
            w_vals = tl.load(W_ptr + o * IN + k_offsets, mask=mask, other=-1e30)
            
            # Tropical multiplication: x + W
            sums = x_vals + w_vals
            
            # Max reduction within block
            block_max = tl.max(sums, axis=0)
            block_argmax = tl.argmax(sums, axis=0)
            
            # Update global max
            is_new_max = block_max > max_val
            max_val = tl.where(is_new_max, block_max, max_val)
            max_idx = tl.where(is_new_max, k_start + block_argmax, max_idx)
        
        # Store results
        tl.store(y_ptr + b * OUT + o, max_val)
        if argmax_ptr:
            tl.store(argmax_ptr + b * OUT + o, max_idx)


# ============================================================================
# Triton Kernel: Max-Plus Backward (τ = 0, hard tropical)
# ============================================================================
@triton.jit
def tropical_max_plus_bwd_kernel(
    go_ptr,     # [B, OUT] gradient w.r.t. output
    x_ptr,      # [B, IN] input
    W_ptr,      # [OUT, IN] weights
    argmax_ptr, # [B, OUT] argmax indices from forward
    gx_ptr,     # [B, IN] gradient w.r.t. input (optional)
    gW_ptr,     # [OUT, IN] gradient w.r.t. weights
    B, IN, OUT,
):
    """Max-plus backward: gradient scatters to argmax index"""
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    
    for idx in range(pid, B * OUT, num_programs):
        b = idx // OUT
        o = idx % OUT
        
        g = tl.load(go_ptr + idx)
        k = tl.load(argmax_ptr + idx)
        
        # Scatter to input gradient
        if gx_ptr:
            tl.atomic_add(gx_ptr + b * IN + k, g)
        
        # Scatter to weight gradient
        tl.atomic_add(gW_ptr + o * IN + k, g)


# ============================================================================
# Triton Kernel: LogSumExp Forward (τ > 0, soft tropical)
# ============================================================================
@triton.jit
def tropical_logsumexp_fwd_kernel(
    x_ptr, W_ptr, y_ptr, B, IN, OUT, tau, BLOCK_SIZE: tl.constexpr
):
    """Soft tropical forward: y = tau * log(sum_k(exp((x + W)/tau)))"""
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    
    for idx in range(pid, B * OUT, num_programs):
        b = idx // OUT
        o = idx % OUT
        
        max_val = -1e30
        acc = 0.0
        
        for k_start in range(0, IN, BLOCK_SIZE):
            k_end = tl.minimum(k_start + BLOCK_SIZE, IN)
            k_offsets = k_start + tl.arange(0, BLOCK_SIZE)
            mask = k_offsets < IN
            
            x_vals = tl.load(x_ptr + b * IN + k_offsets, mask=mask, other=-1e30)
            w_vals = tl.load(W_ptr + o * IN + k_offsets, mask=mask, other=-1e30)
            
            sums = x_vals + w_vals
            shifted = (sums - max_val) / tau
            exp_vals = tl.exp(shifted)
            
            # Update max
            block_max = tl.max(sums, axis=0)
            is_new_max = block_max > max_val
            max_val = tl.where(is_new_max, block_max, max_val)
            # Adjust accumulator for new max
            acc = tl.where(is_new_max, acc * tl.exp((max_val - block_max) / tau) + tl.sum(exp_vals, axis=0), acc + tl.sum(exp_vals, axis=0))
        
        y_val = max_val + tau * tl.log(acc)
        tl.store(y_ptr + idx, y_val)


# ============================================================================
# PyTorch Autograd Wrapper
# ============================================================================
class TropicalMaxPlus(torch.autograd.Function):
    """Hard tropical (max-plus) layer with autograd support"""
    
    @staticmethod
    def forward(ctx, x, W, tau=0.0):
        """
        x: [B, IN]
        W: [OUT, IN]
        tau: temperature (0 = hard tropical)
        """
        B, IN = x.shape
        OUT = W.shape[0]
        
        assert x.is_cuda and W.is_cuda, "Tropical layers require CUDA tensors"
        assert x.dtype == torch.float32, "Only float32 supported"
        
        y = torch.empty(B, OUT, device=x.device, dtype=torch.float32)
        argmax = torch.empty(B, OUT, device=x.device, dtype=torch.int32)
        
        if tau > 0:
            # Soft tropical (LogSumExp)
            grid = min(1024, (B * OUT + 255) // 256)
            tropical_logsumexp_fwd_kernel[grid, 1](
                x, W, y, B, IN, OUT, tau, 256
            )
            ctx.save_for_backward(x, W, y)
            ctx.tau = tau
            return y, None
        else:
            # Hard tropical (max-plus)
            grid = min(1024, (B * OUT + 255) // 256)
            tropical_max_plus_fwd_kernel[grid, 1](
                x, W, y, argmax, B, IN, OUT, 256
            )
            ctx.save_for_backward(x, W, argmax)
            ctx.tau = 0.0
            return y, argmax
    
    @staticmethod
    def backward(ctx, grad_y, grad_argmax=None):
        if ctx.tau > 0:
            # Soft tropical backward
            x, W, y = ctx.saved_tensors
            B, IN = x.shape
            OUT = W.shape[0]
            tau = ctx.tau
            
            gx = torch.zeros_like(x)
            gW = torch.zeros_like(W)
            
            # Implement soft tropical backward
            # grad_x[b, k] = sum_o grad_y[b, o] * exp((x[b,k] + W[o,k] - y[b,o]) / tau)
            # grad_W[o, k] = sum_b grad_y[b, o] * exp((x[b,k] + W[o,k] - y[b,o]) / tau)
            
            # For efficiency, use PyTorch operations
            # [B, OUT, IN] = [B, 1, IN] + [1, OUT, IN]
            x_expanded = x.unsqueeze(1)  # [B, 1, IN]
            W_expanded = W.unsqueeze(0)  # [1, OUT, IN]
            y_expanded = y.unsqueeze(2)  # [B, OUT, 1]
            
            # p = exp((x + W - y) / tau)
            p = torch.exp((x_expanded + W_expanded - y_expanded) / tau)  # [B, OUT, IN]
            
            # grad_x = sum_o grad_y * p
            grad_y_expanded = grad_y.unsqueeze(2)  # [B, OUT, 1]
            gx = (grad_y_expanded * p).sum(dim=1)  # [B, IN]
            
            # grad_W = sum_b grad_y * p
            gW = (grad_y_expanded * p).sum(dim=0)  # [OUT, IN]
            
            return gx, gW, None
        else:
            # Hard tropical backward
            x, W, argmax = ctx.saved_tensors
            B, IN = x.shape
            OUT = W.shape[0]
            
            gx = torch.zeros_like(x)
            gW = torch.zeros_like(W)
            
            # Scatter gradients to argmax indices
            # grad_x[b, argmax[b,o]] += grad_y[b, o]
            # grad_W[o, argmax[b,o]] += grad_y[b, o]
            
            for b in range(B):
                for o in range(OUT):
                    k = argmax[b, o].item()
                    g = grad_y[b, o].item()
                    gx[b, k] += g
                    gW[o, k] += g
            
            return gx, gW, None


class TropicalLayer(torch.nn.Module):
    """PyTorch module for tropical (max-plus) layer"""
    
    def __init__(self, in_features, out_features, tau=0.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.tau = tau
        
        # Initialize weights
        self.weight = torch.nn.Parameter(
            torch.empty(out_features, in_features)
        )
        torch.nn.init.xavier_uniform_(self.weight)
    
    def forward(self, x):
        """x: [B, IN] -> y: [B, OUT]"""
        y, _ = TropicalMaxPlus.apply(x, self.weight, self.tau)
        return y
    
    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}, tau={self.tau}'


# ============================================================================
# Tropical Network Example
# ============================================================================
class TropicalNet(torch.nn.Module):
    """Example tropical network for MNIST"""
    
    def __init__(self, input_dim=784, hidden_dim=128, num_classes=10):
        super().__init__()
        self.layer1 = TropicalLayer(input_dim, hidden_dim, tau=0.5)
        self.layer2 = TropicalLayer(hidden_dim, num_classes, tau=0.0)
        
    def forward(self, x):
        # x: [B, 784]
        x = -x  # Negate for tropical (max-plus) convention
        x = self.layer1(x)
        x = -x  # Negate again
        x = self.layer2(x)
        return x


# ============================================================================
# Quantized INT8 Inference (Zero FP Multiplication)
# ============================================================================
class TropicalINT8Inference:
    """Zero-multiplication INT8 inference engine"""
    
    def __init__(self, weight_int8: torch.Tensor, bias_int8: torch.Tensor = None):
        """
        weight_int8: [OUT, IN] int8 weights
        bias_int8: [OUT] int8 bias (optional)
        """
        self.weight = weight_int8.to(torch.int8).cuda()
        self.bias = bias_int8.to(torch.int8).cuda() if bias_int8 is not None else None
        self.out_features, self.in_features = self.weight.shape
    
    def forward(self, x_int8: torch.Tensor) -> torch.Tensor:
        """
        x_int8: [B, IN] int8 input
        Returns: [B, OUT] int8 output
        """
        B, IN = x_int8.shape
        assert IN == self.in_features
        
        # Max-plus in INT32 accumulator
        # y[b, o] = max_k (x[b, k] + W[o, k]) + bias[o]
        
        # Expand for broadcasting: [B, 1, IN] + [1, OUT, IN] -> [B, OUT, IN]
        x_exp = x_int8.unsqueeze(1).to(torch.int32)  # [B, 1, IN]
        w_exp = self.weight.unsqueeze(0).to(torch.int32)  # [1, OUT, IN]
        
        # Tropical multiplication: x + W
        sums = x_exp + w_exp  # [B, OUT, IN]
        
        # Max reduction over IN dimension
        y, _ = sums.max(dim=2)  # [B, OUT]
        
        # Add bias
        if self.bias is not None:
            y = y + self.bias.to(torch.int32).unsqueeze(0)
        
        # Saturate to int8
        y = torch.clamp(y, -128, 127).to(torch.int8)
        
        return y


# ============================================================================
# Benchmark & Test
# ============================================================================
def benchmark_tropical():
    """Benchmark tropical layers vs standard linear"""
    import time
    
    B, IN, OUT = 256, 784, 256
    device = 'cuda'
    
    x = torch.randn(B, IN, device=device)
    W = torch.randn(OUT, IN, device=device)
    
    # Tropical (hard)
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(100):
        y_trop, _ = TropicalMaxPlus.apply(x, W, 0.0)
    torch.cuda.synchronize()
    trop_time = time.time() - start
    
    # Standard linear (for comparison)
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(100):
        y_lin = x @ W.t()
    torch.cuda.synchronize()
    lin_time = time.time() - start
    
    print(f"Tropical (max-plus): {trop_time*1000/100:.2f} ms/iter")
    print(f"Standard Linear:     {lin_time*1000/100:.2f} ms/iter")
    print(f"Speedup: {lin_time/trop_time:.2f}x")
    
    # Check correctness (both should give same result for linear)
    # Note: Tropical is NOT linear, so results differ
    print(f"Tropical output stats: mean={y_trop.mean():.4f}, std={y_trop.std():.4f}")
    print(f"Linear output stats:   mean={y_lin.mean():.4f}, std={y_lin.std():.4f}")


def test_int8_inference():
    """Test INT8 quantized inference"""
    torch.manual_seed(42)
    
    # Create test data
    B, IN, OUT = 32, 128, 64
    x_fp = torch.randn(B, IN)
    W_fp = torch.randn(OUT, IN)
    
    # Quantize to INT8 (simple scaling)
    scale = 127.0 / max(x_fp.abs().max(), W_fp.abs().max())
    x_int8 = (x_fp * scale).round().clamp(-128, 127).to(torch.int8)
    W_int8 = (W_fp * scale).round().clamp(-128, 127).to(torch.int8)
    
    # INT8 inference
    engine = TropicalINT8Inference(W_int8)
    y_int8 = engine.forward(x_int8.cuda())
    
    # Reference FP32
    y_fp_ref = TropicalMaxPlus.apply(x_fp.cuda(), W_fp.cuda(), 0.0)[0]
    y_int8_fp = (y_int8.to(torch.float32) / scale).cpu()
    
    print(f"INT8 inference output shape: {y_int8.shape}")
    print(f"FP32 reference shape: {y_fp_ref.shape}")
    print(f"Max abs diff: {(y_int8_fp - y_fp_ref.cpu()).abs().max():.4f}")
    print(f"Mean abs diff: {(y_int8_fp - y_fp_ref.cpu()).abs().mean():.4f}")


if __name__ == "__main__":
    print("=== Tropical PyTorch/Triton Demo ===\n")
    
    # Check CUDA availability
    if not torch.cuda.is_available():
        print("CUDA not available, skipping benchmarks")
    else:
        print("CUDA available, running benchmarks...\n")
        
        # Test basic forward/backward
        x = torch.randn(16, 64, device='cuda', requires_grad=True)
        W = torch.randn(32, 64, device='cuda', requires_grad=True)
        
        # Hard tropical
        y, argmax = TropicalMaxPlus.apply(x, W, 0.0)
        loss = y.sum()
        loss.backward()
        print(f"Hard tropical: x={x.shape}, W={W.shape} -> y={y.shape}")
        print(f"  grad_x: {x.grad.shape}, grad_W: {W.grad.shape}")
        
        # Soft tropical
        x.grad.zero_()
        W.grad.zero_()
        y_soft, _ = TropicalMaxPlus.apply(x, W, 0.1)
        loss = y_soft.sum()
        loss.backward()
        print(f"Soft tropical (tau=0.1): grad_x norm={x.grad.norm():.4f}")
        
        print("\n--- INT8 Inference Test ---")
        test_int8_inference()
        
        print("\n--- Benchmark ---")
        benchmark_tropical()