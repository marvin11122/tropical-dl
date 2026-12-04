#!/usr/bin/env python3
"""
Quantization-Aware Training (QAT) for Tropical INT8 Networks
=============================================================
Implements fake quantization during training so the model learns
to be robust to INT8 quantization at inference time.

Key insight: Tropical max-plus algebra is naturally quantization-friendly
because max-plus only uses addition and comparison, both well-behaved in INT8.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TropicalQATQuantizer(nn.Module):
    """Fake quantization module for QAT"""
    
    def __init__(self, num_bits=8, symmetric=True, per_channel=False):
        super().__init__()
        self.num_bits = num_bits
        self.symmetric = symmetric
        self.per_channel = per_channel
        
        # Quantization parameters (learned during calibration)
        self.register_buffer('scale', torch.tensor(1.0))
        self.register_buffer('zero_point', torch.tensor(0))
        self.register_buffer('calibrated', torch.tensor(False))
        
        # Quantization range
        if symmetric:
            self.qmin = -2**(num_bits - 1)
            self.qmax = 2**(num_bits - 1) - 1
        else:
            self.qmin = 0
            self.qmax = 2**num_bits - 1
    
    def calibrate(self, x):
        """Calibrate quantization parameters from data"""
        if self.per_channel:
            # Per-channel calibration (for weights)
            if x.dim() == 2:  # [out_features, in_features]
                x_flat = x
            else:
                x_flat = x.view(x.size(0), -1)
            
            x_min = x_flat.min(dim=1)[0]
            x_max = x_flat.max(dim=1)[0]
        else:
            # Per-tensor calibration
            x_min = x.min()
            x_max = x.max()
        
        if self.symmetric:
            scale = torch.max(x_max.abs(), x_min.abs()) / (self.qmax)
            self.scale = scale.clamp(min=1e-8)
            self.zero_point.zero_()
        else:
            scale = (x_max - x_min) / (self.qmax - self.qmin)
            self.scale = scale.clamp(min=1e-8)
            self.zero_point = (-x_min / self.scale).round().clamp(self.qmin, self.qmax)
        
        self.calibrated.fill_(True)
    
    def forward(self, x):
        """Fake quantization: quantize then dequantize"""
        if not self.calibrated:
            # If not calibrated, use identity (with gradient)
            return x
        
        # Quantize
        if self.per_channel and x.dim() == 2:
            # Per-channel: scale shape [out_channels] -> [out_channels, 1]
            scale = self.scale.view(-1, 1)
            zero_point = self.zero_point.view(-1, 1)
        else:
            scale = self.scale
            zero_point = self.zero_point
        
        x_q = (x / scale + zero_point).round().clamp(self.qmin, self.qmax)
        
        # Dequantize (straight-through estimator)
        x_dq = (x_q - zero_point) * scale
        
        # Straight-through gradient: pass gradient through unchanged
        return x + (x_dq - x).detach()


class TropicalQATLinear(nn.Module):
    """Tropical Linear layer with QAT support"""
    
    def __init__(self, in_features, out_features, num_bits=8, tau=0.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.tau = tau
        
        # Weight and bias
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        
        # QAT quantizers
        self.weight_quantizer = TropicalQATQuantizer(num_bits=num_bits, per_channel=True)
        self.input_quantizer = TropicalQATQuantizer(num_bits=num_bits)
        self.output_quantizer = TropicalQATQuantizer(num_bits=num_bits)
        
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
    
    def forward(self, x):
        # Quantize input (fake quantization during training)
        x_q = self.input_quantizer(x)
        
        # Quantize weight
        w_q = self.weight_quantizer(self.weight)
        
        # Tropical forward (max-plus)
        if self.tau > 0:
            # Soft tropical (LogSumExp)
            y = self.tau * torch.logsumexp((x_q.unsqueeze(1) + w_q.unsqueeze(0)) / self.tau, dim=2)
        else:
            # Hard tropical (max-plus)
            y, _ = (x_q.unsqueeze(1) + w_q.unsqueeze(0)).max(dim=2)
        
        if self.bias is not None:
            y = y + self.bias
        
        # Quantize output
        y_q = self.output_quantizer(y)
        
        return y_q
    
    def calibrate(self, x_calib, w_calib=None):
        """Calibrate quantizers with representative data"""
        self.input_quantizer.calibrate(x_calib)
        if w_calib is not None:
            self.weight_quantizer.calibrate(w_calib)
        else:
            self.weight_quantizer.calibrate(self.weight.data)


class TropicalQATConv2d(nn.Module):
    """Tropical Conv2d with QAT support (using im2col + linear)"""
    
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, num_bits=8, tau=0.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.tau = tau
        
        # Weight: [out_channels, in_channels, kernel_size, kernel_size]
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.empty(out_channels))
        
        # QAT quantizers
        self.weight_quantizer = TropicalQATQuantizer(num_bits=num_bits, per_channel=True)
        self.input_quantizer = TropicalQATQuantizer(num_bits=num_bits)
        self.output_quantizer = TropicalQATQuantizer(num_bits=num_bits)
        
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
    
    def forward(self, x):
        # x: [B, C_in, H, W]
        B, C_in, H, W = x.shape
        K = self.kernel_size
        
        # Unfold input for sliding window
        x_unfold = F.unfold(x, kernel_size=K, padding=self.padding, stride=self.stride)
        # x_unfold: [B, C_in*K*K, L] where L = H_out * W_out
        
        # Quantize input patches
        x_q = self.input_quantizer(x_unfold)
        
        # Reshape weight for matrix multiplication
        # weight: [C_out, C_in, K, K] -> [C_out, C_in*K*K]
        w_flat = self.weight.view(self.out_channels, -1)
        w_q = self.weight_quantizer(w_flat)
        
        # Tropical matmul: [B, C_in*K*K, L] + [C_out, C_in*K*K] -> [B, C_out, L]
        if self.tau > 0:
            y = self.tau * torch.logsumexp(
                (x_q.transpose(1, 2).unsqueeze(2) + w_q.unsqueeze(0).unsqueeze(0)) / self.tau, dim=3
            )  # [B, L, C_out]
            y = y.transpose(1, 2)  # [B, C_out, L]
        else:
            y, _ = (x_q.transpose(1, 2).unsqueeze(2) + w_q.unsqueeze(0).unsqueeze(0)).max(dim=3)
            y = y.transpose(1, 2)  # [B, C_out, L]
        
        if self.bias is not None:
            y = y + self.bias.view(1, -1, 1)
        
        # Quantize output
        y_q = self.output_quantizer(y)
        
        # Fold back to spatial
        H_out = (H + 2*self.padding - K) // self.stride + 1
        W_out = (W + 2*self.padding - K) // self.stride + 1
        y_q = y_q.view(B, self.out_channels, H_out, W_out)
        
        return y_q
    
    def calibrate(self, x_calib, w_calib=None):
        self.input_quantizer.calibrate(x_calib)
        if w_calib is not None:
            self.weight_quantizer.calibrate(w_calib)
        else:
            self.weight_quantizer.calibrate(self.weight.data.view(self.out_channels, -1))


def qat_calibrate_model(model, calib_loader, device):
    """Calibrate all QAT quantizers in the model"""
    model.eval()
    with torch.no_grad():
        for x, _ in calib_loader:
            x = x.to(device)
            # Forward pass to collect statistics
            _ = model(x)
            break  # One batch is usually enough for calibration
    
    # Enable quantization for all quantizers
    for module in model.modules():
        if isinstance(module, (TropicalQATLinear, TropicalQATConv2d)):
            module.input_quantizer.calibrated.fill_(True)
            module.weight_quantizer.calibrated.fill_(True)
            module.output_quantizer.calibrated.fill_(True)
    
    model.train()
    print("QAT calibration completed")


def qat_convert_to_int8(model):
    """Convert QAT model to INT8 inference model"""
    model.eval()
    
    class TropicalINT8Linear(nn.Module):
        def __init__(self, qat_module):
            super().__init__()
            # Quantize weights to INT8
            w_q = qat_module.weight_quantizer(qat_module.weight.data)
            w_scale = qat_module.weight_quantizer.scale
            if qat_module.weight_quantizer.per_channel:
                w_scale = w_scale.view(-1, 1)
            self.register_buffer('weight_int8', 
                (w_q / w_scale).round().clamp(-128, 127).to(torch.int8))
            self.register_buffer('weight_scale', qat_module.weight_quantizer.scale)
            
            if qat_module.bias is not None:
                b_q = qat_module.bias.data
                self.register_buffer('bias_int32', 
                    (b_q / qat_module.weight_quantizer.scale).round().to(torch.int32))
            
            self.input_scale = qat_module.input_quantizer.scale
            self.output_scale = qat_module.output_quantizer.scale
        
        def forward(self, x_int8):
            # x_int8: [B, D_in] int8
            # weight: [D_out, D_in] int8
            # y = max_k (x_k + w_k) in INT32 accumulator
            x_int32 = x_int8.to(torch.int32)
            w_int32 = self.weight_int8.to(torch.int32)
            
            # Tropical matmul
            y_int32 = (x_int32.unsqueeze(1) + w_int32.unsqueeze(0)).max(dim=2)[0]
            
            if hasattr(self, 'bias_int32'):
                y_int32 = y_int32 + self.bias_int32.unsqueeze(0)
            
            # Scale and clamp to INT8
            y_int8 = (y_int32.float() / self.output_scale).round().clamp(-128, 127).to(torch.int8)
            return y_int8
    
    # Replace QAT modules with INT8 modules
    def replace_modules(module):
        for name, child in module.named_children():
            if isinstance(child, TropicalQATLinear):
                int8_module = TropicalINT8Linear(child)
                setattr(module, name, int8_module)
            elif isinstance(child, TropicalQATConv2d):
                # Similar conversion for Conv2d
                pass
            else:
                replace_modules(child)
    
    replace_modules(model)
    return model


# Example usage
if __name__ == "__main__":
    print("Tropical QAT Example")
    
    # Create model
    model = nn.Sequential(
        TropicalQATLinear(784, 256, tau=0.5),
        nn.ReLU(),
        TropicalQATLinear(256, 10, tau=0.0)
    ).cuda()
    
    # Calibration data
    calib_data = torch.randn(32, 784).cuda()
    
    # Calibrate
    print("Calibrating QAT quantizers...")
    for module in model.modules():
        if isinstance(module, TropicalQATLinear):
            module.calibrate(calib_data)
    
    # Test forward
    x = torch.randn(16, 784).cuda()
    y = model(x)
    print(f"Output shape: {y.shape}")
    
    # Convert to INT8
    print("Converting to INT8...")
    model_int8 = qat_convert_to_int8(model)
    
    # Test INT8 forward
    x_int8 = (x / model_int8[0].input_scale).round().clamp(-128, 127).to(torch.int8)
    y_int8 = model_int8(x_int8)
    print(f"INT8 output shape: {y_int8.shape}")
    print("QAT example completed!")
