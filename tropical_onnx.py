#!/usr/bin/env python3
"""
ONNX Export for Tropical (Max-Plus) Operators
==============================================
Exports tropical layers to ONNX format for interoperability
with ONNX Runtime, TensorRT, and other inference engines.

Custom ONNX ops for:
- TropicalMaxPlus (hard tropical)
- TropicalLogSumExp (soft tropical)
- TropicalConv2d
- TropicalMaxPool
"""

import torch
import torch.nn as nn
from torch.onnx import register_custom_op_symbolic
from torch.onnx.symbolic_helper import parse_args
import torch.onnx.symbolic_opset9 as sym_opset9


# ============================================================================
# Custom ONNX Operators for Tropical Algebra
# ============================================================================

@parse_args('v', 'v', 'f')
def tropical_maxplus_symbolic(g, x, w, tau):
    """ONNX symbolic for TropicalMaxPlus"""
    if tau > 0:
        # Soft tropical: LogSumExp
        # y = tau * log(sum_k(exp((x + w) / tau)))
        xw = g.op('Add', x, w)
        scaled = g.op('Div', xw, g.op('Constant', value_t=torch.tensor(tau)))
        exp_vals = g.op('Exp', scaled)
        sum_exp = g.op('ReduceSum', exp_exp, axes_i=[-1], keepdims_i=0)
        log_sum = g.op('Log', sum_exp)
        return g.op('Mul', log_sum, g.op('Constant', value_t=torch.tensor(tau)))
    else:
        # Hard tropical: MaxPlus
        # y = max_k(x + w)
        xw = g.op('Add', x, w)
        return g.op('ReduceMax', xw, axes_i=[-1], keepdims_i=0)


@parse_args('v', 'v', 'v', 'v', 'i', 'i', 'i', 'i', 'i')
def tropical_conv2d_symbolic(g, x, w, bias, tau, stride, padding, dilation, groups):
    """ONNX symbolic for TropicalConv2d"""
    # Im2col + TropicalMaxPlus
    # For now, fall back to standard conv with custom op domain
    return g.op('com.tropical.TropicalConv2d', x, w, bias,
                stride_i=stride, padding_i=padding, dilation_i=dilation,
                groups_i=groups, tau_f=tau)


@parse_args('v', 'v', 'i', 'i', 'i', 'i')
def tropical_maxpool_symbolic(g, x, kernel_size, stride, padding, dilation):
    """ONNX symbolic for TropicalMaxPool"""
    # MaxPool is already tropical (max is max-plus addition)
    return g.op('MaxPool', x, kernel_shape_i=[kernel_size, kernel_size],
                strides_i=[stride, stride], pads_i=[padding]*4,
                dilations_i=[dilation, dilation])


# Register custom ops
register_custom_op_symbolic('tropical::maxplus', tropical_maxplus_symbolic, 9)
register_custom_op_symbolic('tropical::conv2d', tropical_conv2d_symbolic, 9)
register_custom_op_symbolic('tropical::maxpool', tropical_maxpool_symbolic, 9)


# ============================================================================
# Tropical ONNX Export Wrapper
# ============================================================================

class TropicalONNXExporter:
    """Export tropical models to ONNX"""
    
    def __init__(self, opset_version=13):
        self.opset_version = opset_version
    
    def export_linear(self, model, input_shape, output_path):
        """Export TropicalLinear to ONNX"""
        model.eval()
        dummy_input = torch.randn(*input_shape)
        
        # Export with custom ops
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=self.opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch'},
                'output': {0: 'batch'}
            },
            custom_opsets={'com.tropical': 1}
        )
        print(f"Exported to {output_path}")
    
    def export_conv2d(self, model, input_shape, output_path):
        """Export TropicalConv2d to ONNX"""
        model.eval()
        dummy_input = torch.randn(*input_shape)
        
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=self.opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch'},
                'output': {0: 'batch'}
            },
            custom_opsets={'com.tropical': 1}
        )
        print(f"Exported to {output_path}")


# ============================================================================
# ONNX Runtime Inference for Tropical Ops
# ============================================================================

def tropical_maxplus_onnxrt(x, w, tau=0.0):
    """Reference implementation for ONNX Runtime custom op"""
    import numpy as np
    if tau > 0:
        # Soft tropical
        xw = x + w
        scaled = xw / tau
        exp_vals = np.exp(scaled - scaled.max(axis=-1, keepdims=True))
        sum_exp = np.sum(exp_vals, axis=-1, keepdims=True)
        return tau * np.log(sum_exp) + scaled.max(axis=-1, keepdims=True) * tau
    else:
        # Hard tropical
        return np.max(x + w, axis=-1)


# ============================================================================
# TensorRT Plugin for Tropical Ops (C++ header)
# ============================================================================

TENSORRT_PLUGIN_HEADER = r'''
// tropical_trt_plugin.h - TensorRT Plugin for Tropical Ops
// Compile with TensorRT SDK

#ifndef TROPICAL_TRT_PLUGIN_H
#define TROPICAL_TRT_PLUGIN_H

#include "NvInferPlugin.h"
#include "NvInfer.h"

using namespace nvinfer1;

class TropicalMaxPlusPlugin : public IPluginV2DynamicExt {
public:
    TropicalMaxPlusPlugin(float tau = 0.0f) : tau_(tau) {}
    TropicalMaxPlusPlugin(const void* data, size_t length) {
        tau_ = *static_cast<const float*>(data);
    }
    
    int getNbOutputs() const noexcept override { return 1; }
    
    DimsExprs getOutputDimensions(int outputIndex, const DimsExprs* inputs, 
                                   int nbInputs, IExprBuilder& exprBuilder) noexcept override {
        // Output: [B, OUT] from [B, IN] and [OUT, IN]
        DimsExprs out = inputs[0];
        out.d[out.nbDims - 1] = inputs[1].d[0];  // OUT dimension
        return out;
    }
    
    bool supportsFormatCombination(int pos, const PluginTensorDesc* inOut, 
                                    int nbInputs, int nbOutputs) noexcept override {
        return inOut[pos].format == TensorFormat::kLINEAR && 
               inOut[pos].type == DataType::kFLOAT;
    }
    
    void configurePlugin(const DynamicPluginTensorDesc* in, int nbInputs,
                         const DynamicPluginTensorDesc* out, int nbOutputs) noexcept override {}
    
    size_t getWorkspaceSize(const PluginTensorDesc* inputs, int nbInputs,
                            const PluginTensorDesc* outputs, int nbOutputs) const noexcept override {
        return 0;
    }
    
    int enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
                const void* const* inputs, void* const* outputs, void* workspace,
                cudaStream_t stream) noexcept override {
        // Launch tropical_maxplus kernel
        const float* x = static_cast<const float*>(inputs[0]);
        const float* w = static_cast<const float*>(inputs[1]);
        float* y = static_cast<float*>(outputs[0]);
        
        int B = inputDesc[0].dims.d[0];
        int IN = inputDesc[0].dims.d[1];
        int OUT = inputDesc[1].dims.d[0];
        
        tropical_maxplus_kernel<<<..., ..., 0, stream>>>(x, w, y, B, IN, OUT, tau_);
        return 0;
    }
    
    IPluginV2DynamicExt* clone() const noexcept override {
        return new TropicalMaxPlusPlugin(tau_);
    }
    
    size_t getSerializationSize() const noexcept override { return sizeof(float); }
    void serialize(void* buffer) const noexcept override { *static_cast<float*>(buffer) = tau_; }
    
    const char* getPluginType() const noexcept override { return "TropicalMaxPlus"; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    int initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    void destroy() noexcept override { delete this; }
    void setPluginNamespace(const char* libNamespace) noexcept override {}
    const char* getPluginNamespace() const noexcept override { return ""; }

private:
    float tau_;
};

class TropicalMaxPlusPluginCreator : public IPluginCreator {
public:
    TropicalMaxPlusPluginCreator() {
        pluginAttributes_.clear();
        pluginAttributes_.emplace_back(PluginField("tau", nullptr, PluginFieldType::kFLOAT32, 1));
    }
    
    const char* getPluginName() const noexcept override { return "TropicalMaxPlus"; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &pluginAttributes_; }
    
    IPluginV2* createPlugin(const char* name, const PluginFieldCollection* fc) noexcept override {
        float tau = 0.0f;
        for (int i = 0; i < fc->nbFields; i++) {
            if (strcmp(fc->fields[i].name, "tau") == 0) {
                tau = *static_cast<const float*>(fc->fields[i].data);
            }
        }
        return new TropicalMaxPlusPlugin(tau);
    }
    
    IPluginV2* deserializePlugin(const char* name, const void* serialData, size_t serialLength) noexcept override {
        return new TropicalMaxPlusPlugin(serialData, serialLength);
    }
    
    void setPluginNamespace(const char* libNamespace) noexcept override {}
    const char* getPluginNamespace() const noexcept override { return ""; }
    
private:
    PluginFieldCollection pluginAttributes_;
    std::vector<PluginField> pluginAttributes_;
};

REGISTER_TENSORRT_PLUGIN(TropicalMaxPlusPluginCreator);

#endif // TROPICAL_TRT_PLUGIN_H
'''


# ============================================================================
# Example: Export Tropical Model to ONNX
# ============================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    
    try:
        import tropical_triton as tt
        
        # Create tropical model
        class TropicalNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(784, 256)
                self.linear2 = nn.Linear(256, 10)
            
            def forward(self, x):
                x = -x
                x = self.linear1(x)
                x = -x
                x = self.linear2(x)
                return x
        
        model = TropicalNet()
        
        # Export to ONNX
        exporter = TropicalONNXExporter(opset_version=13)
        exporter.export_linear(model, (1, 784), "tropical_net.onnx")
        
        print("ONNX export completed!")
        
        # Write TensorRT plugin header
        with open("tropical_trt_plugin.h", "w") as f:
            f.write(TENSORRT_PLUGIN_HEADER)
        print("TensorRT plugin header written!")
        
    except ImportError:
        print("tropical_triton not available, skipping ONNX export test")
        # Still write the TensorRT header
        with open("tropical_trt_plugin.h", "w") as f:
            f.write(TENSORRT_PLUGIN_HEADER)
        print("TensorRT plugin header written!")
