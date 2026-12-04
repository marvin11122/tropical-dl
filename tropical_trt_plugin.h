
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
