/*
 * tropical_hls.cpp - Vivado HLS Implementation of Tropical (Max-Plus) Kernels
 * 
 * Target: Xilinx UltraScale+/Versal FPGAs
 * Kernel: Tropical Conv2D, MaxPool, Linear (Max-Plus)
 * 
 * Key insight: Max-plus algebra replaces MAC with MAX+ADD
 * - No DSP blocks needed for multiplication
 * - Uses LUTs/FFs for comparators and adders
 * - Enables massive parallelism at low power
 */

#ifdef __SYNTHESIS__
#include <hls_stream.h>
#include <ap_int.h>
#include <ap_fixed.h>
#include <hls_math.h>
#else
#include "hls_stream_mock.h"
#endif

// Configuration
#define MAX_BATCH     4
#define MAX_CH_IN     64
#define MAX_CH_OUT    128
#define MAX_H         32
#define MAX_W         32
#define MAX_K         3
#define MAX_D_IN      512
#define MAX_D_OUT     512

// Data types
typedef ap_fixed<16, 8> data_t;    // Q8.8 fixed-point
typedef ap_int<16>    data_int_t;  // 16-bit integer
typedef ap_uint<8>    idx_t;       // Index type

// ============================================================================
// Tropical Max-Plus Operations
// ============================================================================

// Tropical addition (max)
inline data_t tropical_add(data_t a, data_t b) {
    return (a > b) ? a : b;
}

// Tropical multiplication (add)
inline data_t tropical_mul(data_t a, data_t b) {
    return a + b;
}

// Tropical multiply-accumulate: acc = max(acc, a + b)
inline void tropical_macc(data_t& acc, data_t a, data_t b) {
    data_t sum = a + b;
    if (sum > acc) acc = sum;
}

// ============================================================================
// Tropical Conv2D Kernel (Max-Plus Convolution)
// ============================================================================

void tropical_conv2d_hls(
    hls::stream<data_t>& input,    // [B, C_in, H, W]
    hls::stream<data_t>& weight,   // [C_out, C_in, K, K]
    hls::stream<data_t>& bias,     // [C_out] or empty
    hls::stream<data_t>& output,   // [B, C_out, H_out, W_out]
    int B, int C_in, int C_out, int H, int W, int K,
    int stride, int padding, bool has_bias
) {
    // Input/output buffers for line buffering
    static data_t line_buf[MAX_CH_IN][MAX_H][MAX_W];
    static data_t weight_buf[MAX_CH_OUT][MAX_CH_IN][MAX_K][MAX_K];
    static data_t bias_buf[MAX_CH_OUT];
    
    // Load weights (once per inference)
    for (int co = 0; co < C_out; co++) {
        for (int ci = 0; ci < C_in; ci++) {
            for (int kh = 0; kh < K; kh++) {
                for (int kw = 0; kw < K; kw++) {
                    weight_buf[co][ci][kh][kw] = weight.read();
                }
            }
        }
    }
    
    // Load bias if present
    if (has_bias) {
        for (int co = 0; co < C_out; co++) {
            bias_buf[co] = bias.read();
        }
    } else {
        for (int co = 0; co < C_out; co++) {
            bias_buf[co] = 0;
        }
    }
    
    int H_out = (H + 2 * padding - K) / stride + 1;
    int W_out = (W + 2 * padding - K) / stride + 1;
    
    // Process each batch
    for (int b = 0; b < B; b++) {
        // Load input for this batch into line buffer
        for (int ci = 0; ci < C_in; ci++) {
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    line_buf[ci][h][w] = input.read();
                }
            }
        }
        
        // Compute convolution
        for (int co = 0; co < C_out; co++) {
            for (int h_out = 0; h_out < H_out; h_out++) {
                for (int w_out = 0; w_out < W_out; w_out++) {
                    data_t acc = -1000.0;  // -inf approximation
                    
                    int h_start = h_out * stride - padding;
                    int w_start = w_out * stride - padding;
                    
                    // Max-plus over input channels and kernel
                    for (int ci = 0; ci < C_in; ci++) {
                        for (int kh = 0; kh < K; kh++) {
                            for (int kw = 0; kw < K; kw++) {
                                int h_in = h_start + kh;
                                int w_in = w_start + kw;
                                
                                if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                                    data_t in_val = line_buf[ci][h_in][w_in];
                                    data_t w_val = weight_buf[co][ci][kh][kw];
                                    tropical_macc(acc, in_val, w_val);
                                }
                            }
                        }
                    }
                    
                    // Add bias (tropical multiplication: acc + bias)
                    acc = tropical_mul(acc, bias_buf[co]);
                    
                    output.write(acc);
                }
            }
        }
    }
}

// ============================================================================
// Tropical MaxPool Kernel
// ============================================================================

void tropical_maxpool_hls(
    hls::stream<data_t>& input,    // [B, C, H, W]
    hls::stream<data_t>& output,   // [B, C, H_out, W_out]
    int B, int C, int H, int W, int K, int stride
) {
    int H_out = (H - K) / stride + 1;
    int W_out = (W - K) / stride + 1;
    
    static data_t line_buf[MAX_CH_IN][MAX_H][MAX_W];
    
    for (int b = 0; b < B; b++) {
        // Load input
        for (int c = 0; c < C; c++) {
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    line_buf[c][h][w] = input.read();
                }
            }
        }
        
        // Max pooling
        for (int c = 0; c < C; c++) {
            for (int h_out = 0; h_out < H_out; h_out++) {
                for (int w_out = 0; w_out < W_out; w_out++) {
                    data_t max_val = -1000.0;
                    int h_start = h_out * stride;
                    int w_start = w_out * stride;
                    
                    for (int kh = 0; kh < K; kh++) {
                        for (int kw = 0; kw < K; kw++) {
                            data_t val = line_buf[c][h_start + kh][w_start + kw];
                            if (val > max_val) max_val = val;
                        }
                    }
                    
                    output.write(max_val);
                }
            }
        }
    }
}

// ============================================================================
// Tropical Linear (FC) Kernel
// ============================================================================

void tropical_linear_hls(
    hls::stream<data_t>& input,    // [B, D_in]
    hls::stream<data_t>& weight,   // [D_out, D_in]
    hls::stream<data_t>& bias,     // [D_out]
    hls::stream<data_t>& output,   // [B, D_out]
    int B, int D_in, int D_out
) {
    static data_t weight_buf[MAX_D_OUT][MAX_D_IN];
    static data_t bias_buf[MAX_D_OUT];
    
    // Load weights
    for (int do_ = 0; do_ < D_out; do_++) {
        for (int di = 0; di < D_in; di++) {
            weight_buf[do_][di] = weight.read();
        }
    }
    
    // Load bias
    for (int do_ = 0; do_ < D_out; do_++) {
        bias_buf[do_] = bias.read();
    }
    
    // Process each batch
    for (int b = 0; b < B; b++) {
        // Load input for this batch
        data_t input_buf[MAX_D_IN];
        for (int di = 0; di < D_in; di++) {
            input_buf[di] = input.read();
        }
        
        // Compute tropical matvec
        for (int do_ = 0; do_ < D_out; do_++) {
            data_t acc = -1000.0;
            
            for (int di = 0; di < D_in; di++) {
                tropical_macc(acc, input_buf[di], weight_buf[do_][di]);
            }
            
            acc = tropical_mul(acc, bias_buf[do_]);
            output.write(acc);
        }
    }
}

// ============================================================================
// Top-Level Function for HLS Synthesis
// ============================================================================

void tropical_cnn_top(
    hls::stream<data_t>& in_stream,
    hls::stream<data_t>& out_stream,
    int layer_type,  // 0=conv, 1=pool, 2=linear
    int B, int C_in, int C_out, int H, int W, int K, int stride, int padding,
    int D_in, int D_out
) {
    #pragma HLS INTERFACE axis port=in_stream
    #pragma HLS INTERFACE axis port=out_stream
    #pragma HLS INTERFACE s_axilite port=layer_type
    #pragma HLS INTERFACE s_axilite port=B
    #pragma HLS INTERFACE s_axilite port=C_in
    #pragma HLS INTERFACE s_axilite port=C_out
    #pragma HLS INTERFACE s_axilite port=H
    #pragma HLS INTERFACE s_axilite port=W
    #pragma HLS INTERFACE s_axilite port=K
    #pragma HLS INTERFACE s_axilite port=stride
    #pragma HLS INTERFACE s_axilite port=padding
    #pragma HLS INTERFACE s_axilite port=D_in
    #pragma HLS INTERFACE s_axilite port=D_out
    #pragma HLS INTERFACE s_axilite port=return
    
    if (layer_type == 0) {
        // Conv2D
        hls::stream<data_t> weight_stream, bias_stream;
        // Weights would be loaded from memory in real implementation
        tropical_conv2d_hls(in_stream, weight_stream, bias_stream, out_stream,
                           B, C_in, C_out, H, W, K, stride, padding, false);
    } else if (layer_type == 1) {
        // MaxPool
        tropical_maxpool_hls(in_stream, out_stream, B, C_in, H, W, K, stride);
    } else if (layer_type == 2) {
        // Linear
        hls::stream<data_t> weight_stream, bias_stream;
        tropical_linear_hls(in_stream, weight_stream, bias_stream, out_stream,
                           B, D_in, D_out);
    }
}
