/*
 * Detailed debug test for tropical_hls conv2d
 */

#ifdef HLS_SIMULATION
#include "hls_stream_mock.h"
#else
#include <hls_stream.h>
#include <ap_fixed.h>
#endif

#include "tropical_hls.cpp"
#include <stdio.h>
#include <math.h>

void debug_tropical_conv2d_hls(
    hls::stream<data_t>& input,    // [B, C_in, H, W]
    hls::stream<data_t>& weight,   // [C_out, C_in, K, K]
    hls::stream<data_t>& bias,     // [C_out] or empty
    hls::stream<data_t>& output,   // [B, C_out, H_out, W_out]
    int B, int C_in, int C_out, int H, int W, int K,
    int stride, int padding, bool has_bias
) {
    static data_t line_buf[3][8][8];
    static data_t weight_buf[8][3][3][3];
    static data_t bias_buf[8];
    
    // Load weights
    for (int co = 0; co < C_out; co++) {
        for (int ci = 0; ci < C_in; ci++) {
            for (int kh = 0; kh < K; kh++) {
                for (int kw = 0; kw < K; kw++) {
                    weight_buf[co][ci][kh][kw] = weight.read();
                    if (co==0 && ci==0) {
                        printf("  Loaded weight[%d][%d][%d][%d] = %.4f\n", co, ci, kh, kw, (float)weight_buf[co][ci][kh][kw]);
                    }
                }
            }
        }
    }
    
    if (has_bias) {
        for (int co = 0; co < C_out; co++) {
            bias_buf[co] = bias.read();
            printf("  Loaded bias[%d] = %.4f\n", co, (float)bias_buf[co]);
        }
    }
    
    int H_out = (H + 2 * padding - K) / stride + 1;
    int W_out = (W + 2 * padding - K) / stride + 1;
    
    for (int b = 0; b < B; b++) {
        // Load input
        for (int ci = 0; ci < C_in; ci++) {
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    line_buf[ci][h][w] = input.read();
                }
            }
        }
        
        // Debug: print first few input values
        printf("  Input[0][0][0] = %.4f, Input[0][0][1] = %.4f\n", (float)line_buf[0][0][0], (float)line_buf[0][0][1]);
        printf("  Input[1][0][0] = %.4f, Input[2][0][0] = %.4f\n", (float)line_buf[1][0][0], (float)line_buf[2][0][0]);
        
        // Compute convolution
        for (int co = 0; co < C_out; co++) {
            for (int h_out = 0; h_out < H_out; h_out++) {
                for (int w_out = 0; w_out < W_out; w_out++) {
                    data_t acc = -1000.0;
                    
                    int h_start = h_out * stride - padding;
                    int w_start = w_out * stride - padding;
                    
                    if (co == 0 && h_out == 0 && w_out == 0) {
                        printf("\n  Computing output[0][0][0]:\n");
                    }
                    
                    for (int ci = 0; ci < C_in; ci++) {
                        for (int kh = 0; kh < K; kh++) {
                            for (int kw = 0; kw < K; kw++) {
                                int h_in = h_start + kh;
                                int w_in = w_start + kw;
                                
                                if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                                    data_t in_val = line_buf[ci][h_in][w_in];
                                    data_t w_val = weight_buf[co][ci][kh][kw];
                                    data_t sum = in_val + w_val;
                                    
                                    if (co == 0 && h_out == 0 && w_out == 0) {
                                        printf("    ci=%d, kh=%d, kw=%d: in=%.4f, w=%.4f, sum=%.4f, acc=%.4f\n",
                                               ci, kh, kw, (float)in_val, (float)w_val, (float)sum, (float)acc);
                                    }
                                    
                                    if (sum > acc) acc = sum;
                                }
                            }
                        }
                    }
                    
                    // Add bias (tropical multiplication: acc + bias)
                    data_t bias_added = acc + bias_buf[co];
                    acc = bias_added;
                    
                    if (co == 0 && h_out == 0 && w_out == 0) {
                        printf("    Final acc=%.4f, bias=%.4f, output=%.4f\n", (float)acc, (float)bias_buf[co], (float)acc);
                    }
                    
                    output.write(acc);
                }
            }
        }
    }
}

void debug_ref_tropical_conv2d(
    const float* input, const float* weight, const float* bias,
    float* output, int B, int C_in, int C_out, int H, int W, int K,
    int stride, int padding
) {
    int H_out = (H + 2 * padding - K) / stride + 1;
    int W_out = (W + 2 * padding - K) / stride + 1;
    
    for (int b = 0; b < B; b++) {
        for (int co = 0; co < C_out; co++) {
            for (int h_out = 0; h_out < H_out; h_out++) {
                for (int w_out = 0; w_out < W_out; w_out++) {
                    float acc = -1e30f;
                    int h_start = h_out * stride - padding;
                    int w_start = w_out * stride - padding;
                    
                    if (co == 0 && h_out == 0 && w_out == 0) {
                        printf("\n  REF Computing output[0][0][0]:\n");
                    }
                    
                    for (int ci = 0; ci < C_in; ci++) {
                        for (int kh = 0; kh < K; kh++) {
                            for (int kw = 0; kw < K; kw++) {
                                int h_in = h_start + kh;
                                int w_in = w_start + kw;
                                if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                                    float in_val = input[((b * C_in + ci) * H + h_in) * W + w_in];
                                    float w_val = weight[((co * C_in + ci) * K + kh) * K + kw];
                                    float sum = in_val + w_val;
                                    
                                    if (co == 0 && h_out == 0 && w_out == 0) {
                                        printf("    ci=%d, kh=%d, kw=%d: in=%.4f, w=%.4f, sum=%.4f, acc=%.4f\n",
                                               ci, kh, kw, in_val, w_val, sum, acc);
                                    }
                                    
                                    if (sum > acc) acc = sum;
                                }
                            }
                        }
                    }
                    
                    acc += bias[co];
                    
                    if (co == 0 && h_out == 0 && w_out == 0) {
                        printf("    REF Final acc=%.4f, bias=%.4f, output=%.4f\n", acc, bias[co], acc);
                    }
                    
                    output[((b * C_out + co) * H_out + h_out) * W_out + w_out] = acc;
                }
            }
        }
    }
}

int main() {
    int B=1, C_in=3, C_out=8, H=8, W=8, K=3, stride=1, padding=0;
    int H_out = (H + 2*padding - K)/stride + 1;
    int W_out = (W + 2*padding - K)/stride + 1;
    
    // Use fixed seed
    srand(12345);
    float *input = new float[B * C_in * H * W];
    for (int i = 0; i < B * C_in * H * W; i++) input[i] = (float)rand() / RAND_MAX * 2 - 1;
    
    srand(54321);
    float *weight = new float[C_out * C_in * K * K];
    for (int i = 0; i < C_out * C_in * K * K; i++) weight[i] = (float)rand() / RAND_MAX * 2 - 1;
    
    srand(99999);
    float *bias = new float[C_out];
    for (int i = 0; i < C_out; i++) bias[i] = (float)rand() / RAND_MAX * 2 - 1;
    
    float *ref_out = new float[B * C_out * H_out * W_out];
    float *hls_out = new float[B * C_out * H_out * W_out];
    
    printf("=== Reference ===\n");
    debug_ref_tropical_conv2d(input, weight, bias, ref_out, B, C_in, C_out, H, W, K, stride, padding);
    
    printf("\n=== HLS ===\n");
    hls::stream<data_t> in_stream, weight_stream, bias_stream, out_stream;
    for (int i = 0; i < B * C_in * H * W; i++) in_stream.write((data_t)input[i]);
    for (int i = 0; i < C_out * C_in * K * K; i++) weight_stream.write((data_t)weight[i]);
    for (int i = 0; i < C_out; i++) bias_stream.write((data_t)bias[i]);
    
    debug_tropical_conv2d_hls(in_stream, weight_stream, bias_stream, out_stream,
                       B, C_in, C_out, H, W, K, stride, padding, true);
    
    for (int i = 0; i < B * C_out * H_out * W_out; i++) {
        hls_out[i] = (float)out_stream.read();
    }
    
    printf("\n=== Comparison ===\n");
    for (int i = 0; i < 10; i++) {
        printf("  [%d] ref=%.6f, hls=%.6f, diff=%.6f\n", i, ref_out[i], hls_out[i], ref_out[i] - hls_out[i]);
    }
    
    delete[] input; delete[] weight; delete[] bias; delete[] ref_out; delete[] hls_out;
    return 0;
}
