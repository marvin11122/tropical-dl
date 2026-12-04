/*
 * tropical_hls_tb.cpp - Testbench for Tropical HLS Kernels
 */

#ifdef HLS_SIMULATION
#include "hls_stream_mock.h"
#else
#include <hls_stream.h>
#include <ap_fixed.h>
#include <ap_int.h>
#endif

#include "tropical_hls.cpp"
#include <stdio.h>
#include <math.h>
#include <stdlib.h>

#define EPS 1e-3

// Reference implementations
void ref_tropical_conv2d(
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
                    
                    for (int ci = 0; ci < C_in; ci++) {
                        for (int kh = 0; kh < K; kh++) {
                            for (int kw = 0; kw < K; kw++) {
                                int h_in = h_start + kh;
                                int w_in = w_start + kw;
                                if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                                    float in_val = input[((b * C_in + ci) * H + h_in) * W + w_in];
                                    float w_val = weight[((co * C_in + ci) * K + kh) * K + kw];
                                    float sum = in_val + w_val;
                                    if (sum > acc) acc = sum;
                                }
                            }
                        }
                    }
                    
                    if (bias) acc += bias[co];
                    output[((b * C_out + co) * H_out + h_out) * W_out + w_out] = acc;
                }
            }
        }
    }
}

void ref_tropical_maxpool(
    const float* input, float* output,
    int B, int C, int H, int W, int K, int stride
) {
    int H_out = (H - K) / stride + 1;
    int W_out = (W - K) / stride + 1;
    
    for (int b = 0; b < B; b++) {
        for (int c = 0; c < C; c++) {
            for (int h_out = 0; h_out < H_out; h_out++) {
                for (int w_out = 0; w_out < W_out; w_out++) {
                    float max_val = -1e30f;
                    int h_start = h_out * stride;
                    int w_start = w_out * stride;
                    
                    for (int kh = 0; kh < K; kh++) {
                        for (int kw = 0; kw < K; kw++) {
                            float val = input[((b * C + c) * H + h_start + kh) * W + w_start + kw];
                            if (val > max_val) max_val = val;
                        }
                    }
                    output[((b * C + c) * H_out + h_out) * W_out + w_out] = max_val;
                }
            }
        }
    }
}

void ref_tropical_linear(
    const float* input, const float* weight, const float* bias,
    float* output, int B, int D_in, int D_out
) {
    for (int b = 0; b < B; b++) {
        for (int do_ = 0; do_ < D_out; do_++) {
            float acc = -1e30f;
            for (int di = 0; di < D_in; di++) {
                float sum = input[b * D_in + di] + weight[do_ * D_in + di];
                if (sum > acc) acc = sum;
            }
            acc += bias[do_];
            output[b * D_out + do_] = acc;
        }
    }
}

// Test functions
bool test_conv2d() {
    printf("Testing Tropical Conv2D...\n");
    
    int B = 1, C_in = 3, C_out = 8, H = 8, W = 8, K = 3, stride = 1, padding = 0;
    int H_out = (H + 2*padding - K) / stride + 1;
    int W_out = (W + 2*padding - K) / stride + 1;
    
    float *input = new float[B * C_in * H * W];
    float *weight = new float[C_out * C_in * K * K];
    float *bias = new float[C_out];
    float *ref_out = new float[B * C_out * H_out * W_out];
    float *hls_out = new float[B * C_out * H_out * W_out];
    
    // Use fixed seed for reproducibility
    srand(12345);
    for (int i = 0; i < B * C_in * H * W; i++) input[i] = (float)rand() / RAND_MAX * 2 - 1;
    srand(54321);
    for (int i = 0; i < C_out * C_in * K * K; i++) weight[i] = (float)rand() / RAND_MAX * 2 - 1;
    srand(99999);
    for (int i = 0; i < C_out; i++) bias[i] = (float)rand() / RAND_MAX * 2 - 1;
    
    // Debug: print first few weights
    printf("  First 10 weights: ");
    for (int i = 0; i < 10; i++) printf("%.4f ", weight[i]);
    printf("\n");
    
    // Reference
    ref_tropical_conv2d(input, weight, bias, ref_out, B, C_in, C_out, H, W, K, stride, padding);
    
    // HLS simulation
    hls::stream<data_t> in_stream, weight_stream, bias_stream, out_stream;
    
    for (int i = 0; i < B * C_in * H * W; i++) in_stream.write((data_t)input[i]);
    for (int i = 0; i < C_out * C_in * K * K; i++) weight_stream.write((data_t)weight[i]);
    for (int i = 0; i < C_out; i++) bias_stream.write((data_t)bias[i]);
    
    // Debug: read back first few weights from stream
    printf("  First 10 weights from stream: ");
    hls::stream<data_t> weight_stream_copy;
    for (int i = 0; i < C_out * C_in * K * K; i++) weight_stream_copy.write((data_t)weight[i]);
    for (int i = 0; i < 10; i++) printf("%.4f ", (float)weight_stream_copy.read());
    printf("\n");
    
    tropical_conv2d_hls(in_stream, weight_stream, bias_stream, out_stream,
                       B, C_in, C_out, H, W, K, stride, padding, true);
    
    for (int i = 0; i < B * C_out * H_out * W_out; i++) {
        hls_out[i] = (float)out_stream.read();
    }
    
    // Compare
    bool pass = true;
    float max_err = 0;
    for (int i = 0; i < B * C_out * H_out * W_out; i++) {
        float err = fabsf(ref_out[i] - hls_out[i]);
        if (err > max_err) max_err = err;
        if (err > EPS) {
            printf("  Mismatch at %d: ref=%.6f, hls=%.6f, err=%.6f\n", i, ref_out[i], hls_out[i], err);
            pass = false;
        }
    }
    
    if (pass) printf("  PASS (max_err=%.6f)\n", max_err);
    else printf("  FAIL\n");
    
    delete[] input; delete[] weight; delete[] bias; delete[] ref_out; delete[] hls_out;
    return pass;
}

bool test_maxpool() {
    printf("Testing Tropical MaxPool...\n");
    
    int B = 1, C = 8, H = 8, W = 8, K = 2, stride = 2;
    int H_out = (H - K) / stride + 1;
    int W_out = (W - K) / stride + 1;
    
    float *input = new float[B * C * H * W];
    float *ref_out = new float[B * C * H_out * W_out];
    float *hls_out = new float[B * C * H_out * W_out];
    
    for (int i = 0; i < B * C * H * W; i++) input[i] = (float)rand() / RAND_MAX * 2 - 1;
    
    ref_tropical_maxpool(input, ref_out, B, C, H, W, K, stride);
    
    hls::stream<data_t> in_stream, out_stream;
    for (int i = 0; i < B * C * H * W; i++) in_stream.write((data_t)input[i]);
    
    tropical_maxpool_hls(in_stream, out_stream, B, C, H, W, K, stride);
    
    for (int i = 0; i < B * C * H_out * W_out; i++) {
        hls_out[i] = (float)out_stream.read();
    }
    
    bool pass = true;
    float max_err = 0;
    for (int i = 0; i < B * C * H_out * W_out; i++) {
        float err = fabsf(ref_out[i] - hls_out[i]);
        if (err > max_err) max_err = err;
        if (err > EPS) pass = false;
    }
    
    if (pass) printf("  PASS (max_err=%.6f)\n", max_err);
    else printf("  FAIL\n");
    
    delete[] input; delete[] ref_out; delete[] hls_out;
    return pass;
}

bool test_linear() {
    printf("Testing Tropical Linear...\n");
    
    int B = 2, D_in = 16, D_out = 10;
    
    float *input = new float[B * D_in];
    float *weight = new float[D_out * D_in];
    float *bias = new float[D_out];
    float *ref_out = new float[B * D_out];
    float *hls_out = new float[B * D_out];
    
    for (int i = 0; i < B * D_in; i++) input[i] = (float)rand() / RAND_MAX * 2 - 1;
    for (int i = 0; i < D_out * D_in; i++) weight[i] = (float)rand() / RAND_MAX * 2 - 1;
    for (int i = 0; i < D_out; i++) bias[i] = (float)rand() / RAND_MAX * 2 - 1;
    
    ref_tropical_linear(input, weight, bias, ref_out, B, D_in, D_out);
    
    hls::stream<data_t> in_stream, weight_stream, bias_stream, out_stream;
    for (int i = 0; i < B * D_in; i++) in_stream.write((data_t)input[i]);
    for (int i = 0; i < D_out * D_in; i++) weight_stream.write((data_t)weight[i]);
    for (int i = 0; i < D_out; i++) bias_stream.write((data_t)bias[i]);
    
    tropical_linear_hls(in_stream, weight_stream, bias_stream, out_stream, B, D_in, D_out);
    
    for (int i = 0; i < B * D_out; i++) {
        hls_out[i] = (float)out_stream.read();
    }
    
    bool pass = true;
    float max_err = 0;
    for (int i = 0; i < B * D_out; i++) {
        float err = fabsf(ref_out[i] - hls_out[i]);
        if (err > max_err) max_err = err;
        if (err > EPS) pass = false;
    }
    
    if (pass) printf("  PASS (max_err=%.6f)\n", max_err);
    else printf("  FAIL\n");
    
    delete[] input; delete[] weight; delete[] bias; delete[] ref_out; delete[] hls_out;
    return pass;
}

int main() {
    srand(42);
    
    printf("========================================\n");
    printf("Tropical HLS Kernel Testbench\n");
    printf("========================================\n\n");
    
    bool all_pass = true;
    all_pass &= test_conv2d();
    all_pass &= test_maxpool();
    all_pass &= test_linear();
    
    printf("\n========================================\n");
    if (all_pass) {
        printf("All tests PASSED!\n");
    } else {
        printf("Some tests FAILED!\n");
    }
    printf("========================================\n");
    
    return all_pass ? 0 : 1;
}
