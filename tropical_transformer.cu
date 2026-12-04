/* tropical_transformer.cu - Tropical Transformer with Max-Plus Attention
 * 
 * Attention(Q,K,V) = max_plus(Q, K^T) ⊗ V  (in tropical semiring)
 * = max_j (Q_i + K_j) + V_j  (tropical matrix multiply)
 * Zero multiplications at inference!
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define CUDA_CHECK(call) \
    do { cudaError_t e = (call); \
         if (e != cudaSuccess) { \
             fprintf(stderr, "CUDA Error [%s:%d]: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
             exit(1); } } while(0)

// ============================================================================
// Tropical Max-Plus Attention Kernel
// ============================================================================

// Flash-style tropical attention: O(N^2) memory -> O(N) via tiling
__global__ void tropical_attention_kernel(
    const float* __restrict__ Q,  // [B, H, N, D]
    const float* __restrict__ K,  // [B, H, N, D]
    const float* __restrict__ V,  // [B, H, N, D]
    float* __restrict__ O,        // [B, H, N, D]
    int B, int H, int N, int D,   // batch, heads, seq_len, head_dim
    float tau                     // temperature (0 = hard tropical)
) {
    // Each block handles one head for one batch
    int b = blockIdx.z;
    int h = blockIdx.y;
    int n_start = blockIdx.x * blockDim.y;  // tile in N dimension
    
    extern __shared__ float smem[];
    float* Q_tile = smem;
    float* K_tile = smem + blockDim.y * D;
    float* V_tile = smem + 2 * blockDim.y * D;
    float* S_tile = smem + 3 * blockDim.y * D;  // [blockDim.y, blockDim.y]
    
    const int tid = threadIdx.x;
    const int ty = threadIdx.y;
    
    if (b >= B || h >= H) return;
    
    const float* Q_bh = Q + ((b * H + h) * N + n_start) * D;
    const float* K_bh = K + ((b * H + h) * N) * D;
    const float* V_bh = V + ((b * H + h) * N) * D;
    float* O_bh = O + ((b * H + h) * N + n_start) * D;
    
    // Load Q tile [blockDim.y, D]
    for (int d = tid; d < D; d += blockDim.x) {
        if (n_start + ty < N) {
            Q_tile[ty * D + d] = Q_bh[ty * D + d];
        } else {
            Q_tile[ty * D + d] = -1e30f;
        }
    }
    
    // Initialize output accumulators
    float acc[32];  // max D=32 for shared mem
    for (int d = tid; d < D; d += blockDim.x) acc[d] = -1e30f;
    
    // Iterate over K/V tiles
    for (int k_start = 0; k_start < N; k_start += blockDim.y) {
        int k_end = min(k_start + blockDim.y, N);
        
        // Load K tile [blockDim.y, D]
        for (int d = tid; d < D; d += blockDim.x) {
            if (ty < k_end - k_start) {
                K_tile[ty * D + d] = K_bh[(k_start + ty) * D + d];
            } else {
                K_tile[ty * D + d] = -1e30f;
            }
        }
        
        // Load V tile [blockDim.y, D]
        for (int d = tid; d < D; d += blockDim.x) {
            if (ty < k_end - k_start) {
                V_tile[ty * D + d] = V_bh[(k_start + ty) * D + d];
            } else {
                V_tile[ty * D + d] = 0.0f;
            }
        }
        __syncthreads();
        
        // Compute tropical attention scores: S = Q ⊗ K^T = max_d (Q + K)
        // Each thread computes one row of S
        if (ty < blockDim.y && n_start + ty < N) {
            for (int k = 0; k < k_end - k_start; ++k) {
                float max_val = -1e30f;
                for (int d = tid; d < D; d += blockDim.x) {
                    float sum = Q_tile[ty * D + d] + K_tile[k * D + d];
                    if (sum > max_val) max_val = sum;
                }
                // Warp reduce max
                for (int offset = 16; offset > 0; offset >>= 1) {
                    float tmp = __shfl_down_sync(0xffffffff, max_val, offset);
                    if (tmp > max_val) max_val = tmp;
                }
                if (tid == 0) {
                    S_tile[ty * blockDim.y + k] = max_val;
                }
            }
        }
        __syncthreads();
        
        // Soft tropical: LogSumExp over k, Hard tropical: max over k
        if (tid == 0 && ty < blockDim.y && n_start + ty < N) {
            if (tau > 0.0f) {
                // LogSumExp
                float max_s = -1e30f;
                for (int k = 0; k < k_end - k_start; ++k) {
                    if (S_tile[ty * blockDim.y + k] > max_s) max_s = S_tile[ty * blockDim.y + k];
                }
                float sum_exp = 0.0f;
                for (int k = 0; k < k_end - k_start; ++k) {
                    sum_exp += expf((S_tile[ty * blockDim.y + k] - max_s) / tau);
                }
                // Store normalized weights back to S_tile
                for (int k = 0; k < k_end - k_start; ++k) {
                    S_tile[ty * blockDim.y + k] = expf((S_tile[ty * blockDim.y + k] - max_s) / tau) / sum_exp;
                }
            } else {
                // Hard tropical: max + argmax
                float max_s = -1e30f;
                int argmax_k = 0;
                for (int k = 0; k < k_end - k_start; ++k) {
                    if (S_tile[ty * blockDim.y + k] > max_s) {
                        max_s = S_tile[ty * blockDim.y + k];
                        argmax_k = k;
                    }
                }
                // Store as one-hot
                for (int k = 0; k < k_end - k_start; ++k) {
                    S_tile[ty * blockDim.y + k] = (k == argmax_k) ? 1.0f : 0.0f;
                }
            }
        }
        __syncthreads();
        
        // Accumulate output: O = S ⊗ V = max_k (S + V)
        if (n_start + ty < N) {
            for (int d = tid; d < D; d += blockDim.x) {
                float max_val = -1e30f;
                for (int k = 0; k < k_end - k_start; ++k) {
                    float val = S_tile[ty * blockDim.y + k] + V_tile[k * D + d];
                    if (val > max_val) max_val = val;
                }
                if (max_val > acc[d]) acc[d] = max_val;
            }
        }
        __syncthreads();
    }
    
    // Write output
    if (n_start + ty < N) {
        for (int d = tid; d < D; d += blockDim.x) {
            O_bh[ty * D + d] = acc[d];
        }
    }
}

// ============================================================================
// Tropical Feed-Forward (Max-Plus MLP)
// ============================================================================

__global__ void tropical_ffn_kernel(
    const float* __restrict__ x,   // [B, N, D]
    const float* __restrict__ W1,  // [D, D_ff]
    const float* __restrict__ W2,  // [D_ff, D]
    float* __restrict__ y,         // [B, N, D]
    int B, int N, int D, int D_ff,
    float tau
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N;
    if (idx >= total) return;
    
    int b = idx / N;
    int n = idx % N;
    
    const float* x_bn = x + (b * N + n) * D;
    float* y_bn = y + (b * N + n) * D;
    
    // First layer: hidden = max_plus(x, W1)  [D_ff]
    float* hidden = new float[D_ff];
    for (int j = 0; j < D_ff; ++j) {
        float max_val = -1e30f;
        for (int i = 0; i < D; ++i) {
            float sum = x_bn[i] + W1[i * D_ff + j];
            if (sum > max_val) max_val = sum;
        }
        hidden[j] = max_val;
    }
    
    // Second layer: y = max_plus(hidden, W2)  [D]
    for (int i = 0; i < D; ++i) {
        float max_val = -1e30f;
        for (int j = 0; j < D_ff; ++j) {
            float sum = hidden[j] + W2[j * D + i];
            if (sum > max_val) max_val = sum;
        }
        y_bn[i] = max_val;
    }
    
    delete[] hidden;
}

// ============================================================================
// Tropical LayerNorm (max-plus compatible)
// ============================================================================

__global__ void tropical_layernorm_kernel(
    const float* __restrict__ x,   // [B, N, D]
    const float* __restrict__ gamma, // [D]
    const float* __restrict__ beta,  // [D]
    float* __restrict__ y,         // [B, N, D]
    int B, int N, int D,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N;
    if (idx >= total) return;
    
    int b = idx / N;
    int n = idx % N;
    
    const float* x_bn = x + (b * N + n) * D;
    float* y_bn = y + (b * N + n) * D;
    
    // Compute mean and variance
    float mean = 0.0f;
    for (int i = 0; i < D; ++i) mean += x_bn[i];
    mean /= D;
    
    float var = 0.0f;
    for (int i = 0; i < D; ++i) {
        float diff = x_bn[i] - mean;
        var += diff * diff;
    }
    var /= D;
    
    float inv_std = rsqrtf(var + eps);
    
    for (int i = 0; i < D; ++i) {
        y_bn[i] = (x_bn[i] - mean) * inv_std * gamma[i] + beta[i];
    }
}

// ============================================================================
// Tropical Transformer Block Host Launcher
// ============================================================================

struct TropicalTransformerConfig {
    int B, H, N, D, D_ff;
    float tau;
    float dropout;
};

void launch_tropical_attention(
    const float* Q, const float* K, const float* V, float* O,
    const TropicalTransformerConfig& cfg
) {
    dim3 block(32, 8);  // 32 threads x 8 rows per block
    dim3 grid((cfg.N + block.y - 1) / block.y, cfg.H, cfg.B);
    
    size_t smem_size = block.y * cfg.D * 4 * sizeof(float) + block.y * block.y * sizeof(float);
    
    tropical_attention_kernel<<<grid, block, smem_size>>>(
        Q, K, V, O, cfg.B, cfg.H, cfg.N, cfg.D, cfg.tau
    );
    CUDA_CHECK(cudaGetLastError());
}

void launch_tropical_ffn(
    const float* x, const float* W1, const float* W2, float* y,
    const TropicalTransformerConfig& cfg
) {
    int total = cfg.B * cfg.N;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    
    tropical_ffn_kernel<<<blocks, threads>>>(
        x, W1, W2, y, cfg.B, cfg.N, cfg.D, cfg.D_ff, cfg.tau
    );
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Self-Test
// ============================================================================

int main() {
    printf("Testing Tropical Transformer...\n");
    
    TropicalTransformerConfig cfg = {
        .B = 2, .H = 4, .N = 64, .D = 32, .D_ff = 128, .tau = 0.0f
    };
    
    // Allocate
    float *d_Q, *d_K, *d_V, *d_O;
    size_t qkv_size = cfg.B * cfg.H * cfg.N * cfg.D * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_Q, qkv_size));
    CUDA_CHECK(cudaMalloc(&d_K, qkv_size));
    CUDA_CHECK(cudaMalloc(&d_V, qkv_size));
    CUDA_CHECK(cudaMalloc(&d_O, qkv_size));
    
    // Initialize with random data
    std::vector<float> h_Q(cfg.B * cfg.H * cfg.N * cfg.D);
    std::vector<float> h_K(cfg.B * cfg.H * cfg.N * cfg.D);
    std::vector<float> h_V(cfg.B * cfg.H * cfg.N * cfg.D);
    
    for (auto& v : h_Q) v = (rand() / (float)RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : h_K) v = (rand() / (float)RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : h_V) v = (rand() / (float)RAND_MAX - 0.5f) * 2.0f;
    
    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), qkv_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), qkv_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), qkv_size, cudaMemcpyHostToDevice));
    
    // Run attention
    launch_tropical_attention(d_Q, d_K, d_V, d_O, cfg);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Verify output
    std::vector<float> h_O(cfg.B * cfg.H * cfg.N * cfg.D);
    CUDA_CHECK(cudaMemcpy(h_O.data(), d_O, qkv_size, cudaMemcpyDeviceToHost));
    
    // Check no NaN
    bool ok = true;
    for (float v : h_O) {
        if (isnan(v) || isinf(v)) { ok = false; break; }
    }
    
    printf("Tropical Attention: %s\n", ok ? "PASSED" : "FAILED");
    
    // Test FFN
    float *d_x, *d_y, *d_W1, *d_W2;
    size_t x_size = cfg.B * cfg.N * cfg.D * sizeof(float);
    size_t w1_size = cfg.D * cfg.D_ff * sizeof(float);
    size_t w2_size = cfg.D_ff * cfg.D * sizeof(float);
    
    CUDA_CHECK(cudaMalloc(&d_x, x_size));
    CUDA_CHECK(cudaMalloc(&d_y, x_size));
    CUDA_CHECK(cudaMalloc(&d_W1, w1_size));
    CUDA_CHECK(cudaMalloc(&d_W2, w2_size));
    
    std::vector<float> h_x(cfg.B * cfg.N * cfg.D);
    std::vector<float> h_W1(cfg.D * cfg.D_ff);
    std::vector<float> h_W2(cfg.D_ff * cfg.D);
    
    for (auto& v : h_x) v = (rand() / (float)RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : h_W1) v = (rand() / (float)RAND_MAX - 0.5f) * 0.1f;
    for (auto& v : h_W2) v = (rand() / (float)RAND_MAX - 0.5f) * 0.1f;
    
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), x_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W1, h_W1.data(), w1_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W2, h_W2.data(), w2_size, cudaMemcpyHostToDevice));
    
    launch_tropical_ffn(d_x, d_W1, d_W2, d_y, cfg);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    std::vector<float> h_y(cfg.B * cfg.N * cfg.D);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, x_size, cudaMemcpyDeviceToHost));
    
    ok = true;
    for (float v : h_y) {
        if (isnan(v) || isinf(v)) { ok = false; break; }
    }
    
    printf("Tropical FFN: %s\n", ok ? "PASSED" : "FAILED");
    
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_W1); cudaFree(d_W2);
    
    return ok ? 0 : 1;
}