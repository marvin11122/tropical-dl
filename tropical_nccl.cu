/*
 * tropical_nccl.cu - Multi-GPU Tropical Training with NCCL
 * 
 * Distributed data-parallel training for tropical neural networks
 * Uses NCCL for all-reduce gradient synchronization
 */

#include <cuda_runtime.h>
#include <nccl.h>
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call) \
    do { cudaError_t e = (call); \
         if (e != cudaSuccess) { \
             fprintf(stderr, "CUDA Error [%s:%d]: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
             exit(1); } } while(0)

#define NCCL_CHECK(call) \
    do { ncclResult_t r = (call); \
         if (r != ncclSuccess) { \
             fprintf(stderr, "NCCL Error [%s:%d]: %s\n", __FILE__, __LINE__, ncclGetErrorString(r)); \
             exit(1); } } while(0)

struct TropicalNCCLContext {
    int rank, world_size;
    int local_rank, local_size;
    ncclComm_t comm;
    cudaStream_t stream;
    
    TropicalNCCLContext(int argc, char** argv) {
        // Initialize MPI
        MPI_Init(&argc, &argv);
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &world_size);
        
        // Get local rank (GPU index on this node)
        int gpu_count;
        CUDA_CHECK(cudaGetDeviceCount(&gpu_count));
        local_rank = rank % gpu_count;
        local_size = gpu_count;
        
        CUDA_CHECK(cudaSetDevice(local_rank));
        CUDA_CHECK(cudaStreamCreate(&stream));
        
        // Initialize NCCL
        ncclUniqueId id;
        if (rank == 0) {
            NCCL_CHECK(ncclGetUniqueId(&id));
        }
        MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
        
        NCCL_CHECK(ncclCommInitRank(&comm, world_size, id, rank));
        
        printf("Rank %d/%d: local_rank=%d, GPU=%d\n", rank, world_size, local_rank, local_rank);
    }
    
    ~TropicalNCCLContext() {
        ncclCommDestroy(comm);
        cudaStreamDestroy(stream);
        MPI_Finalize();
    }
    
    void all_reduce_sum(float* buffer, size_t count) {
        NCCL_CHECK(ncclAllReduce(
            buffer, buffer, count, ncclFloat, ncclSum, comm, stream
        ));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    
    void all_reduce_max(float* buffer, size_t count) {
        NCCL_CHECK(ncclAllReduce(
            buffer, buffer, count, ncclFloat, ncclMax, comm, stream
        ));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    
    void broadcast(float* buffer, size_t count, int root) {
        NCCL_CHECK(ncclBroadcast(
            buffer, buffer, count, ncclFloat, root, comm, stream
        ));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
};

// ============================================================================
// Distributed Tropical Linear Layer
// ============================================================================

__global__ void tropical_linear_forward_kernel(
    const float* __restrict__ input,   // [B, D_in]
    const float* __restrict__ weight,  // [D_out, D_in]
    const float* __restrict__ bias,    // [D_out]
    float* __restrict__ output,        // [B, D_out]
    int* __restrict__ argmax,          // [B, D_out]
    int B, int D_in, int D_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D_out) return;
    
    int b = idx / D_out;
    int d_out = idx % D_out;
    
    float max_val = -1e30f;
    int best_in = 0;
    for (int d_in = 0; d_in < D_in; ++d_in) {
        float sum = input[b * D_in + d_in] + weight[d_out * D_in + d_in];
        if (sum > max_val) {
            max_val = sum;
            best_in = d_in;
        }
    }
    
    if (bias) max_val += bias[d_out];
    output[idx] = max_val;
    if (argmax) argmax[idx] = best_in;
}

__global__ void tropical_linear_backward_kernel(
    const float* __restrict__ grad_output,  // [B, D_out]
    const int* __restrict__ argmax,         // [B, D_out]
    float* __restrict__ grad_input,         // [B, D_in]
    float* __restrict__ grad_weight,        // [D_out, D_in]
    int B, int D_in, int D_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D_out) return;
    
    int b = idx / D_out;
    int d_out = idx % D_out;
    int d_in = argmax[idx];
    
    float g = grad_output[idx];
    atomicAdd(&grad_input[b * D_in + d_in], g);
    atomicAdd(&grad_weight[d_out * D_in + d_in], g);
}

// ============================================================================
// Distributed Training Example: MNIST
// ============================================================================

struct DistributedTropicalTrainer {
    TropicalNCCLContext* ctx;
    int B, D_in, D_out;
    
    // Model parameters (replicated on all GPUs)
    float *d_weight, *d_bias;
    float *d_grad_weight, *d_grad_bias;
    
    // Data (sharded across GPUs)
    float *d_local_input, *d_local_labels;
    int local_batch_size;
    
    // Buffers
    float *d_output, *d_argmax;
    float *d_grad_output, *d_grad_input;
    
    DistributedTropicalTrainer(TropicalNCCLContext* context, 
                               int batch_size, int in_dim, int out_dim,
                               int global_data_size) : ctx(context), B(batch_size), D_in(in_dim), D_out(out_dim) {
        
        // Calculate local batch size
        local_batch_size = (global_data_size + ctx->world_size - 1) / ctx->world_size;
        if (ctx->rank == ctx->world_size - 1) {
            local_batch_size = global_data_size - local_batch_size * (ctx->world_size - 1);
        }
        
        // Allocate model parameters
        CUDA_CHECK(cudaMalloc(&d_weight, D_out * D_in * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bias, D_out * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_grad_weight, D_out * D_in * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_grad_bias, D_out * sizeof(float)));
        
        // Initialize weights (same on all ranks)
        if (ctx->rank == 0) {
            std::vector<float> h_weight(D_out * D_in), h_bias(D_out);
            std::mt19937 gen(42);
            std::normal_distribution<float> dist(0.0f, 0.1f);
            for (auto& v : h_weight) v = dist(gen);
            for (auto& v : h_bias) v = 0.0f;
            CUDA_CHECK(cudaMemcpy(d_weight, h_weight.data(), h_weight.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        // Broadcast weights to all ranks
        ctx->broadcast(d_weight, D_out * D_in, 0);
        ctx->broadcast(d_bias, D_out, 0);
        
        // Allocate data buffers
        CUDA_CHECK(cudaMalloc(&d_local_input, local_batch_size * D_in * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_local_labels, local_batch_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_output, local_batch_size * D_out * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_argmax, local_batch_size * D_out * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_grad_output, local_batch_size * D_out * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_grad_input, local_batch_size * D_in * sizeof(float)));
    }
    
    ~DistributedTropicalTrainer() {
        cudaFree(d_weight); cudaFree(d_bias);
        cudaFree(d_grad_weight); cudaFree(d_grad_bias);
        cudaFree(d_local_input); cudaFree(d_local_labels);
        cudaFree(d_output); cudaFree(d_argmax);
        cudaFree(d_grad_output); cudaFree(d_grad_input);
    }
    
    void load_data_shard(const float* global_input, const int* global_labels, int global_size) {
        // Simple sharding: each rank gets contiguous chunk
        int start = 0;
        for (int r = 0; r < ctx->rank; r++) {
            int shard = (global_size + ctx->world_size - 1) / ctx->world_size;
            if (r == ctx->world_size - 1) {
                shard = global_size - shard * (ctx->world_size - 1);
            }
            start += shard;
        }
        
        CUDA_CHECK(cudaMemcpy(d_local_input, global_input + start * D_in, 
                              local_batch_size * D_in * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_local_labels, global_labels + start, 
                              local_batch_size * sizeof(int), cudaMemcpyHostToDevice));
    }
    
    void train_step(float lr) {
        // Forward pass
        int threads = 256;
        int fwd_size = local_batch_size * D_out;
        int blocks = (fwd_size + threads - 1) / threads;
        tropical_linear_forward_kernel<<<blocks, threads>>>(
            d_local_input, d_weight, d_bias, d_output, d_argmax,
            local_batch_size, D_in, D_out
        );
        CUDA_CHECK(cudaGetLastError());
        
        // Compute loss and gradients (simplified: CE loss)
        // In practice, compute on host or with custom kernel
        // For now, assume grad_output is computed
        
        // Backward pass
        CUDA_CHECK(cudaMemset(d_grad_weight, 0, D_out * D_in * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_grad_bias, 0, D_out * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_grad_input, 0, local_batch_size * D_in * sizeof(float)));
        
        tropical_linear_backward_kernel<<<blocks, threads>>>(
            d_grad_output, d_argmax, d_grad_input, d_grad_weight,
            local_batch_size, D_in, D_out
        );
        CUDA_CHECK(cudaGetLastError());
        
        // Compute bias gradients (sum over batch)
        // Simplified: use a kernel to reduce grad_output to grad_bias
        
        // All-reduce gradients across GPUs
        ctx->all_reduce_sum(d_grad_weight, D_out * D_in);
        ctx->all_reduce_sum(d_grad_bias, D_out);
        
        // Update parameters (on all ranks)
        // weight -= lr * grad_weight / world_size
        // In practice, use a kernel for this
    }
};

int main(int argc, char** argv) {
    printf("Tropical Multi-GPU Training with NCCL\n");
    
    TropicalNCCLContext ctx(argc, argv);
    
    // Example: Distributed linear layer training
    int B = 256, D_in = 784, D_out = 10;
    int global_size = 60000;  // MNIST train size
    
    DistributedTropicalTrainer trainer(&ctx, B, D_in, D_out, global_size);
    
    // Synthetic data
    std::vector<float> h_input(global_size * D_in);
    std::vector<int> h_labels(global_size);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> label_dist(0, 9);
    
    for (int i = 0; i < global_size; i++) {
        for (int j = 0; j < D_in; j++) h_input[i * D_in + j] = dist(gen);
        h_labels[i] = label_dist(gen);
    }
    
    trainer.load_data_shard(h_input.data(), h_labels.data(), global_size);
    
    printf("Rank %d: Starting training (local_batch=%d)...\n", ctx.rank, trainer.local_batch_size);
    
    // Training loop
    for (int epoch = 0; epoch < 5; epoch++) {
        trainer.train_step(0.01f);
        
        if (ctx.rank == 0) {
            printf("Epoch %d completed\n", epoch + 1);
        }
    }
    
    if (ctx.rank == 0) {
        printf("Training completed!\n");
    }
    
    return 0;
}
