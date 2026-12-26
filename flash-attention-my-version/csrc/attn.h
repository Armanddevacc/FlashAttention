#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Defined in attn.cu, called from attn_api.cpp. Pointers are GPU addresses.
// These calls return before the GPU has finished: the work is queued on `stream`.

constexpr int kHeadDim = 64;           // d, the only head size supported
constexpr int kMaxUntiledLen = 11264;  // one row of S must fit in the 48 KB of shared memory

// Sizes shared by all three kernels.
struct AttnShape {
    int batch;  // B
    int heads;  // H
    int n;      // N
};

// What Algorithm 1 keeps in GPU memory between two tiles of keys, always in fp32. The kernels
// initialise it. After the call, m and l hold the final values, which the backward (A4) needs.
struct AttnState {
    float* o;  // (B, H, N, 64), the partial output
    float* l;  // (B, H, N), sum of exp(S - m) for each query
    float* m;  // (B, H, N), max of S for each query; times log2(e) in the fp16 kernel
};

// q, k, v, out: contiguous (B, H, N, 64), aligned on 16 bytes (except for the untiled kernel).
// mask: (B, N), true = keep, or nullptr for no mask.

// Step 1: one query row per thread block, no tiling.
void launch_untiled_fp32(const float* q, const float* k, const float* v, float* out,
                         AttnShape shape, cudaStream_t stream);

// Step 2: FlashAttention v1 (Algorithm 1 of the paper), in plain fp32.
void launch_tiled_fp32(const float* q, const float* k, const float* v, const bool* mask,
                       float* out, AttnState state, AttnShape shape, cudaStream_t stream);

// Step 3: the same on tensor cores. key_tile is the number of keys per tile (B_c), 64, 128 or 192.
void launch_tiled_fp16(const half* q, const half* k, const half* v, const bool* mask, half* out,
                       AttnState state, AttnShape shape, int key_tile, cudaStream_t stream);
