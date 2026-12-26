// Forward attention kernels (milestone A3): softmax(Q K^T / sqrt(d)) V, for d = 64.
//
//   untiled_fp32_kernel   one row of S at a time, to learn the basics
//   tiled_fp32_kernel     Algorithm 1 of the paper, with plain multiplications
//   tiled_fp16_kernel     Algorithm 1 on the tensor cores: the one we benchmark
//
// None of them writes S or P to GPU memory.
//
// The tiled kernels are FlashAttention v1 (Dao et al., 2022): the OUTER loop goes over tiles of
// keys, the INNER loop over tiles of queries. K and V stay in shared memory while all the
// queries go past, and each query tile's partial result (O, l, m) goes back to GPU memory until
// the next key tile. FlashAttention-2 swaps the two loops, which avoids those round trips.
//
// The running softmax. Softmax needs the max and the sum of a whole row of S, but we only see
// one tile of keys at a time. So for each query row we keep:
//   m  the max of S so far
//   l  the sum of exp(S - m) so far
//   O  the attention output if the keys seen so far were the only ones
// When a new tile raises the max from m to m_new, l was computed with exp(-m) instead of
// exp(-m_new): multiplying it by exp(m - m_new) corrects it exactly. O was divided by l, so
// (Algorithm 1, line 12):  O_new = (l * exp(m - m_new) * O + exp(S - m_new) V) / l_new

#include "attn.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <mma.h>

namespace {

namespace wmma = nvcuda::wmma;

constexpr float kScale = 0.125f;  // 1 / sqrt(64)
constexpr int kWarpSize = 32;
constexpr unsigned kAllLanes = 0xffffffffu;

// ---------------------------------------------------------------------------------------------
// Step 1: untiled, fp32
// ---------------------------------------------------------------------------------------------

// Combine one value per thread into one value known by the whole block.
template <bool kIsMax>
__device__ float block_reduce(float x, float* slots) {
    slots[threadIdx.x] = x;
    __syncthreads();  // everyone has written
    if (threadIdx.x == 0) {
        for (int i = 1; i < static_cast<int>(blockDim.x); ++i) {
            slots[0] = kIsMax ? fmaxf(slots[0], slots[i]) : slots[0] + slots[i];
        }
    }
    __syncthreads();  // thread 0 has finished
    const float result = slots[0];
    __syncthreads();  // everyone has read, so `slots` can be reused
    return result;
}

// One block computes one row of the output, with d = 64 threads.
// First, thread t handles keys t, t + 64, t + 128... Then it computes output component t.
__global__ void untiled_fp32_kernel(const float* q, const float* k, const float* v, float* out,
                                    int n) {
    extern __shared__ float p[];  // the whole row of S, then of P: n floats, sized at launch
    __shared__ float slots[kHeadDim];

    const int t = threadIdx.x;
    const int64_t row = blockIdx.x;  // among the B * H * N query rows
    const int64_t head_start = row / n * n * kHeadDim;
    q += row * kHeadDim;
    k += head_start;
    v += head_start;

    float local_max = -FLT_MAX;
    for (int j = t; j < n; j += kHeadDim) {
        float dot = 0.0f;
        for (int c = 0; c < kHeadDim; ++c) {
            dot += q[c] * k[static_cast<int64_t>(j) * kHeadDim + c];
        }
        p[j] = dot * kScale;
        local_max = fmaxf(local_max, p[j]);
    }
    // Subtracting the max does not change the softmax, and prevents exp from overflowing.
    const float m = block_reduce<true>(local_max, slots);

    float local_sum = 0.0f;
    for (int j = t; j < n; j += kHeadDim) {
        p[j] = expf(p[j] - m);
        local_sum += p[j];
    }
    // block_reduce also synchronises, so every p[j] is ready afterwards.
    const float l = block_reduce<false>(local_sum, slots);

    float o = 0.0f;
    for (int j = 0; j < n; ++j) {
        o += p[j] * v[static_cast<int64_t>(j) * kHeadDim + t];
    }
    out[row * kHeadDim + t] = o / l;
}

// ---------------------------------------------------------------------------------------------
// Shared by the tiled kernels
// ---------------------------------------------------------------------------------------------

// v1 gives a whole head to each thread block. When there are too few heads to keep the GPU busy,
// the authors split the query tiles of a head between `splits` blocks: block number `split`
// takes tiles split, split + splits, split + 2 * splits...
struct HeadPosition {
    int batch;           // which mask row to use
    int split;           // first query tile of this block
    int64_t row_start;   // offset of this head in m and l
    int64_t head_start;  // offset of this head in q, k, v and o
};

__device__ HeadPosition head_position(AttnShape shape, int splits) {
    const int head = blockIdx.x / splits;  // among the B * H heads
    const int64_t row_start = static_cast<int64_t>(head) * shape.n;
    return {head / shape.heads, static_cast<int>(blockIdx.x % splits), row_start,
            row_start * kHeadDim};
}

// Copy `rows` rows from GPU memory to shared memory, 16 bytes at a time, sharing the work
// between `count` threads (`id` is this thread's number: whole block, or one warp).
// Rows from `valid_rows` on are past the end of the sequence: fill them with zeros, because
// leftovers in shared memory could be NaN, and 0 * NaN is NaN.
template <typename T>
__device__ void load_rows(const T* src, T* dst, int rows, int valid_rows, int id, int count) {
    constexpr int kWordsPerRow = kHeadDim * sizeof(T) / sizeof(uint4);
    const uint4* src_words = reinterpret_cast<const uint4*>(src);
    uint4* dst_words = reinterpret_cast<uint4*>(dst);
    for (int i = id; i < rows * kWordsPerRow; i += count) {
        dst_words[i] = i < valid_rows * kWordsPerRow ? src_words[i] : make_uint4(0, 0, 0, 0);
    }
}

// The division by l at the end of a key tile. If every key so far is masked, l is 0 and O is
// not defined yet: keep 0, since a NaN would survive the next tiles. If that is still the case
// after the last tile, the result is NaN, as in PyTorch.
__device__ float inverse_sum(float l, bool is_last) {
    return l > 0.0f || is_last ? 1.0f / l : 0.0f;
}

// False for padding tokens and for positions past the end of the sequence.
__device__ bool keep_key(const bool* mask, int j, int n) {
    return j < n && (mask == nullptr || mask[j]);
}

// ---------------------------------------------------------------------------------------------
// Step 2: tiled, fp32
// ---------------------------------------------------------------------------------------------

constexpr int kRows32 = 16;           // queries per tile
constexpr int kKeys32 = 32;           // keys per tile
constexpr int kThreadsPerRow32 = 16;  // so 256 threads per block, and 2 rows per warp

// Combine the values of the 16 threads that share a row. __shfl_xor_sync reads the register of
// another thread of the warp, so this needs neither shared memory nor a block barrier.
template <bool kIsMax>
__device__ float row_reduce(float x) {
    for (int step = kThreadsPerRow32 / 2; step > 0; step /= 2) {
        const float other = __shfl_xor_sync(kAllLanes, x, step);
        x = kIsMax ? fmaxf(x, other) : x + other;
    }
    return x;
}

__global__ void tiled_fp32_kernel(const float* q, const float* k, const float* v,
                                  const bool* mask, float* out, AttnState state,
                                  AttnShape shape, int splits) {
    __shared__ __align__(16) float q_tile[kRows32 * kHeadDim];
    __shared__ __align__(16) float k_tile[kKeys32 * kHeadDim];
    __shared__ __align__(16) float v_tile[kKeys32 * kHeadDim];
    __shared__ float p_tile[kRows32 * kKeys32];

    // Each thread works on one query row, and on 1/16 of the keys, then of the components.
    const int t = threadIdx.x;
    const int row = t / kThreadsPerRow32;
    const int part = t % kThreadsPerRow32;
    constexpr int kKeysPerThread = kKeys32 / kThreadsPerRow32;
    constexpr int kDimsPerThread = kHeadDim / kThreadsPerRow32;

    const int n = shape.n;
    const HeadPosition pos = head_position(shape, splits);
    q += pos.head_start;
    k += pos.head_start;
    v += pos.head_start;
    out += pos.head_start;
    state.o += pos.head_start;
    state.l += pos.row_start;
    state.m += pos.row_start;
    if (mask != nullptr) mask += static_cast<int64_t>(pos.batch) * n;

    for (int j0 = 0; j0 < n; j0 += kKeys32) {  // Algorithm 1, line 5
        const bool is_first = j0 == 0;
        const bool is_last = j0 + kKeys32 >= n;
        load_rows(k + static_cast<int64_t>(j0) * kHeadDim, k_tile, kKeys32, n - j0, t, blockDim.x);
        load_rows(v + static_cast<int64_t>(j0) * kHeadDim, v_tile, kKeys32, n - j0, t, blockDim.x);

        for (int i0 = pos.split * kRows32; i0 < n; i0 += splits * kRows32) {  // line 7
            const int query = i0 + row;
            const bool is_valid = query < n;
            const int64_t o_start = static_cast<int64_t>(query) * kHeadDim + part;

            // Line 8: load Q, O, l and m. The first key tile starts from O = 0, l = 0, m = -inf,
            // written -FLT_MAX because (-inf) - (-inf) is NaN.
            load_rows(q + static_cast<int64_t>(i0) * kHeadDim, q_tile, kRows32, n - i0, t,
                      blockDim.x);
            float m = -FLT_MAX;
            float l = 0.0f;
            float o[kDimsPerThread] = {};
            if (!is_first && is_valid) {
                m = state.m[query];
                l = state.l[query];
                for (int i = 0; i < kDimsPerThread; ++i) {
                    o[i] = state.o[o_start + i * kThreadsPerRow32];
                }
            }
            __syncthreads();  // tiles loaded

            // Line 9: S = Q K^T / sqrt(d)
            float s[kKeysPerThread];
            float m_new = m;
            for (int i = 0; i < kKeysPerThread; ++i) {
                const int j = part + i * kThreadsPerRow32;
                float dot = 0.0f;
                for (int c = 0; c < kHeadDim; ++c) {
                    dot += q_tile[row * kHeadDim + c] * k_tile[j * kHeadDim + c];
                }
                s[i] = keep_key(mask, j0 + j, n) ? dot * kScale : -INFINITY;
                m_new = fmaxf(m_new, s[i]);
            }

            // Lines 10 and 11, using m_new directly instead of the max of the tile
            m_new = row_reduce<true>(m_new);
            float tile_sum = 0.0f;
            for (int i = 0; i < kKeysPerThread; ++i) {
                const float p = expf(s[i] - m_new);
                p_tile[row * kKeys32 + part + i * kThreadsPerRow32] = p;
                tile_sum += p;
            }
            tile_sum = row_reduce<false>(tile_sum);
            const float old_weight = l * expf(m - m_new);
            const float l_new = old_weight + tile_sum;
            __syncthreads();  // p_tile written

            // Line 12: combine with the previous key tiles
            const float inv_l = inverse_sum(l_new, is_last);
            float* o_dst = is_last ? out : state.o;
            for (int i = 0; i < kDimsPerThread; ++i) {
                const int c = part + i * kThreadsPerRow32;
                float sum = 0.0f;
                for (int j = 0; j < kKeys32; ++j) {
                    sum += p_tile[row * kKeys32 + j] * v_tile[j * kHeadDim + c];
                }
                if (is_valid) {
                    o_dst[o_start + i * kThreadsPerRow32] = (old_weight * o[i] + sum) * inv_l;
                }
            }

            // Line 13
            if (is_valid && part == 0) {
                state.m[query] = m_new;
                state.l[query] = l_new;
            }
            __syncthreads();  // tiles no longer in use, they can be overwritten
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Steps 3 and 4: tiled, fp16 inputs on tensor cores, fp32 accumulation, padding mask
// ---------------------------------------------------------------------------------------------
//
// A tensor core multiplies two 16x16 fp16 matrices and adds the result to an fp32 one. The 32
// threads of a warp do it together, through "fragments": registers holding each thread's share
// of a 16x16 matrix. Each warp takes 16 rows of the query tile and works alone on them; the
// warps share only the K and V tiles.
//
// Shared memory, with 4 warps, so 64 queries per tile (the paper's B_r = d):
//   key_tile  64: 8 KB for K,  8 KB for V, 4 KB per warp for S = 32 KB, two blocks per T4 core
//   key_tile 128: 16 KB for K, 16 KB for V, 4 KB per warp for S = 48 KB, one block per core, but
//                 Q and O make half as many trips to GPU memory
// S only has room for 64 keys. With key_tile = 128, a warp does two chunks of 64 keys in a row,
// applying the running softmax between them while O is still in registers.

constexpr int kMma = 16;                    // side of a tensor core matrix
constexpr int kWarps = 4;                   // per block
constexpr int kRows16 = kWarps * kMma;      // queries per tile
constexpr int kKeys16 = 64;                 // keys per chunk
constexpr int kKeyGroups = kKeys16 / kMma;  // a chunk is 4 matrices of 16 keys
constexpr int kDimGroups = kHeadDim / kMma;  // and d is 4 groups of 16 components
constexpr int kColsPerThread = kKeys16 / 2;  // for the softmax: 16 rows, 2 threads per row

using FragQ = wmma::fragment<wmma::matrix_a, kMma, kMma, kMma, half, wmma::row_major>;
using FragP = FragQ;
// K is stored row by row, which is K^T stored column by column: no need to transpose it.
using FragKT = wmma::fragment<wmma::matrix_b, kMma, kMma, kMma, half, wmma::col_major>;
using FragV = wmma::fragment<wmma::matrix_b, kMma, kMma, kMma, half, wmma::row_major>;
using FragAcc = wmma::fragment<wmma::accumulator, kMma, kMma, kMma, float>;
constexpr int kAccElements = FragAcc::num_elements;  // per thread: 256 / 32 = 8

template <int kKeyTile>
__global__ void tiled_fp16_kernel(const half* q, const half* k, const half* v, const bool* mask,
                                  half* out, AttnState state, AttnShape shape, int splits) {
    constexpr int kChunks = kKeyTile / kKeys16;
    __shared__ __align__(16) half k_tile[kKeyTile * kHeadDim];
    __shared__ __align__(16) half v_tile[kKeyTile * kHeadDim];
    __shared__ __align__(16) float s_tile[kRows16 * kKeys16];

    const int t = threadIdx.x;
    const int warp = t / kWarpSize;
    const int lane = t % kWarpSize;
    const int row = lane / 2;         // for the softmax, among the warp's 16 rows
    const int right_half = lane % 2;  // keys 0-31 or 32-63 of the chunk

    // This warp's 16 x 64 part of S, also used to pass Q and O between GPU memory and registers.
    // P overwrites S: each fp16 row of P takes the first half of the fp32 row of S it comes
    // from, hence a stride of 128. The second half is then free, and its first float carries the
    // factor by which to multiply that row of O.
    float* s_warp = s_tile + warp * kMma * kKeys16;
    half* p_warp = reinterpret_cast<half*>(s_warp);
    constexpr int kPStride = 2 * kKeys16;
    constexpr int kFactorCol = kKeys16 / 2;

    const int n = shape.n;
    const HeadPosition pos = head_position(shape, splits);
    q += pos.head_start;
    k += pos.head_start;
    v += pos.head_start;
    out += pos.head_start;
    state.o += pos.head_start;
    state.l += pos.row_start;
    state.m += pos.row_start;
    if (mask != nullptr) mask += static_cast<int64_t>(pos.batch) * n;

    // Rescaling O row by row requires knowing which row each fragment element belongs to, and
    // CUDA leaves that layout unspecified. So load a matrix whose elements are their own row.
    for (int i = lane; i < kMma * kMma; i += kWarpSize) {
        s_warp[i] = static_cast<float>(i / kMma);
    }
    __syncwarp();
    FragAcc row_frag;
    wmma::load_matrix_sync(row_frag, s_warp, kMma, wmma::mem_row_major);
    int row_of[kAccElements];
#pragma unroll
    for (int e = 0; e < kAccElements; ++e) {
        row_of[e] = static_cast<int>(row_frag.x[e]);
    }
    __syncwarp();

    for (int j0 = 0; j0 < n; j0 += kKeyTile) {  // Algorithm 1, line 5
        const bool is_first = j0 == 0;
        const bool is_last = j0 + kKeyTile >= n;
        __syncthreads();  // every warp is done with the previous tiles
        load_rows(k + static_cast<int64_t>(j0) * kHeadDim, k_tile, kKeyTile, n - j0, t, blockDim.x);
        load_rows(v + static_cast<int64_t>(j0) * kHeadDim, v_tile, kKeyTile, n - j0, t, blockDim.x);
        __syncthreads();  // tiles loaded

        // Which keys to keep, for this thread's 32 columns of each chunk. Each thread checks 2
        // keys per chunk, and __ballot_sync gives the warp all the answers as 32-bit integers:
        // bit i is the answer of thread i.
        unsigned keep[kChunks];
#pragma unroll
        for (int chunk = 0; chunk < kChunks; ++chunk) {
            const int j = j0 + chunk * kKeys16 + lane;
            const unsigned left = __ballot_sync(kAllLanes, keep_key(mask, j, n));
            const unsigned right = __ballot_sync(kAllLanes, keep_key(mask, j + kWarpSize, n));
            keep[chunk] = right_half ? right : left;
        }

        // Line 7. From here to the end of this loop, warps work independently: each one takes 16
        // rows of the query tile, and only reads the K and V tiles.
        for (int i0 = pos.split * kRows16 + warp * kMma; i0 < n; i0 += splits * kRows16) {
            const int valid_rows = n - i0;  // may exceed 16
            const int query = i0 + row;     // this thread's row for the softmax
            const int64_t start = static_cast<int64_t>(i0) * kHeadDim;

            // Line 8: load Q, O, l and m
            half* q_warp = reinterpret_cast<half*>(s_warp);
            load_rows(q + start, q_warp, kMma, valid_rows, lane, kWarpSize);
            __syncwarp();
            FragQ q_frag[kDimGroups];
#pragma unroll
            for (int c = 0; c < kDimGroups; ++c) {
                wmma::load_matrix_sync(q_frag[c], q_warp + c * kMma, kHeadDim);
            }
            __syncwarp();  // s_warp is free again

            // The first key tile starts from O = 0, l = 0, m = -inf. Written -FLT_MAX, because
            // (-inf) - (-inf) is NaN.
            float m = -FLT_MAX;
            float l = 0.0f;
            FragAcc o_frag[kDimGroups];
            if (is_first) {
#pragma unroll
                for (int c = 0; c < kDimGroups; ++c) {
                    wmma::fill_fragment(o_frag[c], 0.0f);
                }
            } else {
                if (query < n) {
                    m = state.m[query];
                    l = state.l[query];
                }
                load_rows(state.o + start, s_warp, kMma, valid_rows, lane, kWarpSize);
                __syncwarp();
#pragma unroll
                for (int c = 0; c < kDimGroups; ++c) {
                    wmma::load_matrix_sync(o_frag[c], s_warp + c * kMma, kHeadDim,
                                           wmma::mem_row_major);
                }
                __syncwarp();
            }

#pragma unroll
            for (int chunk = 0; chunk < kChunks; ++chunk) {
                const half* k_chunk = k_tile + chunk * kKeys16 * kHeadDim;
                const half* v_chunk = v_tile + chunk * kKeys16 * kHeadDim;

                // Line 9: S = Q K^T, 16 keys at a time. The scale is applied below.
#pragma unroll
                for (int g = 0; g < kKeyGroups; ++g) {
                    FragAcc s_frag;
                    wmma::fill_fragment(s_frag, 0.0f);
#pragma unroll
                    for (int c = 0; c < kDimGroups; ++c) {
                        FragKT k_frag;
                        wmma::load_matrix_sync(k_frag, k_chunk + g * kMma * kHeadDim + c * kMma,
                                               kHeadDim);
                        wmma::mma_sync(s_frag, q_frag[c], k_frag, s_frag);
                    }
                    wmma::store_matrix_sync(s_warp + g * kMma, s_frag, kKeys16,
                                            wmma::mem_row_major);
                }
                __syncwarp();

                // Lines 10 and 11, using m_new directly instead of the max of the tile.
                // Max of the row: this thread's 32 keys, then the other thread of the row.
                const float* s_row = s_warp + row * kKeys16 + right_half * kColsPerThread;
                float s[kColsPerThread];
                float m_new = m;
#pragma unroll
                for (int i = 0; i < kColsPerThread; ++i) {
                    s[i] = (keep[chunk] >> i) & 1u ? s_row[i] * kScale : -INFINITY;
                    m_new = fmaxf(m_new, s[i]);
                }
                m_new = fmaxf(m_new, __shfl_xor_sync(kAllLanes, m_new, 1));
                __syncwarp();  // S fully read, P can overwrite it

                // P = exp(S - m_new). The sum uses the fp32 values.
                half* p_row = p_warp + row * kPStride + right_half * kColsPerThread;
                float chunk_sum = 0.0f;
#pragma unroll
                for (int i = 0; i < kColsPerThread; ++i) {
                    const float p = expf(s[i] - m_new);
                    p_row[i] = __float2half(p);
                    chunk_sum += p;
                }
                chunk_sum += __shfl_xor_sync(kAllLanes, chunk_sum, 1);

                // Line 12, first half: multiply O by exp(m - m_new), and by l if it comes from
                // GPU memory, where it is stored divided by l. Between chunks it is not divided.
                const float correction = expf(m - m_new);
                if (!right_half) {
                    s_warp[row * kKeys16 + kFactorCol] = chunk == 0 ? l * correction : correction;
                }
                m = m_new;
                l = l * correction + chunk_sum;
                __syncwarp();  // P and factors written
                float factor[kAccElements];
#pragma unroll
                for (int e = 0; e < kAccElements; ++e) {
                    factor[e] = s_warp[row_of[e] * kKeys16 + kFactorCol];
                }
#pragma unroll
                for (int c = 0; c < kDimGroups; ++c) {
#pragma unroll
                    for (int e = 0; e < kAccElements; ++e) {
                        o_frag[c].x[e] *= factor[e];
                    }
                }

                // Line 12, second half: O += P V
#pragma unroll
                for (int g = 0; g < kKeyGroups; ++g) {
                    FragP p_frag;
                    wmma::load_matrix_sync(p_frag, p_warp + g * kMma, kPStride);
#pragma unroll
                    for (int c = 0; c < kDimGroups; ++c) {
                        FragV v_frag;
                        wmma::load_matrix_sync(v_frag, v_chunk + g * kMma * kHeadDim + c * kMma,
                                               kHeadDim);
                        wmma::mma_sync(o_frag[c], p_frag, v_frag, o_frag[c]);
                    }
                }
                __syncwarp();  // P fully read, the next chunk can overwrite it
            }

            // Line 12, end: divide by l, then write O through s_warp
            if (!right_half) s_warp[row] = inverse_sum(l, is_last);
            __syncwarp();
            float inv_l[kAccElements];
#pragma unroll
            for (int e = 0; e < kAccElements; ++e) {
                inv_l[e] = s_warp[row_of[e]];
            }
            __syncwarp();  // read before the stores below overwrite it
#pragma unroll
            for (int c = 0; c < kDimGroups; ++c) {
#pragma unroll
                for (int e = 0; e < kAccElements; ++e) {
                    o_frag[c].x[e] *= inv_l[e];
                }
                wmma::store_matrix_sync(s_warp + c * kMma, o_frag[c], kHeadDim,
                                        wmma::mem_row_major);
            }
            __syncwarp();
            if (is_last) {  // the final output, in fp16
                for (int i = lane; i < kMma * kHeadDim; i += kWarpSize) {
                    if (i / kHeadDim < valid_rows) out[start + i] = __float2half(s_warp[i]);
                }
            } else {  // a partial result, in fp32 and 16 bytes at a time
                constexpr int kWordsPerRow = kHeadDim / 4;
                const uint4* src = reinterpret_cast<const uint4*>(s_warp);
                uint4* dst = reinterpret_cast<uint4*>(state.o + start);
                for (int i = lane; i < kMma * kWordsPerRow; i += kWarpSize) {
                    if (i / kWordsPerRow < valid_rows) dst[i] = src[i];
                }
            }

            // Line 13
            if (!right_half && query < n) {
                state.m[query] = m;
                state.l[query] = l;
            }
            __syncwarp();  // s_warp fully read, the next queries can overwrite it
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Launch functions
// ---------------------------------------------------------------------------------------------

bool is_empty(AttnShape shape) {
    return shape.batch == 0 || shape.heads == 0 || shape.n == 0;
}

unsigned checked_grid(int64_t blocks) {
    if (blocks > INT32_MAX) throw std::runtime_error("attention: input too large");
    return static_cast<unsigned>(blocks);
}

void check_cuda(cudaError_t err, const char* name) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(err));
    }
}

// How many blocks should share each head. The GPU runs blocks in waves, and a last wave that is
// almost empty wastes time. But every split reloads K and V, so take the smallest number that
// reaches 95% of the best occupancy (num_splits_heuristic_fwd in the authors' v1.0.9).
int choose_splits(int64_t heads, int64_t tiles_per_head, int blocks_per_core) {
    int device = 0;
    int cores = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    check_cuda(cudaDeviceGetAttribute(&cores, cudaDevAttrMultiProcessorCount, device),
               "cudaDeviceGetAttribute");
    const int max_splits = static_cast<int>(std::min<int64_t>(30, tiles_per_head));
    const auto occupancy = [&](int splits) {
        const double waves = static_cast<double>(heads * splits) / (cores * blocks_per_core);
        return waves / std::ceil(waves);
    };
    double best = 0.0;
    for (int splits = 1; splits <= max_splits; ++splits) best = std::max(best, occupancy(splits));
    int splits = 1;
    while (occupancy(splits) < 0.95 * best) ++splits;
    return splits;
}

// Catches a launch that was refused (bad grid size...). Errors inside a running kernel,
// such as an invalid address, only show up at the next synchronisation.
void check_launch(const char* name) { check_cuda(cudaGetLastError(), name); }

template <int kKeyTile>
void launch_fp16(const half* q, const half* k, const half* v, const bool* mask, half* out,
                 AttnState state, AttnShape shape, cudaStream_t stream) {
    constexpr int kThreads = kWarps * kWarpSize;
    int blocks_per_core = 0;
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                   &blocks_per_core, tiled_fp16_kernel<kKeyTile>, kThreads, 0),
               "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
    if (blocks_per_core == 0) throw std::runtime_error("tiled_fp16: does not fit on this GPU");
    const int64_t heads = static_cast<int64_t>(shape.batch) * shape.heads;
    const int splits = choose_splits(heads, (shape.n + kRows16 - 1) / kRows16, blocks_per_core);
    const unsigned grid = checked_grid(heads * splits);
    tiled_fp16_kernel<kKeyTile><<<grid, kThreads, 0, stream>>>(q, k, v, mask, out, state, shape,
                                                               splits);
    check_launch("tiled_fp16");
}

}  // namespace

void launch_untiled_fp32(const float* q, const float* k, const float* v, float* out,
                         AttnShape shape, cudaStream_t stream) {
    if (is_empty(shape)) return;  // CUDA refuses an empty grid
    const unsigned grid = checked_grid(static_cast<int64_t>(shape.batch) * shape.heads * shape.n);
    const size_t shared_bytes = shape.n * sizeof(float);
    // <<<number of blocks, threads per block, bytes of dynamic shared memory, stream>>>
    untiled_fp32_kernel<<<grid, kHeadDim, shared_bytes, stream>>>(q, k, v, out, shape.n);
    check_launch("untiled_fp32");
}

void launch_tiled_fp32(const float* q, const float* k, const float* v, const bool* mask,
                       float* out, AttnState state, AttnShape shape, cudaStream_t stream) {
    if (is_empty(shape)) return;
    constexpr int kThreads = kRows32 * kThreadsPerRow32;
    const int splits = 1;  // one block per head: this kernel is for learning, not for speed
    const unsigned grid = checked_grid(static_cast<int64_t>(shape.batch) * shape.heads * splits);
    tiled_fp32_kernel<<<grid, kThreads, 0, stream>>>(q, k, v, mask, out, state, shape, splits);
    check_launch("tiled_fp32");
}

void launch_tiled_fp16(const half* q, const half* k, const half* v, const bool* mask, half* out,
                       AttnState state, AttnShape shape, int key_tile, cudaStream_t stream) {
    if (is_empty(shape)) return;
    if (key_tile == 64) {
        launch_fp16<64>(q, k, v, mask, out, state, shape, stream);
    } else if (key_tile == 128) {
        launch_fp16<128>(q, k, v, mask, out, state, shape, stream);
    } else {
        throw std::invalid_argument("key_tile must be 64 or 128");
    }
}
