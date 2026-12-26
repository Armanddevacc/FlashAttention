// Attention kernels for d = 64: softmax(Q K^T / sqrt(d)) V and its gradients.
//
//   untiled_fp32_kernel    one row of S at a time, to learn the basics
//   tiled_fp32_kernel      Algorithm 1 of the paper, with plain multiplications
//   tiled_fp16_kernel      Algorithm 1 on the tensor cores, each warp taking its own queries
//   paper_fp16_kernel      the same, organised like the authors' code of Figure 8: the default
//   backward_fp16_kernel   Algorithm 4: the gradients, recomputing P tile by tile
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
// Dropout
// ---------------------------------------------------------------------------------------------
//
// The backward must drop exactly the same elements of P as the forward, without storing which
// ones. An ordinary generator gives a sequence, so its result depends on the order of the calls.
// Philox (Salmon et al., 2011) is instead a function: it scrambles a counter using a key. With
// the seed as key and the position in P as counter, both passes get the same bits in any order.

__device__ uint4 philox(uint4 counter, uint64_t seed) {
    unsigned key0 = static_cast<unsigned>(seed);
    unsigned key1 = static_cast<unsigned>(seed >> 32);
#pragma unroll
    for (int round = 0; round < 10; ++round) {
        const uint64_t product0 = static_cast<uint64_t>(0xD2511F53u) * counter.x;
        const uint64_t product1 = static_cast<uint64_t>(0xCD9E8D57u) * counter.z;
        counter = make_uint4(static_cast<unsigned>(product1 >> 32) ^ counter.y ^ key0,
                             static_cast<unsigned>(product1),
                             static_cast<unsigned>(product0 >> 32) ^ counter.w ^ key1,
                             static_cast<unsigned>(product0));
        key0 += 0x9E3779B9u;
        key1 += 0xBB67AE85u;
    }
    return counter;
}

// One call gives 128 bits, enough for the 8 elements of a 16x16 block of P that one thread of a
// warp holds (see frag_element below), with 16 bits each.
__device__ uint4 dropout_bits(uint64_t seed, int head, int query, int key, int lane) {
    return philox(make_uint4(query / 16, key / 16, head, lane), seed);
}

// What to multiply element `slot` (0 to 7) by: 0 if it is dropped, else 1 / (1 - p).
__device__ float dropout_factor(uint4 bits, int slot, AttnDropout dropout) {
    const unsigned word = slot < 4 ? (slot < 2 ? bits.x : bits.y) : (slot < 6 ? bits.z : bits.w);
    const unsigned value = (word >> (slot % 2 * 16)) & 0xffffu;
    return value < dropout.threshold ? 0.0f : dropout.scale;
}

// Write the factors of every element of P, for the tests: they need to give the same dropout to
// the naive version. One thread per element.
__global__ void dropout_mask_kernel(float* factors, AttnShape shape, AttnDropout dropout) {
    const int64_t size = static_cast<int64_t>(shape.n) * shape.n;
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= size * shape.batch * shape.heads) return;
    const int head = static_cast<int>(index / size);
    const int query = static_cast<int>(index % size / shape.n);
    const int key = static_cast<int>(index % size % shape.n);
    // Inverse of frag_element and frag_col: which thread holds this element, and in which slot
    const int lane = query % 8 * 4 + key % 8 / 2;
    const int slot = query % 16 / 8 * 4 + key % 16 / 8 * 2 + key % 2;
    factors[index] =
        dropout_factor(dropout_bits(dropout.seed, head, query, key, lane), slot, dropout);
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
// of a 16x16 matrix. Each warp takes 32 rows of the query tile (2 groups of 16) and works alone
// on them; the warps share only the K and V tiles.
//
// Two things matter for speed here:
//
// 1. Shared memory is made of 32 banks of 4-byte words, and each bank serves one address at a
//    time. Reading a 16x16 block reads 8 rows at once. In a plain (keys, 64) array, rows are
//    128 bytes apart, which is exactly 32 banks: the 8 rows fall on the same banks and wait for
//    each other. So the tiles are stored block by block, each 16x16 block being contiguous.
//
// 2. S never goes through shared memory: the softmax works directly on the fragments. This
//    needs the layout of an accumulator fragment, which CUDA does not document. It was read
//    from the code nvcc generates for sm_75: see frag_element and frag_col. The authors rely on
//    it too. If a GPU used another layout, the results would be wrong and test_ext.py would fail.

constexpr int kMma = 16;                     // side of a tensor core matrix
constexpr int kBlock = kMma * kMma;          // elements of a 16x16 block
constexpr int kDimGroups = kHeadDim / kMma;  // d is 4 groups of 16 components
constexpr int kRowGroups = 2;                // groups of 16 queries per warp
constexpr int kWarpRows = kRowGroups * kMma;
constexpr int kChunkGroups = 2;  // S is computed by chunks of 2 groups of 16 keys
constexpr int kChunkKeys = kChunkGroups * kMma;

// exp(x) = 2^(x * log2(e)), and the GPU has an instruction for powers of 2. So S is multiplied
// by log2(e) along with 1 / sqrt(d), and m is in the same unit.
constexpr float kScaleBase2 = kScale * 1.44269504088896f;

using FragQ = wmma::fragment<wmma::matrix_a, kMma, kMma, kMma, half, wmma::row_major>;
using FragP = FragQ;
// K is stored row by row, which is K^T stored column by column: no need to transpose it.
using FragKT = wmma::fragment<wmma::matrix_b, kMma, kMma, kMma, half, wmma::col_major>;
using FragV = wmma::fragment<wmma::matrix_b, kMma, kMma, kMma, half, wmma::row_major>;
using FragAcc = wmma::fragment<wmma::accumulator, kMma, kMma, kMma, float>;
static_assert(FragAcc::num_elements == 8, "unexpected fragment layout");

// Layout of an accumulator: each thread holds 4 elements of row lane / 4, and the same 4
// columns of row lane / 4 + 8. So 4 consecutive threads share the same two rows.
// `half_block` (0 or 1) selects the row, and i (0 to 3) one of the 4 elements.
// i = 0, 1 are neighbours in the matrix, and so are i = 2, 3.
__device__ int frag_element(int half_block, int i) { return i / 2 * 4 + half_block * 2 + i % 2; }
__device__ int frag_col(int lane, int i) { return i / 2 * 8 + lane % 4 * 2 + i % 2; }

// Combine the values of the 4 threads that share a row.
template <bool kIsMax>
__device__ float quad_reduce(float x) {
#pragma unroll
    for (int step = 1; step <= 2; step *= 2) {
        const float other = __shfl_xor_sync(kAllLanes, x, step);
        x = kIsMax ? fmaxf(x, other) : x + other;
    }
    return x;
}

constexpr int kWordsPerRow = kHeadDim * sizeof(half) / sizeof(uint4);  // 8 values per word

// Where word i of a (rows, 64) tile goes when the tile is stored block by block: first the 16x16
// block of rows 0-15 and components 0-15, then rows 0-15 and components 16-31, and so on.
__device__ int block_word(int i) {
    constexpr int kWordsPerBlock = kBlock * sizeof(half) / sizeof(uint4);
    const int row = i / kWordsPerRow;
    const int word = i % kWordsPerRow;
    const int block = row / kMma * kDimGroups + word / 2;
    return block * kWordsPerBlock + row % kMma * 2 + word % 2;
}

// Same as load_rows, but stores the tile block by block.
__device__ void load_blocks(const half* src, half* dst, int rows, int valid_rows, int id,
                            int count) {
    const uint4* src_words = reinterpret_cast<const uint4*>(src);
    uint4* dst_words = reinterpret_cast<uint4*>(dst);
    for (int i = id; i < rows * kWordsPerRow; i += count) {
        dst_words[block_word(i)] =
            i < valid_rows * kWordsPerRow ? src_words[i] : make_uint4(0, 0, 0, 0);
    }
}

// Shared memory: the K tile, the V tile, and for each warp a 2 KB buffer through which P (and Q)
// go to be read back as tensor core inputs.
template <int kKeyTile, int kWarps>
constexpr size_t shared_bytes_fp16() {
    return (2 * kKeyTile * kHeadDim + kWarps * kWarpRows * kChunkKeys) * sizeof(half);
}

template <int kKeyTile, int kWarps, bool kDropout>
__global__ void tiled_fp16_kernel(const half* q, const half* k, const half* v, const bool* mask,
                                  half* out, AttnState state, AttnShape shape,
                                  AttnDropout dropout, int splits) {
    constexpr int kRows = kWarps * kWarpRows;  // queries per tile
    constexpr int kChunks = kKeyTile / kChunkKeys;
    static_assert(kWarpRows * kChunkKeys == kMma * kHeadDim, "Q must fit in the warp's buffer");
    static_assert(kChunks <= 8, "`keep` has 8 bits per chunk");

    extern __shared__ uint4 shared_fp16[];
    half* k_tile = reinterpret_cast<half*>(shared_fp16);
    half* v_tile = k_tile + kKeyTile * kHeadDim;

    const int t = threadIdx.x;
    const int warp = t / kWarpSize;
    const int lane = t % kWarpSize;
    half* buffer = v_tile + kKeyTile * kHeadDim + warp * kWarpRows * kChunkKeys;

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

    for (int j0 = 0; j0 < n; j0 += kKeyTile) {  // Algorithm 1, line 5
        const bool is_first = j0 == 0;
        const bool is_last = j0 + kKeyTile >= n;
        __syncthreads();  // every warp is done with the previous tiles
        load_blocks(k + static_cast<int64_t>(j0) * kHeadDim, k_tile, kKeyTile, n - j0, t,
                    blockDim.x);
        load_blocks(v + static_cast<int64_t>(j0) * kHeadDim, v_tile, kKeyTile, n - j0, t,
                    blockDim.x);
        __syncthreads();  // tiles loaded

        // Which keys to keep: this thread sees 8 columns of S per chunk, so 8 bits per chunk.
        uint64_t keep = 0;
        for (int bit = 0; bit < kChunks * 8; ++bit) {
            const int j = j0 + bit / 4 * kMma + frag_col(lane, bit % 4);
            keep |= static_cast<uint64_t>(keep_key(mask, j, n)) << bit;
        }

        // Line 7. From here to the end of this loop, warps work independently: each one takes 32
        // rows of the query tile, and only reads the K and V tiles.
        for (int i0 = pos.split * kRows + warp * kWarpRows; i0 < n; i0 += splits * kRows) {
            // Line 8: load Q, O, l and m.
            // m, l and O are indexed by [2 * group + half_block] and [group]: see frag_element.
            FragQ q_frag[kRowGroups][kDimGroups];
            FragAcc o_frag[kRowGroups][kDimGroups];
            float m[kRowGroups * 2];
            float l[kRowGroups * 2];
#pragma unroll
            for (int group = 0; group < kRowGroups; ++group) {
                const int first_row = i0 + group * kMma;
                load_blocks(q + static_cast<int64_t>(first_row) * kHeadDim, buffer, kMma,
                            n - first_row, lane, kWarpSize);
                __syncwarp();
#pragma unroll
                for (int c = 0; c < kDimGroups; ++c) {
                    wmma::load_matrix_sync(q_frag[group][c], buffer + c * kBlock, kMma);
                    wmma::fill_fragment(o_frag[group][c], 0.0f);
                }
                __syncwarp();  // the buffer is free again

#pragma unroll
                for (int half_block = 0; half_block < 2; ++half_block) {
                    // The first key tile starts from O = 0, l = 0, m = -inf. Written -FLT_MAX,
                    // because (-inf) - (-inf) is NaN.
                    const int r = 2 * group + half_block;
                    m[r] = -FLT_MAX;
                    l[r] = 0.0f;
                    const int query = first_row + lane / 4 + half_block * 8;
                    if (is_first || query >= n) continue;
                    m[r] = state.m[query];
                    l[r] = state.l[query];
                    const float* o_row = state.o + static_cast<int64_t>(query) * kHeadDim;
#pragma unroll
                    for (int c = 0; c < kDimGroups; ++c) {
#pragma unroll
                        for (int i = 0; i < 4; i += 2) {
                            const float2 pair = *reinterpret_cast<const float2*>(
                                o_row + c * kMma + frag_col(lane, i));
                            // O is stored divided by l. Undo it: from here to the end of the
                            // tile, O is the plain sum of exp(S - m) V.
                            o_frag[group][c].x[frag_element(half_block, i)] = pair.x * l[r];
                            o_frag[group][c].x[frag_element(half_block, i + 1)] = pair.y * l[r];
                        }
                    }
                }
            }

            for (int chunk = 0; chunk < kChunks; ++chunk) {
                if (j0 + chunk * kChunkKeys >= n) break;  // nothing left but padding
                const half* k_chunk = k_tile + chunk * kChunkKeys * kHeadDim;
                const half* v_chunk = v_tile + chunk * kChunkKeys * kHeadDim;

                // Line 9: S = Q K^T. Each block of K is loaded once for both groups of queries.
                FragAcc s_frag[kRowGroups][kChunkGroups];
#pragma unroll
                for (int g = 0; g < kChunkGroups; ++g) {
#pragma unroll
                    for (int group = 0; group < kRowGroups; ++group) {
                        wmma::fill_fragment(s_frag[group][g], 0.0f);
                    }
#pragma unroll
                    for (int c = 0; c < kDimGroups; ++c) {
                        FragKT k_frag;
                        wmma::load_matrix_sync(k_frag, k_chunk + (g * kDimGroups + c) * kBlock,
                                               kMma);
#pragma unroll
                        for (int group = 0; group < kRowGroups; ++group) {
                            wmma::mma_sync(s_frag[group][g], q_frag[group][c], k_frag,
                                           s_frag[group][g]);
                        }
                    }
                }

                uint4 bits[kRowGroups][kChunkGroups];
                if (kDropout) {
                    const int head = blockIdx.x / splits;
                    const int key = j0 + chunk * kChunkKeys;
#pragma unroll
                    for (int group = 0; group < kRowGroups; ++group) {
#pragma unroll
                        for (int g = 0; g < kChunkGroups; ++g) {
                            bits[group][g] = dropout_bits(dropout.seed, head, i0 + group * kMma,
                                                          key + g * kMma, lane);
                        }
                    }
                }

                // Lines 10 and 11, using m_new directly instead of the max of the tile.
                // This thread has 4 rows of S, and 8 of the 32 keys for each.
                const unsigned keep_chunk = static_cast<unsigned>(keep >> (chunk * 8));
#pragma unroll
                for (int r = 0; r < kRowGroups * 2; ++r) {
                    const int group = r / 2;
                    const int half_block = r % 2;

                    float m_new = m[r];
#pragma unroll
                    for (int bit = 0; bit < 8; ++bit) {
                        float& x = s_frag[group][bit / 4].x[frag_element(half_block, bit % 4)];
                        x = (keep_chunk >> bit) & 1u ? x * kScaleBase2 : -INFINITY;
                        m_new = fmaxf(m_new, x);
                    }
                    m_new = quad_reduce<true>(m_new);

                    // P = exp(S - m_new). The sum uses the fp32 values.
                    float sum = 0.0f;
#pragma unroll
                    for (int bit = 0; bit < 8; ++bit) {
                        float& x = s_frag[group][bit / 4].x[frag_element(half_block, bit % 4)];
                        x = exp2f(x - m_new);
                        sum += x;
                    }
                    sum = quad_reduce<false>(sum);

                    // Correct what was accumulated with the old max
                    const float correction = exp2f(m[r] - m_new);
                    m[r] = m_new;
                    l[r] = l[r] * correction + sum;
#pragma unroll
                    for (int c = 0; c < kDimGroups; ++c) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            o_frag[group][c].x[frag_element(half_block, i)] *= correction;
                        }
                    }

                    // Dropout comes after the softmax, so the sum above includes every key
                    if (kDropout) {
#pragma unroll
                        for (int bit = 0; bit < 8; ++bit) {
                            s_frag[group][bit / 4].x[frag_element(half_block, bit % 4)] *=
                                dropout_factor(bits[group][bit / 4], half_block * 4 + bit % 4,
                                               dropout);
                        }
                    }

                    // Only P goes through shared memory, in fp16
#pragma unroll
                    for (int bit = 0; bit < 8; bit += 2) {
                        const FragAcc& p = s_frag[group][bit / 4];
                        half* block = buffer + (group * kChunkGroups + bit / 4) * kBlock;
                        const int row = lane / 4 + half_block * 8;
                        *reinterpret_cast<half2*>(block + row * kMma + frag_col(lane, bit % 4)) =
                            __floats2half2_rn(p.x[frag_element(half_block, bit % 4)],
                                              p.x[frag_element(half_block, bit % 4 + 1)]);
                    }
                }
                __syncwarp();  // P written

                // Line 12: O += P V. Each block of V is loaded once for both groups of queries.
#pragma unroll
                for (int g = 0; g < kChunkGroups; ++g) {
                    FragP p_frag[kRowGroups];
#pragma unroll
                    for (int group = 0; group < kRowGroups; ++group) {
                        wmma::load_matrix_sync(p_frag[group],
                                               buffer + (group * kChunkGroups + g) * kBlock, kMma);
                    }
#pragma unroll
                    for (int c = 0; c < kDimGroups; ++c) {
                        FragV v_frag;
                        wmma::load_matrix_sync(v_frag, v_chunk + (g * kDimGroups + c) * kBlock,
                                               kMma);
#pragma unroll
                        for (int group = 0; group < kRowGroups; ++group) {
                            wmma::mma_sync(o_frag[group][c], p_frag[group], v_frag,
                                           o_frag[group][c]);
                        }
                    }
                }
                __syncwarp();  // P fully read, the next chunk can overwrite it
            }

            // Lines 12 and 13: divide O by l, then write O, l and m
#pragma unroll
            for (int r = 0; r < kRowGroups * 2; ++r) {
                const int group = r / 2;
                const int half_block = r % 2;
                const int query = i0 + group * kMma + lane / 4 + half_block * 8;
                if (query >= n) continue;
                if (lane % 4 == 0) {  // the 4 threads of the row have the same values
                    state.m[query] = m[r];
                    state.l[query] = l[r];
                }
                const float inv_l = inverse_sum(l[r], is_last);
                const int64_t start = static_cast<int64_t>(query) * kHeadDim;
#pragma unroll
                for (int c = 0; c < kDimGroups; ++c) {
#pragma unroll
                    for (int i = 0; i < 4; i += 2) {
                        const float x = o_frag[group][c].x[frag_element(half_block, i)] * inv_l;
                        const float y = o_frag[group][c].x[frag_element(half_block, i + 1)] * inv_l;
                        const int64_t col = start + c * kMma + frag_col(lane, i);
                        if (is_last) {  // the final output, in fp16
                            *reinterpret_cast<half2*>(out + col) = __floats2half2_rn(x, y);
                        } else {
                            *reinterpret_cast<float2*>(state.o + col) = make_float2(x, y);
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The forward of the paper: same tiles and same split of the work as the authors in June 2022
// ---------------------------------------------------------------------------------------------
//
// Same algorithm and same inputs as tiled_fp16_kernel, organised like the code behind Figure 8
// (github.com/Dao-AILab/flash-attention, commit bd60750e, function device_1xN_):
//
// 1. The 4 warps split the KEYS of the tile, and all work on the same 16 queries. Each warp has
//    only 64 keys out of 256, few enough to keep its part of K and V in registers.
// 2. K and V only go through shared memory to be put in the right order, one after the other in
//    the same place. That is how 256 keys fit: O makes half as many round trips to GPU memory
//    as with 128. Once K and V are in registers, the same place is used to add up O.
// 3. Q and m of the next 16 queries are loaded while the current ones are computed.
//
// The price: a row of S is spread over the 4 warps, so its max, its sum and its O must be
// combined through shared memory, with 2 barriers for each 16 queries.
//
// Here the tensor cores are programmed with PTX instructions instead of wmma. Their layouts are
// documented (PTX ISA, "mma" and "ldmatrix"), which allows P to go from the softmax to the
// second product without leaving the registers.

constexpr int kTile = kMma * kHeadDim;           // elements in 16 rows
constexpr int kTileWords = kMma * kWordsPerRow;  // the same in fp16, in 16-byte words
constexpr int kPaperWarps = 4;
constexpr int kPaperThreads = kPaperWarps * kWarpSize;

// One thread's share of a 16x16 fp16 matrix: 8 elements, two per register. For Q, K and P,
// reg[i / 2] holds the same elements as x[i] and x[i + 1] of an accumulator: see frag_element.
struct HalfFrag {
    unsigned reg[4];
};
// One thread's share of a 16x16 fp32 result, laid out like FragAcc.
struct FloatFrag {
    float x[8];
};

// Read four 8x8 matrices. Each thread gives the address of one row of 8 values (threads 0 to 7
// for the first matrix, and so on), and gets 2 values of each matrix.
template <bool kTransposed>
__device__ void ldmatrix(HalfFrag& dst, const half* row) {
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(row));
    if (kTransposed) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(dst.reg[0]), "=r"(dst.reg[1]), "=r"(dst.reg[2]), "=r"(dst.reg[3])
                     : "r"(address));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(dst.reg[0]), "=r"(dst.reg[1]), "=r"(dst.reg[2]), "=r"(dst.reg[3])
                     : "r"(address));
    }
}

// c += a * b, where a is 16x8, b is 8x8 and c is 16x8.
__device__ void mma_16x8x8(float* c, unsigned a0, unsigned a1, unsigned b) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b));
}

// Load a 16x16 block stored row by row (see load_blocks). Of the four 8x8 matrices, number
// 2 * (half of the columns) + (half of the rows) goes to the register with the same number.
__device__ void load_block(HalfFrag& dst, const half* block, int lane) {
    const int row = lane % 8 + lane / 8 % 2 * 8;
    ldmatrix<false>(dst, block + row * kMma + lane / 16 * 8);
}

// The same for the transpose of the block.
__device__ void load_block_transposed(HalfFrag& dst, const half* block, int lane) {
    const int row = lane % 8 + lane / 16 * 8;
    ldmatrix<true>(dst, block + row * kMma + lane / 8 % 2 * 8);
}

// acc += a * b^T, all 16x16. The instruction wants its second matrix column by column, so giving
// it a block that was loaded row by row multiplies by the transpose. That is what Q K^T needs.
// For P V, V is loaded transposed, and the two cancel out.
__device__ void mma_transposed(FloatFrag& acc, const HalfFrag& a, const HalfFrag& b) {
#pragma unroll
    for (int col_half = 0; col_half < 2; ++col_half) {
#pragma unroll
        for (int k_half = 0; k_half < 2; ++k_half) {
            mma_16x8x8(acc.x + 4 * col_half, a.reg[2 * k_half], a.reg[2 * k_half + 1],
                       b.reg[2 * k_half + col_half]);
        }
    }
}

// load_blocks in two steps. A thread waits for GPU memory only when it uses the value, so
// starting all the loads before the first use means waiting once. Each thread of the block
// loads kWords words of 8 values.
template <int kWords>
struct TileWords {
    uint4 word[kWords];
};

template <int kWords>
__device__ void fetch_tile(TileWords<kWords>& tile, const half* src, int valid_rows, int t) {
    const uint4* src_words = reinterpret_cast<const uint4*>(src);
#pragma unroll
    for (int i = 0; i < kWords; ++i) {
        const int word = i * kPaperThreads + t;
        tile.word[i] = make_uint4(0, 0, 0, 0);
        if (word < valid_rows * kWordsPerRow) tile.word[i] = src_words[word];
    }
}

template <int kWords>
__device__ void store_tile(const TileWords<kWords>& tile, half* dst, int t) {
#pragma unroll
    for (int i = 0; i < kWords; ++i) {
        reinterpret_cast<uint4*>(dst)[block_word(i * kPaperThreads + t)] = tile.word[i];
    }
}

// m of the two rows this thread has in the accumulators, -FLT_MAX if there is none yet.
__device__ float2 load_row_max(const float* m, int first_query, int row, int n, bool is_first) {
    float2 result = make_float2(-FLT_MAX, -FLT_MAX);
    if (is_first) return result;
    if (first_query + row < n) result.x = m[first_query + row];
    if (first_query + row + 8 < n) result.y = m[first_query + row + 8];
    return result;
}

// Shared memory: the tile of 16 queries, the max and the sum of each row for each warp, then the
// place used by V, by K, and by the 4 parts of O (fp32). 35 KB with 256 keys, 19 KB with 128.
constexpr int kStatsFloats = 2 * kPaperWarps * kMma;
template <int kKeyTile>
constexpr size_t shared_bytes_paper() {
    static_assert(kKeyTile * sizeof(half) >= kPaperWarps * kMma * sizeof(float), "O must fit");
    return kTile * sizeof(half) + kStatsFloats * sizeof(float) +
           kKeyTile * kHeadDim * sizeof(half);
}

// With 128 keys, 3 blocks fit in the shared memory of a T4 core. They must also fit in its
// registers: __launch_bounds__(threads, blocks per core) tells the compiler how many it can use.
template <int kKeyTile, bool kDropout>
__global__ __launch_bounds__(kPaperThreads, kKeyTile == 128 ? 3 : 1) void paper_fp16_kernel(const half* q, const half* k, const half* v, const bool* mask,
                                  half* out, AttnState state, AttnShape shape,
                                  AttnDropout dropout) {
    constexpr int kWarpKeys = kKeyTile / kPaperWarps;
    constexpr int kKeyGroups = kWarpKeys / kMma;  // groups of 16 keys per warp
    constexpr int kWordsPerThread = kKeyTile * kWordsPerRow / kPaperThreads;
    static_assert(kTileWords == kPaperThreads, "one word of Q per thread");

    extern __shared__ uint4 shared_paper[];
    half* q_tile = reinterpret_cast<half*>(shared_paper);
    float* row_max = reinterpret_cast<float*>(q_tile + kTile);  // [warp][row]
    float* row_sum = row_max + kPaperWarps * kMma;
    half* kv_tile = reinterpret_cast<half*>(row_sum + kPaperWarps * kMma);
    float2* o_parts = reinterpret_cast<float2*>(kv_tile);

    const int t = threadIdx.x;
    const int warp = t / kWarpSize;
    const int lane = t % kWarpSize;

    const int n = shape.n;
    const int head = blockIdx.x;  // one block per head
    const int64_t row_start = static_cast<int64_t>(head) * n;
    const int64_t head_start = row_start * kHeadDim;
    q += head_start;
    k += head_start;
    v += head_start;
    out += head_start;
    state.o += head_start;
    state.l += row_start;
    state.m += row_start;
    if (mask != nullptr) mask += static_cast<int64_t>(head / shape.heads) * n;

    // This thread has two rows of the query tile, 8 apart, but not the same ones in the two
    // halves of the work:
    //   - in the accumulators, rows s_row and s_row + 8, for the keys of its warp;
    //   - when the 4 parts of O are added up, rows o_row and o_row + 8, and 4 components.
    const int s_row = lane / 4;
    const int o_row = t % 16 / 2;
    const int o_col = t / 32 * kMma + t / 16 % 2 * 8 + t % 2 * 4;
    constexpr int kPartPairs = kMma * kHeadDim / 2;  // float2 in one part of O

    const auto fetch_query = [&](TileWords<1>& words, int i0) {
        fetch_tile(words, q + static_cast<int64_t>(i0) * kHeadDim, n - i0, t);
    };

    for (int j0 = 0; j0 < n; j0 += kKeyTile) {  // Algorithm 1, line 5
        const bool is_first = j0 == 0;
        const bool is_last = j0 + kKeyTile >= n;
        const int first_key = j0 + warp * kWarpKeys;
        __syncthreads();  // O, l and m of the previous key tile are written, O parts are read

        // Lines 6 and 8: load K, V and the first Q
        HalfFrag k_frag[kKeyGroups][kDimGroups];
        HalfFrag v_frag[kKeyGroups][kDimGroups];
        TileWords<1> next_q;
        float2 next_m = load_row_max(state.m, 0, s_row, n, is_first);
        {
            TileWords<kWordsPerThread> k_words;
            TileWords<kWordsPerThread> v_words;
            fetch_tile(k_words, k + static_cast<int64_t>(j0) * kHeadDim, n - j0, t);
            fetch_tile(v_words, v + static_cast<int64_t>(j0) * kHeadDim, n - j0, t);
            fetch_query(next_q, 0);
            store_tile(next_q, q_tile, t);

            const half* warp_tile = kv_tile + warp * kWarpKeys * kHeadDim;
            store_tile(v_words, kv_tile, t);
            __syncthreads();  // V written
#pragma unroll
            for (int g = 0; g < kKeyGroups; ++g) {
#pragma unroll
                for (int c = 0; c < kDimGroups; ++c) {
                    load_block_transposed(v_frag[g][c],
                                          warp_tile + (g * kDimGroups + c) * kBlock, lane);
                }
            }
            __syncthreads();  // V read, K can overwrite it
            store_tile(k_words, kv_tile, t);
            __syncthreads();  // K written
#pragma unroll
            for (int g = 0; g < kKeyGroups; ++g) {
#pragma unroll
                for (int c = 0; c < kDimGroups; ++c) {
                    load_block(k_frag[g][c], warp_tile + (g * kDimGroups + c) * kBlock, lane);
                }
            }
        }

        unsigned keep = 0;  // this thread sees 4 columns of S per group of 16 keys
#pragma unroll
        for (int bit = 0; bit < kKeyGroups * 4; ++bit) {
            const int j = first_key + bit / 4 * kMma + frag_col(lane, bit % 4);
            keep |= static_cast<unsigned>(keep_key(mask, j, n)) << bit;
        }

        for (int i0 = 0; i0 < n; i0 += kMma) {  // line 7
            const float2 m_old = next_m;
            const bool has_next = i0 + kMma < n;

            // Line 8, for the end of this iteration: O, l and m so far
            float4 o_old[2];
            float o_m[2];
            float o_l[2];
#pragma unroll
            for (int half_block = 0; half_block < 2; ++half_block) {
                const int query = i0 + o_row + half_block * 8;
                o_old[half_block] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                o_m[half_block] = -FLT_MAX;
                o_l[half_block] = 0.0f;
                if (is_first || query >= n) continue;
                o_old[half_block] = *reinterpret_cast<const float4*>(
                    state.o + static_cast<int64_t>(query) * kHeadDim + o_col);
                o_m[half_block] = state.m[query];
                o_l[half_block] = state.l[query];
            }
            // Line 8, for the next iteration
            if (has_next) {
                fetch_query(next_q, i0 + kMma);
                next_m = load_row_max(state.m, i0 + kMma, s_row, n, is_first);
            }

            // Line 9: S = Q K^T
            FloatFrag s_frag[kKeyGroups];
#pragma unroll
            for (int g = 0; g < kKeyGroups; ++g) {
#pragma unroll
                for (int i = 0; i < 8; ++i) s_frag[g].x[i] = 0.0f;
            }
#pragma unroll
            for (int c = 0; c < kDimGroups; ++c) {
                HalfFrag q_frag;
                load_block(q_frag, q_tile + c * kBlock, lane);
#pragma unroll
                for (int g = 0; g < kKeyGroups; ++g) {
                    mma_transposed(s_frag[g], q_frag, k_frag[g][c]);
                }
            }

            // Line 10: the max of each row, first over the keys of this warp
#pragma unroll
            for (int half_block = 0; half_block < 2; ++half_block) {
                float warp_max = -INFINITY;
#pragma unroll
                for (int bit = 0; bit < kKeyGroups * 4; ++bit) {
                    float& s = s_frag[bit / 4].x[frag_element(half_block, bit % 4)];
                    s = (keep >> bit) & 1u ? s * kScaleBase2 : -INFINITY;
                    warp_max = fmaxf(warp_max, s);
                }
                warp_max = quad_reduce<true>(warp_max);
                if (lane % 4 == 0) row_max[warp * kMma + s_row + half_block * 8] = warp_max;
            }
            __syncthreads();  // every max is written, Q and K are read

            if (has_next) store_tile(next_q, q_tile, t);

            // ... then over the whole tile, and the previous ones (line 11)
            const auto max_over_warps = [&](int row, float result) {
#pragma unroll
                for (int w = 0; w < kPaperWarps; ++w) {
                    result = fmaxf(result, row_max[w * kMma + row]);
                }
                return result;
            };
            float o_m_new[2];
#pragma unroll
            for (int half_block = 0; half_block < 2; ++half_block) {
                o_m_new[half_block] =
                    max_over_warps(o_row + half_block * 8, o_m[half_block]);
            }

            // P = exp(S - m_new), kept in registers in fp16. The sum uses the fp32 values, and
            // every key: dropout comes after the softmax.
            const float m_new[2] = {max_over_warps(s_row, m_old.x),
                                    max_over_warps(s_row + 8, m_old.y)};
            float warp_sum[2] = {0.0f, 0.0f};
            HalfFrag p_frag[kKeyGroups];
#pragma unroll
            for (int g = 0; g < kKeyGroups; ++g) {
                uint4 bits = make_uint4(0, 0, 0, 0);
                if (kDropout) {
                    bits = dropout_bits(dropout.seed, head, i0, first_key + g * kMma, lane);
                }
#pragma unroll
                for (int half_block = 0; half_block < 2; ++half_block) {
#pragma unroll
                    for (int i = 0; i < 4; i += 2) {
                        const int e = frag_element(half_block, i);  // e + 1 is its neighbour
                        float p0 = exp2f(s_frag[g].x[e] - m_new[half_block]);
                        float p1 = exp2f(s_frag[g].x[e + 1] - m_new[half_block]);
                        warp_sum[half_block] += p0 + p1;
                        if (kDropout) {
                            p0 *= dropout_factor(bits, half_block * 4 + i, dropout);
                            p1 *= dropout_factor(bits, half_block * 4 + i + 1, dropout);
                        }
                        const half2 p = __floats2half2_rn(p0, p1);
                        p_frag[g].reg[e / 2] = reinterpret_cast<const unsigned&>(p);
                    }
                }
            }
#pragma unroll
            for (int half_block = 0; half_block < 2; ++half_block) {
                const float sum = quad_reduce<false>(warp_sum[half_block]);
                if (lane % 4 == 0) row_sum[warp * kMma + s_row + half_block * 8] = sum;
            }

            // Line 12: this warp's part of P V
#pragma unroll
            for (int c = 0; c < kDimGroups; ++c) {
                FloatFrag o_frag;
#pragma unroll
                for (int i = 0; i < 8; ++i) o_frag.x[i] = 0.0f;
#pragma unroll
                for (int g = 0; g < kKeyGroups; ++g) {
                    mma_transposed(o_frag, p_frag[g], v_frag[g][c]);
                }
                // 32 threads write 32 neighbours at a time, so no bank serves two of them. Two
                // neighbour threads have 4 components in a row, which are read back as a float4.
#pragma unroll
                for (int half_block = 0; half_block < 2; ++half_block) {
#pragma unroll
                    for (int i = 0; i < 4; i += 2) {
                        const int e = frag_element(half_block, i);
                        const int slot = half_block * 128 * 2 + c * 32 * 2 + i / 2 * 32 + lane;
                        o_parts[warp * kPartPairs + slot] =
                            make_float2(o_frag.x[e], o_frag.x[e + 1]);
                    }
                }
            }
            __syncthreads();  // the sums, the parts of O and the next Q are written

            // Lines 12 and 13: add up the 4 warps, combine with the previous key tiles
#pragma unroll
            for (int half_block = 0; half_block < 2; ++half_block) {
                const int row = o_row + half_block * 8;
                const int query = i0 + row;
                float sum = 0.0f;
                float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                for (int w = 0; w < kPaperWarps; ++w) {
                    sum += row_sum[w * kMma + row];
                    const float4 part = reinterpret_cast<const float4*>(
                        o_parts + w * kPartPairs)[half_block * 128 + t];
                    o.x += part.x;
                    o.y += part.y;
                    o.z += part.z;
                    o.w += part.w;
                }
                if (query >= n) continue;
                const float old_weight =
                    o_l[half_block] * exp2f(o_m[half_block] - o_m_new[half_block]);
                const float l_new = old_weight + sum;
                const float inv_l = inverse_sum(l_new, is_last);
                o.x = (old_weight * o_old[half_block].x + o.x) * inv_l;
                o.y = (old_weight * o_old[half_block].y + o.y) * inv_l;
                o.z = (old_weight * o_old[half_block].z + o.z) * inv_l;
                o.w = (old_weight * o_old[half_block].w + o.w) * inv_l;

                const int64_t start = static_cast<int64_t>(query) * kHeadDim + o_col;
                if (is_last) {  // the final output, in fp16
                    half2* dst = reinterpret_cast<half2*>(out + start);
                    dst[0] = __floats2half2_rn(o.x, o.y);
                    dst[1] = __floats2half2_rn(o.z, o.w);
                } else {
                    *reinterpret_cast<float4*>(state.o + start) = o;
                }
                if (o_col == 0) {  // one thread per row
                    state.m[query] = o_m_new[half_block];
                    state.l[query] = l_new;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Backward: fp16 on tensor cores (Algorithm 4 of the paper)
// ---------------------------------------------------------------------------------------------
//
// Given G = dLoss/dO, and writing Z for the dropout factors and * for elementwise products:
//
//   O  = (P * Z) V        so   dV = (P * Z)^T G    and   dP = (G V^T) * Z
//   P  = softmax(S)       so   dS = P * (dP - D),  with  D[i] = sum over j of P[i, j] dP[i, j]
//   S  = Q K^T / sqrt(d)  so   dQ = dS K / sqrt(d) and   dK = dS^T Q / sqrt(d)
//
// Two facts avoid ever needing a whole row of P:
//   - The forward saved the final m and l of each query, so P = exp(S - m) / l is exact right
//     away for any tile. There is no running softmax here.
//   - D looks like a sum over all the keys, but it is also the dot product of G[i] and O[i]:
//     swap the sums over j and over the components of V in D = sum_j P Z (G V^T).
//
// The loops are those of the forward: key tiles outside, query tiles inside. dK and dV belong
// to the key tile, so they stay in registers while all the queries go past. dQ belongs to the
// query tile, so it goes back to GPU memory (in fp32) between two key tiles.
//
// The warps split the KEYS here, 16 each, instead of the queries. This way each warp owns its
// part of dK and dV, and no other warp ever adds to them. The price is that dQ needs a sum over
// the warps, done through shared memory.

constexpr int kBackwardWarps = 8;
constexpr int kBackwardThreads = kBackwardWarps * kWarpSize;
constexpr int kBackwardKeys = kBackwardWarps * kMma;  // keys per tile; there are 16 queries

// Shared memory: the Q and G tiles, then for each warp its 16 rows of K (fp16) and its part of
// dQ (fp32). 52 KB in total.
constexpr size_t kBackwardSharedBytes =
    2 * kTile * sizeof(half) + kBackwardWarps * kTile * (sizeof(half) + sizeof(float));

// The same tensor core matrices as above, read the other way: a tile stored row by row and
// loaded as col_major is its transpose.
using FragTransposed = wmma::fragment<wmma::matrix_a, kMma, kMma, kMma, half, wmma::col_major>;

// Everything the backward needs to know about a query: x = m, y = 1 / l, z = D. Computed once,
// before the main kernel, with one thread per query.
__global__ void backward_rows_kernel(const half* grad, const half* out, const float* l,
                                     const float* m, float4* rows, int64_t num_rows) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;
    float dot = 0.0f;
    for (int c = 0; c < kHeadDim; ++c) {
        dot += __half2float(grad[row * kHeadDim + c]) * __half2float(out[row * kHeadDim + c]);
    }
    rows[row] = make_float4(m[row], 1.0f / l[row], dot, 0.0f);
}

// One thread's share of what is loaded from GPU memory for a tile of 16 queries.
struct QueryLoad {
    uint4 word;      // 8 values of Q (threads 0 to 127) or of G (threads 128 to 255)
    float4 dq;       // 4 values of the partial dQ
    float4 rows[2];  // for the two rows this thread holds in the fragments
};

template <bool kDropout>
__global__ void backward_fp16_kernel(const half* q, const half* k, const half* v,
                                     const half* grad, const bool* mask, const float4* rows,
                                     float4* dq_partial, half* dq, half* dk, half* dv,
                                     AttnShape shape, AttnDropout dropout) {
    static_assert(kBackwardThreads == 2 * kTileWords, "one word of Q or G per thread");
    static_assert(kBackwardThreads == kTile / 4, "one float4 of dQ per thread");

    extern __shared__ uint4 shared_backward[];
    const int t = threadIdx.x;
    const int warp = t / kWarpSize;
    const int lane = t % kWarpSize;
    half* q_tile = reinterpret_cast<half*>(shared_backward);
    half* grad_tile = q_tile + kTile;
    half* k_tile = grad_tile + kTile + warp * kTile;  // this warp's 16 keys
    float* dq_tiles = reinterpret_cast<float*>(grad_tile + kTile + kBackwardWarps * kTile);
    float* dq_tile = dq_tiles + warp * kTile;  // this warp's part of dQ
    // V, P and dS go through the memory of dq_tile, which is free until dQ is written.
    half* buffer = reinterpret_cast<half*>(dq_tile);
    half* p_block = buffer;
    half* ds_block = buffer + kBlock;

    const int n = shape.n;
    const int head = blockIdx.x;  // one block per head
    const int64_t row_start = static_cast<int64_t>(head) * n;
    const int64_t head_start = row_start * kHeadDim;
    q += head_start;
    k += head_start;
    v += head_start;
    grad += head_start;
    dq += head_start;
    dk += head_start;
    dv += head_start;
    rows += row_start;
    dq_partial += head_start / 4;
    if (mask != nullptr) mask += static_cast<int64_t>(head / shape.heads) * n;

    // This thread's position when a tile of 16 queries is shared between the whole block
    const int word = t % kTileWords;
    const int word_row = word / kWordsPerRow;
    // For dQ, in the order of store_matrix_sync: block by block, then row by row
    const int dq_row = t % 64 / 4;
    const int dq_col = t / 64 * 4 + t % 4;  // in units of 4 components

    // Rows past the end of the sequence are 0. With 1 / l = 0 too, their P is 0, so they add
    // nothing to dK and dV.
    const auto load_queries = [&](int i0, bool is_first) {
        const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        QueryLoad load = {make_uint4(0, 0, 0, 0), zero, {zero, zero}};
        const uint4* words = reinterpret_cast<const uint4*>(t < kTileWords ? q : grad);
        if (i0 + word_row < n) load.word = words[static_cast<int64_t>(i0) * kWordsPerRow + word];
        if (!is_first && i0 + dq_row < n) {
            load.dq = dq_partial[static_cast<int64_t>(i0 + dq_row) * (kHeadDim / 4) + dq_col];
        }
#pragma unroll
        for (int half_block = 0; half_block < 2; ++half_block) {
            const int query = i0 + lane / 4 + half_block * 8;
            if (query < n) load.rows[half_block] = rows[query];
        }
        return load;
    };
    uint4* const word_dst =
        reinterpret_cast<uint4*>(t < kTileWords ? q_tile : grad_tile) + block_word(word);

    for (int j0 = 0; j0 < n; j0 += kBackwardKeys) {  // Algorithm 4, line 6
        const bool is_first = j0 == 0;
        const bool is_last = j0 + kBackwardKeys >= n;
        const int first_key = j0 + warp * kMma;
        const int active_warps = min(kBackwardWarps, (n - j0 + kMma - 1) / kMma);
        const bool is_active = warp < active_warps;  // else this warp has only padding

        // Line 7: load K and V. Each warp only needs its own 16 keys.
        FragKT k_frag[kDimGroups];
        FragKT v_frag[kDimGroups];
        load_blocks(k + static_cast<int64_t>(first_key) * kHeadDim, k_tile, kMma, n - first_key,
                    lane, kWarpSize);
        load_blocks(v + static_cast<int64_t>(first_key) * kHeadDim, buffer, kMma, n - first_key,
                    lane, kWarpSize);
        __syncwarp();
        // Line 8: dK = 0, dV = 0
        FragAcc dk_frag[kDimGroups];
        FragAcc dv_frag[kDimGroups];
#pragma unroll
        for (int c = 0; c < kDimGroups; ++c) {
            wmma::load_matrix_sync(k_frag[c], k_tile + c * kBlock, kMma);
            wmma::load_matrix_sync(v_frag[c], buffer + c * kBlock, kMma);
            wmma::fill_fragment(dk_frag[c], 0.0f);
            wmma::fill_fragment(dv_frag[c], 0.0f);
        }

        bool keep[4];  // this thread sees 4 columns of S
#pragma unroll
        for (int i = 0; i < 4; ++i) keep[i] = keep_key(mask, first_key + frag_col(lane, i), n);

        QueryLoad next = load_queries(0, is_first);
        *word_dst = next.word;
        __syncthreads();  // Q and G tiles ready, and V read: its buffer is free again

        for (int i0 = 0; i0 < n; i0 += kMma) {  // line 9
            // Line 10. Reading GPU memory takes hundreds of cycles, but a thread only waits when
            // it uses the value. So start loading the next tile now, and compute meanwhile.
            const QueryLoad current = next;
            const bool has_next = i0 + kMma < n;
            if (has_next) next = load_queries(i0 + kMma, is_first);

            if (is_active) {
                // Lines 11 and 17: S = Q K^T and G V^T
                FragAcc s_frag;
                FragAcc dp_frag;
                wmma::fill_fragment(s_frag, 0.0f);
                wmma::fill_fragment(dp_frag, 0.0f);
#pragma unroll
                for (int c = 0; c < kDimGroups; ++c) {
                    FragQ row_frag;
                    wmma::load_matrix_sync(row_frag, q_tile + c * kBlock, kMma);
                    wmma::mma_sync(s_frag, row_frag, k_frag[c], s_frag);
                    wmma::load_matrix_sync(row_frag, grad_tile + c * kBlock, kMma);
                    wmma::mma_sync(dp_frag, row_frag, v_frag[c], dp_frag);
                }

                uint4 bits = make_uint4(0, 0, 0, 0);
                if (kDropout) bits = dropout_bits(dropout.seed, head, i0, first_key, lane);

#pragma unroll
                for (int half_block = 0; half_block < 2; ++half_block) {
                    const float m = current.rows[half_block].x;
                    const float inv_l = current.rows[half_block].y;
                    const float row_sum = current.rows[half_block].z;  // D
                    float p_dropped[4];
                    float ds[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        // Lines 12 and 13. m is in the unit of S * kScaleBase2, see the forward.
                        const int e = frag_element(half_block, i);
                        const float s = keep[i] ? s_frag.x[e] * kScaleBase2 : -INFINITY;
                        const float p = exp2f(s - m) * inv_l;
                        // Lines 14, 15, 18 and 20
                        const float z =
                            kDropout ? dropout_factor(bits, half_block * 4 + i, dropout) : 1.0f;
                        p_dropped[i] = p * z;
                        ds[i] = p * (dp_frag.x[e] * z - row_sum);
                    }
                    const int row = lane / 4 + half_block * 8;
#pragma unroll
                    for (int i = 0; i < 4; i += 2) {
                        const int offset = row * kMma + frag_col(lane, i);
                        *reinterpret_cast<half2*>(p_block + offset) =
                            __floats2half2_rn(p_dropped[i], p_dropped[i + 1]);
                        *reinterpret_cast<half2*>(ds_block + offset) =
                            __floats2half2_rn(ds[i], ds[i + 1]);
                    }
                }
                __syncwarp();  // P and dS written

                FragTransposed p_transposed;
                FragTransposed ds_transposed;
                FragP ds_frag;
                wmma::load_matrix_sync(p_transposed, p_block, kMma);
                wmma::load_matrix_sync(ds_transposed, ds_block, kMma);
                wmma::load_matrix_sync(ds_frag, ds_block, kMma);
                __syncwarp();  // P and dS read, dQ can overwrite them

#pragma unroll
                for (int c = 0; c < kDimGroups; ++c) {
                    FragV col_frag;
                    // Line 16: dV += P^T G
                    wmma::load_matrix_sync(col_frag, grad_tile + c * kBlock, kMma);
                    wmma::mma_sync(dv_frag[c], p_transposed, col_frag, dv_frag[c]);
                    // Line 22: dK += dS^T Q
                    wmma::load_matrix_sync(col_frag, q_tile + c * kBlock, kMma);
                    wmma::mma_sync(dk_frag[c], ds_transposed, col_frag, dk_frag[c]);
                    // Line 21: this warp's part of dS K
                    FragAcc dq_frag;
                    wmma::fill_fragment(dq_frag, 0.0f);
                    wmma::load_matrix_sync(col_frag, k_tile + c * kBlock, kMma);
                    wmma::mma_sync(dq_frag, ds_frag, col_frag, dq_frag);
                    wmma::store_matrix_sync(dq_tile + c * kBlock, dq_frag, kMma,
                                            wmma::mem_row_major);
                }
            }
            __syncthreads();  // every part of dQ is written, Q and G are no longer in use

            // Line 21: add the parts of all the warps to what the previous key tiles gave
            float4 sum = current.dq;
#pragma unroll
            for (int w = 0; w < kBackwardWarps; ++w) {
                if (w >= active_warps) break;
                const float4 part = reinterpret_cast<const float4*>(dq_tiles + w * kTile)[t];
                sum.x += part.x;
                sum.y += part.y;
                sum.z += part.z;
                sum.w += part.w;
            }
            if (i0 + dq_row < n) {
                const int64_t index = static_cast<int64_t>(i0 + dq_row) * (kHeadDim / 4) + dq_col;
                if (is_last) {  // the final gradient, in fp16
                    half2* dst = reinterpret_cast<half2*>(dq + index * 4);
                    dst[0] = __floats2half2_rn(sum.x * kScale, sum.y * kScale);
                    dst[1] = __floats2half2_rn(sum.z * kScale, sum.w * kScale);
                } else {
                    dq_partial[index] = sum;
                }
            }
            if (has_next) *word_dst = next.word;
            __syncthreads();  // next Q and G tiles ready, dQ parts read
        }

        // Line 24: write dK and dV
#pragma unroll
        for (int half_block = 0; half_block < 2; ++half_block) {
            const int key = first_key + lane / 4 + half_block * 8;
            if (key >= n) continue;
#pragma unroll
            for (int c = 0; c < kDimGroups; ++c) {
#pragma unroll
                for (int i = 0; i < 4; i += 2) {
                    const int e = frag_element(half_block, i);  // e + 1 is its neighbour
                    const int64_t index =
                        static_cast<int64_t>(key) * kHeadDim + c * kMma + frag_col(lane, i);
                    *reinterpret_cast<half2*>(dk + index) = __floats2half2_rn(
                        dk_frag[c].x[e] * kScale, dk_frag[c].x[e + 1] * kScale);
                    *reinterpret_cast<half2*>(dv + index) =
                        __floats2half2_rn(dv_frag[c].x[e], dv_frag[c].x[e + 1]);
                }
            }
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
// almost empty wastes time, so more and smaller blocks can help. But each block reloads K and V,
// which costs about 1/5 of the memory traffic of one query tile. Estimate the time for each
// number of splits and keep the best one. (The authors' num_splits_heuristic_fwd only looks at
// how full the waves are, not at the reloads or at splits that get more tiles than others.)
int choose_splits(int64_t heads, int64_t tiles_per_head, int blocks_per_core) {
    int device = 0;
    int cores = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    check_cuda(cudaDeviceGetAttribute(&cores, cudaDevAttrMultiProcessorCount, device),
               "cudaDeviceGetAttribute");
    int best = 1;
    double best_time = 0.0;
    for (int splits = 1; splits <= std::min<int64_t>(30, tiles_per_head); ++splits) {
        const double waves =
            std::ceil(static_cast<double>(heads * splits) / (cores * blocks_per_core));
        const double tiles_per_block = std::ceil(static_cast<double>(tiles_per_head) / splits);
        const double time = waves * (tiles_per_block + 0.2);
        if (splits == 1 || time < best_time) {
            best = splits;
            best_time = time;
        }
    }
    return best;
}

// Catches a launch that was refused (bad grid size...). Errors inside a running kernel,
// such as an invalid address, only show up at the next synchronisation.
void check_launch(const char* name) { check_cuda(cudaGetLastError(), name); }

// CUDA wants an explicit request above 48 KB of shared memory.
template <typename Kernel>
void request_shared_memory(Kernel* kernel, size_t bytes) {
    if (bytes <= 48 * 1024) return;
    check_cuda(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(bytes)),
               "cudaFuncSetAttribute");
}

template <int kKeyTile, int kWarps, bool kDropout>
void launch_fp16(const half* q, const half* k, const half* v, const bool* mask, half* out,
                 AttnState state, AttnShape shape, AttnDropout dropout, cudaStream_t stream) {
    constexpr int kThreads = kWarps * kWarpSize;
    constexpr int kRows = kWarps * kWarpRows;
    constexpr size_t kSharedBytes = shared_bytes_fp16<kKeyTile, kWarps>();
    const auto kernel = tiled_fp16_kernel<kKeyTile, kWarps, kDropout>;
    request_shared_memory(kernel, kSharedBytes);
    int blocks_per_core = 0;
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_core, kernel, kThreads,
                                                             kSharedBytes),
               "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
    if (blocks_per_core == 0) throw std::runtime_error("tiled_fp16: does not fit on this GPU");
    const int64_t heads = static_cast<int64_t>(shape.batch) * shape.heads;
    const int splits = choose_splits(heads, (shape.n + kRows - 1) / kRows, blocks_per_core);
    const unsigned grid = checked_grid(heads * splits);
    kernel<<<grid, kThreads, kSharedBytes, stream>>>(q, k, v, mask, out, state, shape, dropout,
                                                 splits);
    check_launch("tiled_fp16");
}

// One block per head, like the authors in June 2022.
template <int kKeyTile, bool kDropout>
void launch_paper(const half* q, const half* k, const half* v, const bool* mask, half* out,
                  AttnState state, AttnShape shape, AttnDropout dropout, cudaStream_t stream) {
    constexpr size_t kSharedBytes = shared_bytes_paper<kKeyTile>();
    static_assert(kSharedBytes <= 48 * 1024, "more would need request_shared_memory");
    const unsigned grid = checked_grid(static_cast<int64_t>(shape.batch) * shape.heads);
    paper_fp16_kernel<kKeyTile, kDropout><<<grid, kPaperThreads, kSharedBytes, stream>>>(
        q, k, v, mask, out, state, shape, dropout);
    check_launch("paper_fp16");
}

template <bool kDropout>
void launch_fp16_key_tile(const half* q, const half* k, const half* v, const bool* mask,
                          half* out, AttnState state, AttnShape shape, AttnDropout dropout,
                          int key_tile, cudaStream_t stream) {
    // Enough warps to keep a T4 core busy: 8, in two blocks if the tiles are small enough.
    if (key_tile == 64) {  // 24 KB per block
        launch_fp16<64, 4, kDropout>(q, k, v, mask, out, state, shape, dropout, stream);
    } else if (key_tile == 128) {  // 48 KB
        launch_fp16<128, 8, kDropout>(q, k, v, mask, out, state, shape, dropout, stream);
    } else if (key_tile == 192) {  // 64 KB, all the shared memory of a T4 core
        launch_fp16<192, 8, kDropout>(q, k, v, mask, out, state, shape, dropout, stream);
    } else {
        throw std::invalid_argument("key_tile must be 64, 128 or 192");
    }
}

// One block per head, unlike the forward: two blocks sharing the queries of a head would both
// have to add to the same dK and dV.
template <bool kDropout>
void launch_backward(const half* q, const half* k, const half* v, const half* grad,
                     const bool* mask, BackwardBuffers buffers, half* dq, half* dk, half* dv,
                     AttnShape shape, AttnDropout dropout, cudaStream_t stream) {
    const auto kernel = backward_fp16_kernel<kDropout>;
    request_shared_memory(kernel, kBackwardSharedBytes);
    const unsigned grid = checked_grid(static_cast<int64_t>(shape.batch) * shape.heads);
    kernel<<<grid, kBackwardThreads, kBackwardSharedBytes, stream>>>(
        q, k, v, grad, mask, buffers.rows, buffers.dq, dq, dk, dv, shape, dropout);
    check_launch("backward_fp16");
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
                       AttnState state, AttnShape shape, AttnDropout dropout, int key_tile,
                       cudaStream_t stream) {
    if (is_empty(shape)) return;
    // Two versions of the kernel, so that dropout costs nothing when it is off.
    if (dropout.threshold > 0) {
        launch_fp16_key_tile<true>(q, k, v, mask, out, state, shape, dropout, key_tile, stream);
    } else {
        launch_fp16_key_tile<false>(q, k, v, mask, out, state, shape, dropout, key_tile, stream);
    }
}

void launch_paper_fp16(const half* q, const half* k, const half* v, const bool* mask, half* out,
                       AttnState state, AttnShape shape, AttnDropout dropout,
                       cudaStream_t stream) {
    if (is_empty(shape)) return;
    // The authors' choice of tiles on a T4: 256 keys, but 128 for short sequences and dropout
    if (dropout.threshold > 0) {
        launch_paper<128, true>(q, k, v, mask, out, state, shape, dropout, stream);
    } else if (shape.n <= 128) {
        launch_paper<128, false>(q, k, v, mask, out, state, shape, dropout, stream);
    } else {
        launch_paper<256, false>(q, k, v, mask, out, state, shape, dropout, stream);
    }
}

void launch_backward_fp16(const half* q, const half* k, const half* v, const half* out,
                          const half* grad, const bool* mask, const float* l, const float* m,
                          BackwardBuffers buffers, half* dq, half* dk, half* dv, AttnShape shape,
                          AttnDropout dropout, cudaStream_t stream) {
    if (is_empty(shape)) return;
    const int64_t num_rows = static_cast<int64_t>(shape.batch) * shape.heads * shape.n;
    const unsigned rows_grid = checked_grid((num_rows + kBackwardThreads - 1) / kBackwardThreads);
    // Kernels queued on the same stream run in order, so the second one sees the final rows.
    backward_rows_kernel<<<rows_grid, kBackwardThreads, 0, stream>>>(grad, out, l, m, buffers.rows,
                                                                    num_rows);
    check_launch("backward_rows");

    if (dropout.threshold > 0) {
        launch_backward<true>(q, k, v, grad, mask, buffers, dq, dk, dv, shape, dropout, stream);
    } else {
        launch_backward<false>(q, k, v, grad, mask, buffers, dq, dk, dv, shape, dropout, stream);
    }
}

void launch_dropout_mask(float* factors, AttnShape shape, AttnDropout dropout,
                         cudaStream_t stream) {
    if (is_empty(shape)) return;
    constexpr int kThreads = 256;
    const int64_t size = static_cast<int64_t>(shape.batch) * shape.heads * shape.n * shape.n;
    dropout_mask_kernel<<<checked_grid((size + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        factors, shape, dropout);
    check_launch("dropout_mask");
}
