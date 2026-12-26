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

// Same as load_rows, but stores the tile block by block: first the 16x16 block of rows 0-15 and
// components 0-15, then rows 0-15 and components 16-31, and so on.
__device__ void load_blocks(const half* src, half* dst, int rows, int valid_rows, int id,
                            int count) {
    constexpr int kWordsPerRow = kHeadDim * sizeof(half) / sizeof(uint4);  // 8 values per word
    constexpr int kWordsPerBlock = kBlock * sizeof(half) / sizeof(uint4);
    const uint4* src_words = reinterpret_cast<const uint4*>(src);
    uint4* dst_words = reinterpret_cast<uint4*>(dst);
    for (int i = id; i < rows * kWordsPerRow; i += count) {
        const int row = i / kWordsPerRow;
        const int word = i % kWordsPerRow;
        const int block = row / kMma * kDimGroups + word / 2;
        dst_words[block * kWordsPerBlock + row % kMma * 2 + word % 2] =
            row < valid_rows ? src_words[i] : make_uint4(0, 0, 0, 0);
    }
}

// Shared memory: the K tile, the V tile, and for each warp a 2 KB buffer through which P (and Q)
// go to be read back as tensor core inputs.
template <int kKeyTile, int kWarps>
constexpr size_t shared_bytes_fp16() {
    return (2 * kKeyTile * kHeadDim + kWarps * kWarpRows * kChunkKeys) * sizeof(half);
}

template <int kKeyTile, int kWarps>
__global__ void tiled_fp16_kernel(const half* q, const half* k, const half* v, const bool* mask,
                                  half* out, AttnState state, AttnShape shape, int splits) {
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

template <int kKeyTile, int kWarps>
void launch_fp16(const half* q, const half* k, const half* v, const bool* mask, half* out,
                 AttnState state, AttnShape shape, cudaStream_t stream) {
    constexpr int kThreads = kWarps * kWarpSize;
    constexpr int kRows = kWarps * kWarpRows;
    constexpr size_t kSharedBytes = shared_bytes_fp16<kKeyTile, kWarps>();
    const auto kernel = tiled_fp16_kernel<kKeyTile, kWarps>;
    if (kSharedBytes > 48 * 1024) {  // CUDA wants an explicit request above 48 KB
        check_cuda(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kSharedBytes)),
                   "cudaFuncSetAttribute");
    }
    int blocks_per_core = 0;
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_core, kernel, kThreads,
                                                             kSharedBytes),
               "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
    if (blocks_per_core == 0) throw std::runtime_error("tiled_fp16: does not fit on this GPU");
    const int64_t heads = static_cast<int64_t>(shape.batch) * shape.heads;
    const int splits = choose_splits(heads, (shape.n + kRows - 1) / kRows, blocks_per_core);
    const unsigned grid = checked_grid(heads * splits);
    kernel<<<grid, kThreads, kSharedBytes, stream>>>(q, k, v, mask, out, state, shape, splits);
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
    // Enough warps to keep a T4 core busy: 8, in two blocks if the tiles are small enough.
    if (key_tile == 64) {  // 24 KB per block
        launch_fp16<64, 4>(q, k, v, mask, out, state, shape, stream);
    } else if (key_tile == 128) {  // 48 KB
        launch_fp16<128, 8>(q, k, v, mask, out, state, shape, stream);
    } else if (key_tile == 192) {  // 64 KB, all the shared memory of a T4 core
        launch_fp16<192, 8>(q, k, v, mask, out, state, shape, stream);
    } else {
        throw std::invalid_argument("key_tile must be 64, 128 or 192");
    }
}
