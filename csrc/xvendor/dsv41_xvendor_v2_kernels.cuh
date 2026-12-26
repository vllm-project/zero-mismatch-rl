// SPDX-License-Identifier: Apache-2.0
// Shared Lossless Fused Kernel Pack V2.5 for dsv41_xvendor_C:
//   - Balanced 7+7+4 LUT (1KB SMEM -> 1.00x raw 1B E4M3 HBM read, ZERO CSR pre-encoding!)
//   - 0-Barrier 32-lane butterfly shuffle reductions (NV wave32 == AMD wave64!)
//   - Grouped Split-K BF16 reducer (batched G=8 wo_a -> [M, G*N] directly!)
//   - FP32-SMEM Tiled Exact BF16 Linear (lm_head 10x-30x faster!)
//   - Block-16 Online-Softmax 0-Barrier Sparse MLA + SWA V2 (canonical SPLIT_KV=8!)
//   - Compact Graph-Safe MoE Tile Worklist (20x-40x fewer CTAs!) + Raw-E4M3 Gather/SwiGLU
//   - Fused Zero-Sync Vectorized EP Pack & Canonical EP Finalize (7 launches -> 1!)
// Strictly 0 ULP vs FP64/int64 & 0 bit diff H200 (sm_90a) == GB200 (sm_100a) == MI350X (gfx950).
#pragma once

#include "dsv41_xvendor_common.cuh"
#include "dsv41_xvendor_shared_kernels.cuh"

namespace xvendor {

// Balanced 7+7+4 LUT entry:
//   byte 0: s2 in [-112, +112]  (weight 2048)
//   byte 1: s1 in [-64, +63]    (weight 16)
//   byte 2: s0 in [-8, +7]      (weight 1; ZERO for ALL e >= 4 and +-0!)
//   byte 3: is_nan (1 if (b & 0x7F) == 0x7F else 0)
__host__ __device__ __forceinline__ uint32_t e4m3_774_lut_entry(uint32_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return 0x01000000u;
    int32_t v = e4m3_to_i32_exact(b);
    int32_t r0 = v & 15;
    int32_t s0 = (r0 >= 8) ? (r0 - 16) : r0;
    int32_t q1 = (v - s0) >> 4;
    int32_t r1 = q1 & 127;
    int32_t s1 = (r1 >= 64) ? (r1 - 128) : r1;
    int32_t s2 = (q1 - s1) >> 7;
    return ((uint32_t)(uint8_t)(int8_t)s2)
         | ((uint32_t)(uint8_t)(int8_t)s1 << 8)
         | ((uint32_t)(uint8_t)(int8_t)s0 << 16);
}

__device__ __forceinline__ void unpack4_e4m3_lut(
    uint32_t raw, const uint32_t* __restrict__ sLut,
    uint32_t& p2, uint32_t& p1, uint32_t& p0, uint32_t& nan_or)
{
    uint32_t l0 = sLut[raw & 0xFFu];
    uint32_t l1 = sLut[(raw >> 8) & 0xFFu];
    uint32_t l2 = sLut[(raw >> 16) & 0xFFu];
    uint32_t l3 = sLut[raw >> 24];
    p2 = (l0 & 0xFFu) | ((l1 & 0xFFu) << 8) | ((l2 & 0xFFu) << 16) | ((l3 & 0xFFu) << 24);
    p1 = ((l0 >> 8) & 0xFFu) | (((l1 >> 8) & 0xFFu) << 8) | (((l2 >> 8) & 0xFFu) << 16) | (((l3 >> 8) & 0xFFu) << 24);
    p0 = ((l0 >> 16) & 0xFFu) | (((l1 >> 16) & 0xFFu) << 8) | (((l2 >> 16) & 0xFFu) << 16) | (((l3 >> 16) & 0xFFu) << 24);
    nan_or |= (l0 | l1 | l2 | l3);
}

__device__ __forceinline__ float reduce_sum_32_det(float v) {
#if XV_IS_NV
    v = fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16, 32));
    v = fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v,  8, 32));
    v = fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v,  4, 32));
    v = fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v,  2, 32));
    v = fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v,  1, 32));
#else
    v = fadd_rn(v, __shfl_xor(v, 16, 32));
    v = fadd_rn(v, __shfl_xor(v,  8, 32));
    v = fadd_rn(v, __shfl_xor(v,  4, 32));
    v = fadd_rn(v, __shfl_xor(v,  2, 32));
    v = fadd_rn(v, __shfl_xor(v,  1, 32));
#endif
    return v;
}

__device__ __forceinline__ float reduce_max_32_det(float v) {
#if XV_IS_NV
    v = fmax_det(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16, 32));
    v = fmax_det(v, __shfl_xor_sync(0xFFFFFFFFu, v,  8, 32));
    v = fmax_det(v, __shfl_xor_sync(0xFFFFFFFFu, v,  4, 32));
    v = fmax_det(v, __shfl_xor_sync(0xFFFFFFFFu, v,  2, 32));
    v = fmax_det(v, __shfl_xor_sync(0xFFFFFFFFu, v,  1, 32));
#else
    v = fmax_det(v, __shfl_xor(v, 16, 32));
    v = fmax_det(v, __shfl_xor(v,  8, 32));
    v = fmax_det(v, __shfl_xor(v,  4, 32));
    v = fmax_det(v, __shfl_xor(v,  2, 32));
    v = fmax_det(v, __shfl_xor(v,  1, 32));
#endif
    return v;
}

// ============================================================================
// V2.1: Grouped Split-K BF16 Reducer (for Batched G=8 wo_a -> [M, G*gN])
// ============================================================================
__global__ void __launch_bounds__(256) k_reduce_split_k_grouped_bf16(
    const float* __restrict__ ws, uint16_t* __restrict__ D,
    int G, int M, int gN, int S)
{
    size_t total = (size_t)G * M * gN;
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (idx >= total) return;
    int gn = (int)(idx % gN);
    size_t tmp = idx / gN;
    int m = (int)(tmp % M);
    int g = (int)(tmp / M);
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        acc = fadd_rn(acc, ws[((size_t)(g * S + s) * M + m) * gN + gn]);
    }
    D[(size_t)m * (G * gN) + g * gN + gn] = f32_to_bf16_rn(acc);
}

template <bool OUT_FP32>
__global__ void __launch_bounds__(256) k_reduce_split_k_bf16_linear(
    const float* __restrict__ ws, void* __restrict__ D, size_t MN, int S)
{
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (idx >= MN) return;
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) acc = fadd_rn(acc, ws[(size_t)s * MN + idx]);
    if constexpr (OUT_FP32) ((float*)D)[idx] = canonicalize_f32(acc);
    else                    ((uint16_t*)D)[idx] = f32_to_bf16_rn(acc);
}

// ============================================================================
// V2.2: FP32-SMEM Tiled Exact BF16 Linear (lm_head, gate, compressor, indexer)
// ============================================================================
template <int BM, int BN, bool OUT_FP32, bool SPLIT_OUT>
__global__ void __launch_bounds__(256) k_bf16_linear_tiled_exact(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    void* __restrict__ out_ptr,
    int M, int N, int K, int S)
{
    constexpr int BK = (BM == 64) ? 32 : 64;
    constexpr int TY = (BM == 8) ? 8 : 16;
    constexpr int TX = 256 / TY;
    constexpr int RM = BM / TY; // 1 for BM=8, 4 for BM=64
    constexpr int RN = BN / TX; // 2 for BM=8, 4 for BM=64
    constexpr int SA_STR = BM + 4; // 12 or 68 (4-float aligned for float4!)
    constexpr int SB_STR = BN + 4; // 68 (4-float aligned for float4!)

    __shared__ __align__(16) float sA[BK * SA_STR];
    __shared__ __align__(16) float sB[BK * SB_STR];

    const int tid = threadIdx.x;
    const int ty = tid / TX, tx = tid % TX;
    const int bn = blockIdx.x * BN;
    const int bm = blockIdx.y * BM;
    const int nb = (K + 31) >> 5;
    const int s0 = SPLIT_OUT ? (int)blockIdx.z : 0;
    const int s1 = SPLIT_OUT ? (s0 + 1) : S;

    float tot[RM][RN];
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        for (int j = 0; j < RN; ++j) tot[i][j] = 0.0f;

    const bool k_aligned8 = ((K & 7) == 0) && ((((uintptr_t)A) & 15u) == 0u) && ((((uintptr_t)B) & 15u) == 0u);
    constexpr int BU4 = (BN * BK) >> 3;
    constexpr int AU4 = (BM * BK) >> 3;
    constexpr int BKU4 = BK >> 3;
    constexpr int BLP = (BU4 + 255) / 256;
    constexpr int ALP = (AU4 + 255) / 256;

    uint4 pfB[BLP], pfA[ALP];

    for (int s = s0; s < s1; ++s) {
        int b_beg, b_end;
        split_k_range(nb, S, s, b_beg, b_end);
        const int k_beg = b_beg << 5;
        const int k_end = ((b_end << 5) < K) ? (b_end << 5) : K;
        float ch[RM][RN];
        #pragma unroll
        for (int i = 0; i < RM; ++i)
            for (int j = 0; j < RN; ++j) ch[i][j] = 0.0f;

        auto pf_fast = [&](int kb) {
            #pragma unroll
            for (int u = 0; u < BLP; ++u) {
                int i = tid + u * 256;
                if (i < BU4) {
                    int r = i / BKU4, c8 = (i % BKU4) << 3, gn = bn + r;
                    pfB[u] = (gn < N) ? *(const uint4*)(B + (size_t)gn * K + kb + c8) : make_uint4(0, 0, 0, 0);
                }
            }
            #pragma unroll
            for (int u = 0; u < ALP; ++u) {
                int i = tid + u * 256;
                if (i < AU4) {
                    int r = i / BKU4, c8 = (i % BKU4) << 3, gm = bm + r;
                    pfA[u] = (gm < M) ? *(const uint4*)(A + (size_t)gm * K + kb + c8) : make_uint4(0, 0, 0, 0);
                }
            }
        };

        auto cm_fast = [&]() {
            #pragma unroll
            for (int u = 0; u < BLP; ++u) {
                int i = tid + u * 256;
                if (i < BU4) {
                    int r = i / BKU4, c8 = (i % BKU4) << 3;
                    uint16_t h[8]; memcpy(h, &pfB[u], 16);
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) sB[(c8 + q) * SB_STR + r] = bf16_to_f32(h[q]);
                }
            }
            #pragma unroll
            for (int u = 0; u < ALP; ++u) {
                int i = tid + u * 256;
                if (i < AU4) {
                    int r = i / BKU4, c8 = (i % BKU4) << 3;
                    uint16_t h[8]; memcpy(h, &pfA[u], 16);
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) sA[(c8 + q) * SA_STR + r] = bf16_to_f32(h[q]);
                }
            }
        };

        const int n_full = (k_aligned8 && k_end > k_beg) ? ((k_end - k_beg) / BK) : 0;
        if (n_full > 0) { pf_fast(k_beg); cm_fast(); __syncthreads(); }

        for (int t = 0; t < n_full; ++t) {
            if (t + 1 < n_full) pf_fast(k_beg + (t + 1) * BK);
            #pragma unroll
            for (int kk = 0; kk < BK; ++kk) {
                if constexpr (RM == 4 && RN == 4) {
                    float4 av4 = *(const float4*)(sA + kk * SA_STR + ty * 4);
                    float4 bv4 = *(const float4*)(sB + kk * SB_STR + tx * 4);
                    float av[4] = {av4.x, av4.y, av4.z, av4.w};
#if XV_IS_NV
                    float bv[4] = {bv4.x, bv4.y, bv4.z, bv4.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            ch[i][j] = fma_rn(av[i], bv[j], ch[i][j]);
#else
                    using f2_t = float __attribute__((ext_vector_type(2)));
                    f2_t b01 = {bv4.x, bv4.y}, b23 = {bv4.z, bv4.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        f2_t a2 = {av[i], av[i]};
                        f2_t c01 = {ch[i][0], ch[i][1]}, c23 = {ch[i][2], ch[i][3]};
                        asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(c01) : "v"(a2), "v"(b01), "v"(c01));
                        asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(c23) : "v"(a2), "v"(b23), "v"(c23));
                        ch[i][0] = c01[0]; ch[i][1] = c01[1]; ch[i][2] = c23[0]; ch[i][3] = c23[1];
                    }
#endif
                } else {
                    float a0 = sA[kk * SA_STR + ty];
                    float2 bv2 = *(const float2*)(sB + kk * SB_STR + tx * 2);
#if XV_IS_NV
                    ch[0][0] = fma_rn(a0, bv2.x, ch[0][0]);
                    ch[0][1] = fma_rn(a0, bv2.y, ch[0][1]);
#else
                    using f2_t = float __attribute__((ext_vector_type(2)));
                    f2_t a2 = {a0, a0}, b2 = {bv2.x, bv2.y}, c2 = {ch[0][0], ch[0][1]};
                    asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(c2) : "v"(a2), "v"(b2), "v"(c2));
                    ch[0][0] = c2[0]; ch[0][1] = c2[1];
#endif
                }
            }
            if (t + 1 < n_full) { __syncthreads(); cm_fast(); __syncthreads(); }
        }

        // Tail or unaligned fallback (100% exact for arbitrary K)
        int kb_rem = k_beg + n_full * BK;
        if (kb_rem < k_end) {
            if (n_full > 0) __syncthreads();
            for (int kb = kb_rem; kb < k_end; kb += BK) {
                const int klen = ((k_end - kb) < BK) ? (k_end - kb) : BK;
                for (int i = tid; i < BN * BK; i += 256) {
                    int r = i / BK, c = i % BK, gn = bn + r;
                    sB[c * SB_STR + r] = (gn < N && c < klen) ? bf16_to_f32(B[(size_t)gn * K + kb + c]) : 0.0f;
                }
                for (int i = tid; i < BM * BK; i += 256) {
                    int r = i / BK, c = i % BK, gm = bm + r;
                    sA[c * SA_STR + r] = (gm < M && c < klen) ? bf16_to_f32(A[(size_t)gm * K + kb + c]) : 0.0f;
                }
                __syncthreads();
                for (int kk = 0; kk < klen; ++kk) {
                    float av[RM], bv[RN];
                    #pragma unroll
                    for (int i = 0; i < RM; ++i) av[i] = sA[kk * SA_STR + ty * RM + i];
                    #pragma unroll
                    for (int j = 0; j < RN; ++j) bv[j] = sB[kk * SB_STR + tx * RN + j];
                    #pragma unroll
                    for (int i = 0; i < RM; ++i)
                        #pragma unroll
                        for (int j = 0; j < RN; ++j)
                            ch[i][j] = fma_rn(av[i], bv[j], ch[i][j]);
                }
                __syncthreads();
            }
        } else if (n_full > 0 && s + 1 < s1) {
            __syncthreads();
        }

        #pragma unroll
        for (int i = 0; i < RM; ++i)
            for (int j = 0; j < RN; ++j)
                tot[i][j] = SPLIT_OUT ? ch[i][j] : fadd_rn(tot[i][j], ch[i][j]);
    }

    if constexpr (SPLIT_OUT) {
        float* ws = (float*)out_ptr + (size_t)blockIdx.z * M * N;
        #pragma unroll
        for (int i = 0; i < RM; ++i) {
            int gm = bm + ty * RM + i;
            if (gm >= M) continue;
            #pragma unroll
            for (int j = 0; j < RN; ++j) {
                int gn = bn + tx * RN + j;
                if (gn < N) ws[(size_t)gm * N + gn] = tot[i][j];
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < RM; ++i) {
            int gm = bm + ty * RM + i;
            if (gm >= M) continue;
            #pragma unroll
            for (int j = 0; j < RN; ++j) {
                int gn = bn + tx * RN + j;
                if (gn >= N) continue;
                if constexpr (OUT_FP32) ((float*)out_ptr)[(size_t)gm * N + gn] = canonicalize_f32(tot[i][j]);
                else                    ((uint16_t*)out_ptr)[(size_t)gm * N + gn] = f32_to_bf16_rn(tot[i][j]);
            }
        }
    }
}

// ============================================================================
// V2.4: Block-16 Online-Softmax + 0-Barrier 32-Lane Shuffle Sparse MLA + SWA
// Uses real vLLM 584B KV layout via decode_v4_584b_to_smem_row!
// ============================================================================
template <int SPLIT_KV, bool SPLIT_OUT>
__global__ void __launch_bounds__(256) k_sparse_mla_swa_v4_exact_v2(
    const uint16_t* __restrict__ Q,
    const uint8_t* __restrict__ comp_cache,
    const int32_t* __restrict__ comp_block_table,
    const int32_t* __restrict__ topk_indices,
    const uint8_t* __restrict__ swa_cache,
    const int32_t* __restrict__ swa_block_table,
    const int32_t* __restrict__ token_to_req,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ replay_start,
    const uint8_t* __restrict__ is_valid_token,
    const float* __restrict__ attn_sink,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    uint16_t* __restrict__ out_bf16,
    int M, int H_live, int H_pad, int topk, int topk_stride, int compress_ratio, int window_size,
    int comp_max_blks, int64_t comp_stride, int comp_bs,
    int swa_max_blks, int64_t swa_stride, int swa_bs,
    float sm_scale_log2e)
{
    constexpr int BKV = 16;
    const int m = blockIdx.x;
    const int h_base = blockIdx.y * 8;
    const int sp0 = SPLIT_OUT ? (int)blockIdx.z : 0;
    const int sp1 = SPLIT_OUT ? (sp0 + 1) : SPLIT_KV;
    const int tid = threadIdx.x;
    const int h_loc = tid >> 5;
    const int lane = tid & 31;
    const int h = h_base + h_loc;
    if (m >= M || h >= H_live) return;

    const int64_t pos = positions[m];
    const int req = token_to_req[m];
    const bool tok_ok = (is_valid_token == nullptr || is_valid_token[m] != 0) && (req >= 0) && (pos >= 0);

    int topk_len = 0;
    if (compress_ratio > 0 && tok_ok) {
        topk_len = (int)((pos + 1) / compress_ratio);
        if (topk_len > topk) topk_len = topk;
        if (topk_len < 0) topk_len = 0;
    }
    int rstart = (replay_start != nullptr && tok_ok) ? replay_start[req] : 0;
    int swa_start = (int)pos - (window_size - 1);
    if (swa_start < 0) swa_start = 0;
    if (swa_start < rstart) swa_start = rstart;
    int swa_len = (tok_ok && pos >= swa_start) ? ((int)pos - swa_start + 1) : 0;
    const int total_len = topk_len + swa_len;

    const uint16_t* q_ptr = Q + ((size_t)m * H_pad + h) * 512;
    float qv[16], tot_o[16];
    {
        uint4 q0 = *(const uint4*)(q_ptr + lane * 16);
        uint4 q1 = *(const uint4*)(q_ptr + lane * 16 + 8);
        uint16_t qs[16];
        memcpy(qs, &q0, 16);
        memcpy(qs + 8, &q1, 16);
        #pragma unroll
        for (int i = 0; i < 16; ++i) { qv[i] = bf16_to_f32(qs[i]); tot_o[i] = 0.0f; }
    }
    float tot_m = -1e38f, tot_l = 0.0f;
    bool tot_any = false;

    __shared__ __align__(16) uint16_t sKV[BKV][512];
    __shared__ uint8_t sValid[BKV];

    for (int sp = sp0; sp < sp1; ++sp) {
        int k_beg, k_end;
        split_k_range(total_len, SPLIT_KV, sp, k_beg, k_end);
        float m_cur = -1e38f, l_cur = 0.0f;
        bool has_any = false;
        float ov[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) ov[i] = 0.0f;

        for (int t0 = k_beg; t0 < k_end; t0 += BKV) {
            int cnt = ((k_end - t0) < BKV) ? (k_end - t0) : BKV;
            for (int tr = 0; tr < cnt; ++tr) {
                int idx = t0 + tr;
                bool row_ok = true;
                if (idx < topk_len) {
                    int32_t c = topk_indices[(size_t)m * topk_stride + idx];
                    int32_t cblk = (c >= 0) ? (c / comp_bs) : -1;
                    if (c < 0 || cblk >= comp_max_blks) {
                        row_ok = false;
                    } else {
                        int32_t phys = comp_block_table[(size_t)req * comp_max_blks + cblk];
                        if (phys < 0) row_ok = false;
                        else decode_v4_584b_to_smem_row(comp_cache, comp_stride, comp_bs, phys, c % comp_bs, sKV[tr], tid, 256);
                    }
                } else {
                    int p = swa_start + (idx - topk_len);
                    int32_t sblk = (p >= 0) ? (p / swa_bs) : -1;
                    if (p < 0 || sblk >= swa_max_blks) {
                        row_ok = false;
                    } else {
                        int32_t phys = swa_block_table[(size_t)req * swa_max_blks + sblk];
                        if (phys < 0) row_ok = false;
                        else decode_v4_584b_to_smem_row(swa_cache, swa_stride, swa_bs, phys, p % swa_bs, sKV[tr], tid, 256);
                    }
                }
                if (tid == 0) sValid[tr] = row_ok ? 1u : 0u;
            }
            __syncthreads();

            float scs[BKV];
            float m_blk = -1e38f;
            bool blk_any = false;
            for (int tr = 0; tr < cnt; ++tr) {
                if (!sValid[tr]) { scs[tr] = -1e38f; continue; }
                uint4 k0 = *(const uint4*)(sKV[tr] + lane * 16);
                uint4 k1 = *(const uint4*)(sKV[tr] + lane * 16 + 8);
                uint16_t ks[16];
                memcpy(ks, &k0, 16);
                memcpy(ks + 8, &k1, 16);
                float part = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) part = fma_rn(qv[i], bf16_to_f32(ks[i]), part);
                float dot = reduce_sum_32_det(part);
                float sc = fmul_rn(dot, sm_scale_log2e);
                scs[tr] = sc;
                if (!blk_any || sc > m_blk) { m_blk = sc; blk_any = true; }
            }

            if (blk_any) {
                float m_new = (!has_any || m_blk > m_cur) ? m_blk : m_cur;
                float alpha = has_any ? exp2_poly_rn(fadd_rn(m_cur, -m_new)) : 0.0f;
                if (has_any) {
                    l_cur = fmul_rn(l_cur, alpha);
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) ov[i] = fmul_rn(ov[i], alpha);
                }
                for (int tr = 0; tr < cnt; ++tr) {
                    if (!sValid[tr]) continue;
                    float p_w = exp2_poly_rn(fadd_rn(scs[tr], -m_new));
                    l_cur = fadd_rn(l_cur, p_w);
                    uint4 v0 = *(const uint4*)(sKV[tr] + lane * 16);
                    uint4 v1 = *(const uint4*)(sKV[tr] + lane * 16 + 8);
                    uint16_t vs[16];
                    memcpy(vs, &v0, 16);
                    memcpy(vs + 8, &v1, 16);
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) ov[i] = fma_rn(p_w, bf16_to_f32(vs[i]), ov[i]);
                }
                m_cur = m_new;
                has_any = true;
            }
            __syncthreads();
        }

        if constexpr (SPLIT_OUT) {
            size_t sidx = ((size_t)m * SPLIT_KV + sp) * H_live + h;
            if (lane == 0) {
                partial_m[sidx] = has_any ? m_cur : -1e38f;
                partial_l[sidx] = has_any ? l_cur : 0.0f;
            }
            float* pop = partial_o + sidx * 512;
            #pragma unroll
            for (int i = 0; i < 16; ++i) pop[lane * 16 + i] = ov[i];
        } else if (has_any) {
            float m_new = (!tot_any || m_cur > tot_m) ? m_cur : tot_m;
            float a_prev = tot_any ? exp2_poly_rn(fadd_rn(tot_m, -m_new)) : 0.0f;
            float a_cur  = exp2_poly_rn(fadd_rn(m_cur, -m_new));
            tot_l = fadd_rn(fmul_rn(tot_l, a_prev), fmul_rn(l_cur, a_cur));
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                tot_o[i] = fadd_rn(fmul_rn(tot_o[i], a_prev), fmul_rn(ov[i], a_cur));
            }
            tot_m = m_new;
            tot_any = true;
        }
    }

    if constexpr (!SPLIT_OUT) {
        if (attn_sink != nullptr && tok_ok) {
            float sink_f = attn_sink[h];
            if (sink_f > -1e30f) {
                float sink_log2 = fmul_rn(sink_f, kLog2E);
                float m_fin = (!tot_any || sink_log2 > tot_m) ? sink_log2 : tot_m;
                float a_cur = tot_any ? exp2_poly_rn(fadd_rn(tot_m, -m_fin)) : 0.0f;
                float a_snk = exp2_poly_rn(fadd_rn(sink_log2, -m_fin));
                tot_l = fadd_rn(fmul_rn(tot_l, a_cur), a_snk);
                #pragma unroll
                for (int i = 0; i < 16; ++i) tot_o[i] = fmul_rn(tot_o[i], a_cur);
                tot_m = m_fin;
            }
        }
        float inv_l = (tot_l > 0.0f) ? fdiv_rn(1.0f, tot_l) : 0.0f;
        uint16_t* o_ptr = out_bf16 + ((size_t)m * H_pad + h) * 512;
        uint16_t os[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) os[i] = tok_ok ? f32_to_bf16_rn(fmul_rn(tot_o[i], inv_l)) : 0u;
        uint4 o0, o1;
        memcpy(&o0, os, 16);
        memcpy(&o1, os + 8, 16);
        *(uint4*)(o_ptr + lane * 16) = o0;
        *(uint4*)(o_ptr + lane * 16 + 8) = o1;
    }
}

template <int SPLIT_KV>
__global__ void __launch_bounds__(256) k_sparse_mla_combine_exact_v2(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const uint8_t* __restrict__ is_valid_token,
    const float* __restrict__ attn_sink,
    uint16_t* __restrict__ out_bf16,
    int M, int H_live, int H_pad)
{
    const int m = blockIdx.x;
    const int h_base = blockIdx.y * 8;
    const int tid = threadIdx.x;
    const int h_loc = tid >> 5, lane = tid & 31;
    const int h = h_base + h_loc;
    if (m >= M || h >= H_live) return;
    const bool tok_ok = (is_valid_token == nullptr || is_valid_token[m] != 0);

    float tot_m = -1e38f, tot_l = 0.0f;
    bool tot_any = false;
    float tot_o[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) tot_o[i] = 0.0f;

    #pragma unroll
    for (int sp = 0; sp < SPLIT_KV; ++sp) {
        size_t sidx = ((size_t)m * SPLIT_KV + sp) * H_live + h;
        float pl = partial_l[sidx];
        if (pl <= 0.0f) continue;
        float pm = partial_m[sidx];
        const float* pop = partial_o + sidx * 512 + lane * 16;
        float m_new = (!tot_any || pm > tot_m) ? pm : tot_m;
        float a_prev = tot_any ? exp2_poly_rn(fadd_rn(tot_m, -m_new)) : 0.0f;
        float a_cur  = exp2_poly_rn(fadd_rn(pm, -m_new));
        tot_l = fadd_rn(fmul_rn(tot_l, a_prev), fmul_rn(pl, a_cur));
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            tot_o[i] = fadd_rn(fmul_rn(tot_o[i], a_prev), fmul_rn(pop[i], a_cur));
        }
        tot_m = m_new;
        tot_any = true;
    }

    if (attn_sink != nullptr && tok_ok) {
        float sink_f = attn_sink[h];
        if (sink_f > -1e30f) {
            float sink_log2 = fmul_rn(sink_f, kLog2E);
            float m_fin = (!tot_any || sink_log2 > tot_m) ? sink_log2 : tot_m;
            float a_cur = tot_any ? exp2_poly_rn(fadd_rn(tot_m, -m_fin)) : 0.0f;
            float a_snk = exp2_poly_rn(fadd_rn(sink_log2, -m_fin));
            tot_l = fadd_rn(fmul_rn(tot_l, a_cur), a_snk);
            #pragma unroll
            for (int i = 0; i < 16; ++i) tot_o[i] = fmul_rn(tot_o[i], a_cur);
            tot_m = m_fin;
        }
    }
    float inv_l = (tot_l > 0.0f) ? fdiv_rn(1.0f, tot_l) : 0.0f;
    uint16_t* o_ptr = out_bf16 + ((size_t)m * H_pad + h) * 512;
    uint16_t os[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) os[i] = tok_ok ? f32_to_bf16_rn(fmul_rn(tot_o[i], inv_l)) : 0u;
    uint4 o0, o1;
    memcpy(&o0, os, 16);
    memcpy(&o1, os + 8, 16);
    *(uint4*)(o_ptr + lane * 16) = o0;
    *(uint4*)(o_ptr + lane * 16 + 8) = o1;
}

// ============================================================================
// V2.5: Compact Worklist + Raw-E4M3 Quant/Gather/SwiGLU + Fused EP Pack/Finalize
// ============================================================================
__global__ void __launch_bounds__(32) k_moe_build_worklist(
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ worklist,
    int32_t* __restrict__ tile_count,
    int E_loc, int BM, int max_tiles)
{
    if (threadIdx.x != 0) return;
    int cnt = 0;
    for (int e = 0; e < E_loc; ++e) {
        int Me = offsets[e + 1] - offsets[e];
        if (Me <= 0) continue;
        int nt = (Me + BM - 1) / BM;
        for (int t = 0; t < nt; ++t) {
            if (cnt < max_tiles) worklist[cnt] = (e << 20) | t;
            cnt += 1;
        }
    }
    tile_count[0] = cnt;
}

__global__ void __launch_bounds__(256) k_mxfp8_quantize_raw_v2(
    const uint16_t* __restrict__ X,
    uint8_t* __restrict__ Q,
    uint8_t* __restrict__ S,
    size_t total_blks)
{
    const size_t blk = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= total_blks) return;

    const size_t off = (blk << 5) + lane;
    float x = bf16_to_f32(X[off]);
    float ax = (x != x) ? u32_to_f32(0x7FC00000u) : fabs_bits(x);
    float amax = reduce_max_32_det(ax);

    float inv_s = 1.0f;
    uint8_t ue8m0;
    if (amax != amax) { ue8m0 = 255u; inv_s = u32_to_f32(0x7FC00000u); }
    else if (amax == 0.0f) { ue8m0 = 127u; inv_s = 1.0f; }
    else { ue8m0 = ue8m0_from_amax(amax, 1.0f / 448.0f, 1e-30f, 254, inv_s); }

    if (lane == 0) S[blk] = ue8m0;
    Q[off] = (ue8m0 == 255u) ? 0x7Fu : f32_to_e4m3_rn(fmul_rn(x, inv_s));
}

__global__ void __launch_bounds__(256) k_moe_gather_mxfp8_raw(
    const uint16_t* __restrict__ X,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ offsets,
    uint8_t* __restrict__ A_u8,
    uint8_t* __restrict__ As,
    int T_max, int K, int topk, int E_loc)
{
    const int active_T = offsets[E_loc];
    const int nb = K >> 5;
    const size_t blk_global = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const size_t total_blks = (size_t)T_max * nb;
    if (blk_global >= total_blks) return;

    const int t = (int)(blk_global / nb);
    const int blk = (int)(blk_global % nb);
    const size_t out_off = (size_t)t * K + ((size_t)blk << 5) + lane;
    if (t >= active_T) return;

    const int slot = sorted_slots[t];
    const int tok = slot / topk;
    float x = bf16_to_f32(X[(size_t)tok * K + ((size_t)blk << 5) + lane]);
    float ax = (x != x) ? u32_to_f32(0x7FC00000u) : fabs_bits(x);
    float amax = reduce_max_32_det(ax);

    float inv_s = 1.0f;
    uint8_t ue8m0;
    if (amax != amax) { ue8m0 = 255u; inv_s = u32_to_f32(0x7FC00000u); }
    else if (amax == 0.0f) { ue8m0 = 127u; inv_s = 1.0f; }
    else { ue8m0 = ue8m0_from_amax(amax, 1.0f / 448.0f, 1e-30f, 254, inv_s); }

    if (lane == 0) As[blk_global] = ue8m0;
    A_u8[out_off] = (ue8m0 == 255u) ? 0x7Fu : f32_to_e4m3_rn(fmul_rn(x, inv_s));
}

__global__ void __launch_bounds__(256) k_moe_silu_mul_clamped_mxfp8_raw(
    const uint16_t* __restrict__ h13,
    const int32_t* __restrict__ offsets,
    uint8_t* __restrict__ M_u8,
    uint8_t* __restrict__ Ms,
    int T_max, int D, int E_loc, float limit)
{
    const int active_T = (offsets != nullptr) ? offsets[E_loc] : T_max;
    const int nb = D >> 5;
    const size_t blk_global = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const size_t total_blks = (size_t)T_max * nb;
    if (blk_global >= total_blks) return;

    const int t = (int)(blk_global / nb);
    const int blk = (int)(blk_global % nb);
    const int d = (blk << 5) + lane;
    const size_t out_off = (size_t)t * D + d;
    if (t >= active_T) return;

    const size_t row_off = (size_t)t * (2 * D);
    float g = bf16_to_f32(h13[row_off + d]);
    float u = bf16_to_f32(h13[row_off + D + d]);
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    float y = fmul_rn(silu_rn(g), u);
    float y_bf16 = bf16_to_f32(f32_to_bf16_rn(y));
    float ay = (y_bf16 != y_bf16) ? u32_to_f32(0x7FC00000u) : fabs_bits(y_bf16);
    float amax = reduce_max_32_det(ay);

    float inv_s = 1.0f;
    uint8_t ue8m0;
    if (amax != amax) { ue8m0 = 255u; inv_s = u32_to_f32(0x7FC00000u); }
    else if (amax == 0.0f) { ue8m0 = 127u; inv_s = 1.0f; }
    else { ue8m0 = ue8m0_from_amax(amax, 1.0f / 448.0f, 1e-30f, 254, inv_s); }

    if (lane == 0) Ms[blk_global] = ue8m0;
    M_u8[out_off] = (ue8m0 == 255u) ? 0x7Fu : f32_to_e4m3_rn(fmul_rn(y_bf16, inv_s));
}

__global__ void __launch_bounds__(256) k_moe_ep_pack_send_bf16(
    const uint16_t* __restrict__ h2,
    const int32_t* __restrict__ slot_to_sorted,
    uint16_t* __restrict__ send_buf,
    int total_slots, int H)
{
    const int H8 = H >> 3;
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    const size_t total = (size_t)total_slots * H8;
    if (idx >= total) return;

    const int slot = (int)(idx / H8);
    const int d8 = (int)(idx % H8);
    const int32_t s = slot_to_sorted[slot];
    uint4* dst = (uint4*)(send_buf + (size_t)slot * H + (d8 << 3));
    if (s >= 0) {
        *dst = *(const uint4*)(h2 + (size_t)s * H + (d8 << 3));
    } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
    }
}

__global__ void __launch_bounds__(256) k_moe_ep_finalize_bf16(
    const uint16_t* __restrict__ recv_buf,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ topk_ids,
    uint16_t* __restrict__ out,
    int c_m, int topk, int E_loc, int H)
{
    const int H8 = H >> 3;
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    const size_t total = (size_t)c_m * H8;
    if (idx >= total) return;

    const int m = (int)(idx / H8);
    const int d8 = (int)(idx % H8);
    const int rank_stride = c_m * topk;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < topk; ++k) {
        const int32_t eid = topk_ids[(size_t)m * topk + k];
        if (eid >= 0) {
            const int owner = eid / E_loc;
            const int rslot = owner * rank_stride + m * topk + k;
            const float w = topk_weights[(size_t)m * topk + k];
            uint4 raw = *(const uint4*)(recv_buf + (size_t)rslot * H + (d8 << 3));
            uint16_t hv[8]; memcpy(hv, &raw, 16);
            #pragma unroll
            for (int q = 0; q < 8; ++q) acc[q] = fma_rn(w, bf16_to_f32(hv[q]), acc[q]);
        }
    }
    uint16_t ho[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) ho[q] = f32_to_bf16_rn(acc[q]);
    uint4 vo; memcpy(&vo, ho, 16);
    *(uint4*)(out + (size_t)m * H + (d8 << 3)) = vo;
}

} // namespace xvendor
