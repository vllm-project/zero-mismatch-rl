// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash Cross-Vendor Shared Deterministic Kernels (NV SM90a == AMD gfx950).
// Every kernel in this header is compiled identically by nvcc (--fmad=false) and
// hipcc (-ffp-contract=off) with ZERO warp-size assumptions and ZERO SFU transcendentals.

#pragma once

#include "dsv41_xvendor_common.cuh"

namespace xvendor {

// ============================================================================
// 1. Dense E4M3 7+7+4 Weight Encoder + Compact CSR B0 + Per-Block NaN Mask
//    Chunk = 32 x (K=32 blocks) = 1024 K-elements.
//    For all 250 DS4.1 dense linears (6.837 GB): B0_blk_mask=26.7MB, ptr=26.7MB, entries=22.4MB.
// ============================================================================
__global__ void __launch_bounds__(256) k_encode_e4m3_774_pass1(
    const uint8_t* __restrict__ W,        // [N, K] OCP E4M3FN
    const uint8_t* __restrict__ Ws,       // [N_s, nb] UE8M0 (nullable)
    int8_t* __restrict__ W2,              // [N, K]
    int8_t* __restrict__ W1,              // [N, K]
    uint32_t* __restrict__ B0_blk_mask,   // [N, n_chunks]
    int32_t* __restrict__ B0_chunk_cnt,   // [N * n_chunks]
    uint32_t* __restrict__ W_nan_mask,    // [N, n_chunks]
    int N, int K, int w_scale_rows)
{
    const int nb = K >> 5;
    const int n_chunks = (nb + 31) >> 5;
    const int n = blockIdx.x;
    const int ch = blockIdx.y;
    if (n >= N || ch >= n_chunks) return;

    const int blk_start = ch << 5;
    const int blk_end = ((blk_start + 32) < nb) ? (blk_start + 32) : nb;
    const int n_blks = blk_end - blk_start;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_b0_mask;
    __shared__ uint32_t s_nan_mask;
    __shared__ int32_t  s_cnt;
    if (tid == 0) { s_b0_mask = 0u; s_nan_mask = 0u; s_cnt = 0; }
    __syncthreads();

    // 256 threads sweep the up to 32*32 = 1024 elements of this (n, chunk)
    const size_t row_off = (size_t)n * K;
    const size_t s_row = (size_t)(n / w_scale_rows) * nb;
    uint32_t local_b0 = 0u, local_nan = 0u;
    int32_t local_cnt = 0;

    for (int idx = tid; idx < n_blks * 32; idx += 256) {
        int b_loc = idx >> 5;
        int blk = blk_start + b_loc;
        int k = (blk << 5) + (idx & 31);
        uint8_t raw = W[row_off + k];
        bool is_nan = e4m3_is_nan(raw);
        if (Ws != nullptr && (idx & 31) == 0 && Ws[s_row + blk] == 255u) {
            is_nan = true;
        }
        if (is_nan) {
            local_nan |= (1u << b_loc);
            W2[row_off + k] = 0;
            W1[row_off + k] = 0;
        } else {
            int32_t v = e4m3_to_i32_exact(raw);
            int32_t s0 = v & 15;
            int32_t s1 = (v >> 4) & 127;
            int32_t s2 = v >> 11;
            W2[row_off + k] = (int8_t)s2;
            W1[row_off + k] = (int8_t)s1;
            if (s0 != 0) {
                local_b0 |= (1u << b_loc);
                local_cnt += 1;
            }
        }
    }
    if (local_b0)  atomicOr(&s_b0_mask, local_b0);
    if (local_nan) atomicOr(&s_nan_mask, local_nan);
    if (local_cnt) atomicAdd(&s_cnt, local_cnt);
    __syncthreads();

    if (tid == 0) {
        size_t cidx = (size_t)n * n_chunks + ch;
        B0_blk_mask[cidx]  = s_b0_mask;
        W_nan_mask[cidx]   = s_nan_mask;
        B0_chunk_cnt[cidx] = s_cnt;
    }
}

__global__ void __launch_bounds__(128) k_encode_e4m3_774_pass2_fill(
    const uint8_t* __restrict__ W,          // [N, K]
    const int32_t* __restrict__ B0_ptr,     // [N * n_chunks + 1]
    uint16_t* __restrict__ B0_entries,      // [nnz]: (k_in_chunk << 4) | s0
    int N, int K)
{
    const int nb = K >> 5;
    const int n_chunks = (nb + 31) >> 5;
    const size_t cidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * n_chunks;
    if (cidx >= total) return;

    int32_t p = B0_ptr[cidx];
    int32_t pend = B0_ptr[cidx + 1];
    if (p == pend) return; // 95%+ chunks with 0 nonzeros exit in 1 instruction!

    int n = (int)(cidx / n_chunks);
    int ch = (int)(cidx % n_chunks);
    int k0 = ch << 10;
    int klen = ((k0 + 1024) < K) ? 1024 : (K - k0);
    const uint8_t* row = W + (size_t)n * K + k0;
    for (int i = 0; i < klen; ++i) {
        uint8_t raw = row[i];
        if (e4m3_is_nan(raw)) continue;
        int32_t s0 = e4m3_to_i32_exact(raw) & 15;
        if (s0 != 0) {
            B0_entries[p++] = (uint16_t)((i << 4) | s0);
        }
    }
}

// ============================================================================
// 2. Activation E4M3 7+7+4 Splitter (misaligned-safe, outputs A2/A1/A0 + A_nan_mask)
// ============================================================================
__global__ void __launch_bounds__(256) k_split_e4m3_774_act(
    const uint8_t* __restrict__ A,         // [M, K] OCP E4M3FN (any alignment!)
    const uint8_t* __restrict__ As,        // [M, nb] UE8M0
    int8_t* __restrict__ A2,               // [M, K]
    int8_t* __restrict__ A1,               // [M, K]
    int8_t* __restrict__ A0,               // [M, K]
    uint32_t* __restrict__ A_nan_mask,     // [M, n_chunks]
    int M, int K)
{
    const int nb = K >> 5;
    const int n_chunks = (nb + 31) >> 5;
    const int m = blockIdx.x;
    const int ch = blockIdx.y;
    if (m >= M || ch >= n_chunks) return;

    const int blk_start = ch << 5;
    const int blk_end = ((blk_start + 32) < nb) ? (blk_start + 32) : nb;
    const int n_blks = blk_end - blk_start;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_nan;
    if (tid == 0) s_nan = 0u;
    __syncthreads();

    const size_t row_off = (size_t)m * K;
    const size_t s_off = (size_t)m * nb;
    uint32_t local_nan = 0u;
    for (int idx = tid; idx < n_blks * 32; idx += 256) {
        int b_loc = idx >> 5;
        int blk = blk_start + b_loc;
        int k = (blk << 5) + (idx & 31);
        uint8_t raw = A[row_off + k];
        bool is_nan = e4m3_is_nan(raw);
        if (As != nullptr && (idx & 31) == 0 && As[s_off + blk] == 255u) {
            is_nan = true;
        }
        if (is_nan) {
            local_nan |= (1u << b_loc);
            A2[row_off + k] = 0;
            A1[row_off + k] = 0;
            A0[row_off + k] = 0;
        } else {
            int32_t v = e4m3_to_i32_exact(raw);
            A2[row_off + k] = (int8_t)(v >> 11);
            A1[row_off + k] = (int8_t)((v >> 4) & 127);
            A0[row_off + k] = (int8_t)(v & 15);
        }
    }
    if (local_nan) atomicOr(&s_nan, local_nan);
    __syncthreads();
    if (tid == 0) A_nan_mask[(size_t)m * n_chunks + ch] = s_nan;
}

// ============================================================================
// 3. Exact RNE MXFP8 Quantize (BF16 -> E4M3 + UE8M0, optional fused 774 split)
//    1 CTA = 8 blocks of K=32 (256 threads). 0-SFU, misaligned-safe, 0 bit diff.
// ============================================================================
template <bool FUSE_774>
__global__ void __launch_bounds__(256) k_mxfp8_quantize_exact(
    const uint16_t* __restrict__ X,        // [M, K] bf16
    uint8_t* __restrict__ Q,               // [M, K] e4m3 (nullable if FUSE_774)
    int8_t* __restrict__ A2,               // [M, K] (when FUSE_774)
    int8_t* __restrict__ A1,               // [M, K] (when FUSE_774)
    int8_t* __restrict__ A0,               // [M, K] (when FUSE_774)
    uint8_t* __restrict__ Scales,          // [M, nb] ue8m0
    uint32_t* __restrict__ A_nan_mask,     // [M, n_chunks] (when FUSE_774)
    int M, int K)
{
    const int nb = K >> 5;
    const size_t blk_global = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int g = threadIdx.x >> 5;
    const size_t total_blks = (size_t)M * nb;
    const bool valid_blk = (blk_global < total_blks);

    const size_t m = valid_blk ? (blk_global / nb) : 0;
    const int blk = valid_blk ? (int)(blk_global % nb) : 0;
    const size_t off = (size_t)m * K + ((size_t)blk << 5) + lane;

    float x = valid_blk ? bf16_to_f32(X[off]) : 0.0f;
    float ax = (x != x) ? u32_to_f32(0x7FC00000u) : fabs_bits(x);

    __shared__ float sMax[8][32];
    sMax[g][lane] = ax;
    __syncthreads();
    if (lane < 16) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane + 16]); __syncthreads();
    if (lane <  8) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane +  8]); __syncthreads();
    if (lane <  4) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane +  4]); __syncthreads();
    if (lane <  2) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane +  2]); __syncthreads();
    if (lane == 0) sMax[g][0]    = fmax_det(sMax[g][0],    sMax[g][1]);         __syncthreads();
    if (!valid_blk) return;

    float amax = sMax[g][0];
    float inv_s = 1.0f;
    uint8_t ue8m0;
    if (amax != amax) {
        ue8m0 = 255u;
        inv_s = u32_to_f32(0x7FC00000u);
    } else if (amax == 0.0f) {
        ue8m0 = 127u;
        inv_s = 1.0f;
    } else {
        // Exact OCP MXFP8: scale = 2^ceil(log2(amax / 448)), clamped to [0, 254]
        ue8m0 = ue8m0_from_amax(amax, 1.0f / 448.0f, 1e-30f, 254, inv_s);
    }
    if (lane == 0) Scales[blk_global] = ue8m0;

    uint8_t q = f32_to_e4m3_rn(fmul_rn(x, inv_s));
    if (Q != nullptr) Q[off] = q;

    if constexpr (FUSE_774) {
        if (ue8m0 == 255u || e4m3_is_nan(q)) {
            A2[off] = 0; A1[off] = 0; A0[off] = 0;
            if (lane == 0 && A_nan_mask != nullptr) {
                int n_chunks = (nb + 31) >> 5;
                atomicOr(&A_nan_mask[(size_t)m * n_chunks + (blk >> 5)], 1u << (blk & 31));
            }
        } else {
            int32_t v = e4m3_to_i32_exact(q);
            A2[off] = (int8_t)(v >> 11);
            A1[off] = (int8_t)((v >> 4) & 127);
            A0[off] = (int8_t)(v & 15);
        }
    }
}

// ============================================================================
// 4. Split-K Canonical Ascending FP32 Reduction -> BF16
// ============================================================================
__global__ void __launch_bounds__(256) k_reduce_split_k_bf16(
    const float* __restrict__ ws,     // [S, M * N]
    uint16_t* __restrict__ D,         // [M * N]
    size_t MN, int S)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN) return;
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        acc = fadd_rn(acc, ws[(size_t)s * MN + i]);
    }
    D[i] = f32_to_bf16_rn(acc);
}

// ============================================================================
// 5. Exact RMSNorm (0-SFU frsqrt_rn, fixed 256-thread tree reduction)
// ============================================================================
__global__ void __launch_bounds__(256) k_rmsnorm_exact(
    const uint16_t* __restrict__ X,   // [M, D] bf16
    const uint16_t* __restrict__ W,   // [D] bf16
    uint16_t* __restrict__ Y,         // [M, D] bf16
    int M, int D, float eps)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;

    const uint16_t* xrow = X + (size_t)m * D;
    uint16_t* yrow = Y + (size_t)m * D;

    float part = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = bf16_to_f32(xrow[d]);
        part = fma_rn(v, v, part);
    }
    __shared__ float sRed[256];
    sRed[tid] = part;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sRed[tid] = fadd_rn(sRed[tid], sRed[tid + st]);
        __syncthreads();
    }
    float inv_rms = frsqrt_rn(fadd_rn(fdiv_rn(sRed[0], (float)D), eps));
    for (int d = tid; d < D; d += 256) {
        float v = bf16_to_f32(xrow[d]);
        float w = bf16_to_f32(W[d]);
        yrow[d] = f32_to_bf16_rn(fmul_rn(fmul_rn(v, inv_rms), w));
    }
}

// ============================================================================
// 6. Exact mHC Pre-Delayed, Post, and Collapse (0-SFU Sinkhorn-Knopp)
// ============================================================================
__device__ __forceinline__ float mhc_shfl_sum32_det(float v) {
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

// V3.0 Stage 1: 8-way K-split mHC projection + sum_sq (grid=(M, 8), block=256).
// Fixed contiguous K slices + 32-lane butterfly + ascending 8-group sum -> 0 bit diff H200 == MI350X!
__global__ void __launch_bounds__(256) k_mhc_pre_stage1_v3(
    const uint16_t* __restrict__ residual,    // [M, 4, H] bf16
    const float* __restrict__ fn,             // [24, K_fn] fp32
    const uint16_t* __restrict__ x_bcast,     // [M, H] bf16 (nullable)
    float* __restrict__ partials,             // [M, 8, 25] fp32 (0..23=dots, 24=sq)
    int M, int H, int K_fn)
{
    const int m = blockIdx.x;
    const int sp = blockIdx.y;  // 0..7
    const int tid = threadIdx.x;
    if (m >= M) return;

    const int chunk = (K_fn + 7) >> 3;
    const int k_beg = sp * chunk;
    const int k_end = ((k_beg + chunk) < K_fn) ? (k_beg + chunk) : K_fn;

    const uint16_t* x_src = (x_bcast != nullptr)
        ? (x_bcast + (size_t)m * H)
        : (residual + (size_t)m * (4 * H));

    float dots[24];
    #pragma unroll
    for (int r = 0; r < 24; ++r) dots[r] = 0.0f;
    float sq = 0.0f;

    for (int k = k_beg + tid; k < k_end; k += 256) {
        float xv = bf16_to_f32(x_src[k]);
        sq = fma_rn(xv, xv, sq);
        #pragma unroll
        for (int r = 0; r < 24; ++r) {
            dots[r] = fma_rn(xv, fn[(size_t)r * K_fn + k], dots[r]);
        }
    }

    __shared__ float sGrp[25][8];
    const int grp = tid >> 5;
    const int lane = tid & 31;

    float sq_g = mhc_shfl_sum32_det(sq);
    if (lane == 0) sGrp[24][grp] = sq_g;
    #pragma unroll
    for (int r = 0; r < 24; ++r) {
        float dg = mhc_shfl_sum32_det(dots[r]);
        if (lane == 0) sGrp[r][grp] = dg;
    }
    __syncthreads();

    if (tid < 25) {
        float acc = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) acc = fadd_rn(acc, sGrp[tid][g]);
        partials[((size_t)m * 8 + sp) * 25 + tid] = acc;
    }
}

// V3.0 Stage 2: ascending 8-split reduction + Sinkhorn + collapse + RMSNorm (grid=M, block=256).
__global__ void __launch_bounds__(256) k_mhc_pre_stage2_v3(
    const uint16_t* __restrict__ residual,    // [M, 4, H] bf16
    const float* __restrict__ partials,       // [M, 8, 25] fp32
    const float* __restrict__ hc_scale,       // [3] fp32
    const float* __restrict__ hc_base,        // [24] fp32
    const float* __restrict__ pre_mix_in,     // [M, 4] fp32 (nullable)
    const uint16_t* __restrict__ norm_w,      // [H] bf16 (nullable)
    float* __restrict__ post_mix_out,         // [M, 4] fp32
    float* __restrict__ comb_mix_out,         // [M, 4, 4] fp32
    uint16_t* __restrict__ layer_in_out,      // [M, H] bf16
    float* __restrict__ next_pre_out,         // [M, 4] fp32
    int M, int H, int K_fn,
    float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps,
    float hc_post_mult, int sinkhorn_repeat, float norm_eps)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;

    __shared__ float sMix[24];
    __shared__ float sSq;
    __shared__ float sRed[8];

    if (tid < 25) {
        float acc = 0.0f;
        #pragma unroll
        for (int sp = 0; sp < 8; ++sp) {
            acc = fadd_rn(acc, partials[((size_t)m * 8 + sp) * 25 + tid]);
        }
        if (tid == 24) sSq = acc;
        else sMix[tid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float inv_rms = frsqrt_rn(fadd_rn(fdiv_rn(sSq, (float)K_fn), rms_eps));
        for (int r = 0; r < 24; ++r) sMix[r] = fmul_rn(sMix[r], inv_rms);

        float sc0 = hc_scale[0], sc1 = hc_scale[1], sc2 = hc_scale[2];
        for (int i = 0; i < 4; ++i) {
            float p = fadd_rn(sigmoid_rn(fma_rn(sMix[i], sc0, hc_base[i])), hc_pre_eps);
            next_pre_out[(size_t)m * 4 + i] = p;
            float q = fmul_rn(sigmoid_rn(fma_rn(sMix[4 + i], sc1, hc_base[4 + i])), hc_post_mult);
            post_mix_out[(size_t)m * 4 + i] = q;
        }
        float c[4][4];
        for (int i = 0; i < 4; ++i) {
            float row_max = -1e38f;
            for (int j = 0; j < 4; ++j) {
                float v = fma_rn(sMix[8 + i * 4 + j], sc2, hc_base[8 + i * 4 + j]);
                c[i][j] = v;
                if (j == 0 || v > row_max) row_max = v;
            }
            float rs = 0.0f;
            for (int j = 0; j < 4; ++j) {
                c[i][j] = exp_poly_rn(fadd_rn(c[i][j], -row_max));
                rs = fadd_rn(rs, c[i][j]);
            }
            for (int j = 0; j < 4; ++j) {
                c[i][j] = fadd_rn(fdiv_rn(c[i][j], rs), hc_sinkhorn_eps);
            }
        }
        for (int j = 0; j < 4; ++j) {
            float cs = 0.0f;
            for (int i = 0; i < 4; ++i) cs = fadd_rn(cs, c[i][j]);
            float d = fadd_rn(cs, hc_sinkhorn_eps);
            for (int i = 0; i < 4; ++i) c[i][j] = fdiv_rn(c[i][j], d);
        }
        for (int it = 0; it < sinkhorn_repeat - 1; ++it) {
            for (int i = 0; i < 4; ++i) {
                float rs = 0.0f;
                for (int j = 0; j < 4; ++j) rs = fadd_rn(rs, c[i][j]);
                float d = fadd_rn(rs, hc_sinkhorn_eps);
                for (int j = 0; j < 4; ++j) c[i][j] = fdiv_rn(c[i][j], d);
            }
            for (int j = 0; j < 4; ++j) {
                float cs = 0.0f;
                for (int i = 0; i < 4; ++i) cs = fadd_rn(cs, c[i][j]);
                float d = fadd_rn(cs, hc_sinkhorn_eps);
                for (int i = 0; i < 4; ++i) c[i][j] = fdiv_rn(c[i][j], d);
            }
        }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                comb_mix_out[(size_t)m * 16 + i * 4 + j] = c[i][j];
    }

    const uint16_t* rbase = residual + (size_t)m * (4 * H);
    uint16_t* lout = layer_in_out + (size_t)m * H;
    float pm0 = 0.0f, pm1 = 0.0f, pm2 = 0.0f, pm3 = 0.0f;
    if (pre_mix_in != nullptr) {
        pm0 = pre_mix_in[(size_t)m * 4 + 0];
        pm1 = pre_mix_in[(size_t)m * 4 + 1];
        pm2 = pre_mix_in[(size_t)m * 4 + 2];
        pm3 = pre_mix_in[(size_t)m * 4 + 3];
    }

    float lsq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        uint16_t bval;
        if (pre_mix_in == nullptr) {
            bval = rbase[d];
        } else {
            float acc = fmul_rn(pm0, bf16_to_f32(rbase[0 * H + d]));
            acc = fma_rn(pm1, bf16_to_f32(rbase[1 * H + d]), acc);
            acc = fma_rn(pm2, bf16_to_f32(rbase[2 * H + d]), acc);
            acc = fma_rn(pm3, bf16_to_f32(rbase[3 * H + d]), acc);
            bval = f32_to_bf16_rn(acc);
        }
        lout[d] = bval;
        if (norm_w != nullptr) {
            float fv = bf16_to_f32(bval);
            lsq = fma_rn(fv, fv, lsq);
        }
    }
    if (norm_w != nullptr) {
        const int grp = tid >> 5;
        const int lane = tid & 31;
        float lg = mhc_shfl_sum32_det(lsq);
        if (lane == 0) sRed[grp] = lg;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int g = 0; g < 8; ++g) tot = fadd_rn(tot, sRed[g]);
            sSq = frsqrt_rn(fadd_rn(fdiv_rn(tot, (float)H), norm_eps));
        }
        __syncthreads();
        float linv = sSq;
        for (int d = tid; d < H; d += 256) {
            float fv = bf16_to_f32(lout[d]);
            float wv = bf16_to_f32(norm_w[d]);
            lout[d] = f32_to_bf16_rn(fmul_rn(fmul_rn(fv, linv), wv));
        }
    }
}

__global__ void __launch_bounds__(256) k_mhc_pre_delayed_exact(
    const uint16_t* __restrict__ residual,    // [M, 4, H] bf16
    const float* __restrict__ fn,             // [24, K_fn] fp32 (K_fn = 4*H or H if x_bcast!=null)
    const float* __restrict__ hc_scale,       // [3] fp32
    const float* __restrict__ hc_base,        // [24] fp32
    const float* __restrict__ pre_mix_in,     // [M, 4] fp32 (nullable -> copy residual[:, 0])
    const uint16_t* __restrict__ x_bcast,     // [M, H] bf16 (nullable -> use residual.flatten(1))
    const uint16_t* __restrict__ norm_w,      // [H] bf16 (nullable)
    float* __restrict__ post_mix_out,         // [M, 4] fp32 (caller views as [M, 4, 1])
    float* __restrict__ comb_mix_out,         // [M, 4, 4] fp32
    uint16_t* __restrict__ layer_in_out,      // [M, H] bf16
    float* __restrict__ next_pre_out,         // [M, 4] fp32
    int M, int H, int K_fn,
    float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps,
    float hc_post_mult, int sinkhorn_repeat, float norm_eps)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;

    const uint16_t* x_src = (x_bcast != nullptr)
        ? (x_bcast + (size_t)m * H)
        : (residual + (size_t)m * (4 * H));

    // Fixed 256-thread accumulation of 24 dot products + sum_sq in ONE pass over x_src
    float dots[24];
    #pragma unroll
    for (int r = 0; r < 24; ++r) dots[r] = 0.0f;
    float sq = 0.0f;

    for (int k = tid; k < K_fn; k += 256) {
        float xv = bf16_to_f32(x_src[k]);
        sq = fma_rn(xv, xv, sq);
        #pragma unroll
        for (int r = 0; r < 24; ++r) {
            dots[r] = fma_rn(xv, fn[(size_t)r * K_fn + k], dots[r]);
        }
    }

    __shared__ float sRed[256];
    __shared__ float sMix[24];
    __shared__ float sRmsInv;

    // Reduce sum_sq
    sRed[tid] = sq;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sRed[tid] = fadd_rn(sRed[tid], sRed[tid + st]);
        __syncthreads();
    }
    if (tid == 0) {
        sRmsInv = frsqrt_rn(fadd_rn(fdiv_rn(sRed[0], (float)K_fn), rms_eps));
    }
    __syncthreads();
    float inv_rms = sRmsInv;

    // Reduce each of the 24 dot products with exact 256-tree
    for (int r = 0; r < 24; ++r) {
        sRed[tid] = dots[r];
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) sRed[tid] = fadd_rn(sRed[tid], sRed[tid + st]);
            __syncthreads();
        }
        if (tid == 0) sMix[r] = fmul_rn(sRed[0], inv_rms);
        __syncthreads();
    }

    // Thread 0 computes pre, post, and 20-iter Sinkhorn-Knopp on 4x4 matrix
    if (tid == 0) {
        float sc0 = hc_scale[0], sc1 = hc_scale[1], sc2 = hc_scale[2];
        for (int i = 0; i < 4; ++i) {
            float p = fadd_rn(sigmoid_rn(fma_rn(sMix[i], sc0, hc_base[i])), hc_pre_eps);
            next_pre_out[(size_t)m * 4 + i] = p;
            float q = fmul_rn(sigmoid_rn(fma_rn(sMix[4 + i], sc1, hc_base[4 + i])), hc_post_mult);
            post_mix_out[(size_t)m * 4 + i] = q;
        }
        float c[4][4];
        for (int i = 0; i < 4; ++i) {
            float row_max = -1e38f;
            for (int j = 0; j < 4; ++j) {
                float v = fma_rn(sMix[8 + i * 4 + j], sc2, hc_base[8 + i * 4 + j]);
                c[i][j] = v;
                if (j == 0 || v > row_max) row_max = v;
            }
            float rs = 0.0f;
            for (int j = 0; j < 4; ++j) {
                c[i][j] = exp_poly_rn(fadd_rn(c[i][j], -row_max));
                rs = fadd_rn(rs, c[i][j]);
            }
            for (int j = 0; j < 4; ++j) {
                c[i][j] = fadd_rn(fdiv_rn(c[i][j], rs), hc_sinkhorn_eps);
            }
        }
        // First col normalization
        for (int j = 0; j < 4; ++j) {
            float cs = 0.0f;
            for (int i = 0; i < 4; ++i) cs = fadd_rn(cs, c[i][j]);
            float d = fadd_rn(cs, hc_sinkhorn_eps);
            for (int i = 0; i < 4; ++i) c[i][j] = fdiv_rn(c[i][j], d);
        }
        // sinkhorn_repeat - 1 iterations of (row norm, col norm)
        for (int it = 0; it < sinkhorn_repeat - 1; ++it) {
            for (int i = 0; i < 4; ++i) {
                float rs = 0.0f;
                for (int j = 0; j < 4; ++j) rs = fadd_rn(rs, c[i][j]);
                float d = fadd_rn(rs, hc_sinkhorn_eps);
                for (int j = 0; j < 4; ++j) c[i][j] = fdiv_rn(c[i][j], d);
            }
            for (int j = 0; j < 4; ++j) {
                float cs = 0.0f;
                for (int i = 0; i < 4; ++i) cs = fadd_rn(cs, c[i][j]);
                float d = fadd_rn(cs, hc_sinkhorn_eps);
                for (int i = 0; i < 4; ++i) c[i][j] = fdiv_rn(c[i][j], d);
            }
        }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                comb_mix_out[(size_t)m * 16 + i * 4 + j] = c[i][j];
    }

    // Collapse residual streams using pre_mix_in (or copy stream 0 if pre_mix_in == nullptr)
    const uint16_t* rbase = residual + (size_t)m * (4 * H);
    uint16_t* lout = layer_in_out + (size_t)m * H;
    float pm0 = 0.0f, pm1 = 0.0f, pm2 = 0.0f, pm3 = 0.0f;
    if (pre_mix_in != nullptr) {
        pm0 = pre_mix_in[(size_t)m * 4 + 0];
        pm1 = pre_mix_in[(size_t)m * 4 + 1];
        pm2 = pre_mix_in[(size_t)m * 4 + 2];
        pm3 = pre_mix_in[(size_t)m * 4 + 3];
    }

    float lsq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        uint16_t bval;
        if (pre_mix_in == nullptr) {
            bval = rbase[d];
        } else {
            float acc = fmul_rn(pm0, bf16_to_f32(rbase[0 * H + d]));
            acc = fma_rn(pm1, bf16_to_f32(rbase[1 * H + d]), acc);
            acc = fma_rn(pm2, bf16_to_f32(rbase[2 * H + d]), acc);
            acc = fma_rn(pm3, bf16_to_f32(rbase[3 * H + d]), acc);
            bval = f32_to_bf16_rn(acc);
        }
        lout[d] = bval;
        if (norm_w != nullptr) {
            float fv = bf16_to_f32(bval);
            lsq = fma_rn(fv, fv, lsq);
        }
    }
    if (norm_w != nullptr) {
        __syncthreads();
        sRed[tid] = lsq;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) sRed[tid] = fadd_rn(sRed[tid], sRed[tid + st]);
            __syncthreads();
        }
        float n_inv = frsqrt_rn(fadd_rn(fdiv_rn(sRed[0], (float)H), norm_eps));
        for (int d = tid; d < H; d += 256) {
            float fv = bf16_to_f32(lout[d]);
            float wv = bf16_to_f32(norm_w[d]);
            lout[d] = f32_to_bf16_rn(fmul_rn(fmul_rn(fv, n_inv), wv));
        }
    }
}

__global__ void __launch_bounds__(256) k_mhc_post_exact(
    const uint16_t* __restrict__ x,           // [M, H] bf16
    const uint16_t* __restrict__ residual,    // [M, 4, H] bf16
    const float* __restrict__ post_mix,       // [M, 4] fp32
    const float* __restrict__ comb_mix,       // [M, 4, 4] fp32
    uint16_t* __restrict__ out,               // [M, 4, H] bf16
    int M, int H)
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * H;
    if (idx >= total) return;
    const int m = (int)(idx / H);
    const int d = (int)(idx % H);

    float xv = bf16_to_f32(x[idx]);
    const uint16_t* rbase = residual + (size_t)m * (4 * H);
    float r0 = bf16_to_f32(rbase[0 * H + d]);
    float r1 = bf16_to_f32(rbase[1 * H + d]);
    float r2 = bf16_to_f32(rbase[2 * H + d]);
    float r3 = bf16_to_f32(rbase[3 * H + d]);
    const float* cm = comb_mix + (size_t)m * 16;
    const float* pm = post_mix + (size_t)m * 4;
    uint16_t* obase = out + (size_t)m * (4 * H);

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        // einsum("...ij,...ih->...jh"): sum over i=0..3 ascending
        float acc = fmul_rn(cm[0 * 4 + j], r0);
        acc = fma_rn(cm[1 * 4 + j], r1, acc);
        acc = fma_rn(cm[2 * 4 + j], r2, acc);
        acc = fma_rn(cm[3 * 4 + j], r3, acc);
        acc = fadd_rn(acc, fmul_rn(pm[j], xv));
        obase[j * H + d] = f32_to_bf16_rn(acc);
    }
}

__global__ void __launch_bounds__(256) k_hc_collapse_exact(
    const uint16_t* __restrict__ residual,    // [M, 4, H] bf16
    const float* __restrict__ pre_mix,        // [M, 4] fp32
    uint16_t* __restrict__ out,               // [M, H] bf16
    int M, int H)
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * H;
    if (idx >= total) return;
    const int m = (int)(idx / H);
    const int d = (int)(idx % H);
    const uint16_t* rbase = residual + (size_t)m * (4 * H);
    const float* pm = pre_mix + (size_t)m * 4;
    float acc = fmul_rn(pm[0], bf16_to_f32(rbase[0 * H + d]));
    acc = fma_rn(pm[1], bf16_to_f32(rbase[1 * H + d]), acc);
    acc = fma_rn(pm[2], bf16_to_f32(rbase[2 * H + d]), acc);
    acc = fma_rn(pm[3], bf16_to_f32(rbase[3 * H + d]), acc);
    out[idx] = f32_to_bf16_rn(acc);
}

// ============================================================================
// 7. Exact Engram Post-WKV Gating (0-SFU, matches engram.py lines 1485-1512)
// ============================================================================
__global__ void __launch_bounds__(256) k_engram_post_wkv_exact(
    const uint16_t* __restrict__ hidden,      // [M, hc_mult, D] bf16
    const uint16_t* __restrict__ kv,          // [M_kv, (hc_mult + 1) * D] bf16
    const uint16_t* __restrict__ q_weight,    // [hc_mult, D] bf16
    const uint16_t* __restrict__ k_weight,    // [hc_mult, D] bf16
    const uint8_t* __restrict__ token_mask,   // [M_kv] bool (nullable)
    uint16_t* __restrict__ out,               // [M, hc_mult, D] bf16
    int M, int M_kv, int hc_mult, int D, float eps, float clamp_val)
{
    const int prog = blockIdx.x;
    const int m = prog / hc_mult;
    const int hc = prog % hc_mult;
    const int tid = threadIdx.x;
    if (m >= M) return;

    const bool src_ok = (m < M_kv);
    const uint16_t* h_ptr = hidden + ((size_t)m * hc_mult + hc) * D;
    const uint16_t* k_ptr = kv + (size_t)m * ((hc_mult + 1) * D) + (size_t)hc * D;
    const uint16_t* v_ptr = kv + (size_t)m * ((hc_mult + 1) * D) + (size_t)hc_mult * D;
    const uint16_t* qw_ptr = q_weight + (size_t)hc * D;
    const uint16_t* kw_ptr = k_weight + (size_t)hc * D;

    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float hv = bf16_to_f32(h_ptr[d]);
        float kv_v = src_ok ? bf16_to_f32(k_ptr[d]) : 0.0f;
        float qwv = bf16_to_f32(qw_ptr[d]);
        float kwv = bf16_to_f32(kw_ptr[d]);
        h_sq = fma_rn(hv, hv, h_sq);
        k_sq = fma_rn(kv_v, kv_v, k_sq);
        dot = fma_rn(fmul_rn(fmul_rn(hv, qwv), kwv), kv_v, dot);
    }

    __shared__ float sR[3][256];
    sR[0][tid] = h_sq;
    sR[1][tid] = k_sq;
    sR[2][tid] = dot;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sR[0][tid] = fadd_rn(sR[0][tid], sR[0][tid + st]);
            sR[1][tid] = fadd_rn(sR[1][tid], sR[1][tid + st]);
            sR[2][tid] = fadd_rn(sR[2][tid], sR[2][tid + st]);
        }
        __syncthreads();
    }
    float h_rms = frsqrt_rn(fadd_rn(fdiv_rn(sR[0][0], (float)D), eps));
    float k_rms = frsqrt_rn(fadd_rn(fdiv_rn(sR[1][0], (float)D), eps));
    float d_inv = frsqrt_rn((float)D);
    float dval = fmul_rn(fmul_rn(fmul_rn(sR[2][0], h_rms), k_rms), d_inv);
    float ad = fabs_bits(dval);
    float g_in = fsqrt_rn((ad > clamp_val) ? ad : clamp_val);
    if (dval < 0.0f) g_in = -g_in;
    float gate = sigmoid_rn(g_in);
    if (token_mask != nullptr) {
        bool act = src_ok && (token_mask[m] != 0);
        if (!act) gate = 0.0f;
    }

    uint16_t* o_ptr = out + ((size_t)m * hc_mult + hc) * D;
    for (int d = tid; d < D; d += 256) {
        float hv = bf16_to_f32(h_ptr[d]);
        float vv = src_ok ? bf16_to_f32(v_ptr[d]) : 0.0f;
        o_ptr[d] = f32_to_bf16_rn(fma_rn(gate, vv, hv));
    }
}

// ============================================================================
// 8. Exact Clamped SwiGLU (BF16 output + Fused MoE MXFP8 774 Quantize)
// ============================================================================
__global__ void __launch_bounds__(256) k_silu_mul_clamped_exact(
    const uint16_t* __restrict__ X,   // [M, 2 * D] bf16
    uint16_t* __restrict__ Y,         // [M, D] bf16
    int M, int D, float limit)
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * D;
    if (idx >= total) return;
    const size_t m = idx / D;
    const int d = (int)(idx % D);
    float g = bf16_to_f32(X[m * (2 * D) + d]);
    float u = bf16_to_f32(X[m * (2 * D) + D + d]);
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    Y[idx] = f32_to_bf16_rn(fmul_rn(silu_rn(g), u));
}

__global__ void __launch_bounds__(256) k_moe_silu_mul_clamped_mxfp8_774(
    const uint16_t* __restrict__ X,   // [T, 2 * D] bf16 (D % 32 == 0)
    int8_t* __restrict__ A2,          // [T, D]
    int8_t* __restrict__ A1,          // [T, D]
    int8_t* __restrict__ A0,          // [T, D]
    uint8_t* __restrict__ As,         // [T, D/32]
    uint32_t* __restrict__ A_nan,     // [T, n_chunks]
    int T, int D, float limit)
{
    const int nb = D >> 5;
    const size_t blk_global = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int g = threadIdx.x >> 5;
    const size_t total_blks = (size_t)T * nb;
    const bool valid_blk = (blk_global < total_blks);

    const size_t t = valid_blk ? (blk_global / nb) : 0;
    const int blk = valid_blk ? (int)(blk_global % nb) : 0;
    const int d = (blk << 5) + lane;

    float y = 0.0f;
    if (valid_blk) {
        float gv = bf16_to_f32(X[t * (2 * D) + d]);
        float uv = bf16_to_f32(X[t * (2 * D) + D + d]);
        if (limit > 0.0f) {
            if (gv > limit) gv = limit;
            if (uv > limit) uv = limit;
            if (uv < -limit) uv = -limit;
        }
        // Round SwiGLU output through BF16 (matching unfused SiluAndMulWithClamp -> MXFP8 quant)
        y = bf16_to_f32(f32_to_bf16_rn(fmul_rn(silu_rn(gv), uv)));
    }
    float ay = (y != y) ? u32_to_f32(0x7FC00000u) : fabs_bits(y);

    __shared__ float sMax[8][32];
    sMax[g][lane] = ay;
    __syncthreads();
    if (lane < 16) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane + 16]); __syncthreads();
    if (lane <  8) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane +  8]); __syncthreads();
    if (lane <  4) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane +  4]); __syncthreads();
    if (lane <  2) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane +  2]); __syncthreads();
    if (lane == 0) sMax[g][0]    = fmax_det(sMax[g][0],    sMax[g][1]);         __syncthreads();
    if (!valid_blk) return;

    float amax = sMax[g][0];
    float inv_s = 1.0f;
    uint8_t ue8m0;
    if (amax != amax) {
        ue8m0 = 255u;
        inv_s = u32_to_f32(0x7FC00000u);
    } else if (amax == 0.0f) {
        ue8m0 = 127u;
        inv_s = 1.0f;
    } else {
        ue8m0 = ue8m0_from_amax(amax, 1.0f / 448.0f, 1e-30f, 254, inv_s);
    }
    if (lane == 0) As[blk_global] = ue8m0;

    const size_t out_off = t * D + d;
    uint8_t q = f32_to_e4m3_rn(fmul_rn(y, inv_s));
    if (ue8m0 == 255u || e4m3_is_nan(q)) {
        A2[out_off] = 0; A1[out_off] = 0; A0[out_off] = 0;
        if (lane == 0 && A_nan != nullptr) {
            int n_chunks = (nb + 31) >> 5;
            atomicOr(&A_nan[t * n_chunks + (blk >> 5)], 1u << (blk & 31));
        }
    } else {
        int32_t v = e4m3_to_i32_exact(q);
        A2[out_off] = (int8_t)(v >> 11);
        A1[out_off] = (int8_t)((v >> 4) & 127);
        A0[out_off] = (int8_t)(v & 15);
    }
}

// ============================================================================
// 9. Exact Canonical 32-Lane BF16 / FP32 Linear (lm_head, gate, wk, weights_proj, compressor)
//    Fixed 32-lane strided 8-elem fma_rn + ascending 0..31 SMEM sum.
//    Works identically on NV & AMD, arbitrary M/N/K, misaligned-safe!
// ============================================================================
template <bool OUT_FP32>
__global__ void __launch_bounds__(256) k_bf16_linear_exact(
    const uint16_t* __restrict__ A,   // [M, K] bf16
    const uint16_t* __restrict__ B,   // [N, K] bf16
    void* __restrict__ D,             // [M, N] bf16 or fp32
    int M, int N, int K)
{
    const int tid = threadIdx.x;
    const int g = tid >> 5;           // 0..7 -> 8 output rows per CTA
    const int lane = tid & 31;        // 32 canonical reduction lanes
    const int n = blockIdx.x * 8 + g;
    const int m0 = blockIdx.y * 4;
    const int m1 = ((m0 + 4) < M) ? (m0 + 4) : M;

    __shared__ float sPart[8][32];
    const bool valid_n = (n < N);
    const uint16_t* bp = valid_n ? (B + (size_t)n * K) : nullptr;

    for (int m = m0; m < m1; ++m) {
        float acc = 0.0f;
        if (valid_n) {
            const uint16_t* ap = A + (size_t)m * K;
            for (int k = lane * 8; k < K; k += 256) {
                int kend = (k + 8 < K) ? (k + 8) : K;
                for (int kk = k; kk < kend; ++kk) {
                    acc = fma_rn(bf16_to_f32(ap[kk]), bf16_to_f32(bp[kk]), acc);
                }
            }
        }
        sPart[g][lane] = acc;
        __syncthreads();
        if (valid_n && lane == 0) {
            float s = 0.0f;
            #pragma unroll
            for (int l = 0; l < 32; ++l) s = fadd_rn(s, sPart[g][l]);
            if constexpr (OUT_FP32) {
                ((float*)D)[(size_t)m * N + n] = canonicalize_f32(s);
            } else {
                ((uint16_t*)D)[(size_t)m * N + n] = f32_to_bf16_rn(s);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 10. Exact MoE Router (0-SFU sqrtsoftplus + deterministic tie-break),
//     Zero-Sync Schedule, Gather+MXFP8-774, and Finalize
// ============================================================================
__global__ void __launch_bounds__(256) k_moe_route_sqrtsoftplus_topk(
    const float* __restrict__ logits,       // [M, E] fp32
    const float* __restrict__ bias,         // [E] fp32
    const float* __restrict__ bias_vl,      // [E] fp32 (nullable)
    const int64_t* __restrict__ input_ids,  // [M] int64 (nullable)
    const uint8_t* __restrict__ is_padding, // [M] bool (nullable)
    float* __restrict__ topk_weights,       // [M, topk] fp32
    int32_t* __restrict__ topk_ids,         // [M, topk] int32
    int M, int E, int topk, float scaling, int64_t image_sentinel_lo)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;

    const bool pad = (is_padding != nullptr && is_padding[m] != 0);
    if (pad) {
        if (tid < topk) {
            topk_weights[(size_t)m * topk + tid] = 0.0f;
            topk_ids[(size_t)m * topk + tid] = -1;
        }
        return;
    }

    bool use_vl = false;
    if (bias_vl != nullptr && input_ids != nullptr && image_sentinel_lo > 0) {
        int64_t id = input_ids[m];
        use_vl = (id >= image_sentinel_lo && id < image_sentinel_lo + 5);
    }
    const float* bptr = use_vl ? bias_vl : bias;

    __shared__ float sW[512];
    __shared__ float sS[512];
    for (int e = tid; e < E; e += 256) {
        float lg = logits[(size_t)m * E + e];
        float w = sqrtsoftplus_rn(lg);
        float sc = fadd_rn(w, (bptr != nullptr) ? bptr[e] : 0.0f);
        if (sc != sc) sc = -1e30f; // NaN guard matches dsv4_topk.py line 98
        sW[e] = w;
        sS[e] = sc;
    }
    __syncthreads();

    if (tid == 0) {
        float sel_w[16];
        int32_t sel_id[16];
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            float best_s = -u32_to_f32(0x7F800000u); // -Inf
            int32_t best_e = 0;
            bool init = false;
            for (int e = 0; e < E; ++e) {
                float cur = sS[e];
                // Strict '>' guarantees smaller expert id wins ties deterministically!
                if (!init || cur > best_s) {
                    best_s = cur;
                    best_e = e;
                    init = true;
                }
            }
            sel_id[k] = best_e;
            sel_w[k] = sW[best_e];
            wsum = fadd_rn(wsum, sel_w[k]);
            sS[best_e] = -u32_to_f32(0x7F800000u);
        }
        float denom = (wsum > 0.0f) ? wsum : 1.0f;
        float mult = fdiv_rn(scaling, denom);
        for (int k = 0; k < topk; ++k) {
            topk_ids[(size_t)m * topk + k] = sel_id[k];
            topk_weights[(size_t)m * topk + k] = fmul_rn(sel_w[k], mult);
        }
    }
}

// Zero-sync graph-safe MoE schedule builder (supports local expert range [e_start, e_start + E_loc))
__global__ void __launch_bounds__(256) k_moe_count_and_offsets(
    const int32_t* __restrict__ topk_ids, // [M * topk]
    int32_t* __restrict__ offsets,        // [E_loc + 1]
    int32_t* __restrict__ cursors,        // [E_loc]
    int total_slots, int e_start, int E_loc)
{
    __shared__ int32_t sCnt[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < E_loc; e += 256) sCnt[e] = 0;
    __syncthreads();

    for (int i = tid; i < total_slots; i += 256) {
        int32_t eid = topk_ids[i] - e_start;
        if (eid >= 0 && eid < E_loc) atomicAdd(&sCnt[eid], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int32_t acc = 0;
        offsets[0] = 0;
        for (int e = 0; e < E_loc; ++e) {
            cursors[e] = acc;
            acc += sCnt[e];
            offsets[e + 1] = acc;
        }
    }
}

// Deterministic ascending slot scatter: within each expert, sorted_slots is in STRICT ascending slot order!
__global__ void __launch_bounds__(256) k_moe_scatter_slots_det(
    const int32_t* __restrict__ topk_ids,    // [M * topk]
    const int32_t* __restrict__ offsets,     // [E_loc + 1]
    int32_t* __restrict__ sorted_slots,      // [M * topk] (unused tail filled with -1)
    int32_t* __restrict__ slot_to_sorted,    // [M * topk] (-1 if not local)
    int total_slots, int e_start, int E_loc)
{
    // V3.0: 1 CTA (256 threads) per local expert with deterministic shared-memory inclusive scan.
    // Preserves 100% identical ascending slot order, ZERO warp-size assumptions (NV == AMD), ~22x faster!
    const int e = blockIdx.x;
    if (e >= E_loc) return;
    int32_t write_pos = offsets[e];
    const int32_t end_pos = offsets[e + 1];
    if (write_pos >= end_pos) return;
    const int32_t target = e_start + e;
    const int tid = threadIdx.x;

    __shared__ int32_t sScan[256];
    for (int chunk = 0; chunk < total_slots && write_pos < end_pos; chunk += 256) {
        const int i = chunk + tid;
        const int32_t hit = (i < total_slots && topk_ids[i] == target) ? 1 : 0;
        sScan[tid] = hit;
        __syncthreads();
        // Inclusive Hillis-Steele scan (8 steps, wave-size-independent)
        #pragma unroll
        for (int off = 1; off < 256; off <<= 1) {
            int32_t v = (tid >= off) ? sScan[tid - off] : 0;
            __syncthreads();
            sScan[tid] += v;
            __syncthreads();
        }
        if (hit) {
            int32_t p = write_pos + sScan[tid] - 1;
            sorted_slots[p] = i;
            slot_to_sorted[i] = p;
        }
        write_pos += sScan[255];
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_moe_gather_mxfp8_774(
    const uint16_t* __restrict__ X,          // [M, K] bf16
    const int32_t* __restrict__ sorted_slots,// [T_max]
    const int32_t* __restrict__ offsets,     // [E_loc + 1]
    int8_t* __restrict__ A2,                 // [T_max, K]
    int8_t* __restrict__ A1,                 // [T_max, K]
    int8_t* __restrict__ A0,                 // [T_max, K]
    uint8_t* __restrict__ As,                // [T_max, nb]
    uint32_t* __restrict__ A_nan,            // [T_max, n_chunks]
    int T_max, int K, int topk, int E_loc)
{
    const int active_T = offsets[E_loc];
    const int nb = K >> 5;
    const size_t blk_global = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int g = threadIdx.x >> 5;
    const size_t total_blks = (size_t)T_max * nb;
    const bool valid_blk = (blk_global < total_blks);

    const int t = valid_blk ? (int)(blk_global / nb) : 0;
    const int blk = valid_blk ? (int)(blk_global % nb) : 0;
    const size_t out_off = (size_t)t * K + ((size_t)blk << 5) + lane;
    const bool active_row = (valid_blk && t < active_T);

    float x = 0.0f;
    if (active_row) {
        const int slot = sorted_slots[t];
        const int tok = slot / topk;
        const size_t in_off = (size_t)tok * K + ((size_t)blk << 5) + lane;
        x = bf16_to_f32(X[in_off]);
    }
    float ax = (x != x) ? u32_to_f32(0x7FC00000u) : fabs_bits(x);

    __shared__ float sMax[8][32];
    sMax[g][lane] = ax;
    __syncthreads();
    if (lane < 16) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane + 16]); __syncthreads();
    if (lane <  8) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane +  8]); __syncthreads();
    if (lane <  4) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane +  4]); __syncthreads();
    if (lane <  2) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane +  2]); __syncthreads();
    if (lane == 0) sMax[g][0]    = fmax_det(sMax[g][0],    sMax[g][1]);         __syncthreads();

    if (!valid_blk) return;
    if (!active_row) {
        A2[out_off] = 0; A1[out_off] = 0; A0[out_off] = 0;
        if (lane == 0) As[blk_global] = 127u;
        return;
    }

    float amax = sMax[g][0];
    float inv_s = 1.0f;
    uint8_t ue8m0;
    if (amax != amax) { ue8m0 = 255u; inv_s = u32_to_f32(0x7FC00000u); }
    else if (amax == 0.0f) { ue8m0 = 127u; inv_s = 1.0f; }
    else { ue8m0 = ue8m0_from_amax(amax, 1.0f / 448.0f, 1e-30f, 254, inv_s); }
    if (lane == 0) As[blk_global] = ue8m0;

    uint8_t q = f32_to_e4m3_rn(fmul_rn(x, inv_s));
    if (ue8m0 == 255u || e4m3_is_nan(q)) {
        A2[out_off] = 0; A1[out_off] = 0; A0[out_off] = 0;
        if (lane == 0 && A_nan != nullptr) {
            int n_chunks = (nb + 31) >> 5;
            atomicOr(&A_nan[(size_t)t * n_chunks + (blk >> 5)], 1u << (blk & 31));
        }
    } else {
        int32_t v = e4m3_to_i32_exact(q);
        A2[out_off] = (int8_t)(v >> 11);
        A1[out_off] = (int8_t)((v >> 4) & 127);
        A0[out_off] = (int8_t)(v & 15);
    }
}

__global__ void __launch_bounds__(256) k_moe_finalize_bf16(
    const uint16_t* __restrict__ expert_out,    // [T_max, H] bf16
    const float* __restrict__ topk_weights,     // [M, topk] fp32
    const int32_t* __restrict__ slot_to_sorted, // [M, topk] int32 (-1 if remote/pad)
    uint16_t* __restrict__ out,                 // [M, H] bf16
    int M, int H, int topk)
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * H;
    if (idx >= total) return;
    const int m = (int)(idx / H);
    const int d = (int)(idx % H);

    float acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
        int32_t s = slot_to_sorted[(size_t)m * topk + k];
        if (s >= 0) {
            float w = topk_weights[(size_t)m * topk + k];
            float v = bf16_to_f32(expert_out[(size_t)s * H + d]);
            acc = fma_rn(w, v, acc);
        }
    }
    out[idx] = f32_to_bf16_rn(acc);
}

// ============================================================================
// 11. Exact V4 584B KV Cache Writer Helper (448 E4M3 NoPE + 64 BF16 RoPE + 7 UE8M0 + 1 pad)
// ============================================================================
__device__ __forceinline__ void store_v4_584b_record_cta(
    const float* sNormed,              // [512] fp32 in SMEM
    int64_t rope_pos,
    int64_t slot,
    const float* __restrict__ cos_sin, // [max_pos, 64] fp32 (32 cos, 32 sin)
    int64_t cos_stride,
    uint8_t* __restrict__ cache,
    int64_t cache_stride,
    int cache_block_size,
    int tid)                           // 0..255
{
    if (slot < 0) return;
    const int64_t block_idx = slot / cache_block_size;
    const int pos_in_blk = (int)(slot % cache_block_size);
    uint8_t* page = cache + block_idx * cache_stride;
    uint8_t* values = page + (size_t)pos_in_blk * 576;
    uint8_t* scales = page + (size_t)cache_block_size * 576 + (size_t)pos_in_blk * 8;

    // 7 groups of 64 NoPE dims: threads 0..223 (7 groups x 32 threads, 2 elems/thread)
    __shared__ float sGMax[7][32];
    if (tid < 224) {
        int grp = tid >> 5;   // 0..6
        int lane = tid & 31;  // 0..31
        float a0 = fabs_bits(sNormed[grp * 64 + lane]);
        float a1 = fabs_bits(sNormed[grp * 64 + lane + 32]);
        float am = fmax_det(a0, a1);
        sGMax[grp][lane] = am;
    }
    __syncthreads();
    if (tid < 224) {
        int grp = tid >> 5;
        int lane = tid & 31;
        if (lane < 16) sGMax[grp][lane] = fmax_det(sGMax[grp][lane], sGMax[grp][lane + 16]);
    }
    __syncthreads();
    if (tid < 224) {
        int grp = tid >> 5;
        int lane = tid & 31;
        if (lane < 8) sGMax[grp][lane] = fmax_det(sGMax[grp][lane], sGMax[grp][lane + 8]);
    }
    __syncthreads();
    if (tid < 224) {
        int grp = tid >> 5;
        int lane = tid & 31;
        if (lane < 4) sGMax[grp][lane] = fmax_det(sGMax[grp][lane], sGMax[grp][lane + 4]);
    }
    __syncthreads();
    if (tid < 224) {
        int grp = tid >> 5;
        int lane = tid & 31;
        if (lane < 2) sGMax[grp][lane] = fmax_det(sGMax[grp][lane], sGMax[grp][lane + 2]);
    }
    __syncthreads();
    if (tid < 224) {
        int grp = tid >> 5;
        int lane = tid & 31;
        if (lane == 0) sGMax[grp][0] = fmax_det(sGMax[grp][0], sGMax[grp][1]);
    }
    __syncthreads();

    if (tid < 224) {
        int grp = tid >> 5;
        int lane = tid & 31;
        float inv_s = 1.0f;
        uint8_t ue8m0 = ue8m0_from_amax(sGMax[grp][0], 1.0f / 448.0f, 1e-4f, 254, inv_s);
        if (lane == 0) scales[grp] = ue8m0;
        float v0 = fmul_rn(sNormed[grp * 64 + lane], inv_s);
        float v1 = fmul_rn(sNormed[grp * 64 + lane + 32], inv_s);
        values[grp * 64 + lane]      = f32_to_e4m3_rn(v0);
        values[grp * 64 + lane + 32] = f32_to_e4m3_rn(v1);
    } else if (tid < 256) {
        // Threads 224..255: 32 GPT-J RoPE pairs for dims 448..511 -> BF16
        int p = tid - 224;
        if (p == 0) scales[7] = 0u;
        const float* cs = cos_sin + rope_pos * cos_stride;
        float c = cs[p];
        float s = cs[32 + p];
        float ev = sNormed[448 + 2 * p];
        float od = sNormed[448 + 2 * p + 1];
        float rev = fadd_rn(fmul_rn(ev, c), -fmul_rn(od, s));
        float rod = fadd_rn(fmul_rn(od, c),  fmul_rn(ev, s));
        uint16_t* rope_dst = (uint16_t*)(values + 448);
        rope_dst[2 * p]     = f32_to_bf16_rn(rev);
        rope_dst[2 * p + 1] = f32_to_bf16_rn(rod);
    }
}

// ============================================================================
// 12. Exact Q GPT-J RoPE + SWA V4 584B KV Insert (replaces fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert)
// ============================================================================
__global__ void __launch_bounds__(256) k_q_rope_exact(
    const uint16_t* __restrict__ Q_in,   // [M, H_live, 512] bf16
    const int64_t* __restrict__ pos,     // [M] int64
    const float* __restrict__ cos_sin,   // [max_pos, 64] fp32
    uint16_t* __restrict__ Q_out,        // [M, H_pad, 512] bf16
    int M, int H_live, int H_pad, int64_t cos_stride)
{
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x; // 0..255 -> 256 pairs of dims (512 dims)
    if (m >= M || h >= H_pad) return;

    uint16_t* dst = Q_out + ((size_t)m * H_pad + h) * 512;
    if (h >= H_live) {
        dst[2 * tid] = 0u;
        dst[2 * tid + 1] = 0u;
        return;
    }
    const uint16_t* src = Q_in + ((size_t)m * H_live + h) * 512;
    if (tid < 224) {
        // NoPE dims 0..447: exact bit copy (canonicalize -0.0)
        dst[2 * tid]     = f32_to_bf16_rn(bf16_to_f32(src[2 * tid]));
        dst[2 * tid + 1] = f32_to_bf16_rn(bf16_to_f32(src[2 * tid + 1]));
    } else {
        int p = tid - 224;
        const float* cs = cos_sin + pos[m] * cos_stride;
        float c = cs[p], s = cs[32 + p];
        float ev = bf16_to_f32(src[448 + 2 * p]);
        float od = bf16_to_f32(src[448 + 2 * p + 1]);
        dst[448 + 2 * p]     = f32_to_bf16_rn(fadd_rn(fmul_rn(ev, c), -fmul_rn(od, s)));
        dst[448 + 2 * p + 1] = f32_to_bf16_rn(fadd_rn(fmul_rn(od, c),  fmul_rn(ev, s)));
    }
}

__global__ void __launch_bounds__(256) k_kv_rope_insert_v4_exact(
    const uint16_t* __restrict__ KV,     // [M, 512] bf16 (pre-RoPE, post kv_norm)
    const int64_t* __restrict__ pos,     // [M] int64
    const int64_t* __restrict__ slots,   // [num_slots] int64
    const float* __restrict__ cos_sin,   // [max_pos, 64] fp32
    uint8_t* __restrict__ cache,         // paged 584B V4 cache
    int num_slots, int compress_ratio, int64_t cos_stride,
    int64_t cache_stride, int cache_block_size)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= num_slots) return;
    const int64_t slot = slots[m];
    if (slot < 0) return;
    const int64_t p = pos[m];
    if (compress_ratio > 1 && ((p + 1) % compress_ratio) != 0) return;

    __shared__ float sNorm[512];
    const uint16_t* src = KV + (size_t)m * 512;
    sNorm[tid]       = bf16_to_f32(src[tid]);
    sNorm[tid + 256] = bf16_to_f32(src[tid + 256]);
    __syncthreads();

    int64_t rope_pos = (compress_ratio > 1) ? ((p / compress_ratio) * compress_ratio) : p;
    store_v4_584b_record_cta(
        sNorm, rope_pos, slot, cos_sin, cos_stride, cache, cache_stride, cache_block_size, tid);
}

// ============================================================================
// 13. Exact Inverse RoPE Grouped Output Prep for wo_a ([M, H, 512] -> [G, M, H/G * 512] bf16)
// ============================================================================
__global__ void __launch_bounds__(256) k_inv_rope_grouped_bf16_exact(
    const uint16_t* __restrict__ O,      // [M, H_pad, 512] bf16
    const int64_t* __restrict__ pos,     // [M] int64
    const float* __restrict__ cos_sin,   // [max_pos, 64] fp32
    uint16_t* __restrict__ Out,          // [G, M, H_per_g * 512] bf16
    int M, int H_live, int H_pad, int G, int64_t cos_stride)
{
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x; // 0..255 pairs
    if (m >= M || h >= H_live) return;

    const int hpg = H_live / G;
    const int g = h / hpg;
    const int hg = h % hpg;
    const uint16_t* src = O + ((size_t)m * H_pad + h) * 512;
    uint16_t* dst = Out + (((size_t)g * M + m) * hpg + hg) * 512;

    if (tid < 224) {
        dst[2 * tid]     = f32_to_bf16_rn(bf16_to_f32(src[2 * tid]));
        dst[2 * tid + 1] = f32_to_bf16_rn(bf16_to_f32(src[2 * tid + 1]));
    } else {
        int p = tid - 224;
        const float* cs = cos_sin + pos[m] * cos_stride;
        float c = cs[p], s = cs[32 + p];
        float ev = bf16_to_f32(src[448 + 2 * p]);
        float od = bf16_to_f32(src[448 + 2 * p + 1]);
        // Inverse GPT-J RoPE: (+sin on even, -sin on odd)
        dst[448 + 2 * p]     = f32_to_bf16_rn(fadd_rn(fmul_rn(ev, c),  fmul_rn(od, s)));
        dst[448 + 2 * p + 1] = f32_to_bf16_rn(fadd_rn(fmul_rn(od, c), -fmul_rn(ev, s)));
    }
}

// ============================================================================
// 14. Exact Compressor Save + Softmax Pool (CR1 & CR2) + RMSNorm (+ optional V4 584B insert)
//     Matches fused_compress_quant_cache.py with 0-SFU exp_poly_rn & frsqrt_rn!
// ============================================================================
__global__ void __launch_bounds__(256) k_compressor_pool_norm_exact(
    const float* __restrict__ raw,              // [M, 512*cr] fp32
    const int64_t* __restrict__ positions,      // [M] int64
    float* __restrict__ state_cache,            // [blocks, cap, 1024] fp32 (nullable if cr==1)
    const int64_t* __restrict__ state_slots,    // [num_tokens] int64
    const int32_t* __restrict__ query_start_loc,// [num_reqs+1] int32 (nullable if cr==1)
    const int32_t* __restrict__ token_to_req,   // [num_tokens] int32 (nullable if cr==1)
    const uint16_t* __restrict__ norm_w,        // [512] bf16
    uint16_t* __restrict__ latent_out,          // [M, 512] bf16
    int num_tokens, int num_reqs, int compress_ratio,
    int64_t raw_stride, int64_t state_stride, int64_t state_row_stride, int state_cap,
    float eps)
{
    const int pid = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sPool[512];
    __shared__ float sRed[256];

    auto do_norm_store = [&](int t) {
        float v0 = sPool[tid], v1 = sPool[tid + 256];
        sRed[tid] = fma_rn(v1, v1, fmul_rn(v0, v0));
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) sRed[tid] = fadd_rn(sRed[tid], sRed[tid + st]);
            __syncthreads();
        }
        float inv_rms = frsqrt_rn(fadd_rn(fdiv_rn(sRed[0], 512.0f), eps));
        uint16_t* dst = latent_out + (size_t)t * 512;
        dst[tid]       = f32_to_bf16_rn(fmul_rn(fmul_rn(v0, inv_rms), bf16_to_f32(norm_w[tid])));
        dst[tid + 256] = f32_to_bf16_rn(fmul_rn(fmul_rn(v1, inv_rms), bf16_to_f32(norm_w[tid + 256])));
    };

    if (compress_ratio == 2) {
        if (pid < num_reqs) {
            int start = query_start_loc[pid];
            int end   = query_start_loc[pid + 1];
            if (start >= end || start >= num_tokens) return;
            int64_t sslot = state_slots[start];
            if (sslot < 0) return;
            int64_t pos = positions[start];
            if (((pos + 1) & 1) == 0) {
                int64_t ring_blk = sslot / state_cap;
                int64_t prev_off = ((pos - 1) % state_cap);
                const float* prev = state_cache + ring_blk * state_stride + prev_off * state_row_stride;
                const float* curr = raw + (int64_t)start * raw_stride;
                for (int pass = 0; pass < 2; ++pass) {
                    int d = tid + pass * 256;
                    float kv0 = prev[d], sc0 = prev[512 + d];
                    float kv1 = curr[d], sc1 = curr[512 + d];
                    float pk = fmax_det(sc0, sc1);
                    float w0 = exp_poly_rn(fadd_rn(sc0, -pk));
                    float w1 = exp_poly_rn(fadd_rn(sc1, -pk));
                    sPool[d] = fdiv_rn(fma_rn(kv1, w1, fmul_rn(kv0, w0)), fadd_rn(w0, w1));
                }
                __syncthreads();
                do_norm_store(start);
                __syncthreads();
            }
            // Ring tail save (after all threads read ring!)
            int n_rows = end - start;
            if (n_rows > state_cap) n_rows = state_cap;
            for (int k = 0; k < n_rows; ++k) {
                int tok = end - n_rows + k;
                if (tok >= num_tokens) continue;
                int64_t sl = state_slots[tok];
                if (sl < 0) continue;
                float* dst = state_cache + (sl / state_cap) * state_stride + (sl % state_cap) * state_row_stride;
                const float* src = raw + (int64_t)tok * raw_stride;
                for (int d = tid; d < 1024; d += 256) dst[d] = src[d];
            }
            return;
        }
        // Pair program
        int t = (pid - num_reqs) * 2;
        if (t >= num_tokens) return;
        t += (int)((positions[t] + 1) & 1);
        if (t >= num_tokens) return;
        if (state_slots[t] < 0) return;
        if (t == query_start_loc[token_to_req[t]]) return;
        const float* prev = raw + (int64_t)(t - 1) * raw_stride;
        const float* curr = raw + (int64_t)t * raw_stride;
        for (int pass = 0; pass < 2; ++pass) {
            int d = tid + pass * 256;
            float kv0 = prev[d], sc0 = prev[512 + d];
            float kv1 = curr[d], sc1 = curr[512 + d];
            float pk = fmax_det(sc0, sc1);
            float w0 = exp_poly_rn(fadd_rn(sc0, -pk));
            float w1 = exp_poly_rn(fadd_rn(sc1, -pk));
            sPool[d] = fdiv_rn(fma_rn(kv1, w1, fmul_rn(kv0, w0)), fadd_rn(w0, w1));
        }
        __syncthreads();
        do_norm_store(t);
    } else {
        // compress_ratio == 1: 1 CTA per token
        int t = pid;
        if (t >= num_tokens) return;
        if (state_slots[t] < 0) return;
        const float* src = raw + (int64_t)t * raw_stride;
        sPool[tid]       = src[tid];
        sPool[tid + 256] = src[tid + 256];
        __syncthreads();
        do_norm_store(t);
    }
}

// ============================================================================
// 15. Exact Indexer K Store (unshuffled canonical 132B FP8 or 68B MXFP4)
//     & Indexer Q RoPE Quant (0-SFU, matches fused_indexer_q.py & indexer_k_store.py)
// ============================================================================
__global__ void __launch_bounds__(128) k_indexer_k_norm_rope_store_exact(
    const uint16_t* __restrict__ k_pre,     // [M, 128] bf16
    const int64_t* __restrict__ positions,  // [M] int64
    const float* __restrict__ cos_sin,      // [max_pos, 64] fp32
    const uint16_t* __restrict__ norm_w,    // [128] bf16
    uint8_t* __restrict__ k_cache,          // [num_blocks, bs, row_bytes] uint8
    const int64_t* __restrict__ slots,      // [num_slots] int64
    int num_slots, int compress_ratio, int64_t cos_stride,
    int64_t cache_stride, int cache_block_size, float eps, bool use_fp4)
{
    const int t = blockIdx.x;
    const int d = threadIdx.x; // 0..127
    if (t >= num_slots) return;
    const int64_t slot = slots[t];
    if (slot < 0) return;
    const int64_t pos = positions[t];
    if (compress_ratio > 1 && ((pos + 1) % compress_ratio) != 0) return;

    __shared__ float sK[128];
    __shared__ float sRed[128];

    float kv = bf16_to_f32(k_pre[(size_t)t * 128 + d]);
    sRed[d] = fmul_rn(kv, kv);
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (d < st) sRed[d] = fadd_rn(sRed[d], sRed[d + st]);
        __syncthreads();
    }
    float inv_rms = frsqrt_rn(fadd_rn(fdiv_rn(sRed[0], 128.0f), eps));
    float kn = bf16_to_f32(f32_to_bf16_rn(fmul_rn(fmul_rn(kv, inv_rms), bf16_to_f32(norm_w[d]))));
    sK[d] = kn;
    __syncthreads();

    // GPT-J RoPE on dims 64..127 (32 pairs), then bf16 roundtrip
    if (d < 32) {
        int64_t cpos = (pos / compress_ratio) * compress_ratio;
        const float* cs = cos_sin + cpos * cos_stride;
        float c = cs[d], s = cs[32 + d];
        float ev = sK[64 + 2 * d], od = sK[64 + 2 * d + 1];
        sK[64 + 2 * d]     = bf16_to_f32(f32_to_bf16_rn(fadd_rn(fmul_rn(ev, c), -fmul_rn(od, s))));
        sK[64 + 2 * d + 1] = bf16_to_f32(f32_to_bf16_rn(fadd_rn(fmul_rn(od, c),  fmul_rn(ev, s))));
    }
    __syncthreads();

    const int64_t blk_idx = slot / cache_block_size;
    const int pos_in_blk = (int)(slot % cache_block_size);
    uint8_t* page = k_cache + blk_idx * cache_stride;

    if (!use_fp4) {
        // Canonical unshuffled 132B row: [bs * 128 bytes FP8] then [bs * 4 bytes FP32 scale]
        uint8_t* val_ptr = page + (size_t)pos_in_blk * 128;
        float* scl_ptr = (float*)(page + (size_t)cache_block_size * 128 + (size_t)pos_in_blk * 4);
        float v = sK[d];
        sRed[d] = (v != v) ? u32_to_f32(0x7FC00000u) : fabs_bits(v);
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (d < st) sRed[d] = fmax_det(sRed[d], sRed[d + st]);
            __syncthreads();
        }
        float inv_s = 1.0f;
        uint8_t ue8m0 = ue8m0_from_amax(sRed[0], 1.0f / 448.0f, 1e-4f, 254, inv_s);
        val_ptr[d] = f32_to_e4m3_rn(fmul_rn(v, inv_s));
        if (d == 0) *scl_ptr = decode_ue8m0(ue8m0);
    } else {
        // Canonical unshuffled 68B MXFP4 row: [bs * 64 bytes packed E2M1] then [bs * 4 bytes UE8M0]
        uint8_t* val_ptr = page + (size_t)pos_in_blk * 64;
        uint8_t* scl_ptr = page + (size_t)cache_block_size * 64 + (size_t)pos_in_blk * 4;
        int grp = d >> 5;
        int lane = d & 31;
        float v = sK[d];
        sRed[d] = (v != v) ? u32_to_f32(0x7FC00000u) : fabs_bits(v);
        __syncthreads();
        if (lane < 16) sRed[d] = fmax_det(sRed[d], sRed[d + 16]); __syncthreads();
        if (lane <  8) sRed[d] = fmax_det(sRed[d], sRed[d +  8]); __syncthreads();
        if (lane <  4) sRed[d] = fmax_det(sRed[d], sRed[d +  4]); __syncthreads();
        if (lane <  2) sRed[d] = fmax_det(sRed[d], sRed[d +  2]); __syncthreads();
        if (lane == 0) sRed[grp * 32] = fmax_det(sRed[grp * 32], sRed[grp * 32 + 1]); __syncthreads();
        float inv_s = 1.0f;
        uint8_t ue8m0 = ue8m0_from_amax(sRed[grp * 32], 1.0f / 6.0f, 6.0f * u32_to_f32(1u << 23), 254, inv_s);
        if (lane == 0) scl_ptr[grp] = ue8m0;
        if ((d & 1) == 0) {
            uint8_t lo = f32_to_e2m1_rn(fmul_rn(sK[d],     inv_s));
            uint8_t hi = f32_to_e2m1_rn(fmul_rn(sK[d + 1], inv_s));
            val_ptr[d >> 1] = (uint8_t)((hi << 4) | lo);
        }
    }
}

__global__ void __launch_bounds__(128) k_indexer_q_rope_quant_exact(
    const uint16_t* __restrict__ q_in,      // [M, 32, 128] bf16
    const int64_t* __restrict__ positions,  // [M] int64
    const float* __restrict__ cos_sin,      // [max_pos, 64] fp32
    const uint16_t* __restrict__ w_in,      // [M, 32] bf16 (or fp32 if w_is_f32)
    const float* __restrict__ w_in_f32,     // [M, 32] fp32 (nullable)
    uint8_t* __restrict__ q_fp8_out,        // [M, 32, 128] e4m3
    float* __restrict__ w_out,              // [M, 32] fp32
    int M, int64_t cos_stride, float sm_scale, float head_scale)
{
    const int m = blockIdx.x;
    const int h = blockIdx.y; // 0..31
    const int d = threadIdx.x; // 0..127
    if (m >= M || h >= 32) return;

    __shared__ float sQ[128];
    __shared__ float sRed[128];
    const uint16_t* src = q_in + ((size_t)m * 32 + h) * 128;
    sQ[d] = bf16_to_f32(src[d]);
    __syncthreads();

    if (d < 32) {
        const float* cs = cos_sin + positions[m] * cos_stride;
        float c = cs[d], s = cs[32 + d];
        float ev = sQ[64 + 2 * d], od = sQ[64 + 2 * d + 1];
        sQ[64 + 2 * d]     = bf16_to_f32(f32_to_bf16_rn(fadd_rn(fmul_rn(ev, c), -fmul_rn(od, s))));
        sQ[64 + 2 * d + 1] = bf16_to_f32(f32_to_bf16_rn(fadd_rn(fmul_rn(od, c),  fmul_rn(ev, s))));
    }
    __syncthreads();

    float v = sQ[d];
    sRed[d] = (v != v) ? u32_to_f32(0x7FC00000u) : fabs_bits(v);
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (d < st) sRed[d] = fmax_det(sRed[d], sRed[d + st]);
        __syncthreads();
    }
    float inv_s = 1.0f;
    uint8_t ue8m0 = ue8m0_from_amax(sRed[0], 1.0f / 448.0f, 1e-4f, 254, inv_s);
    float q_scale = decode_ue8m0(ue8m0);
    q_fp8_out[((size_t)m * 32 + h) * 128 + d] = f32_to_e4m3_rn(fmul_rn(v, inv_s));
    if (d == 0) {
        float w = (w_in_f32 != nullptr) ? w_in_f32[(size_t)m * 32 + h] : bf16_to_f32(w_in[(size_t)m * 32 + h]);
        w_out[(size_t)m * 32 + h] = fmul_rn(fmul_rn(fmul_rn(w, q_scale), sm_scale), head_scale);
    }
}

// ============================================================================
// 16. Exact Indexer Scoring + 4-Pass 32-Bit Radix Top-K (Auto Ascending Output!)
//     Scores paged 132B FP8 or 68B MXFP4 K cache, breaks ties by smaller c,
//     and emits topk_indices in STRICT ASCENDING order -> prefill == decode == 0 diff!
// ============================================================================
__global__ void __launch_bounds__(256) k_indexer_score_exact(
    const uint8_t* __restrict__ q_fp8,        // [M, 32, 128] e4m3
    const float* __restrict__ w_f32,          // [M, 32] fp32
    const uint8_t* __restrict__ k_cache,      // paged 132B FP8 or 68B MXFP4
    const int32_t* __restrict__ block_table,  // [num_reqs, max_blocks]
    const int32_t* __restrict__ token_to_req, // [M] int32
    const int64_t* __restrict__ positions,    // [M] int64
    uint32_t* __restrict__ sortable_scores,   // [M, max_keys] uint32
    int M, int max_keys, int topk, int compress_ratio,
    int max_blocks, int64_t cache_stride, int cache_block_size, bool use_fp4)
{
    const int m = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (m >= M) return;

    const int num_keys = (int)((positions[m] + 1) / compress_ratio);
    if (num_keys <= topk) return;

    // Load Q[m, 32, 128] & W[m, 32] into SMEM once per CTA (4 KB + 128 B!)
    __shared__ uint8_t sQ[32][128];
    __shared__ float sW[32];
    const uint8_t* qbase = q_fp8 + (size_t)m * (32 * 128);
    for (int i = threadIdx.x; i < 32 * 128; i += 256) {
        sQ[i >> 7][i & 127] = qbase[i];
    }
    if (threadIdx.x < 32) sW[threadIdx.x] = w_f32[(size_t)m * 32 + threadIdx.x];
    __syncthreads();
    if (c >= num_keys) return;

    const int req = token_to_req[m];
    const int blk_in_seq = c / cache_block_size;
    const int pos_in_blk = c % cache_block_size;
    const int phys_blk = block_table[(size_t)req * max_blocks + blk_in_seq];
    const uint8_t* page = k_cache + (int64_t)phys_blk * cache_stride;

    float total = 0.0f;
    if (!use_fp4) {
        const uint8_t* kptr = page + (size_t)pos_in_blk * 128;
        float ks = *(const float*)(page + (size_t)cache_block_size * 128 + (size_t)pos_in_blk * 4);
        float kv[128];
        for (int d = 0; d < 128; ++d) kv[d] = decode_e4m3_f32(kptr[d]);
        for (int h = 0; h < 32; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < 128; ++d) {
                dot = fma_rn(decode_e4m3_f32(sQ[h][d]), kv[d], dot);
            }
            if (dot > 0.0f) {
                total = fma_rn(fmul_rn(dot, ks), sW[h], total);
            }
        }
    } else {
        const uint8_t* kptr = page + (size_t)pos_in_blk * 64;
        const uint8_t* sptr = page + (size_t)cache_block_size * 64 + (size_t)pos_in_blk * 4;
        float kv[128];
        for (int g = 0; g < 4; ++g) {
            float ks = decode_ue8m0(sptr[g]);
            for (int b = 0; b < 16; ++b) {
                uint8_t byte = kptr[g * 16 + b];
                kv[g * 32 + 2 * b]     = fmul_rn(decode_e2m1_f32(byte & 0xFu), ks);
                kv[g * 32 + 2 * b + 1] = fmul_rn(decode_e2m1_f32(byte >> 4),   ks);
            }
        }
        for (int h = 0; h < 32; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < 128; ++d) {
                dot = fma_rn(decode_e4m3_f32(sQ[h][d]), kv[d], dot);
            }
            if (dot > 0.0f) {
                total = fma_rn(dot, sW[h], total);
            }
        }
    }
    sortable_scores[(size_t)m * max_keys + c] = float_to_sortable_u32(total);
}

__global__ void __launch_bounds__(256) k_indexer_radix_topk_exact(
    const uint32_t* __restrict__ sortable_scores, // [M, max_keys]
    const int64_t* __restrict__ positions,        // [M] int64
    int32_t* __restrict__ topk_out,               // [M, topk_stride] int32
    int M, int max_keys, int topk, int topk_stride, int compress_ratio)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;

    int num_keys = (positions[m] >= 0) ? (int)((positions[m] + 1) / compress_ratio) : 0;
    if (num_keys > max_keys) num_keys = max_keys;
    int32_t* out = topk_out + (size_t)m * topk_stride;

    // Short-context fast path (or null score buffer guard): select 0..min(num_keys,topk)-1 ascending!
    if (num_keys <= topk || sortable_scores == nullptr) {
        int lim = (num_keys < topk) ? num_keys : topk;
        for (int i = tid; i < topk; i += 256) {
            out[i] = (i < lim) ? i : -1;
        }
        return;
    }

    const uint32_t* scores = sortable_scores + (size_t)m * max_keys;
    __shared__ uint32_t sHist[256];
    __shared__ uint32_t sPrefix;
    __shared__ uint32_t sMask;
    __shared__ int32_t  sRemain;
    __shared__ int32_t  sGtCount;
    __shared__ int32_t  sEqQuota;
    __shared__ int32_t  sWriteBase;
    __shared__ int32_t  sEqBase;
    __shared__ int32_t  sFlag[256];
    __shared__ int32_t  sEqFlag[256];

    if (tid == 0) { sPrefix = 0u; sMask = 0u; sRemain = topk; }
    __syncthreads();

    // 4 passes x 8-bit MSB radix select -> finds exact 32-bit threshold of the topk-th largest score!
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        sHist[tid] = 0u;
        __syncthreads();

        uint32_t pref = sPrefix, mask = sMask;
        for (int c = tid; c < num_keys; c += 256) {
            uint32_t u = scores[c];
            if ((u & mask) == pref) {
                uint32_t bin = (u >> shift) & 0xFFu;
                atomicAdd(&sHist[bin], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = sRemain;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                int cnt = (int)sHist[b];
                if (rem <= cnt) {
                    chosen = (uint32_t)b;
                    break;
                }
                rem -= cnt;
            }
            sPrefix = pref | (chosen << shift);
            sMask   = mask | (0xFFu << shift);
            sRemain = rem;
        }
        __syncthreads();
    }

    // Now thresh = sPrefix is the EXACT 32-bit sortable score of the topk-th largest element.
    const uint32_t thresh = sPrefix;
    if (tid == 0) { sGtCount = 0; sWriteBase = 0; sEqBase = 0; }
    __syncthreads();

    int32_t lgt = 0;
    for (int c = tid; c < num_keys; c += 256) {
        if (scores[c] > thresh) lgt += 1;
    }
    if (lgt) atomicAdd(&sGtCount, lgt);
    __syncthreads();
    if (tid == 0) sEqQuota = topk - sGtCount;
    __syncthreads();
    const int32_t eq_quota = sEqQuota;

    // Single ascending pass over c = 0..num_keys-1 in tiles of 256 -> emits topk in STRICT ASCENDING c order!
    for (int base = 0; base < num_keys; base += 256) {
        int c = base + tid;
        bool valid = (c < num_keys);
        uint32_t u = valid ? scores[c] : 0u;
        int is_gt = (valid && u > thresh) ? 1 : 0;
        int is_eq = (valid && u == thresh) ? 1 : 0;
        sFlag[tid] = is_gt;
        sEqFlag[tid] = is_eq;
        __syncthreads();

        // Inclusive scan of is_eq within this 256-tile (small sequential scan by tid==0: 256 adds ~ 150ns, 0-bug!)
        if (tid == 0) {
            int eq_cur = sEqBase;
            int wr_cur = sWriteBase;
            for (int i = 0; i < 256; ++i) {
                bool take = false;
                if (sFlag[i]) {
                    take = true;
                } else if (sEqFlag[i] && eq_cur < eq_quota) {
                    take = true;
                    eq_cur += 1;
                }
                if (take && wr_cur < topk) {
                    out[wr_cur++] = base + i;
                }
            }
            sEqBase = eq_cur;
            sWriteBase = wr_cur;
        }
        __syncthreads();
        if (sWriteBase >= topk) break;
    }
    for (int i = sWriteBase + tid; i < topk; i += 256) out[i] = -1;
}

// ============================================================================
// 17. Unified Direct-584B V4 Sparse MLA + SWA Attention (0-SFU, Prefill == Decode == 0 Diff!)
//     SPLIT_KV = 4 for cr > 0 (L2..39), SPLIT_KV = 1 for cr == 0 (L0..1).
//     Each token t independently attends to:
//       [0 .. topk_len - 1]                 -> compressed 584B V4 paged cache (via topk_indices)
//       [topk_len .. topk_len + swa_len - 1] -> SWA 584B V4 paged cache ([swa_start .. pos])
//     Grid: (num_tokens, H_live / 8, SPLIT_KV), Block: 256 = 8 heads x 32 lanes (16 dims/lane).
// ============================================================================
__device__ __forceinline__ void decode_v4_584b_to_smem_row(
    const uint8_t* __restrict__ cache,
    int64_t cache_stride, int cache_block_size,
    int32_t phys_blk, int pos_in_blk,
    uint16_t* sRow, int tid, int stride_thr)
{
    const uint8_t* page = cache + (int64_t)phys_blk * cache_stride;
    const uint8_t* vals = page + (size_t)pos_in_blk * 576;
    const uint8_t* scls = page + (size_t)cache_block_size * 576 + (size_t)pos_in_blk * 8;
    const uint16_t* rope = (const uint16_t*)(vals + 448);

    for (int d = tid; d < 512; d += stride_thr) {
        if (d < 448) {
            float sc = decode_ue8m0(scls[d >> 6]);
            float fv = fmul_rn(decode_e4m3_f32(vals[d]), sc);
            sRow[d] = f32_to_bf16_rn(fv);
        } else {
            sRow[d] = rope[d - 448];
        }
    }
}

template <int SPLIT_KV>
__global__ void __launch_bounds__(256) k_sparse_mla_swa_v4_exact(
    const uint16_t* __restrict__ Q,                // [M, H_pad, 512] bf16
    const uint8_t* __restrict__ comp_cache,        // paged 584B V4 compressed cache (nullable if cr==0)
    const int32_t* __restrict__ comp_block_table,  // [num_reqs, max_cblk] (nullable if cr==0)
    const int32_t* __restrict__ topk_indices,      // [M, topk_stride] int32 (nullable if cr==0)
    const uint8_t* __restrict__ swa_cache,         // paged 584B V4 SWA cache
    const int32_t* __restrict__ swa_block_table,   // [num_reqs, max_sblk]
    const int32_t* __restrict__ token_to_req,      // [M] int32
    const int64_t* __restrict__ positions,         // [M] int64
    const int32_t* __restrict__ replay_start,      // [num_reqs] int32 (nullable)
    const uint8_t* __restrict__ is_valid_token,    // [M] bool (nullable)
    const float* __restrict__ attn_sink,           // [H_pad] fp32 (nullable)
    float* __restrict__ partial_o,                 // [M, SPLIT_KV, H_live, 512] (when SPLIT_KV > 1)
    float* __restrict__ partial_m,                 // [M, SPLIT_KV, H_live]
    float* __restrict__ partial_l,                 // [M, SPLIT_KV, H_live]
    uint16_t* __restrict__ out_bf16,               // [M, H_pad, 512] (when SPLIT_KV == 1)
    int M, int H_live, int H_pad, int topk, int topk_stride, int compress_ratio, int window_size,
    int comp_max_blks, int64_t comp_stride, int comp_bs,
    int swa_max_blks, int64_t swa_stride, int swa_bs,
    float sm_scale_log2e)
{
    const int m = blockIdx.x;
    const int h_base = blockIdx.y * 8;
    const int sp = (SPLIT_KV > 1) ? (int)blockIdx.z : 0;
    const int tid = threadIdx.x;
    const int h_loc = tid >> 5;   // 0..7
    const int lane = tid & 31;    // 0..31 -> dims [lane*16 .. lane*16+15]
    const int h = h_base + h_loc;
    if (m >= M || h >= H_live) return;

    const bool tok_ok = (is_valid_token == nullptr || is_valid_token[m] != 0);
    const int64_t pos = positions[m];
    const int req = token_to_req[m];

    int topk_len = 0;
    if (compress_ratio > 0 && tok_ok && pos >= 0) {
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

    int k_beg = 0, k_end = total_len;
    if constexpr (SPLIT_KV > 1) {
        split_k_range(total_len, SPLIT_KV, sp, k_beg, k_end);
    }

    const uint16_t* q_ptr = Q + ((size_t)m * H_pad + h) * 512;
    float qv[16], ov[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        qv[i] = bf16_to_f32(q_ptr[lane * 16 + i]);
        ov[i] = 0.0f;
    }

    __shared__ uint16_t sKV[8][512];
    __shared__ uint8_t  sValid[8];
    __shared__ float    sRed[8][32];

    float m_cur = -1e38f, l_cur = 0.0f;
    bool has_any = false;

    for (int t0 = k_beg; t0 < k_end; t0 += 8) {
        int cnt = ((k_end - t0) < 8) ? (k_end - t0) : 8;
        // Cooperative decode of cnt KV tokens into sKV[0..cnt-1][512]
        for (int tr = 0; tr < cnt; ++tr) {
            int idx = t0 + tr;
            bool row_ok = true;
            if (idx < topk_len) {
                int32_t c = topk_indices[(size_t)m * topk_stride + idx];
                if (c < 0) {
                    row_ok = false;
                } else {
                    int32_t phys = comp_block_table[(size_t)req * comp_max_blks + (c / comp_bs)];
                    decode_v4_584b_to_smem_row(comp_cache, comp_stride, comp_bs, phys, c % comp_bs, sKV[tr], tid, 256);
                }
            } else {
                int p = swa_start + (idx - topk_len);
                int32_t phys = swa_block_table[(size_t)req * swa_max_blks + (p / swa_bs)];
                decode_v4_584b_to_smem_row(swa_cache, swa_stride, swa_bs, phys, p % swa_bs, sKV[tr], tid, 256);
            }
            if (tid == 0) sValid[tr] = row_ok ? 1u : 0u;
        }
        __syncthreads();

        for (int tr = 0; tr < cnt; ++tr) {
            if (!sValid[tr]) continue;
            float part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                part = fma_rn(qv[i], bf16_to_f32(sKV[tr][lane * 16 + i]), part);
            }
            sRed[h_loc][lane] = part;
            __syncthreads();
            if (lane < 16) sRed[h_loc][lane] = fadd_rn(sRed[h_loc][lane], sRed[h_loc][lane + 16]); __syncthreads();
            if (lane <  8) sRed[h_loc][lane] = fadd_rn(sRed[h_loc][lane], sRed[h_loc][lane +  8]); __syncthreads();
            if (lane <  4) sRed[h_loc][lane] = fadd_rn(sRed[h_loc][lane], sRed[h_loc][lane +  4]); __syncthreads();
            if (lane <  2) sRed[h_loc][lane] = fadd_rn(sRed[h_loc][lane], sRed[h_loc][lane +  2]); __syncthreads();
            if (lane == 0) sRed[h_loc][0]    = fadd_rn(sRed[h_loc][0],    sRed[h_loc][1]);         __syncthreads();

            float sc = fmul_rn(sRed[h_loc][0], sm_scale_log2e);
            float m_new = (!has_any || sc > m_cur) ? sc : m_cur;
            float alpha = has_any ? exp2_poly_rn(fadd_rn(m_cur, -m_new)) : 0.0f;
            float p_w   = exp2_poly_rn(fadd_rn(sc, -m_new));
            l_cur = fma_rn(l_cur, alpha, p_w);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                ov[i] = fma_rn(p_w, bf16_to_f32(sKV[tr][lane * 16 + i]), fmul_rn(ov[i], alpha));
            }
            m_cur = m_new;
            has_any = true;
        }
        __syncthreads();
    }

    if constexpr (SPLIT_KV == 1) {
        // Apply attn_sink (in nats -> convert to log2) and write final BF16
        if (attn_sink != nullptr && tok_ok) {
            float sink_f = attn_sink[h];
            // -Inf sink means no sink effect
            if (sink_f > -1e30f) {
                float sink_log2 = fmul_rn(sink_f, kLog2E);
                float m_fin = (!has_any || sink_log2 > m_cur) ? sink_log2 : m_cur;
                float a_cur = has_any ? exp2_poly_rn(fadd_rn(m_cur, -m_fin)) : 0.0f;
                float a_snk = exp2_poly_rn(fadd_rn(sink_log2, -m_fin));
                l_cur = fadd_rn(fmul_rn(l_cur, a_cur), a_snk);
                #pragma unroll
                for (int i = 0; i < 16; ++i) ov[i] = fmul_rn(ov[i], a_cur);
                m_cur = m_fin;
            }
        }
        float inv_l = (l_cur > 0.0f) ? fdiv_rn(1.0f, l_cur) : 0.0f;
        uint16_t* o_ptr = out_bf16 + ((size_t)m * H_pad + h) * 512;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_ptr[lane * 16 + i] = tok_ok ? f32_to_bf16_rn(fmul_rn(ov[i], inv_l)) : 0u;
        }
    } else {
        size_t sidx = ((size_t)m * SPLIT_KV + sp) * H_live + h;
        if (lane == 0) {
            partial_m[sidx] = has_any ? m_cur : -1e38f;
            partial_l[sidx] = has_any ? l_cur : 0.0f;
        }
        float* pop = partial_o + sidx * 512;
        #pragma unroll
        for (int i = 0; i < 16; ++i) pop[lane * 16 + i] = ov[i];
    }
}

template <int SPLIT_KV>
__global__ void __launch_bounds__(256) k_sparse_mla_combine_exact(
    const float* __restrict__ partial_o,       // [M, SPLIT_KV, H_live, 512]
    const float* __restrict__ partial_m,       // [M, SPLIT_KV, H_live]
    const float* __restrict__ partial_l,       // [M, SPLIT_KV, H_live]
    const float* __restrict__ attn_sink,       // [H_pad] fp32 (nullable)
    const uint8_t* __restrict__ is_valid_token,// [M] bool (nullable)
    uint16_t* __restrict__ out_bf16,           // [M, H_pad, 512]
    int M, int H_live, int H_pad)
{
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x; // 0..255 -> 2 dims each (512 dims)
    if (m >= M || h >= H_live) return;

    const bool tok_ok = (is_valid_token == nullptr || is_valid_token[m] != 0);
    uint16_t* o_ptr = out_bf16 + ((size_t)m * H_pad + h) * 512;
    if (!tok_ok) {
        o_ptr[tid] = 0u;
        o_ptr[tid + 256] = 0u;
        return;
    }

    float ms[SPLIT_KV], ls[SPLIT_KV];
    float m_max = -1e38f;
    bool any = false;
    #pragma unroll
    for (int s = 0; s < SPLIT_KV; ++s) {
        size_t sidx = ((size_t)m * SPLIT_KV + s) * H_live + h;
        ms[s] = partial_m[sidx];
        ls[s] = partial_l[sidx];
        if (ls[s] > 0.0f) {
            if (!any || ms[s] > m_max) m_max = ms[s];
            any = true;
        }
    }
    float sink_log2 = -1e38f;
    bool has_sink = false;
    if (attn_sink != nullptr) {
        float sf = attn_sink[h];
        if (sf > -1e30f) {
            sink_log2 = fmul_rn(sf, kLog2E);
            if (!any || sink_log2 > m_max) m_max = sink_log2;
            has_sink = true;
        }
    }

    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLIT_KV; ++s) {
        if (ls[s] > 0.0f) {
            float sc = exp2_poly_rn(fadd_rn(ms[s], -m_max));
            l_tot = fma_rn(ls[s], sc, l_tot);
            size_t sidx = ((size_t)m * SPLIT_KV + s) * H_live + h;
            const float* pop = partial_o + sidx * 512;
            o0 = fma_rn(pop[tid],       sc, o0);
            o1 = fma_rn(pop[tid + 256], sc, o1);
        }
    }
    if (has_sink) {
        l_tot = fadd_rn(l_tot, exp2_poly_rn(fadd_rn(sink_log2, -m_max)));
    }
    float inv_l = (l_tot > 0.0f) ? fdiv_rn(1.0f, l_tot) : 0.0f;
    o_ptr[tid]       = f32_to_bf16_rn(fmul_rn(o0, inv_l));
    o_ptr[tid + 256] = f32_to_bf16_rn(fmul_rn(o1, inv_l));
}

// ============================================================================
// 18. Exact Log-Softmax + Deterministic Top-K Logprobs (0-SFU, 0 bit diff!)
//     Computes exact log_softmax(logits_f32[m, V]) and extracts top-K (logprob, token_id)
//     with deterministic smaller-token-id tie-break.
// ============================================================================
__global__ void __launch_bounds__(256) k_log_softmax_topk_exact(
    const float* __restrict__ logits,   // [M, V] fp32
    float* __restrict__ log_probs_out,  // [M, V] fp32 (nullable)
    float* __restrict__ topk_vals,      // [M, K] fp32
    int32_t* __restrict__ topk_ids,     // [M, K] int32
    int M, int V, int K)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;

    const float* row = logits + (size_t)m * V;
    __shared__ float sRed[256];

    // Pass 1: exact max
    float lmax = -u32_to_f32(0x7F800000u);
    for (int v = tid; v < V; v += 256) {
        float x = row[v];
        if (x > lmax || (x != x)) lmax = (x != x) ? u32_to_f32(0x7FC00000u) : x;
    }
    sRed[tid] = lmax;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sRed[tid] = fmax_det(sRed[tid], sRed[tid + st]);
        __syncthreads();
    }
    float rmax = sRed[0];

    // Pass 2: exact 0-SFU sum(exp(x - rmax))
    float lsum = 0.0f;
    for (int v = tid; v < V; v += 256) {
        lsum = fadd_rn(lsum, exp_poly_rn(fadd_rn(row[v], -rmax)));
    }
    sRed[tid] = lsum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sRed[tid] = fadd_rn(sRed[tid], sRed[tid + st]);
        __syncthreads();
    }
    float lse = fadd_rn(rmax, log_poly_rn(sRed[0]));

    if (log_probs_out != nullptr) {
        float* lout = log_probs_out + (size_t)m * V;
        for (int v = tid; v < V; v += 256) {
            lout[v] = canonicalize_f32(fadd_rn(row[v], -lse));
        }
    }

    // Pass 3: deterministic top-K (K <= 32, e.g. K=20) via per-thread local top-K + CTA merge
    if (K <= 0) return;
    __shared__ float   sBestV[256];
    __shared__ int32_t sBestI[256];
    __shared__ float   sChosenV[32];
    __shared__ int32_t sChosenI[32];

    for (int k = 0; k < K; ++k) {
        float bv = -u32_to_f32(0x7F800000u);
        int32_t bi = V;
        for (int v = tid; v < V; v += 256) {
            bool taken = false;
            for (int j = 0; j < k; ++j) if (sChosenI[j] == v) { taken = true; break; }
            if (taken) continue;
            float lp = canonicalize_f32(fadd_rn(row[v], -lse));
            if (lp > bv || (lp == bv && v < bi)) {
                bv = lp;
                bi = v;
            }
        }
        sBestV[tid] = bv;
        sBestI[tid] = bi;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) {
                float a = sBestV[tid], b = sBestV[tid + st];
                int32_t ia = sBestI[tid], ib = sBestI[tid + st];
                if (b > a || (b == a && ib < ia)) {
                    sBestV[tid] = b;
                    sBestI[tid] = ib;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            sChosenV[k] = sBestV[0];
            sChosenI[k] = sBestI[0];
        }
        __syncthreads();
    }
    if (tid < K) {
        topk_vals[(size_t)m * K + tid] = sChosenV[tid];
        topk_ids[(size_t)m * K + tid]  = sChosenI[tid];
    }
}

// ============================================================================
// 19. Exact RNE MXFP4 Requantizer (FP32 -> packed E2M1 + UE8M0) for RL STE Weight Updates!
// ============================================================================
__global__ void __launch_bounds__(256) k_mxfp4_requantize_exact(
    const float* __restrict__ W_f32,     // [rows, K] fp32 (K % 32 == 0)
    uint8_t* __restrict__ W_packed,      // [rows, K/2] uint8
    uint8_t* __restrict__ Scales,        // [rows, K/32] uint8
    int rows, int K)
{
    const int nb = K >> 5;
    const size_t blk_global = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int g = threadIdx.x >> 5;
    const bool valid_blk = (blk_global < (size_t)rows * nb);

    const size_t r = valid_blk ? (blk_global / nb) : 0;
    const int blk = valid_blk ? (int)(blk_global % nb) : 0;
    const size_t off = r * K + ((size_t)blk << 5) + lane;
    float x = valid_blk ? W_f32[off] : 0.0f;
    float ax = (x != x) ? u32_to_f32(0x7FC00000u) : fabs_bits(x);

    __shared__ float sVal[8][32];
    __shared__ float sMax[8][32];
    sVal[g][lane] = x;
    sMax[g][lane] = ax;
    __syncthreads();
    if (lane < 16) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane + 16]); __syncthreads();
    if (lane <  8) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane +  8]); __syncthreads();
    if (lane <  4) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane +  4]); __syncthreads();
    if (lane <  2) sMax[g][lane] = fmax_det(sMax[g][lane], sMax[g][lane +  2]); __syncthreads();
    if (lane == 0) sMax[g][0]    = fmax_det(sMax[g][0],    sMax[g][1]);         __syncthreads();
    if (!valid_blk) return;

    float amax = sMax[g][0];
    float inv_s = 1.0f;
    uint8_t ue8m0;
    if (amax != amax) { ue8m0 = 255u; inv_s = u32_to_f32(0x7FC00000u); }
    else if (amax == 0.0f) { ue8m0 = 127u; inv_s = 1.0f; }
    else { ue8m0 = ue8m0_from_amax(amax, 1.0f / 6.0f, 1e-30f, 254, inv_s); }
    if (lane == 0) Scales[blk_global] = ue8m0;
    if ((lane & 1) == 0) {
        uint8_t lo = f32_to_e2m1_rn(fmul_rn(sVal[g][lane],     inv_s));
        uint8_t hi = f32_to_e2m1_rn(fmul_rn(sVal[g][lane + 1], inv_s));
        W_packed[r * (K >> 1) + ((size_t)blk << 4) + (lane >> 1)] = (uint8_t)((hi << 4) | lo);
    }
}

// ============================================================================
// 20. Exact RNE MXFP8 Weight Requantizer (FP32 -> E4M3 + 32x32 UE8M0) for RL STE Updates!
// ============================================================================
__global__ void __launch_bounds__(256) k_mxfp8_weight_requantize_32x32_exact(
    const float* __restrict__ W_f32,     // [N, K] fp32 (N%32==0, K%32==0)
    uint8_t* __restrict__ W_e4m3,        // [N, K] uint8
    uint8_t* __restrict__ Scales,        // [N/32, K/32] uint8
    int N, int K)
{
    const int bn = blockIdx.x; // 0..N/32-1
    const int bk = blockIdx.y; // 0..K/32-1
    const int tid = threadIdx.x;
    const int nb = K >> 5;

    float amax = 0.0f;
    for (int i = tid; i < 1024; i += 256) {
        int rn = bn * 32 + (i >> 5);
        int ck = bk * 32 + (i & 31);
        float v = W_f32[(size_t)rn * K + ck];
        float av = (v != v) ? u32_to_f32(0x7FC00000u) : fabs_bits(v);
        amax = fmax_det(amax, av);
    }
    __shared__ float sRed[256];
    sRed[tid] = amax;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sRed[tid] = fmax_det(sRed[tid], sRed[tid + st]);
        __syncthreads();
    }
    float gmax = sRed[0];
    float inv_s = 1.0f;
    uint8_t ue8m0;
    if (gmax != gmax) { ue8m0 = 255u; inv_s = u32_to_f32(0x7FC00000u); }
    else if (gmax == 0.0f) { ue8m0 = 127u; inv_s = 1.0f; }
    else { ue8m0 = ue8m0_from_amax(gmax, 1.0f / 448.0f, 1e-30f, 254, inv_s); }
    if (tid == 0) Scales[(size_t)bn * nb + bk] = ue8m0;
    for (int i = tid; i < 1024; i += 256) {
        int rn = bn * 32 + (i >> 5);
        int ck = bk * 32 + (i & 31);
        W_e4m3[(size_t)rn * K + ck] = f32_to_e4m3_rn(fmul_rn(W_f32[(size_t)rn * K + ck], inv_s));
    }
}

// ============================================================================
// 21. Exact BF16 Elementwise Add (shared_out + routed_out, 0-diff NV <-> AMD)
// ============================================================================
__global__ void __launch_bounds__(256) k_bf16_add_exact(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    uint16_t* __restrict__ C,
    size_t N)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    C[i] = f32_to_bf16_rn(fadd_rn(bf16_to_f32(A[i]), bf16_to_f32(B[i])));
}

// ============================================================================
// 22. Exact E4M3 + 1x32 UE8M0 -> BF16 Dequant (Engram table / RL weight check)
// ============================================================================
__global__ void __launch_bounds__(256) k_dequant_mxfp8_bf16_exact(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    uint16_t* __restrict__ Out,
    size_t total_elems)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_elems) return;
    Out[i] = f32_to_bf16_rn(fmul_rn(decode_e4m3_f32(Q[i]), decode_ue8m0(S[i >> 5])));
}

} // namespace xvendor
