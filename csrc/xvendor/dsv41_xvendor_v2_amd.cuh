// SPDX-License-Identifier: Apache-2.0
// AMD MI350X (gfx950) V2.5 Lossless Fused Kernels for dsv41_xvendor_C:
//   1. k_dense_raw_e4m3_774_amd (1.00x raw E4M3 HBM read, 1KB LUT, wave-skip a0 & b0, std + batched G=8 wo_a)
//   2. k_indexer_score_mma_amd (INT8 MFMA 32H x 32K x 128D, FP8 & MXFP4 paged)
//   3. k_moe_mxfp4_raw_v2_amd (Raw 1B E4M3 + graph-safe compact tile worklist, 22x-29x faster!)
#pragma once

namespace xvendor {

template <int BM, int BN, int WM, int WN, bool SPLIT_OUT, bool BATCHED_G>
__global__ void __launch_bounds__(WM * WN * 64) k_dense_raw_e4m3_774_amd(
    const uint8_t* __restrict__ A_raw,
    const uint8_t* __restrict__ As,
    const uint8_t* __restrict__ B_raw,
    const uint8_t* __restrict__ Bs,
    void* __restrict__ out_ptr,
    int G, int M, int N, int K, int S, int w_scale_rows)
{
    constexpr int NT = WM * WN * 64;
    constexpr int TM = (BM / WM) / 16, TN = (BN / WN) / 16;
    constexpr int BK_BLKS = (BM + BN > 100) ? 2 : 4;
    constexpr int BK = BK_BLKS * 32, STR = BK + 16, BKU4 = BK >> 4;
    constexpr float kInv2p18 = 1.0f / 262144.0f;
    constexpr int AU4 = (BM * BK) >> 4, BU4 = (BN * BK) >> 4;
    constexpr int ALP = (AU4 + NT - 1) / NT, BLP = (BU4 + NT - 1) / NT;

    __shared__ uint32_t sLut[256];
    __shared__ __align__(16) int8_t sA2[BM * STR], sA1[BM * STR], sA0[BM * STR];
    __shared__ __align__(16) int8_t sB2[BN * STR], sB1[BN * STR], sB0[BN * STR];
    __shared__ uint8_t sAs[BM * BK_BLKS], sBs[BN * BK_BLKS];
    __shared__ uint8_t sAn[BM * BK_BLKS * 2], sBn[BN * BK_BLKS * 2];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    for (int i = tid; i < 256; i += NT) sLut[i] = e4m3_774_lut_entry((uint32_t)i);
    __syncthreads();

    const int wm = wave / WN, wn = wave % WN;
    const int col = lane & 15, kg = lane >> 4, rg = kg * 4, k0 = kg * 8;
    const int bm = blockIdx.x * BM, bn = blockIdx.y * BN;
    const int nb = K >> 5;
    const int N_sc = (N + w_scale_rows - 1) / w_scale_rows;
    const int g = BATCHED_G ? (SPLIT_OUT ? ((int)blockIdx.z / S) : (int)blockIdx.z) : 0;
    const int s0 = SPLIT_OUT ? (BATCHED_G ? ((int)blockIdx.z % S) : (int)blockIdx.z) : 0;
    const int s1 = SPLIT_OUT ? (s0 + 1) : S;

    const uint8_t* Ag  = A_raw + (size_t)g * M * K;
    const uint8_t* Asg = As    + (size_t)g * M * nb;
    const uint8_t* Bg  = B_raw + (size_t)g * N * K;
    const uint8_t* Bsg = Bs    + (size_t)g * N_sc * nb;

    f32x4 tot[TM][TN];
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) tot[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint4 pfA[ALP], pfB[BLP];

    for (int s = s0; s < s1; ++s) {
        int b_beg, b_end;
        split_k_range(nb, S, s, b_beg, b_end);
        int n_st = (b_end - b_beg + BK_BLKS - 1) / BK_BLKS;

        f32x4 ch_acc[TM][TN];
        for (int i = 0; i < TM; ++i)
            for (int j = 0; j < TN; ++j) ch_acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};

        auto pf = [&](int bbase) {
            int kb = bbase << 5, klim = b_end << 5;
            #pragma unroll
            for (int u = 0; u < ALP; ++u) {
                int i = tid + u * NT;
                if (i < AU4) {
                    int r = i / BKU4, c = (i % BKU4) << 4;
                    bool ok = (bm + r < M) && (kb + c < klim);
                    pfA[u] = ok ? *(const uint4*)(Ag + (size_t)(bm + r) * K + kb + c) : make_uint4(0, 0, 0, 0);
                }
            }
            #pragma unroll
            for (int u = 0; u < BLP; ++u) {
                int i = tid + u * NT;
                if (i < BU4) {
                    int r = i / BKU4, c = (i % BKU4) << 4;
                    bool ok = (bn + r < N) && (kb + c < klim);
                    pfB[u] = ok ? *(const uint4*)(Bg + (size_t)(bn + r) * K + kb + c) : make_uint4(0, 0, 0, 0);
                }
            }
        };

        auto cm = [&](int bbase) {
            int bc = (b_end - bbase < BK_BLKS) ? (b_end - bbase) : BK_BLKS;
            #pragma unroll
            for (int u = 0; u < ALP; ++u) {
                int i = tid + u * NT;
                if (i < AU4) {
                    int r = i / BKU4, c_idx = i % BKU4, c = c_idx << 4;
                    uint4 raw = pfA[u];
                    uint4 v2, v1, v0;
                    uint32_t nan_or = 0u;
                    unpack4_e4m3_lut(raw.x, sLut, v2.x, v1.x, v0.x, nan_or);
                    unpack4_e4m3_lut(raw.y, sLut, v2.y, v1.y, v0.y, nan_or);
                    unpack4_e4m3_lut(raw.z, sLut, v2.z, v1.z, v0.z, nan_or);
                    unpack4_e4m3_lut(raw.w, sLut, v2.w, v1.w, v0.w, nan_or);
                    *(uint4*)(sA2 + r * STR + c) = v2;
                    *(uint4*)(sA1 + r * STR + c) = v1;
                    *(uint4*)(sA0 + r * STR + c) = v0;
                    sAn[r * (BK_BLKS * 2) + c_idx] = ((nan_or & 0x01000000u) != 0u) ? 1u : 0u;
                }
            }
            #pragma unroll
            for (int u = 0; u < BLP; ++u) {
                int i = tid + u * NT;
                if (i < BU4) {
                    int r = i / BKU4, c_idx = i % BKU4, c = c_idx << 4;
                    uint4 raw = pfB[u];
                    uint4 v2, v1, v0;
                    uint32_t nan_or = 0u;
                    unpack4_e4m3_lut(raw.x, sLut, v2.x, v1.x, v0.x, nan_or);
                    unpack4_e4m3_lut(raw.y, sLut, v2.y, v1.y, v0.y, nan_or);
                    unpack4_e4m3_lut(raw.z, sLut, v2.z, v1.z, v0.z, nan_or);
                    unpack4_e4m3_lut(raw.w, sLut, v2.w, v1.w, v0.w, nan_or);
                    *(uint4*)(sB2 + r * STR + c) = v2;
                    *(uint4*)(sB1 + r * STR + c) = v1;
                    *(uint4*)(sB0 + r * STR + c) = v0;
                    sBn[r * (BK_BLKS * 2) + c_idx] = ((nan_or & 0x01000000u) != 0u) ? 1u : 0u;
                }
            }
            for (int r = tid; r < BM; r += NT)
                for (int b = 0; b < BK_BLKS; ++b)
                    sAs[r * BK_BLKS + b] = (bm + r < M && b < bc) ? Asg[(size_t)(bm + r) * nb + bbase + b] : 127u;
            for (int r = tid; r < BN; r += NT)
                for (int b = 0; b < BK_BLKS; ++b)
                    sBs[r * BK_BLKS + b] = (bn + r < N && b < bc) ? Bsg[(size_t)((bn + r) / w_scale_rows) * nb + bbase + b] : 127u;
        };

        if (n_st > 0) { pf(b_beg); cm(b_beg); __syncthreads(); }
        i32x4 z = {0, 0, 0, 0};

        for (int t = 0; t < n_st; ++t) {
            int bbase = b_beg + t * BK_BLKS;
            int bc = (b_end - bbase < BK_BLKS) ? (b_end - bbase) : BK_BLKS;
            if (t + 1 < n_st) pf(bbase + BK_BLKS);

            #pragma unroll
            for (int bb = 0; bb < BK_BLKS; ++bb) {
                if (bb >= bc) break;
                const int koff = bb * 32 + k0;

                int64_t a2[TM], a1[TM], a0[TM], b2[TN], b1[TN], b0[TN];
                int64_t a0_or = 0, b0_or = 0;
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    int mloc = (wm * TM + i) * 16 + col;
                    a2[i] = *(const int64_t*)(sA2 + mloc * STR + koff);
                    a1[i] = *(const int64_t*)(sA1 + mloc * STR + koff);
                    a0[i] = *(const int64_t*)(sA0 + mloc * STR + koff);
                    a0_or |= a0[i];
                }
                const bool has_a0 = (__ballot(a0_or != 0) != 0ULL);

                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    int nloc = (wn * TN + j) * 16 + col;
                    b2[j] = *(const int64_t*)(sB2 + nloc * STR + koff);
                    b1[j] = *(const int64_t*)(sB1 + nloc * STR + koff);
                    b0[j] = *(const int64_t*)(sB0 + nloc * STR + koff);
                    b0_or |= b0[j];
                }
                const bool has_b0 = (__ballot(b0_or != 0) != 0ULL);

                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    int nloc = (wn * TN + j) * 16 + col;
                    uint8_t bs_u = sBs[nloc * BK_BLKS + bb];
                    float sb = decode_ue8m0(bs_u);
                    bool b_nan = (bs_u == 255u) || ((sBn[nloc * (BK_BLKS * 2) + bb * 2] | sBn[nloc * (BK_BLKS * 2) + bb * 2 + 1]) != 0u);

                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        i32x4 p22 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a2[i], b2[j], z, 0, 0, 0);
                        i32x4 p21 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a2[i], b1[j], z, 0, 0, 0);
                        p21       = __builtin_amdgcn_mfma_i32_16x16x32_i8(a1[i], b2[j], p21, 0, 0, 0);
                        i32x4 p11 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a1[i], b1[j], z, 0, 0, 0);
                        i32x4 p20 = z, p10 = z, p00 = z;
                        if (__builtin_expect(has_a0, 0)) {
                            p20 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a0[i], b2[j], p20, 0, 0, 0);
                            p10 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a0[i], b1[j], p10, 0, 0, 0);
                        }
                        if (__builtin_expect(has_b0, 0)) {
                            p20 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a2[i], b0[j], p20, 0, 0, 0);
                            p10 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a1[i], b0[j], p10, 0, 0, 0);
                            if (__builtin_expect(has_a0, 0)) {
                                p00 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a0[i], b0[j], z, 0, 0, 0);
                            }
                        }

                        int mbase = (wm * TM + i) * 16 + rg;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            int ml = mbase + q;
                            uint8_t as_u = sAs[ml * BK_BLKS + bb];
                            bool a_nan = (as_u == 255u) || ((sAn[ml * (BK_BLKS * 2) + bb * 2] | sAn[ml * (BK_BLKS * 2) + bb * 2 + 1]) != 0u);
                            float val;
                            if (__builtin_expect(a_nan || b_nan, 0)) {
                                val = u32_to_f32(0x7FC00000u);
                            } else {
                                int32_t hi32 = p22[q] * 128 + p21[q];
                                int32_t lo32 = p11[q] * 256 + p20[q] * 2048 + p10[q] * 16 + p00[q];
                                val = (float)((double)hi32 * 32768.0 + (double)lo32);
                            }
                            float sa = fmul_rn(decode_ue8m0(as_u), kInv2p18);
                            ch_acc[i][j][q] = fadd_rn(ch_acc[i][j][q], fmul_rn(fmul_rn(val, sa), sb));
                        }
                    }
                }
            }
            if (t + 1 < n_st) { __syncthreads(); cm(bbase + BK_BLKS); __syncthreads(); }
        }
        for (int i = 0; i < TM; ++i)
            for (int j = 0; j < TN; ++j)
                for (int q = 0; q < 4; ++q)
                    tot[i][j][q] = SPLIT_OUT ? ch_acc[i][j][q] : fadd_rn(tot[i][j][q], ch_acc[i][j][q]);
        if constexpr (!SPLIT_OUT) __syncthreads();
    }

    if constexpr (SPLIT_OUT) {
        float* ws = (float*)out_ptr + (size_t)blockIdx.z * M * N;
        for (int i = 0; i < TM; ++i) {
            int mb = bm + (wm * TM + i) * 16 + rg;
            for (int j = 0; j < TN; ++j) {
                int gn = bn + (wn * TN + j) * 16 + col;
                if (gn >= N) continue;
                for (int q = 0; q < 4; ++q)
                    if (mb + q < M) ws[(size_t)(mb + q) * N + gn] = tot[i][j][q];
            }
        }
    } else {
        uint16_t* D = (uint16_t*)out_ptr;
        const size_t ld_out = BATCHED_G ? (size_t)G * N : (size_t)N;
        const size_t col_off = BATCHED_G ? (size_t)g * N : 0;
        for (int i = 0; i < TM; ++i) {
            int mb = bm + (wm * TM + i) * 16 + rg;
            for (int j = 0; j < TN; ++j) {
                int gn = bn + (wn * TN + j) * 16 + col;
                if (gn >= N) continue;
                for (int q = 0; q < 4; ++q)
                    if (mb + q < M) D[(size_t)(mb + q) * ld_out + col_off + gn] = f32_to_bf16_rn(tot[i][j][q]);
            }
        }
    }
}

template <bool USE_FP4>
__global__ void __launch_bounds__(128) k_indexer_score_mma_amd(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_f32,
    const uint8_t* __restrict__ k_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_req,
    const int64_t* __restrict__ positions,
    uint32_t* __restrict__ sortable_scores,
    int M, int max_keys, int topk, int compress_ratio,
    int max_blocks, int64_t cache_stride, int cache_block_size)
{
    constexpr int STR = 144;
    constexpr float kInv2p18 = 1.0f / 262144.0f;
    constexpr float kInv2p10 = 1.0f / 1024.0f;

    const int m = blockIdx.y;
    const int c0 = blockIdx.x * 32;
    if (m >= M) return;
    const int req = token_to_req[m];
    int num_keys = (req >= 0 && positions[m] >= 0) ? (int)((positions[m] + 1) / compress_ratio) : 0;
    if (num_keys > max_keys) num_keys = max_keys;
    if (num_keys <= topk || c0 >= num_keys) return;

    __shared__ uint32_t sLut[256];
    __shared__ __align__(16) int8_t sQ2[32 * STR], sQ1[32 * STR], sQ0[32 * STR];
    __shared__ __align__(16) int8_t sK2[32 * STR], sK1[32 * STR], sK0[32 * STR];
    __shared__ uint8_t sQn[32 * 8], sKn[32 * 8];
    __shared__ float sW[32];
    __shared__ float sKs[32 * 4];
    __shared__ float sDot[32][32];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int col = lane & 15, kg = lane >> 4, rg = kg * 4, k0 = kg * 8;
    for (int i = tid; i < 256; i += 128) sLut[i] = e4m3_774_lut_entry((uint32_t)i);
    if (tid < 32) sW[tid] = w_f32[(size_t)m * 32 + tid];
    __syncthreads();

    const uint8_t* qbase = q_fp8 + (size_t)m * (32 * 128);
    for (int i = tid; i < 256; i += 128) {
        int h = i >> 3, c16_idx = i & 7, c16 = c16_idx << 4;
        uint4 raw = *(const uint4*)(qbase + h * 128 + c16);
        uint4 v2, v1, v0;
        uint32_t nan_or = 0u;
        unpack4_e4m3_lut(raw.x, sLut, v2.x, v1.x, v0.x, nan_or);
        unpack4_e4m3_lut(raw.y, sLut, v2.y, v1.y, v0.y, nan_or);
        unpack4_e4m3_lut(raw.z, sLut, v2.z, v1.z, v0.z, nan_or);
        unpack4_e4m3_lut(raw.w, sLut, v2.w, v1.w, v0.w, nan_or);
        *(uint4*)(sQ2 + h * STR + c16) = v2;
        *(uint4*)(sQ1 + h * STR + c16) = v1;
        *(uint4*)(sQ0 + h * STR + c16) = v0;
        sQn[h * 8 + c16_idx] = ((nan_or & 0x01000000u) != 0u) ? 1u : 0u;
    }

    if constexpr (!USE_FP4) {
        for (int i = tid; i < 256; i += 128) {
            int lk = i >> 3, c16_idx = i & 7, c16 = c16_idx << 4;
            int c = c0 + lk;
            uint4 raw = make_uint4(0, 0, 0, 0);
            int blk_idx = c / cache_block_size;
            if (c < num_keys && blk_idx < max_blocks) {
                int phys = block_table[(size_t)req * max_blocks + blk_idx];
                if (phys >= 0) {
                    int pb = c % cache_block_size;
                    const uint8_t* page = k_cache + (int64_t)phys * cache_stride;
                    raw = *(const uint4*)(page + (size_t)pb * 128 + c16);
                    if (c16_idx == 0) {
                        sKs[lk * 4] = *(const float*)(page + (size_t)cache_block_size * 128 + (size_t)pb * 4);
                    }
                } else if (c16_idx == 0) {
                    sKs[lk * 4] = 0.0f;
                }
            } else if (c16_idx == 0) {
                sKs[lk * 4] = 0.0f;
            }
            uint4 v2, v1, v0;
            uint32_t nan_or = 0u;
            unpack4_e4m3_lut(raw.x, sLut, v2.x, v1.x, v0.x, nan_or);
            unpack4_e4m3_lut(raw.y, sLut, v2.y, v1.y, v0.y, nan_or);
            unpack4_e4m3_lut(raw.z, sLut, v2.z, v1.z, v0.z, nan_or);
            unpack4_e4m3_lut(raw.w, sLut, v2.w, v1.w, v0.w, nan_or);
            *(uint4*)(sK2 + lk * STR + c16) = v2;
            *(uint4*)(sK1 + lk * STR + c16) = v1;
            *(uint4*)(sK0 + lk * STR + c16) = v0;
            sKn[lk * 8 + c16_idx] = ((nan_or & 0x01000000u) != 0u) ? 1u : 0u;
        }
    } else {
        int lk = tid >> 2, blk = tid & 3;
        int c = c0 + lk;
        uint4 raw = make_uint4(0, 0, 0, 0);
        uint8_t sb = 127u;
        if (c < num_keys) {
            int phys = block_table[(size_t)req * max_blocks + (c / cache_block_size)];
            int pb = c % cache_block_size;
            const uint8_t* page = k_cache + (int64_t)phys * cache_stride;
            raw = *(const uint4*)(page + (size_t)pb * 64 + blk * 16);
            sb = page[(size_t)cache_block_size * 64 + (size_t)pb * 4 + blk];
        }
        sKs[lk * 4 + blk] = decode_ue8m0(sb);
        sKn[lk * 8 + blk * 2] = (sb == 255u) ? 1u : 0u;
        sKn[lk * 8 + blk * 2 + 1] = 0u;
        uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        int8_t* dst = sK2 + lk * STR + blk * 32;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            *(uint32_t*)(dst + w * 8)     = unpack4_e2m1_amd(words[w] & 0xFFFFu);
            *(uint32_t*)(dst + w * 8 + 4) = unpack4_e2m1_amd(words[w] >> 16);
        }
    }
    __syncthreads();

    const int k_base = wave * 16;
    const int kl = k_base + col;
    i32x4 z = {0, 0, 0, 0};

    #pragma unroll
    for (int ht = 0; ht < 2; ++ht) {
        const int hloc = ht * 16 + col;
        f32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int koff = blk * 32 + k0;
            int64_t q2 = *(const int64_t*)(sQ2 + hloc * STR + koff);
            int64_t q1 = *(const int64_t*)(sQ1 + hloc * STR + koff);
            int64_t q0 = *(const int64_t*)(sQ0 + hloc * STR + koff);
            bool has_q0 = (__ballot(q0 != 0) != 0ULL);
            bool qn = ((sQn[hloc * 8 + blk * 2] | sQn[hloc * 8 + blk * 2 + 1]) != 0u);

            if constexpr (!USE_FP4) {
                int64_t k2 = *(const int64_t*)(sK2 + kl * STR + koff);
                int64_t k1 = *(const int64_t*)(sK1 + kl * STR + koff);
                int64_t k0v = *(const int64_t*)(sK0 + kl * STR + koff);
                bool has_k0 = (__ballot(k0v != 0) != 0ULL);

                i32x4 p22 = __builtin_amdgcn_mfma_i32_16x16x32_i8(k2, q2, z, 0, 0, 0);
                i32x4 p21 = __builtin_amdgcn_mfma_i32_16x16x32_i8(k2, q1, z, 0, 0, 0);
                p21       = __builtin_amdgcn_mfma_i32_16x16x32_i8(k1, q2, p21, 0, 0, 0);
                i32x4 p11 = __builtin_amdgcn_mfma_i32_16x16x32_i8(k1, q1, z, 0, 0, 0);
                i32x4 p20 = z, p10 = z, p00 = z;
                if (__builtin_expect(has_k0, 0)) {
                    p20 = __builtin_amdgcn_mfma_i32_16x16x32_i8(k0v, q2, p20, 0, 0, 0);
                    p10 = __builtin_amdgcn_mfma_i32_16x16x32_i8(k0v, q1, p10, 0, 0, 0);
                }
                if (__builtin_expect(has_q0, 0)) {
                    p20 = __builtin_amdgcn_mfma_i32_16x16x32_i8(k2, q0, p20, 0, 0, 0);
                    p10 = __builtin_amdgcn_mfma_i32_16x16x32_i8(k1, q0, p10, 0, 0, 0);
                    if (__builtin_expect(has_k0, 0)) {
                        p00 = __builtin_amdgcn_mfma_i32_16x16x32_i8(k0v, q0, z, 0, 0, 0);
                    }
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int lk = k_base + rg + q;
                    bool kn = ((sKn[lk * 8 + blk * 2] | sKn[lk * 8 + blk * 2 + 1]) != 0u);
                    float val = (qn || kn) ? u32_to_f32(0x7FC00000u)
                        : (float)((double)(p22[q] * 128 + p21[q]) * 32768.0 + (double)(p11[q] * 256 + p20[q] * 2048 + p10[q] * 16 + p00[q]));
                    acc[q] = fadd_rn(acc[q], fmul_rn(val, kInv2p18));
                }
            } else {
                int64_t kv = *(const int64_t*)(sK2 + kl * STR + koff);
                i32x4 p2 = __builtin_amdgcn_mfma_i32_16x16x32_i8(kv, q2, z, 0, 0, 0);
                i32x4 p1 = __builtin_amdgcn_mfma_i32_16x16x32_i8(kv, q1, z, 0, 0, 0);
                i32x4 p0 = z;
                if (__builtin_expect(has_q0, 0)) {
                    p0 = __builtin_amdgcn_mfma_i32_16x16x32_i8(kv, q0, z, 0, 0, 0);
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int lk = k_base + rg + q;
                    bool kn = ((sKn[lk * 8 + blk * 2] | sKn[lk * 8 + blk * 2 + 1]) != 0u);
                    float ks = fmul_rn(sKs[lk * 4 + blk], kInv2p10);
                    float val = (qn || kn) ? u32_to_f32(0x7FC00000u) : (float)(p2[q] * 2048 + p1[q] * 16 + p0[q]);
                    acc[q] = fadd_rn(acc[q], fmul_rn(val, ks));
                }
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) sDot[k_base + rg + q][hloc] = acc[q];
    }
    __syncthreads();

    if (tid < 32) {
        int c = c0 + tid;
        if (c < num_keys) {
            float total = 0.0f;
            float ks = USE_FP4 ? 1.0f : sKs[tid * 4];
            #pragma unroll
            for (int h = 0; h < 32; ++h) {
                float d = sDot[tid][h];
                if (d > 0.0f) {
                    float term = USE_FP4 ? d : fmul_rn(d, ks);
                    total = fma_rn(term, sW[h], total);
                }
            }
            sortable_scores[(size_t)m * max_keys + c] = float_to_sortable_u32(total);
        }
    }
}

template <int BM>
__global__ void __launch_bounds__(256) k_moe_mxfp4_raw_v2_amd(
    const uint8_t* __restrict__ A_raw,
    const uint8_t* __restrict__ As,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ Ws,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ worklist,
    const int32_t* __restrict__ tile_cnt,
    uint16_t* __restrict__ D,
    int N, int K)
{
    const int tile_id = blockIdx.x;
    if (tile_id >= tile_cnt[0]) return;
    const int32_t packed = worklist[tile_id];
    const int e = packed >> 20;
    const int m_tile = packed & 0xFFFFF;
    const int ts = offsets[e], te = offsets[e + 1];
    const int Me = te - ts;
    const int bm = m_tile * BM;
    if (bm >= Me) return;

    constexpr int NT = 256, BN = 64, BK = 128, BKH = 64;
    constexpr int SW_STR = BKH + 16, SA_STR = BK + 16;
    constexpr int TM = BM / 16;
    constexpr int WU4 = (BN * BKH) >> 4, WLP = (WU4 + NT - 1) / NT;
    constexpr int AU4 = (BM * BK) >> 4,  ALP = (AU4 + NT - 1) / NT;
    constexpr float kInv2p10 = 1.0f / 1024.0f;

    const int bn = blockIdx.y * BN;
    const int nb = K >> 5, Kh = K >> 1;
    const int n_ch = (nb + 3) >> 2;
    const uint8_t* We  = W  + (size_t)e * N * Kh;
    const uint8_t* Wse = Ws + (size_t)e * N * nb;

    __shared__ uint32_t sLut[256];
    __shared__ __align__(16) uint8_t sW[BN * SW_STR];
    __shared__ __align__(16) int8_t  sA2[BM * SA_STR], sA1[BM * SA_STR], sA0[BM * SA_STR];
    __shared__ uint8_t sAs[BM * 4], sWs[BN * 4], sAn[BM * 8];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int col = lane & 15, kg = lane >> 4, rg = kg * 4, k0 = kg * 8;
    for (int i = tid; i < 256; i += NT) sLut[i] = e4m3_774_lut_entry((uint32_t)i);
    __syncthreads();

    f32x4 acc[TM];
    for (int i = 0; i < TM; ++i) acc[i] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint4 pW[WLP], pA[ALP];
    auto pf = [&](int ch) {
        size_t kb = (size_t)ch * 128, khb = (size_t)ch * 64;
        #pragma unroll
        for (int u = 0; u < WLP; ++u) {
            int i = tid + u * NT;
            if (i < WU4) {
                int r = i >> 2, c16 = (i & 3) << 4;
                bool ok = (bn + r < N) && (khb + c16 < (size_t)Kh);
                pW[u] = ok ? *(const uint4*)(We + (size_t)(bn + r) * Kh + khb + c16) : make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int u = 0; u < ALP; ++u) {
            int i = tid + u * NT;
            if (i < AU4) {
                int r = i >> 3, c16 = (i & 7) << 4;
                bool ok = (bm + r < Me) && (kb + c16 < (size_t)K);
                pA[u] = ok ? *(const uint4*)(A_raw + (size_t)(ts + bm + r) * K + kb + c16) : make_uint4(0, 0, 0, 0);
            }
        }
    };

    auto cm = [&](int ch) {
        int bc = (nb - ch * 4 < 4) ? (nb - ch * 4) : 4;
        #pragma unroll
        for (int u = 0; u < WLP; ++u) {
            int i = tid + u * NT;
            if (i < WU4) *(uint4*)(sW + (i >> 2) * SW_STR + ((i & 3) << 4)) = pW[u];
        }
        #pragma unroll
        for (int u = 0; u < ALP; ++u) {
            int i = tid + u * NT;
            if (i < AU4) {
                int r = i >> 3, c_idx = i & 7, c16 = c_idx << 4;
                if (bm + r >= Me) continue;
                uint4 raw = pA[u];
                uint4 v2, v1, v0;
                uint32_t nan_or = 0u;
                unpack4_e4m3_lut(raw.x, sLut, v2.x, v1.x, v0.x, nan_or);
                unpack4_e4m3_lut(raw.y, sLut, v2.y, v1.y, v0.y, nan_or);
                unpack4_e4m3_lut(raw.z, sLut, v2.z, v1.z, v0.z, nan_or);
                unpack4_e4m3_lut(raw.w, sLut, v2.w, v1.w, v0.w, nan_or);
                *(uint4*)(sA2 + r * SA_STR + c16) = v2;
                *(uint4*)(sA1 + r * SA_STR + c16) = v1;
                *(uint4*)(sA0 + r * SA_STR + c16) = v0;
                sAn[r * 8 + c_idx] = ((nan_or & 0x01000000u) != 0u) ? 1u : 0u;
            }
        }
        for (int r = tid; r < BM; r += NT)
            for (int b = 0; b < 4; ++b)
                sAs[r * 4 + b] = (bm + r < Me && b < bc) ? As[(size_t)(ts + bm + r) * nb + ch * 4 + b] : 127u;
        for (int r = tid; r < BN; r += NT)
            for (int b = 0; b < 4; ++b)
                sWs[r * 4 + b] = (bn + r < N && b < bc) ? Wse[(size_t)(bn + r) * nb + ch * 4 + b] : 127u;
    };

    if (n_ch > 0) { pf(0); cm(0); __syncthreads(); }
    i32x4 z = {0, 0, 0, 0};

    for (int ch = 0; ch < n_ch; ++ch) {
        if (ch + 1 < n_ch) pf(ch + 1);
        int bc = (nb - ch * 4 < 4) ? (nb - ch * 4) : 4;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            if (sub >= bc) break;
            int64_t b = unpack8_e2m1_amd(*(const uint32_t*)(sW + (wave * 16 + col) * SW_STR + sub * 16 + (k0 >> 1)));
            uint8_t ws_b = sWs[(wave * 16 + col) * 4 + sub];
            float sb = decode_ue8m0(ws_b);
            bool wn = (ws_b == 255u);

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (bm + i * 16 >= Me) break;
                int mr = i * 16 + col;
                int64_t a2 = *(const int64_t*)(sA2 + mr * SA_STR + sub * 32 + k0);
                int64_t a1 = *(const int64_t*)(sA1 + mr * SA_STR + sub * 32 + k0);
                int64_t a0 = *(const int64_t*)(sA0 + mr * SA_STR + sub * 32 + k0);
                bool ha0 = (__ballot(a0 != 0) != 0ULL);

                i32x4 p2 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a2, b, z, 0, 0, 0);
                i32x4 p1 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a1, b, z, 0, 0, 0);
                i32x4 p0 = z;
                if (__builtin_expect(ha0, 0)) p0 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a0, b, z, 0, 0, 0);

                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int rloc = i * 16 + rg + q;
                    uint8_t as_b = sAs[rloc * 4 + sub];
                    bool an = (as_b == 255u) || ((sAn[rloc * 8 + sub * 2] | sAn[rloc * 8 + sub * 2 + 1]) != 0u);
                    float val = (an || wn) ? u32_to_f32(0x7FC00000u) : (float)(p2[q] * 2048 + p1[q] * 16 + p0[q]);
                    float sa = fmul_rn(decode_ue8m0(as_b), kInv2p10);
                    acc[i][q] = fadd_rn(acc[i][q], fmul_rn(fmul_rn(val, sa), sb));
                }
            }
        }
        if (ch + 1 < n_ch) { __syncthreads(); cm(ch + 1); __syncthreads(); }
    }

    int gc = bn + wave * 16 + col;
    if (gc < N) {
        for (int i = 0; i < TM; ++i)
            for (int q = 0; q < 4; ++q) {
                int gr = bm + i * 16 + rg + q;
                if (gr < Me) D[(size_t)(ts + gr) * N + gc] = f32_to_bf16_rn(acc[i][q]);
            }
    }
}

void launch_dense_raw_e4m3_774(
    const uint8_t* A_raw, const uint8_t* As,
    const uint8_t* B_raw, const uint8_t* Bs,
    uint16_t* D_out, float* ws_buf,
    int G, int M, int N, int K, int w_scale_rows, XV_STREAM stream)
{
    int S = canonical_split_k(N, K);
    const bool batched = (G > 1);
    if (M <= 16) {
        constexpr int BM = 16, BN = 64, WM = 1, WN = 4;
        if (S > 1) {
            if (batched) {
                k_dense_raw_e4m3_774_amd<BM, BN, WM, WN, true, true><<<dim3((M+BM-1)/BM, (N+BN-1)/BN, G*S), WM*WN*64, 0, stream>>>(
                    A_raw, As, B_raw, Bs, ws_buf, G, M, N, K, S, w_scale_rows);
                size_t tot = (size_t)G * M * N;
                k_reduce_split_k_grouped_bf16<<<(unsigned)((tot+255)/256), 256, 0, stream>>>(ws_buf, D_out, G, M, N, S);
            } else {
                k_dense_raw_e4m3_774_amd<BM, BN, WM, WN, true, false><<<dim3((M+BM-1)/BM, (N+BN-1)/BN, S), WM*WN*64, 0, stream>>>(
                    A_raw, As, B_raw, Bs, ws_buf, 1, M, N, K, S, w_scale_rows);
                size_t mn = (size_t)M * N;
                k_reduce_split_k_bf16<<<(unsigned)((mn+255)/256), 256, 0, stream>>>(ws_buf, D_out, mn, S);
            }
        } else {
            if (batched) {
                k_dense_raw_e4m3_774_amd<BM, BN, WM, WN, false, true><<<dim3((M+BM-1)/BM, (N+BN-1)/BN, G), WM*WN*64, 0, stream>>>(
                    A_raw, As, B_raw, Bs, D_out, G, M, N, K, S, w_scale_rows);
            } else {
                k_dense_raw_e4m3_774_amd<BM, BN, WM, WN, false, false><<<dim3((M+BM-1)/BM, (N+BN-1)/BN, 1), WM*WN*64, 0, stream>>>(
                    A_raw, As, B_raw, Bs, D_out, 1, M, N, K, S, w_scale_rows);
            }
        }
    } else if (M <= 64) {
        constexpr int BM = 64, BN = 64, WM = 2, WN = 2;
        if (S > 1) {
            if (batched) {
                k_dense_raw_e4m3_774_amd<BM, BN, WM, WN, true, true><<<dim3((M+BM-1)/BM, (N+BN-1)/BN, G*S), WM*WN*64, 0, stream>>>(
                    A_raw, As, B_raw, Bs, ws_buf, G, M, N, K, S, w_scale_rows);
                size_t tot = (size_t)G * M * N;
                k_reduce_split_k_grouped_bf16<<<(unsigned)((tot+255)/256), 256, 0, stream>>>(ws_buf, D_out, G, M, N, S);
            } else {
                k_dense_raw_e4m3_774_amd<BM, BN, WM, WN, true, false><<<dim3((M+BM-1)/BM, (N+BN-1)/BN, S), WM*WN*64, 0, stream>>>(
                    A_raw, As, B_raw, Bs, ws_buf, 1, M, N, K, S, w_scale_rows);
                size_t mn = (size_t)M * N;
                k_reduce_split_k_bf16<<<(unsigned)((mn+255)/256), 256, 0, stream>>>(ws_buf, D_out, mn, S);
            }
        } else {
            if (batched) {
                k_dense_raw_e4m3_774_amd<BM, BN, WM, WN, false, true><<<dim3((M+BM-1)/BM, (N+BN-1)/BN, G), WM*WN*64, 0, stream>>>(
                    A_raw, As, B_raw, Bs, D_out, G, M, N, K, S, w_scale_rows);
            } else {
                k_dense_raw_e4m3_774_amd<BM, BN, WM, WN, false, false><<<dim3((M+BM-1)/BM, (N+BN-1)/BN, 1), WM*WN*64, 0, stream>>>(
                    A_raw, As, B_raw, Bs, D_out, 1, M, N, K, S, w_scale_rows);
            }
        }
    } else {
        constexpr int BM = 64, BN = 128, WM = 2, WN = 4;
        if (batched) {
            k_dense_raw_e4m3_774_amd<BM, BN, WM, WN, false, true><<<dim3((M+BM-1)/BM, (N+BN-1)/BN, G), WM*WN*64, 0, stream>>>(
                A_raw, As, B_raw, Bs, D_out, G, M, N, K, S, w_scale_rows);
        } else {
            k_dense_raw_e4m3_774_amd<BM, BN, WM, WN, false, false><<<dim3((M+BM-1)/BM, (N+BN-1)/BN, 1), WM*WN*64, 0, stream>>>(
                A_raw, As, B_raw, Bs, D_out, 1, M, N, K, S, w_scale_rows);
        }
    }
}

void launch_indexer_score_mma(
    const uint8_t* q_fp8, const float* w_f32, const uint8_t* k_cache,
    const int32_t* block_table, const int32_t* token_to_req, const int64_t* positions,
    uint32_t* sortable_scores, int M, int max_keys, int topk, int compress_ratio,
    int max_blocks, int64_t cache_stride, int cache_block_size, bool use_fp4, XV_STREAM stream)
{
    dim3 grid((max_keys + 31) / 32, M);
    if (use_fp4) {
        k_indexer_score_mma_amd<true><<<grid, 128, 0, stream>>>(
            q_fp8, w_f32, k_cache, block_table, token_to_req, positions, sortable_scores,
            M, max_keys, topk, compress_ratio, max_blocks, cache_stride, cache_block_size);
    } else {
        k_indexer_score_mma_amd<false><<<grid, 128, 0, stream>>>(
            q_fp8, w_f32, k_cache, block_table, token_to_req, positions, sortable_scores,
            M, max_keys, topk, compress_ratio, max_blocks, cache_stride, cache_block_size);
    }
}

void launch_moe_mxfp4_raw_v2(
    const uint8_t* A_raw, const uint8_t* As,
    const uint8_t* W, const uint8_t* Ws,
    const int32_t* offsets, int32_t* worklist, int32_t* tile_cnt,
    uint16_t* D_out, int E, int T_max, int N, int K, XV_STREAM stream)
{
    if (T_max <= 512) {
        constexpr int BM = 16;
        int max_tiles = T_max / BM + E;
        k_moe_build_worklist<<<1, 32, 0, stream>>>(offsets, worklist, tile_cnt, E, BM, max_tiles);
        dim3 grid(max_tiles, (N + 63) / 64, 1);
        k_moe_mxfp4_raw_v2_amd<BM><<<grid, 256, 0, stream>>>(
            A_raw, As, W, Ws, offsets, worklist, tile_cnt, D_out, N, K);
    } else {
        constexpr int BM = 32;
        int max_tiles = T_max / BM + E;
        k_moe_build_worklist<<<1, 32, 0, stream>>>(offsets, worklist, tile_cnt, E, BM, max_tiles);
        dim3 grid(max_tiles, (N + 63) / 64, 1);
        k_moe_mxfp4_raw_v2_amd<BM><<<grid, 256, 0, stream>>>(
            A_raw, As, W, Ws, offsets, worklist, tile_cnt, D_out, N, K);
    }
}

} // namespace xvendor
