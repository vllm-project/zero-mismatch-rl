// SPDX-License-Identifier: Apache-2.0
// NVIDIA SM90a / SM100a V2.5 Lossless Fused Kernels for dsv41_xvendor_C:
//   1. k_dense_raw_e4m3_774_nv (1.00x raw E4M3 HBM read, 1KB LUT, warp-skip a0 & b0, std + batched G=8 wo_a)
//   2. k_indexer_score_mma_nv (INT8 MMA 32H x 32K x 128D, FP8 & MXFP4 paged)
//   3. k_moe_mxfp4_raw_v2_nv (Raw 1B E4M3 + graph-safe compact tile worklist, 20x-40x fewer CTAs!)
#pragma once

namespace xvendor {

template <int BN, int BM, int WARPS, bool SPLIT_OUT, bool BATCHED_G>
__global__ void __launch_bounds__(WARPS * 32) k_dense_raw_e4m3_774_nv(
    const uint8_t* __restrict__ A_raw,
    const uint8_t* __restrict__ As,
    const uint8_t* __restrict__ B_raw,
    const uint8_t* __restrict__ Bs,
    void* __restrict__ out_ptr,
    int G, int M, int N, int K, int S, int w_scale_rows)
{
    constexpr int NTHREADS = WARPS * 32;
    constexpr int BK_BLKS = 4, BK = 128, STR = 144;
    constexpr int TN_W = (BN / 16) / WARPS;
    constexpr int WM = BM / 8;
    constexpr float kInv2p18 = 1.0f / 262144.0f;
    constexpr int BU4 = (BN * BK) >> 4;
    constexpr int AU4 = (BM * BK) >> 4;
    constexpr int BLP = (BU4 + NTHREADS - 1) / NTHREADS;
    constexpr int ALP = (AU4 + NTHREADS - 1) / NTHREADS;

    extern __shared__ __align__(128) uint8_t smem_raw_nv[];
    uint32_t* sLut = (uint32_t*)smem_raw_nv;
    int8_t*   sB2  = (int8_t*)(sLut + 256);
    int8_t*   sB1  = sB2 + BN * STR;
    int8_t*   sB0  = sB1 + BN * STR;
    int8_t*   sA2  = sB0 + BN * STR;
    int8_t*   sA1  = sA2 + BM * STR;
    int8_t*   sA0  = sA1 + BM * STR;
    uint8_t*  sAs  = (uint8_t*)(sA0 + BM * STR);
    uint8_t*  sBs  = sAs + BM * 4;
    uint8_t*  sAn  = sBs + BN * 4;
    uint8_t*  sBn  = sAn + BM * 8;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tid4 = lane & 3;
    for (int i = tid; i < 256; i += NTHREADS) sLut[i] = e4m3_774_lut_entry((uint32_t)i);
    __syncthreads();

    const int bn = blockIdx.x * BN, bm = blockIdx.y * BM;
    const int nb = K >> 5;
    const int N_sc = (N + w_scale_rows - 1) / w_scale_rows;
    const int g = BATCHED_G ? (SPLIT_OUT ? ((int)blockIdx.z / S) : (int)blockIdx.z) : 0;
    const int s0 = SPLIT_OUT ? (BATCHED_G ? ((int)blockIdx.z % S) : (int)blockIdx.z) : 0;
    const int s1 = SPLIT_OUT ? (s0 + 1) : S;

    const uint8_t* Ag  = A_raw + (size_t)g * M * K;
    const uint8_t* Asg = As    + (size_t)g * M * nb;
    const uint8_t* Bg  = B_raw + (size_t)g * N * K;
    const uint8_t* Bsg = Bs    + (size_t)g * N_sc * nb;

    float tot[TN_W][WM][4];
    #pragma unroll
    for (int i = 0; i < TN_W; ++i)
        for (int j = 0; j < WM; ++j)
            for (int q = 0; q < 4; ++q) tot[i][j][q] = 0.0f;

    uint4 pfB[BLP], pfA[ALP];

    for (int s = s0; s < s1; ++s) {
        int b_beg, b_end;
        split_k_range(nb, S, s, b_beg, b_end);
        int n_st = (b_end - b_beg + 3) >> 2;

        float ch_acc[TN_W][WM][4];
        #pragma unroll
        for (int i = 0; i < TN_W; ++i)
            for (int j = 0; j < WM; ++j)
                for (int q = 0; q < 4; ++q) ch_acc[i][j][q] = 0.0f;

        auto prefetch = [&](int bbase) {
            int kb = bbase << 5, klim = b_end << 5;
            #pragma unroll
            for (int u = 0; u < BLP; ++u) {
                int i = tid + u * NTHREADS;
                if (i < BU4) {
                    int r = i >> 3, c16 = (i & 7) << 4, gn = bn + r;
                    bool ok = (gn < N) && (kb + c16 < klim);
                    pfB[u] = ok ? *(const uint4*)(Bg + (size_t)gn * K + kb + c16) : make_uint4(0, 0, 0, 0);
                }
            }
            #pragma unroll
            for (int u = 0; u < ALP; ++u) {
                int i = tid + u * NTHREADS;
                if (i < AU4) {
                    int r = i >> 3, c16 = (i & 7) << 4, gm = bm + r;
                    bool ok = (gm < M) && (kb + c16 < klim);
                    pfA[u] = ok ? *(const uint4*)(Ag + (size_t)gm * K + kb + c16) : make_uint4(0, 0, 0, 0);
                }
            }
        };

        auto commit = [&](int bbase) {
            int bc = min(4, b_end - bbase);
            #pragma unroll
            for (int u = 0; u < BLP; ++u) {
                int i = tid + u * NTHREADS;
                if (i < BU4) {
                    int r = i >> 3, c16_idx = i & 7, c16 = c16_idx << 4;
                    uint4 raw = pfB[u];
                    uint4 v2, v1, v0;
                    uint32_t nan_or = 0u;
                    unpack4_e4m3_lut(raw.x, sLut, v2.x, v1.x, v0.x, nan_or);
                    unpack4_e4m3_lut(raw.y, sLut, v2.y, v1.y, v0.y, nan_or);
                    unpack4_e4m3_lut(raw.z, sLut, v2.z, v1.z, v0.z, nan_or);
                    unpack4_e4m3_lut(raw.w, sLut, v2.w, v1.w, v0.w, nan_or);
                    *(uint4*)(sB2 + r * STR + c16) = v2;
                    *(uint4*)(sB1 + r * STR + c16) = v1;
                    *(uint4*)(sB0 + r * STR + c16) = v0;
                    sBn[r * 8 + c16_idx] = ((nan_or & 0x01000000u) != 0u) ? 1u : 0u;
                }
            }
            #pragma unroll
            for (int u = 0; u < ALP; ++u) {
                int i = tid + u * NTHREADS;
                if (i < AU4) {
                    int r = i >> 3, c16_idx = i & 7, c16 = c16_idx << 4;
                    uint4 raw = pfA[u];
                    uint4 v2, v1, v0;
                    uint32_t nan_or = 0u;
                    unpack4_e4m3_lut(raw.x, sLut, v2.x, v1.x, v0.x, nan_or);
                    unpack4_e4m3_lut(raw.y, sLut, v2.y, v1.y, v0.y, nan_or);
                    unpack4_e4m3_lut(raw.z, sLut, v2.z, v1.z, v0.z, nan_or);
                    unpack4_e4m3_lut(raw.w, sLut, v2.w, v1.w, v0.w, nan_or);
                    *(uint4*)(sA2 + r * STR + c16) = v2;
                    *(uint4*)(sA1 + r * STR + c16) = v1;
                    *(uint4*)(sA0 + r * STR + c16) = v0;
                    sAn[r * 8 + c16_idx] = ((nan_or & 0x01000000u) != 0u) ? 1u : 0u;
                }
            }
            for (int r = tid; r < BM; r += NTHREADS) {
                for (int b = 0; b < 4; ++b)
                    sAs[r * 4 + b] = (bm + r < M && b < bc) ? Asg[(size_t)(bm + r) * nb + bbase + b] : 127u;
            }
            for (int r = tid; r < BN; r += NTHREADS) {
                for (int b = 0; b < 4; ++b)
                    sBs[r * 4 + b] = (bn + r < N && b < bc) ? Bsg[(size_t)((bn + r) / w_scale_rows) * nb + bbase + b] : 127u;
            }
        };

        if (n_st > 0) { prefetch(b_beg); commit(b_beg); __syncthreads(); }

        for (int t = 0; t < n_st; ++t) {
            int bbase = b_beg + t * 4;
            int bc = min(4, b_end - bbase);
            if (t + 1 < n_st) prefetch(bbase + 4);

            #pragma unroll
            for (int bb = 0; bb < 4; ++bb) {
                if (bb >= bc) break;
                const int koff = bb * 32 + tid4 * 4;

                #pragma unroll
                for (int i = 0; i < TN_W; ++i) {
                    int nr0 = (warp * TN_W + i) * 16 + gid;
                    int nr1 = nr0 + 8;

                    uint32_t w2_0 = *(const uint32_t*)(sB2 + nr0 * STR + koff);
                    uint32_t w2_1 = *(const uint32_t*)(sB2 + nr1 * STR + koff);
                    uint32_t w2_2 = *(const uint32_t*)(sB2 + nr0 * STR + koff + 16);
                    uint32_t w2_3 = *(const uint32_t*)(sB2 + nr1 * STR + koff + 16);

                    uint32_t w1_0 = *(const uint32_t*)(sB1 + nr0 * STR + koff);
                    uint32_t w1_1 = *(const uint32_t*)(sB1 + nr1 * STR + koff);
                    uint32_t w1_2 = *(const uint32_t*)(sB1 + nr0 * STR + koff + 16);
                    uint32_t w1_3 = *(const uint32_t*)(sB1 + nr1 * STR + koff + 16);

                    uint32_t w0_0 = *(const uint32_t*)(sB0 + nr0 * STR + koff);
                    uint32_t w0_1 = *(const uint32_t*)(sB0 + nr1 * STR + koff);
                    uint32_t w0_2 = *(const uint32_t*)(sB0 + nr0 * STR + koff + 16);
                    uint32_t w0_3 = *(const uint32_t*)(sB0 + nr1 * STR + koff + 16);
                    const bool has_b0 = (__ballot_sync(0xFFFFFFFFu, (w0_0 | w0_1 | w0_2 | w0_3) != 0u) != 0u);

                    uint8_t bs0_u = sBs[nr0 * 4 + bb], bs1_u = sBs[nr1 * 4 + bb];
                    float sb0 = decode_ue8m0(bs0_u), sb1 = decode_ue8m0(bs1_u);
                    bool bn0 = (bs0_u == 255u) || ((sBn[nr0 * 8 + bb * 2] | sBn[nr0 * 8 + bb * 2 + 1]) != 0u);
                    bool bn1 = (bs1_u == 255u) || ((sBn[nr1 * 8 + bb * 2] | sBn[nr1 * 8 + bb * 2 + 1]) != 0u);

                    #pragma unroll
                    for (int j = 0; j < WM; ++j) {
                        if (bm + j * 8 >= M) break;
                        int mr = j * 8 + gid;
                        uint32_t x2_0 = *(const uint32_t*)(sA2 + mr * STR + koff);
                        uint32_t x2_1 = *(const uint32_t*)(sA2 + mr * STR + koff + 16);
                        uint32_t x1_0 = *(const uint32_t*)(sA1 + mr * STR + koff);
                        uint32_t x1_1 = *(const uint32_t*)(sA1 + mr * STR + koff + 16);
                        uint32_t x0_0 = *(const uint32_t*)(sA0 + mr * STR + koff);
                        uint32_t x0_1 = *(const uint32_t*)(sA0 + mr * STR + koff + 16);
                        const bool has_a0 = (__ballot_sync(0xFFFFFFFFu, (x0_0 | x0_1) != 0u) != 0u);

                        int32_t p22[4], p21[4], p11[4];
                        mma_s8_nv(p22[0], p22[1], p22[2], p22[3], w2_0, w2_1, w2_2, w2_3, x2_0, x2_1);
                        mma_s8_nv(p21[0], p21[1], p21[2], p21[3], w2_0, w2_1, w2_2, w2_3, x1_0, x1_1);
                        mma_s8_acc_nv(p21[0], p21[1], p21[2], p21[3], w1_0, w1_1, w1_2, w1_3, x2_0, x2_1);
                        mma_s8_nv(p11[0], p11[1], p11[2], p11[3], w1_0, w1_1, w1_2, w1_3, x1_0, x1_1);

                        int32_t p20[4] = {0, 0, 0, 0};
                        int32_t p10[4] = {0, 0, 0, 0};
                        int32_t p00[4] = {0, 0, 0, 0};
                        if (__builtin_expect(has_a0, 0)) {
                            mma_s8_acc_nv(p20[0], p20[1], p20[2], p20[3], w2_0, w2_1, w2_2, w2_3, x0_0, x0_1);
                            mma_s8_acc_nv(p10[0], p10[1], p10[2], p10[3], w1_0, w1_1, w1_2, w1_3, x0_0, x0_1);
                        }
                        if (__builtin_expect(has_b0, 0)) {
                            mma_s8_acc_nv(p20[0], p20[1], p20[2], p20[3], w0_0, w0_1, w0_2, w0_3, x2_0, x2_1);
                            mma_s8_acc_nv(p10[0], p10[1], p10[2], p10[3], w0_0, w0_1, w0_2, w0_3, x1_0, x1_1);
                            if (__builtin_expect(has_a0, 0)) {
                                mma_s8_nv(p00[0], p00[1], p00[2], p00[3], w0_0, w0_1, w0_2, w0_3, x0_0, x0_1);
                            }
                        }

                        int r0 = j * 8 + tid4 * 2;
                        uint8_t as0_u = sAs[r0 * 4 + bb], as1_u = sAs[(r0 + 1) * 4 + bb];
                        float sa0 = fmul_rn(decode_ue8m0(as0_u), kInv2p18);
                        float sa1 = fmul_rn(decode_ue8m0(as1_u), kInv2p18);
                        bool an0 = (as0_u == 255u) || ((sAn[r0 * 8 + bb * 2] | sAn[r0 * 8 + bb * 2 + 1]) != 0u);
                        bool an1 = (as1_u == 255u) || ((sAn[(r0 + 1) * 8 + bb * 2] | sAn[(r0 + 1) * 8 + bb * 2 + 1]) != 0u);

                        float sas[4] = {sa0, sa1, sa0, sa1};
                        float sbs[4] = {sb0, sb0, sb1, sb1};
                        bool nans[4] = {an0 || bn0, an1 || bn0, an0 || bn1, an1 || bn1};

                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            float val;
                            if (__builtin_expect(nans[q], 0)) {
                                val = u32_to_f32(0x7FC00000u);
                            } else {
                                int32_t hi32 = p22[q] * 128 + p21[q];
                                int32_t lo32 = p11[q] * 256 + p20[q] * 2048 + p10[q] * 16 + p00[q];
                                int64_t s64 = ((int64_t)hi32 << 15) + (int64_t)lo32;
                                val = __ll2float_rn(s64);
                            }
                            ch_acc[i][j][q] = fadd_rn(ch_acc[i][j][q], fmul_rn(fmul_rn(val, sas[q]), sbs[q]));
                        }
                    }
                }
            }
            if (t + 1 < n_st) { __syncthreads(); commit(bbase + 4); __syncthreads(); }
        }
        #pragma unroll
        for (int i = 0; i < TN_W; ++i)
            for (int j = 0; j < WM; ++j)
                for (int q = 0; q < 4; ++q)
                    tot[i][j][q] = SPLIT_OUT ? ch_acc[i][j][q] : fadd_rn(tot[i][j][q], ch_acc[i][j][q]);
        if constexpr (!SPLIT_OUT) __syncthreads();
    }

    if constexpr (SPLIT_OUT) {
        float* ws = (float*)out_ptr + (size_t)blockIdx.z * M * N;
        #pragma unroll
        for (int i = 0; i < TN_W; ++i) {
            int gn0 = bn + (warp * TN_W + i) * 16 + gid, gn1 = gn0 + 8;
            #pragma unroll
            for (int j = 0; j < WM; ++j) {
                int gm0 = bm + j * 8 + tid4 * 2, gm1 = gm0 + 1;
                if (gn0 < N && gm0 < M) ws[(size_t)gm0 * N + gn0] = tot[i][j][0];
                if (gn0 < N && gm1 < M) ws[(size_t)gm1 * N + gn0] = tot[i][j][1];
                if (gn1 < N && gm0 < M) ws[(size_t)gm0 * N + gn1] = tot[i][j][2];
                if (gn1 < N && gm1 < M) ws[(size_t)gm1 * N + gn1] = tot[i][j][3];
            }
        }
    } else {
        uint16_t* D = (uint16_t*)out_ptr;
        const size_t ld_out = BATCHED_G ? (size_t)G * N : (size_t)N;
        const size_t col_off = BATCHED_G ? (size_t)g * N : 0;
        #pragma unroll
        for (int i = 0; i < TN_W; ++i) {
            int gn0 = bn + (warp * TN_W + i) * 16 + gid, gn1 = gn0 + 8;
            #pragma unroll
            for (int j = 0; j < WM; ++j) {
                int gm0 = bm + j * 8 + tid4 * 2, gm1 = gm0 + 1;
                if (gn0 < N && gm0 < M) D[(size_t)gm0 * ld_out + col_off + gn0] = f32_to_bf16_rn(tot[i][j][0]);
                if (gn0 < N && gm1 < M) D[(size_t)gm1 * ld_out + col_off + gn0] = f32_to_bf16_rn(tot[i][j][1]);
                if (gn1 < N && gm0 < M) D[(size_t)gm0 * ld_out + col_off + gn1] = f32_to_bf16_rn(tot[i][j][2]);
                if (gn1 < N && gm1 < M) D[(size_t)gm1 * ld_out + col_off + gn1] = f32_to_bf16_rn(tot[i][j][3]);
            }
        }
    }
}

template <bool USE_FP4>
__global__ void __launch_bounds__(128) k_indexer_score_mma_nv(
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

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tid4 = lane & 3;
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
            *(uint32_t*)(dst + w * 8)     = unpack_e2m1x4_s8_nv(words[w] & 0xFFFFu);
            *(uint32_t*)(dst + w * 8 + 4) = unpack_e2m1x4_s8_nv(words[w] >> 16);
        }
    }
    __syncthreads();

    const int k_base = warp * 8;
    const int kr = k_base + gid;
    const int km0 = k_base + tid4 * 2;
    const int km1 = km0 + 1;

    #pragma unroll
    for (int ht = 0; ht < 2; ++ht) {
        int hr0 = ht * 16 + gid;
        int hr1 = hr0 + 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int koff = blk * 32 + tid4 * 4;
            uint32_t q2_0 = *(const uint32_t*)(sQ2 + hr0 * STR + koff);
            uint32_t q2_1 = *(const uint32_t*)(sQ2 + hr1 * STR + koff);
            uint32_t q2_2 = *(const uint32_t*)(sQ2 + hr0 * STR + koff + 16);
            uint32_t q2_3 = *(const uint32_t*)(sQ2 + hr1 * STR + koff + 16);
            uint32_t q1_0 = *(const uint32_t*)(sQ1 + hr0 * STR + koff);
            uint32_t q1_1 = *(const uint32_t*)(sQ1 + hr1 * STR + koff);
            uint32_t q1_2 = *(const uint32_t*)(sQ1 + hr0 * STR + koff + 16);
            uint32_t q1_3 = *(const uint32_t*)(sQ1 + hr1 * STR + koff + 16);
            uint32_t q0_0 = *(const uint32_t*)(sQ0 + hr0 * STR + koff);
            uint32_t q0_1 = *(const uint32_t*)(sQ0 + hr1 * STR + koff);
            uint32_t q0_2 = *(const uint32_t*)(sQ0 + hr0 * STR + koff + 16);
            uint32_t q0_3 = *(const uint32_t*)(sQ0 + hr1 * STR + koff + 16);
            bool has_q0 = (__ballot_sync(0xFFFFFFFFu, (q0_0 | q0_1 | q0_2 | q0_3) != 0u) != 0u);

            bool qn0 = ((sQn[hr0 * 8 + blk * 2] | sQn[hr0 * 8 + blk * 2 + 1]) != 0u);
            bool qn1 = ((sQn[hr1 * 8 + blk * 2] | sQn[hr1 * 8 + blk * 2 + 1]) != 0u);
            bool kn0 = ((sKn[km0 * 8 + blk * 2] | sKn[km0 * 8 + blk * 2 + 1]) != 0u);
            bool kn1 = ((sKn[km1 * 8 + blk * 2] | sKn[km1 * 8 + blk * 2 + 1]) != 0u);
            bool nans[4] = {qn0 || kn0, qn0 || kn1, qn1 || kn0, qn1 || kn1};

            if constexpr (!USE_FP4) {
                uint32_t k2_0 = *(const uint32_t*)(sK2 + kr * STR + koff);
                uint32_t k2_1 = *(const uint32_t*)(sK2 + kr * STR + koff + 16);
                uint32_t k1_0 = *(const uint32_t*)(sK1 + kr * STR + koff);
                uint32_t k1_1 = *(const uint32_t*)(sK1 + kr * STR + koff + 16);
                uint32_t k0_0 = *(const uint32_t*)(sK0 + kr * STR + koff);
                uint32_t k0_1 = *(const uint32_t*)(sK0 + kr * STR + koff + 16);
                bool has_k0 = (__ballot_sync(0xFFFFFFFFu, (k0_0 | k0_1) != 0u) != 0u);

                int32_t p22[4], p21[4], p11[4], p20[4] = {0,0,0,0}, p10[4] = {0,0,0,0}, p00[4] = {0,0,0,0};
                mma_s8_nv(p22[0], p22[1], p22[2], p22[3], q2_0, q2_1, q2_2, q2_3, k2_0, k2_1);
                mma_s8_nv(p21[0], p21[1], p21[2], p21[3], q2_0, q2_1, q2_2, q2_3, k1_0, k1_1);
                mma_s8_acc_nv(p21[0], p21[1], p21[2], p21[3], q1_0, q1_1, q1_2, q1_3, k2_0, k2_1);
                mma_s8_nv(p11[0], p11[1], p11[2], p11[3], q1_0, q1_1, q1_2, q1_3, k1_0, k1_1);
                if (__builtin_expect(has_k0, 0)) {
                    mma_s8_acc_nv(p20[0], p20[1], p20[2], p20[3], q2_0, q2_1, q2_2, q2_3, k0_0, k0_1);
                    mma_s8_acc_nv(p10[0], p10[1], p10[2], p10[3], q1_0, q1_1, q1_2, q1_3, k0_0, k0_1);
                }
                if (__builtin_expect(has_q0, 0)) {
                    mma_s8_acc_nv(p20[0], p20[1], p20[2], p20[3], q0_0, q0_1, q0_2, q0_3, k2_0, k2_1);
                    mma_s8_acc_nv(p10[0], p10[1], p10[2], p10[3], q0_0, q0_1, q0_2, q0_3, k1_0, k1_1);
                    if (__builtin_expect(has_k0, 0)) {
                        mma_s8_nv(p00[0], p00[1], p00[2], p00[3], q0_0, q0_1, q0_2, q0_3, k0_0, k0_1);
                    }
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float val = nans[q] ? u32_to_f32(0x7FC00000u)
                        : __ll2float_rn(((int64_t)(p22[q] * 128 + p21[q]) << 15) + (int64_t)(p11[q] * 256 + p20[q] * 2048 + p10[q] * 16 + p00[q]));
                    acc[q] = fadd_rn(acc[q], fmul_rn(val, kInv2p18));
                }
            } else {
                uint32_t k_0 = *(const uint32_t*)(sK2 + kr * STR + koff);
                uint32_t k_1 = *(const uint32_t*)(sK2 + kr * STR + koff + 16);
                int32_t p2[4], p1[4], p0[4] = {0,0,0,0};
                mma_s8_nv(p2[0], p2[1], p2[2], p2[3], q2_0, q2_1, q2_2, q2_3, k_0, k_1);
                mma_s8_nv(p1[0], p1[1], p1[2], p1[3], q1_0, q1_1, q1_2, q1_3, k_0, k_1);
                if (__builtin_expect(has_q0, 0)) {
                    mma_s8_nv(p0[0], p0[1], p0[2], p0[3], q0_0, q0_1, q0_2, q0_3, k_0, k_1);
                }
                float ks0 = fmul_rn(sKs[km0 * 4 + blk], kInv2p10);
                float ks1 = fmul_rn(sKs[km1 * 4 + blk], kInv2p10);
                float kss[4] = {ks0, ks1, ks0, ks1};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float val = nans[q] ? u32_to_f32(0x7FC00000u)
                        : __int2float_rn(p2[q] * 2048 + p1[q] * 16 + p0[q]);
                    acc[q] = fadd_rn(acc[q], fmul_rn(val, kss[q]));
                }
            }
        }
        sDot[km0][hr0] = acc[0];
        sDot[km1][hr0] = acc[1];
        sDot[km0][hr1] = acc[2];
        sDot[km1][hr1] = acc[3];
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
__global__ void __launch_bounds__(128) k_moe_mxfp4_raw_v2_nv(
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
    const int bm_loc = m_tile * BM;
    if (bm_loc >= Me) return;

    constexpr int BN = 64, BK = 128, BKH = 64;
    constexpr int SW_STR = BKH + 16, SA_STR = BK + 16;
    constexpr int WM = BM / 8;
    constexpr int WU4 = (BN * BKH) >> 4;
    constexpr int AU4 = (BM * BK) >> 4;
    constexpr int WLP = (WU4 + 127) / 128;
    constexpr int ALP = (AU4 + 127) / 128;
    constexpr float kInv2p10 = 1.0f / 1024.0f;

    const int bn = blockIdx.y * BN;
    const int nb = K >> 5, Kh = K >> 1;
    const int n_ch = (nb + 3) >> 2;
    const uint8_t* We  = W  + (size_t)e * N * Kh;
    const uint8_t* Wse = Ws + (size_t)e * N * nb;

    extern __shared__ __align__(128) uint8_t smem_moe_v2_nv[];
    uint32_t* sLut = (uint32_t*)smem_moe_v2_nv;
    uint8_t*  sW   = (uint8_t*)(sLut + 256);
    int8_t*   sA2  = (int8_t*)(sW + BN * SW_STR);
    int8_t*   sA1  = sA2 + BM * SA_STR;
    int8_t*   sA0  = sA1 + BM * SA_STR;
    uint8_t*  sAs  = (uint8_t*)(sA0 + BM * SA_STR);
    uint8_t*  sWs  = sAs + BM * 4;
    uint8_t*  sAn  = sWs + BN * 4;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tid4 = lane & 3;
    const int m_valid = min(BM, Me - bm_loc);
    const int wr0 = warp * 16 + gid;

    for (int i = tid; i < 256; i += 128) sLut[i] = e4m3_774_lut_entry((uint32_t)i);
    __syncthreads();

    float acc[WM][4];
    #pragma unroll
    for (int j = 0; j < WM; ++j)
        for (int q = 0; q < 4; ++q) acc[j][q] = 0.0f;

    uint4 pfW[WLP], pfA[ALP];
    auto prefetch = [&](int ch) {
        size_t kb = (size_t)ch * 128, khb = (size_t)ch * 64;
        #pragma unroll
        for (int u = 0; u < WLP; ++u) {
            int i = tid + u * 128;
            if (i < WU4) {
                int r = i >> 2, c16 = (i & 3) << 4;
                bool ok = (bn + r < N) && (khb + c16 < (size_t)Kh);
                pfW[u] = ok ? *(const uint4*)(We + (size_t)(bn + r) * Kh + khb + c16) : make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int u = 0; u < ALP; ++u) {
            int i = tid + u * 128;
            if (i < AU4) {
                int r = i >> 3, c16 = (i & 7) << 4;
                bool ok = (r < m_valid) && (kb + c16 < (size_t)K);
                pfA[u] = ok ? *(const uint4*)(A_raw + (size_t)(ts + bm_loc + r) * K + kb + c16) : make_uint4(0, 0, 0, 0);
            }
        }
    };

    auto commit = [&](int ch) {
        int bc = min(4, nb - ch * 4);
        #pragma unroll
        for (int u = 0; u < WLP; ++u) {
            int i = tid + u * 128;
            if (i < WU4) *(uint4*)(sW + (i >> 2) * SW_STR + ((i & 3) << 4)) = pfW[u];
        }
        #pragma unroll
        for (int u = 0; u < ALP; ++u) {
            int i = tid + u * 128;
            if (i < AU4) {
                int r = i >> 3, c_idx = i & 7, c16 = c_idx << 4;
                if (r >= m_valid) continue;
                uint4 raw = pfA[u];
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
        for (int r = tid; r < BM; r += 128)
            for (int b = 0; b < 4; ++b)
                sAs[r * 4 + b] = (r < m_valid && b < bc) ? As[(size_t)(ts + bm_loc + r) * nb + ch * 4 + b] : 127u;
        for (int r = tid; r < BN; r += 128)
            for (int b = 0; b < 4; ++b)
                sWs[r * 4 + b] = (bn + r < N && b < bc) ? Wse[(size_t)(bn + r) * nb + ch * 4 + b] : 127u;
    };

    if (n_ch > 0) { prefetch(0); commit(0); __syncthreads(); }

    for (int ch = 0; ch < n_ch; ++ch) {
        if (ch + 1 < n_ch) prefetch(ch + 1);
        int bc = min(4, nb - ch * 4);
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            if (sub >= bc) break;
            int woff = sub * 16 + tid4 * 2;
            uint32_t w0 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW + wr0 * SW_STR + woff));
            uint32_t w1 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW + (wr0 + 8) * SW_STR + woff));
            uint32_t w2 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW + wr0 * SW_STR + woff + 8));
            uint32_t w3 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW + (wr0 + 8) * SW_STR + woff + 8));

            uint8_t ws0_b = sWs[wr0 * 4 + sub], ws1_b = sWs[(wr0 + 8) * 4 + sub];
            float sb0 = decode_ue8m0(ws0_b), sb1 = decode_ue8m0(ws1_b);
            bool wn0 = (ws0_b == 255u), wn1 = (ws1_b == 255u);

            int aoff = sub * 32 + tid4 * 4;
            #pragma unroll
            for (int j = 0; j < WM; ++j) {
                if (j * 8 >= m_valid) break;
                int mr = j * 8 + gid;
                uint32_t x2_0 = *(const uint32_t*)(sA2 + mr * SA_STR + aoff);
                uint32_t x2_1 = *(const uint32_t*)(sA2 + mr * SA_STR + aoff + 16);
                uint32_t x1_0 = *(const uint32_t*)(sA1 + mr * SA_STR + aoff);
                uint32_t x1_1 = *(const uint32_t*)(sA1 + mr * SA_STR + aoff + 16);
                uint32_t x0_0 = *(const uint32_t*)(sA0 + mr * SA_STR + aoff);
                uint32_t x0_1 = *(const uint32_t*)(sA0 + mr * SA_STR + aoff + 16);

                bool has_a0 = (__ballot_sync(0xFFFFFFFFu, (x0_0 | x0_1) != 0u) != 0u);
                int32_t p2[4], p1[4], p0[4] = {0, 0, 0, 0};
                mma_s8_nv(p2[0], p2[1], p2[2], p2[3], w0, w1, w2, w3, x2_0, x2_1);
                mma_s8_nv(p1[0], p1[1], p1[2], p1[3], w0, w1, w2, w3, x1_0, x1_1);
                if (__builtin_expect(has_a0, 0)) {
                    mma_s8_nv(p0[0], p0[1], p0[2], p0[3], w0, w1, w2, w3, x0_0, x0_1);
                }

                int r0 = j * 8 + tid4 * 2;
                uint8_t as0_b = sAs[r0 * 4 + sub], as1_b = sAs[(r0 + 1) * 4 + sub];
                float sa0 = fmul_rn(decode_ue8m0(as0_b), kInv2p10);
                float sa1 = fmul_rn(decode_ue8m0(as1_b), kInv2p10);
                bool an0 = (as0_b == 255u) || ((sAn[r0 * 8 + sub * 2] | sAn[r0 * 8 + sub * 2 + 1]) != 0u);
                bool an1 = (as1_b == 255u) || ((sAn[(r0 + 1) * 8 + sub * 2] | sAn[(r0 + 1) * 8 + sub * 2 + 1]) != 0u);

                float v0 = (an0 || wn0) ? u32_to_f32(0x7FC00000u) : __int2float_rn(p2[0] * 2048 + p1[0] * 16 + p0[0]);
                float v1 = (an1 || wn0) ? u32_to_f32(0x7FC00000u) : __int2float_rn(p2[1] * 2048 + p1[1] * 16 + p0[1]);
                float v2 = (an0 || wn1) ? u32_to_f32(0x7FC00000u) : __int2float_rn(p2[2] * 2048 + p1[2] * 16 + p0[2]);
                float v3 = (an1 || wn1) ? u32_to_f32(0x7FC00000u) : __int2float_rn(p2[3] * 2048 + p1[3] * 16 + p0[3]);

                acc[j][0] = fadd_rn(acc[j][0], fmul_rn(fmul_rn(v0, sa0), sb0));
                acc[j][1] = fadd_rn(acc[j][1], fmul_rn(fmul_rn(v1, sa1), sb0));
                acc[j][2] = fadd_rn(acc[j][2], fmul_rn(fmul_rn(v2, sa0), sb1));
                acc[j][3] = fadd_rn(acc[j][3], fmul_rn(fmul_rn(v3, sa1), sb1));
            }
        }
        if (ch + 1 < n_ch) { __syncthreads(); commit(ch + 1); __syncthreads(); }
    }

    int c0 = bn + wr0, c1 = c0 + 8;
    #pragma unroll
    for (int j = 0; j < WM; ++j) {
        int r0 = bm_loc + j * 8 + tid4 * 2;
        if (c0 < N && r0 < Me)     D[(size_t)(ts + r0) * N + c0]     = f32_to_bf16_rn(acc[j][0]);
        if (c0 < N && r0 + 1 < Me) D[(size_t)(ts + r0 + 1) * N + c0] = f32_to_bf16_rn(acc[j][1]);
        if (c1 < N && r0 < Me)     D[(size_t)(ts + r0) * N + c1]     = f32_to_bf16_rn(acc[j][2]);
        if (c1 < N && r0 + 1 < Me) D[(size_t)(ts + r0 + 1) * N + c1] = f32_to_bf16_rn(acc[j][3]);
    }
}

void launch_dense_raw_e4m3_774(
    const uint8_t* A_raw, const uint8_t* As,
    const uint8_t* B_raw, const uint8_t* Bs,
    uint16_t* D_out, float* ws_buf,
    int G, int M, int N, int K, int w_scale_rows, XV_STREAM stream)
{
    int S = canonical_split_k(N, K);
    auto smem_sz = [](int BN, int BM) -> size_t {
        return 1024 + (size_t)3 * (BN + BM) * 144 + (BM + BN) * 12;
    };
    const bool batched = (G > 1);
    if (M <= 16) {
        constexpr int BN = 64, BM = 16, W = 4;
        size_t sm = smem_sz(BN, BM);
        if (S > 1) {
            if (batched) {
                ensure_smem_nv(k_dense_raw_e4m3_774_nv<BN, BM, W, true, true>, sm);
                k_dense_raw_e4m3_774_nv<BN, BM, W, true, true><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, G*S), W*32, sm, stream>>>(
                    A_raw, As, B_raw, Bs, ws_buf, G, M, N, K, S, w_scale_rows);
                size_t tot = (size_t)G * M * N;
                k_reduce_split_k_grouped_bf16<<<(unsigned)((tot+255)/256), 256, 0, stream>>>(ws_buf, D_out, G, M, N, S);
            } else {
                ensure_smem_nv(k_dense_raw_e4m3_774_nv<BN, BM, W, true, false>, sm);
                k_dense_raw_e4m3_774_nv<BN, BM, W, true, false><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, S), W*32, sm, stream>>>(
                    A_raw, As, B_raw, Bs, ws_buf, 1, M, N, K, S, w_scale_rows);
                size_t mn = (size_t)M * N;
                k_reduce_split_k_bf16<<<(unsigned)((mn+255)/256), 256, 0, stream>>>(ws_buf, D_out, mn, S);
            }
        } else {
            if (batched) {
                ensure_smem_nv(k_dense_raw_e4m3_774_nv<BN, BM, W, false, true>, sm);
                k_dense_raw_e4m3_774_nv<BN, BM, W, false, true><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, G), W*32, sm, stream>>>(
                    A_raw, As, B_raw, Bs, D_out, G, M, N, K, S, w_scale_rows);
            } else {
                ensure_smem_nv(k_dense_raw_e4m3_774_nv<BN, BM, W, false, false>, sm);
                k_dense_raw_e4m3_774_nv<BN, BM, W, false, false><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, 1), W*32, sm, stream>>>(
                    A_raw, As, B_raw, Bs, D_out, 1, M, N, K, S, w_scale_rows);
            }
        }
    } else if (M <= 64) {
        constexpr int BN = 64, BM = 32, W = 4;
        size_t sm = smem_sz(BN, BM);
        if (S > 1) {
            if (batched) {
                ensure_smem_nv(k_dense_raw_e4m3_774_nv<BN, BM, W, true, true>, sm);
                k_dense_raw_e4m3_774_nv<BN, BM, W, true, true><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, G*S), W*32, sm, stream>>>(
                    A_raw, As, B_raw, Bs, ws_buf, G, M, N, K, S, w_scale_rows);
                size_t tot = (size_t)G * M * N;
                k_reduce_split_k_grouped_bf16<<<(unsigned)((tot+255)/256), 256, 0, stream>>>(ws_buf, D_out, G, M, N, S);
            } else {
                ensure_smem_nv(k_dense_raw_e4m3_774_nv<BN, BM, W, true, false>, sm);
                k_dense_raw_e4m3_774_nv<BN, BM, W, true, false><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, S), W*32, sm, stream>>>(
                    A_raw, As, B_raw, Bs, ws_buf, 1, M, N, K, S, w_scale_rows);
                size_t mn = (size_t)M * N;
                k_reduce_split_k_bf16<<<(unsigned)((mn+255)/256), 256, 0, stream>>>(ws_buf, D_out, mn, S);
            }
        } else {
            if (batched) {
                ensure_smem_nv(k_dense_raw_e4m3_774_nv<BN, BM, W, false, true>, sm);
                k_dense_raw_e4m3_774_nv<BN, BM, W, false, true><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, G), W*32, sm, stream>>>(
                    A_raw, As, B_raw, Bs, D_out, G, M, N, K, S, w_scale_rows);
            } else {
                ensure_smem_nv(k_dense_raw_e4m3_774_nv<BN, BM, W, false, false>, sm);
                k_dense_raw_e4m3_774_nv<BN, BM, W, false, false><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, 1), W*32, sm, stream>>>(
                    A_raw, As, B_raw, Bs, D_out, 1, M, N, K, S, w_scale_rows);
            }
        }
    } else {
        constexpr int BN = 128, BM = 32, W = 8;
        size_t sm = smem_sz(BN, BM);
        if (batched) {
            ensure_smem_nv(k_dense_raw_e4m3_774_nv<BN, BM, W, false, true>, sm);
            k_dense_raw_e4m3_774_nv<BN, BM, W, false, true><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, G), W*32, sm, stream>>>(
                A_raw, As, B_raw, Bs, D_out, G, M, N, K, S, w_scale_rows);
        } else {
            ensure_smem_nv(k_dense_raw_e4m3_774_nv<BN, BM, W, false, false>, sm);
            k_dense_raw_e4m3_774_nv<BN, BM, W, false, false><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, 1), W*32, sm, stream>>>(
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
        k_indexer_score_mma_nv<true><<<grid, 128, 0, stream>>>(
            q_fp8, w_f32, k_cache, block_table, token_to_req, positions, sortable_scores,
            M, max_keys, topk, compress_ratio, max_blocks, cache_stride, cache_block_size);
    } else {
        k_indexer_score_mma_nv<false><<<grid, 128, 0, stream>>>(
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
    auto sm_sz = [](int BM) -> size_t {
        return 1024 + 64 * 80 + 3 * BM * 144 + BM * 4 + 64 * 4 + BM * 8;
    };
    if (T_max <= 512) {
        constexpr int BM = 8;
        int max_tiles = T_max / BM + E;
        k_moe_build_worklist<<<1, 32, 0, stream>>>(offsets, worklist, tile_cnt, E, BM, max_tiles);
        dim3 grid(max_tiles, (N + 63) / 64, 1);
        k_moe_mxfp4_raw_v2_nv<BM><<<grid, 128, sm_sz(BM), stream>>>(
            A_raw, As, W, Ws, offsets, worklist, tile_cnt, D_out, N, K);
    } else {
        constexpr int BM = 32;
        int max_tiles = T_max / BM + E;
        k_moe_build_worklist<<<1, 32, 0, stream>>>(offsets, worklist, tile_cnt, E, BM, max_tiles);
        dim3 grid(max_tiles, (N + 63) / 64, 1);
        k_moe_mxfp4_raw_v2_nv<BM><<<grid, 128, sm_sz(BM), stream>>>(
            A_raw, As, W, Ws, offsets, worklist, tile_cnt, D_out, N, K);
    }
}

} // namespace xvendor
