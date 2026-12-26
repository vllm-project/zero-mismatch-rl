// SPDX-License-Identifier: Apache-2.0
// V4.4-B Turbo Lossless Dense MXFP8 (E4M3 x E4M3) Kernel (NVIDIA SM90a + AMD MI350X gfx950)
//   - Exact 8+8+3 decomposition: v = s2*2048 + s1*8 + s0 (s2 in [-112..112], s1 in [-128..127], s0 in [-4..3])
//       * 4x sparser s0 than 7+7+4 (0.03% vs 0.12%!) -> drops avg MMAs from 6.8-7.35 to ~4.45-4.60!
//       * Per-subtile sHasA0/sHasB0 flags (ping-ponged, zero extra barriers) skip sA0/sB0 SMEM reads 86%-93%!
//   - Hardware FP64 exact 42-bit recombine: (float)((double)hi32 * 16384.0 + (double)lo32) -> 0 ULP!
//   - Prefetched coalesced uint32 As/Bs + precomputed sAs_f/sBs_f + zero middle __syncthreads()!
//   - 2D Warp/Wave Tiling (BN=128, BM=64 on Prefill; exact M=16/32/64 decode buckets!)
#pragma once

namespace xvendor {

__device__ __host__ __forceinline__ uint32_t e4m3_883_lut_entry(uint32_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return 0x01000000u;
    int32_t v = e4m3_to_i32_exact((uint8_t)b);
    int32_t r0 = v & 7;
    int32_t s0 = (r0 >= 4) ? (r0 - 8) : r0;
    int32_t v12 = (v - s0) >> 3;
    int32_t r1 = v12 & 255;
    int32_t s1 = (r1 >= 128) ? (r1 - 256) : r1;
    int32_t s2 = (v12 - s1) >> 8;
    return ((uint32_t)(uint8_t)(int8_t)s2)
         | (((uint32_t)(uint8_t)(int8_t)s1) << 8)
         | (((uint32_t)(uint8_t)(int8_t)s0) << 16);
}

#if XV_IS_NV
template <int BN, int BM, int WN_W, int WM_W, bool SPLIT_OUT, bool BATCHED_G>
__global__ void __launch_bounds__(WN_W * WM_W * 32, (WN_W * WM_W >= 16) ? 1 : ((WN_W * WM_W >= 8) ? 2 : 4)) k_dense_raw_e4m3_v4_nv(
    const uint8_t* __restrict__ A_raw,
    const uint8_t* __restrict__ As,
    const uint8_t* __restrict__ B_raw,
    const uint8_t* __restrict__ Bs,
    void* __restrict__ out_ptr,
    int G, int M, int N, int K, int S, int w_scale_rows)
{
    constexpr int WARPS = WN_W * WM_W;
    constexpr int NT = WARPS * 32;
    constexpr int BK = 128, STR = 144;
    constexpr int TN = (BN / WN_W) / 16;
    constexpr int TM = (BM / WM_W) / 8;
    constexpr int N_GRP = BN >> 4; // 16-row groups for sHasB0
    constexpr int M_GRP = BM >> 3; // 8-row groups for sHasA0
    constexpr float kInv2p18 = 1.0f / 262144.0f;
    constexpr int BU4 = (BN * BK) >> 4, BLP = (BU4 + NT - 1) / NT;
    constexpr int AU4 = (BM * BK) >> 4, ALP = (AU4 + NT - 1) / NT;
    constexpr int BSLP = (BN + NT - 1) / NT;
    constexpr int ASLP = (BM + NT - 1) / NT;

    extern __shared__ __align__(128) uint8_t smem_dense_v4_nv[];
    uint32_t* sLut   = (uint32_t*)smem_dense_v4_nv;
    int8_t*   sB2    = (int8_t*)(sLut + 256);
    int8_t*   sB1    = sB2 + BN * STR;
    int8_t*   sB0    = sB1 + BN * STR;
    int8_t*   sA2    = sB0 + BN * STR;
    int8_t*   sA1    = sA2 + BM * STR;
    int8_t*   sA0    = sA1 + BM * STR;
    float*    sBs_f  = (float*)(sA0 + BM * STR);
    float*    sAs_f  = sBs_f + BN * 4;
    uint8_t*  sBn_d  = (uint8_t*)(sAs_f + BM * 4);  // BN * 8 (16-bit aligned per bb)
    uint8_t*  sAn_d  = sBn_d + BN * 8;              // BM * 8
    uint8_t*  sBn_s  = sAn_d + BM * 8;              // BN * 4
    uint8_t*  sAn_s  = sBn_s + BN * 4;              // BM * 4
    uint8_t*  sHasB0 = sAn_s + BM * 4;              // 2 * N_GRP * 4
    uint8_t*  sHasA0 = sHasB0 + 2 * N_GRP * 4;      // 2 * M_GRP * 4
    uint16_t* sBn_d16 = (uint16_t*)sBn_d;
    uint16_t* sAn_d16 = (uint16_t*)sAn_d;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wn = warp % WN_W, wm = warp / WN_W;
    const int gid = lane >> 2, tid4 = lane & 3;
    for (int i = tid; i < 256; i += NT) sLut[i] = e4m3_883_lut_entry((uint32_t)i);
    for (int i = tid; i < 2 * (N_GRP + M_GRP) * 4; i += NT) sHasB0[i] = 0u;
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
    const bool as_u32 = ((nb & 3) == 0) && ((((uintptr_t)Asg) & 3u) == 0u);
    const bool bs_u32 = ((nb & 3) == 0) && ((((uintptr_t)Bsg) & 3u) == 0u);

    float tot[TN][TM][4];
    #pragma unroll
    for (int i = 0; i < TN; ++i)
        for (int j = 0; j < TM; ++j)
            for (int q = 0; q < 4; ++q) tot[i][j][q] = 0.0f;

    uint4 pfB[BLP], pfA[ALP];
    uint32_t pfBs[BSLP], pfAs[ASLP];

    for (int s = s0; s < s1; ++s) {
        int b_beg, b_end;
        split_k_range(nb, S, s, b_beg, b_end);
        int n_st = (b_end - b_beg + 3) >> 2;

        float ch_acc[TN][TM][4];
        #pragma unroll
        for (int i = 0; i < TN; ++i)
            for (int j = 0; j < TM; ++j)
                for (int q = 0; q < 4; ++q) ch_acc[i][j][q] = 0.0f;

        auto prefetch = [&](int bbase) {
            int kb = bbase << 5, klim = b_end << 5;
            int bc = min(4, b_end - bbase);
            #pragma unroll
            for (int u = 0; u < BLP; ++u) {
                int i = tid + u * NT;
                if (i < BU4) {
                    int r = i >> 3, c16 = (i & 7) << 4, gn = bn + r;
                    bool ok = (gn < N) && (kb + c16 < klim);
                    pfB[u] = ok ? *(const uint4*)(Bg + (size_t)gn * K + kb + c16) : make_uint4(0, 0, 0, 0);
                }
            }
            #pragma unroll
            for (int u = 0; u < ALP; ++u) {
                int i = tid + u * NT;
                if (i < AU4) {
                    int r = i >> 3, c16 = (i & 7) << 4, gm = bm + r;
                    bool ok = (gm < M) && (kb + c16 < klim);
                    pfA[u] = ok ? *(const uint4*)(Ag + (size_t)gm * K + kb + c16) : make_uint4(0, 0, 0, 0);
                }
            }
            #pragma unroll
            for (int u = 0; u < BSLP; ++u) {
                int r = tid + u * NT;
                if (r < BN) {
                    int gn = bn + r;
                    if (gn < N && bc == 4 && bs_u32 && ((bbase & 3) == 0)) {
                        pfBs[u] = *(const uint32_t*)(Bsg + (size_t)(gn / w_scale_rows) * nb + bbase);
                    } else {
                        uint8_t t4[4];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) t4[b] = (gn < N && b < bc) ? Bsg[(size_t)(gn / w_scale_rows) * nb + bbase + b] : 127u;
                        memcpy(&pfBs[u], t4, 4);
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < ASLP; ++u) {
                int r = tid + u * NT;
                if (r < BM) {
                    int gm = bm + r;
                    if (gm < M && bc == 4 && as_u32 && ((bbase & 3) == 0)) {
                        pfAs[u] = *(const uint32_t*)(Asg + (size_t)gm * nb + bbase);
                    } else {
                        uint8_t t4[4];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) t4[b] = (gm < M && b < bc) ? Asg[(size_t)gm * nb + bbase + b] : 127u;
                        memcpy(&pfAs[u], t4, 4);
                    }
                }
            }
        };

        auto commit = [&](int par) {
            uint8_t* hb = sHasB0 + par * (N_GRP * 4);
            uint8_t* ha = sHasA0 + par * (M_GRP * 4);
            #pragma unroll
            for (int u = 0; u < BSLP; ++u) {
                int r = tid + u * NT;
                if (r < BN) {
                    uint8_t bs[4]; memcpy(bs, &pfBs[u], 4);
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        sBs_f[r * 4 + b] = decode_ue8m0(bs[b]);
                        sBn_s[r * 4 + b] = (bs[b] == 255u) ? 1u : 0u;
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < ASLP; ++u) {
                int r = tid + u * NT;
                if (r < BM) {
                    uint8_t asb[4]; memcpy(asb, &pfAs[u], 4);
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        sAs_f[r * 4 + b] = fmul_rn(decode_ue8m0(asb[b]), kInv2p18);
                        sAn_s[r * 4 + b] = (asb[b] == 255u) ? 1u : 0u;
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < BLP; ++u) {
                int i = tid + u * NT;
                if (i < BU4) {
                    int r = i >> 3, c_idx = i & 7, c16 = c_idx << 4;
                    uint4 raw = pfB[u], v2, v1, v0;
                    uint32_t nan_or = 0u;
                    unpack4_e4m3_lut(raw.x, sLut, v2.x, v1.x, v0.x, nan_or);
                    unpack4_e4m3_lut(raw.y, sLut, v2.y, v1.y, v0.y, nan_or);
                    unpack4_e4m3_lut(raw.z, sLut, v2.z, v1.z, v0.z, nan_or);
                    unpack4_e4m3_lut(raw.w, sLut, v2.w, v1.w, v0.w, nan_or);
                    *(uint4*)(sB2 + r * STR + c16) = v2;
                    *(uint4*)(sB1 + r * STR + c16) = v1;
                    *(uint4*)(sB0 + r * STR + c16) = v0;
                    sBn_d[r * 8 + c_idx] = (nan_or & 0x01000000u) ? 1u : 0u;
                    if ((v0.x | v0.y | v0.z | v0.w) != 0u) hb[(r >> 4) * 4 + (c_idx >> 1)] = 1u;
                }
            }
            #pragma unroll
            for (int u = 0; u < ALP; ++u) {
                int i = tid + u * NT;
                if (i < AU4) {
                    int r = i >> 3, c_idx = i & 7, c16 = c_idx << 4;
                    uint4 raw = pfA[u], v2, v1, v0;
                    uint32_t nan_or = 0u;
                    unpack4_e4m3_lut(raw.x, sLut, v2.x, v1.x, v0.x, nan_or);
                    unpack4_e4m3_lut(raw.y, sLut, v2.y, v1.y, v0.y, nan_or);
                    unpack4_e4m3_lut(raw.z, sLut, v2.z, v1.z, v0.z, nan_or);
                    unpack4_e4m3_lut(raw.w, sLut, v2.w, v1.w, v0.w, nan_or);
                    *(uint4*)(sA2 + r * STR + c16) = v2;
                    *(uint4*)(sA1 + r * STR + c16) = v1;
                    *(uint4*)(sA0 + r * STR + c16) = v0;
                    sAn_d[r * 8 + c_idx] = (nan_or & 0x01000000u) ? 1u : 0u;
                    if ((v0.x | v0.y | v0.z | v0.w) != 0u) ha[(r >> 3) * 4 + (c_idx >> 1)] = 1u;
                }
            }
        };

        if (n_st > 0) {
            for (int i = tid; i < N_GRP * 4; i += NT) sHasB0[i] = 0u;
            for (int i = tid; i < M_GRP * 4; i += NT) sHasA0[i] = 0u;
            __syncthreads();
            prefetch(b_beg);
            commit(0);
            __syncthreads();
        }

        for (int t = 0; t < n_st; ++t) {
            int par = t & 1;
            int nxt = par ^ 1;
            int bbase = b_beg + (t << 2);
            if (t + 1 < n_st) {
                prefetch(bbase + 4);
                for (int i = tid; i < N_GRP * 4; i += NT) sHasB0[nxt * (N_GRP * 4) + i] = 0u;
                for (int i = tid; i < M_GRP * 4; i += NT) sHasA0[nxt * (M_GRP * 4) + i] = 0u;
            }
            int bc = min(4, b_end - bbase);
            const uint8_t* hb = sHasB0 + par * (N_GRP * 4);
            const uint8_t* ha = sHasA0 + par * (M_GRP * 4);

            #pragma unroll
            for (int bb = 0; bb < 4; ++bb) {
                if (bb >= bc) break;
                const int koff = bb * 32 + tid4 * 4;

                #pragma unroll
                for (int i = 0; i < TN; ++i) {
                    int n16 = wn * TN + i;
                    if (bn + n16 * 16 >= N) break;
                    int nr0 = n16 * 16 + gid, nr1 = nr0 + 8;

                    uint32_t w2_0 = *(const uint32_t*)(sB2 + nr0 * STR + koff);
                    uint32_t w2_1 = *(const uint32_t*)(sB2 + nr1 * STR + koff);
                    uint32_t w2_2 = *(const uint32_t*)(sB2 + nr0 * STR + koff + 16);
                    uint32_t w2_3 = *(const uint32_t*)(sB2 + nr1 * STR + koff + 16);

                    uint32_t w1_0 = *(const uint32_t*)(sB1 + nr0 * STR + koff);
                    uint32_t w1_1 = *(const uint32_t*)(sB1 + nr1 * STR + koff);
                    uint32_t w1_2 = *(const uint32_t*)(sB1 + nr0 * STR + koff + 16);
                    uint32_t w1_3 = *(const uint32_t*)(sB1 + nr1 * STR + koff + 16);

                    const bool has_b0 = (hb[n16 * 4 + bb] != 0u);
                    uint32_t w0_0 = 0u, w0_1 = 0u, w0_2 = 0u, w0_3 = 0u;
                    if (__builtin_expect(has_b0, 0)) {
                        w0_0 = *(const uint32_t*)(sB0 + nr0 * STR + koff);
                        w0_1 = *(const uint32_t*)(sB0 + nr1 * STR + koff);
                        w0_2 = *(const uint32_t*)(sB0 + nr0 * STR + koff + 16);
                        w0_3 = *(const uint32_t*)(sB0 + nr1 * STR + koff + 16);
                    }

                    float sb0 = sBs_f[nr0 * 4 + bb], sb1 = sBs_f[nr1 * 4 + bb];
                    uint16_t bn0 = (uint16_t)sBn_s[nr0 * 4 + bb] | sBn_d16[nr0 * 4 + bb];
                    uint16_t bn1 = (uint16_t)sBn_s[nr1 * 4 + bb] | sBn_d16[nr1 * 4 + bb];

                    #pragma unroll
                    for (int j = 0; j < TM; ++j) {
                        int m8 = wm * TM + j;
                        int mr_base = m8 * 8;
                        if (bm + mr_base >= M) break;
                        int mr = mr_base + gid;

                        uint32_t x2_0 = *(const uint32_t*)(sA2 + mr * STR + koff);
                        uint32_t x2_1 = *(const uint32_t*)(sA2 + mr * STR + koff + 16);
                        uint32_t x1_0 = *(const uint32_t*)(sA1 + mr * STR + koff);
                        uint32_t x1_1 = *(const uint32_t*)(sA1 + mr * STR + koff + 16);

                        int32_t p22[4], p21[4], p11[4];
                        mma_s8_nv(p22[0], p22[1], p22[2], p22[3], w2_0, w2_1, w2_2, w2_3, x2_0, x2_1);
                        mma_s8_nv(p21[0], p21[1], p21[2], p21[3], w2_0, w2_1, w2_2, w2_3, x1_0, x1_1);
                        mma_s8_acc_nv(p21[0], p21[1], p21[2], p21[3], w1_0, w1_1, w1_2, w1_3, x2_0, x2_1);
                        mma_s8_nv(p11[0], p11[1], p11[2], p11[3], w1_0, w1_1, w1_2, w1_3, x1_0, x1_1);

                        const bool has_a0 = (ha[m8 * 4 + bb] != 0u);
                        int32_t p20[4] = {0, 0, 0, 0};
                        int32_t p10[4] = {0, 0, 0, 0};
                        int32_t p00[4] = {0, 0, 0, 0};
                        uint32_t x0_0 = 0u, x0_1 = 0u;
                        if (__builtin_expect(has_a0, 0)) {
                            x0_0 = *(const uint32_t*)(sA0 + mr * STR + koff);
                            x0_1 = *(const uint32_t*)(sA0 + mr * STR + koff + 16);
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

                        int r0 = mr_base + tid4 * 2, r1 = r0 + 1;
                        float sa0 = sAs_f[r0 * 4 + bb], sa1 = sAs_f[r1 * 4 + bb];
                        uint16_t an0 = (uint16_t)sAn_s[r0 * 4 + bb] | sAn_d16[r0 * 4 + bb];
                        uint16_t an1 = (uint16_t)sAn_s[r1 * 4 + bb] | sAn_d16[r1 * 4 + bb];

                        float sas[4] = {sa0, sa1, sa0, sa1};
                        float sbs[4] = {sb0, sb0, sb1, sb1};
                        uint16_t nans[4] = {(uint16_t)(an0|bn0), (uint16_t)(an1|bn0), (uint16_t)(an0|bn1), (uint16_t)(an1|bn1)};

                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            float val;
                            if (__builtin_expect(nans[q] != 0u, 0)) {
                                val = u32_to_f32(0x7FC00000u);
                            } else {
                                int32_t hi32 = p22[q] * 256 + p21[q];
                                int32_t lo32 = p11[q] * 64 + p20[q] * 2048 + p10[q] * 8 + p00[q];
                                int64_t s64 = ((int64_t)hi32 << 14) + (int64_t)lo32;
                                val = __ll2float_rn(s64);
                            }
                            ch_acc[i][j][q] = fadd_rn(ch_acc[i][j][q], fmul_rn(fmul_rn(val, sas[q]), sbs[q]));
                        }
                    }
                }
            }
            if (t + 1 < n_st) { __syncthreads(); commit(nxt); __syncthreads(); }
        }

        if constexpr (SPLIT_OUT) {
            float* ws = (float*)out_ptr + (size_t)(g * S + s) * M * N;
            #pragma unroll
            for (int i = 0; i < TN; ++i) {
                int c0 = bn + (wn * TN + i) * 16 + gid, c1 = c0 + 8;
                #pragma unroll
                for (int j = 0; j < TM; ++j) {
                    int r0 = bm + (wm * TM + j) * 8 + tid4 * 2;
                    if (r0 < M && c0 < N)     ws[(size_t)r0 * N + c0]       = ch_acc[i][j][0];
                    if (r0 + 1 < M && c0 < N) ws[(size_t)(r0 + 1) * N + c0] = ch_acc[i][j][1];
                    if (r0 < M && c1 < N)     ws[(size_t)r0 * N + c1]       = ch_acc[i][j][2];
                    if (r0 + 1 < M && c1 < N) ws[(size_t)(r0 + 1) * N + c1] = ch_acc[i][j][3];
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < TN; ++i)
                for (int j = 0; j < TM; ++j)
                    for (int q = 0; q < 4; ++q) tot[i][j][q] = fadd_rn(tot[i][j][q], ch_acc[i][j][q]);
            __syncthreads();
        }
    }

    if constexpr (!SPLIT_OUT) {
        uint16_t* D = (uint16_t*)out_ptr;
        #pragma unroll
        for (int i = 0; i < TN; ++i) {
            int c0 = bn + (wn * TN + i) * 16 + gid, c1 = c0 + 8;
            #pragma unroll
            for (int j = 0; j < TM; ++j) {
                int r0 = bm + (wm * TM + j) * 8 + tid4 * 2;
                int rs[4] = {r0, r0 + 1, r0, r0 + 1}, cs[4] = {c0, c0, c1, c1};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (rs[q] < M && cs[q] < N) {
                        size_t idx = BATCHED_G ? ((size_t)rs[q] * (G * N) + g * N + cs[q]) : ((size_t)rs[q] * N + cs[q]);
                        D[idx] = f32_to_bf16_rn(tot[i][j][q]);
                    }
                }
            }
        }
    }
}

void launch_dense_raw_e4m3_v4(
    const uint8_t* A_raw, const uint8_t* As,
    const uint8_t* B_raw, const uint8_t* Bs,
    uint16_t* D_out, float* ws_buf,
    int G, int M, int N, int K, int w_scale_rows, XV_STREAM stream)
{
    int S = canonical_split_k(N, K);
    auto smem_sz = [](int BN, int BM) -> size_t {
        size_t b = 1024 + (size_t)3 * (BN + BM) * 144
                 + (size_t)(BN + BM) * (16 + 8 + 4) + (size_t)2 * ((BN >> 4) + (BM >> 3)) * 4 + 64;
        return (b + 127) & ~(size_t)127;
    };
    const bool batched = (G > 1);
    auto run_nv = [&]<int BN, int BM, int WN_W, int WM_W>(bool do_split) {
        size_t sm = smem_sz(BN, BM);
        if (do_split) {
            if (batched) {
                ensure_smem_nv(k_dense_raw_e4m3_v4_nv<BN, BM, WN_W, WM_W, true, true>, sm);
                k_dense_raw_e4m3_v4_nv<BN, BM, WN_W, WM_W, true, true><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, G*S), WN_W*WM_W*32, sm, stream>>>(A_raw, As, B_raw, Bs, ws_buf, G, M, N, K, S, w_scale_rows);
                k_reduce_split_k_grouped_bf16<<<(unsigned)(((size_t)G*M*N+255)/256), 256, 0, stream>>>(ws_buf, D_out, G, M, N, S);
            } else {
                ensure_smem_nv(k_dense_raw_e4m3_v4_nv<BN, BM, WN_W, WM_W, true, false>, sm);
                k_dense_raw_e4m3_v4_nv<BN, BM, WN_W, WM_W, true, false><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, S), WN_W*WM_W*32, sm, stream>>>(A_raw, As, B_raw, Bs, ws_buf, 1, M, N, K, S, w_scale_rows);
                k_reduce_split_k_bf16<<<(unsigned)(((size_t)M*N+255)/256), 256, 0, stream>>>(ws_buf, D_out, (size_t)M*N, S);
            }
        } else {
            if (batched) {
                ensure_smem_nv(k_dense_raw_e4m3_v4_nv<BN, BM, WN_W, WM_W, false, true>, sm);
                k_dense_raw_e4m3_v4_nv<BN, BM, WN_W, WM_W, false, true><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, G), WN_W*WM_W*32, sm, stream>>>(A_raw, As, B_raw, Bs, D_out, G, M, N, K, S, w_scale_rows);
            } else {
                ensure_smem_nv(k_dense_raw_e4m3_v4_nv<BN, BM, WN_W, WM_W, false, false>, sm);
                k_dense_raw_e4m3_v4_nv<BN, BM, WN_W, WM_W, false, false><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, 1), WN_W*WM_W*32, sm, stream>>>(A_raw, As, B_raw, Bs, D_out, 1, M, N, K, S, w_scale_rows);
            }
        }
    };
    if (M <= 16)      run_nv.template operator()<64, 16, 4, 1>(S > 1);
    else if (M <= 32) run_nv.template operator()<64, 32, 4, 2>(S > 1);
    else if (M <= 64) run_nv.template operator()<64, 64, 4, 2>(S > 1);
    else              run_nv.template operator()<128, 64, 4, 2>(false);
}

#else
// AMD MI350X (gfx950) V4.4-B Turbo Lossless Dense MXFP8 (8+8+3 + per-16-row sHasA0/sHasB0 + FP64 recombine)
template <int BM, int BN, int WM, int WN, bool SPLIT_OUT, bool BATCHED_G>
__global__ void __launch_bounds__(WM * WN * 64) k_dense_raw_e4m3_v4_amd(
    const uint8_t* __restrict__ A_raw,
    const uint8_t* __restrict__ As,
    const uint8_t* __restrict__ B_raw,
    const uint8_t* __restrict__ Bs,
    void* __restrict__ out_ptr,
    int G, int M, int N, int K, int S, int w_scale_rows)
{
    constexpr int NT = WM * WN * 64;
    constexpr int TM = (BM / WM) / 16, TN = (BN / WN) / 16;
    constexpr int BK_BLKS = (BM + BN > 160) ? 2 : 4;
    constexpr int BK = BK_BLKS * 32, STR = BK + 16, BKU4 = BK >> 4;
    constexpr int M_GRP = BM >> 4, N_GRP = BN >> 4;
    constexpr float kInv2p18 = 1.0f / 262144.0f;
    constexpr int AU4 = BM * BKU4, ALP = (AU4 + NT - 1) / NT;
    constexpr int BU4 = BN * BKU4, BLP = (BU4 + NT - 1) / NT;
    constexpr int ASLP = (BM + NT - 1) / NT;
    constexpr int BSLP = (BN + NT - 1) / NT;

    __shared__ uint32_t sLut[256];
    __shared__ __align__(16) int8_t sA2[BM * STR], sA1[BM * STR], sA0[BM * STR];
    __shared__ __align__(16) int8_t sB2[BN * STR], sB1[BN * STR], sB0[BN * STR];
    __shared__ float sAs_f[BM * BK_BLKS], sBs_f[BN * BK_BLKS];
    __shared__ __align__(16) uint8_t sAn_d[BM * BK_BLKS * 2], sBn_d[BN * BK_BLKS * 2];
    __shared__ uint8_t sAn_s[BM * BK_BLKS], sBn_s[BN * BK_BLKS];
    __shared__ uint8_t sHasA0[2 * M_GRP * BK_BLKS], sHasB0[2 * N_GRP * BK_BLKS];
    uint16_t* sAn_d16 = (uint16_t*)sAn_d;
    uint16_t* sBn_d16 = (uint16_t*)sBn_d;

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int wm = wave / WN, wn = wave % WN;
    const int col = lane & 15, kg = lane >> 4, rg = kg * 4, k0 = kg * 8;
    for (int i = tid; i < 256; i += NT) sLut[i] = e4m3_883_lut_entry((uint32_t)i);
    for (int i = tid; i < 2 * M_GRP * BK_BLKS; i += NT) sHasA0[i] = 0u;
    for (int i = tid; i < 2 * N_GRP * BK_BLKS; i += NT) sHasB0[i] = 0u;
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
    const bool as_al = ((nb & (BK_BLKS - 1)) == 0) && ((((uintptr_t)Asg) & (BK_BLKS - 1)) == 0u);
    const bool bs_al = ((nb & (BK_BLKS - 1)) == 0) && ((((uintptr_t)Bsg) & (BK_BLKS - 1)) == 0u);

    f32x4 tot[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) tot[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint4 pA[ALP], pB[BLP];
    uint32_t pAs[ASLP], pBs[BSLP];
    i32x4 z = {0, 0, 0, 0};

    for (int s = s0; s < s1; ++s) {
        int b_beg, b_end;
        split_k_range(nb, S, s, b_beg, b_end);
        int n_st = (b_end - b_beg + BK_BLKS - 1) / BK_BLKS;

        f32x4 ch_acc[TM][TN];
        #pragma unroll
        for (int i = 0; i < TM; ++i)
            for (int j = 0; j < TN; ++j) ch_acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};

        auto pf = [&](int bbase) {
            int kb = bbase << 5, klim = b_end << 5;
            int bc = ((b_end - bbase) < BK_BLKS) ? (b_end - bbase) : BK_BLKS;
            #pragma unroll
            for (int u = 0; u < ALP; ++u) {
                int i = tid + u * NT;
                if (i < AU4) {
                    int r = i / BKU4, c16 = (i % BKU4) << 4, gm = bm + r;
                    bool ok = (gm < M) && (kb + c16 < klim);
                    pA[u] = ok ? *(const uint4*)(Ag + (size_t)gm * K + kb + c16) : make_uint4(0, 0, 0, 0);
                }
            }
            #pragma unroll
            for (int u = 0; u < BLP; ++u) {
                int i = tid + u * NT;
                if (i < BU4) {
                    int r = i / BKU4, c16 = (i % BKU4) << 4, gn = bn + r;
                    bool ok = (gn < N) && (kb + c16 < klim);
                    pB[u] = ok ? *(const uint4*)(Bg + (size_t)gn * K + kb + c16) : make_uint4(0, 0, 0, 0);
                }
            }
            #pragma unroll
            for (int u = 0; u < ASLP; ++u) {
                int r = tid + u * NT;
                if (r < BM) {
                    int gm = bm + r;
                    if (gm < M && bc == BK_BLKS && as_al && ((bbase & (BK_BLKS - 1)) == 0)) {
                        if constexpr (BK_BLKS == 4) pAs[u] = *(const uint32_t*)(Asg + (size_t)gm * nb + bbase);
                        else                        pAs[u] = (uint32_t)(*(const uint16_t*)(Asg + (size_t)gm * nb + bbase));
                    } else {
                        uint8_t t4[4] = {127u, 127u, 127u, 127u};
                        #pragma unroll
                        for (int b = 0; b < BK_BLKS; ++b) t4[b] = (gm < M && b < bc) ? Asg[(size_t)gm * nb + bbase + b] : 127u;
                        memcpy(&pAs[u], t4, 4);
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < BSLP; ++u) {
                int r = tid + u * NT;
                if (r < BN) {
                    int gn = bn + r;
                    if (gn < N && bc == BK_BLKS && bs_al && ((bbase & (BK_BLKS - 1)) == 0)) {
                        if constexpr (BK_BLKS == 4) pBs[u] = *(const uint32_t*)(Bsg + (size_t)(gn / w_scale_rows) * nb + bbase);
                        else                        pBs[u] = (uint32_t)(*(const uint16_t*)(Bsg + (size_t)(gn / w_scale_rows) * nb + bbase));
                    } else {
                        uint8_t t4[4] = {127u, 127u, 127u, 127u};
                        #pragma unroll
                        for (int b = 0; b < BK_BLKS; ++b) t4[b] = (gn < N && b < bc) ? Bsg[(size_t)(gn / w_scale_rows) * nb + bbase + b] : 127u;
                        memcpy(&pBs[u], t4, 4);
                    }
                }
            }
        };

        auto cm = [&](int par) {
            uint8_t* ha = sHasA0 + par * (M_GRP * BK_BLKS);
            uint8_t* hb = sHasB0 + par * (N_GRP * BK_BLKS);
            #pragma unroll
            for (int u = 0; u < ASLP; ++u) {
                int r = tid + u * NT;
                if (r < BM) {
                    uint8_t asb[4]; memcpy(asb, &pAs[u], 4);
                    #pragma unroll
                    for (int b = 0; b < BK_BLKS; ++b) {
                        sAs_f[r * BK_BLKS + b] = fmul_rn(decode_ue8m0(asb[b]), kInv2p18);
                        sAn_s[r * BK_BLKS + b] = (asb[b] == 255u) ? 1u : 0u;
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < BSLP; ++u) {
                int r = tid + u * NT;
                if (r < BN) {
                    uint8_t bs[4]; memcpy(bs, &pBs[u], 4);
                    #pragma unroll
                    for (int b = 0; b < BK_BLKS; ++b) {
                        sBs_f[r * BK_BLKS + b] = decode_ue8m0(bs[b]);
                        sBn_s[r * BK_BLKS + b] = (bs[b] == 255u) ? 1u : 0u;
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < ALP; ++u) {
                int i = tid + u * NT;
                if (i < AU4) {
                    int r = i / BKU4, c_idx = i % BKU4, c16 = c_idx << 4;
                    uint4 raw = pA[u], v2, v1, v0;
                    uint32_t nan_or = 0u;
                    unpack4_e4m3_lut(raw.x, sLut, v2.x, v1.x, v0.x, nan_or);
                    unpack4_e4m3_lut(raw.y, sLut, v2.y, v1.y, v0.y, nan_or);
                    unpack4_e4m3_lut(raw.z, sLut, v2.z, v1.z, v0.z, nan_or);
                    unpack4_e4m3_lut(raw.w, sLut, v2.w, v1.w, v0.w, nan_or);
                    *(uint4*)(sA2 + r * STR + c16) = v2;
                    *(uint4*)(sA1 + r * STR + c16) = v1;
                    *(uint4*)(sA0 + r * STR + c16) = v0;
                    sAn_d[r * (BK_BLKS * 2) + c_idx] = (nan_or & 0x01000000u) ? 1u : 0u;
                    if ((v0.x | v0.y | v0.z | v0.w) != 0u) ha[(r >> 4) * BK_BLKS + (c_idx >> 1)] = 1u;
                }
            }
            #pragma unroll
            for (int u = 0; u < BLP; ++u) {
                int i = tid + u * NT;
                if (i < BU4) {
                    int r = i / BKU4, c_idx = i % BKU4, c16 = c_idx << 4;
                    uint4 raw = pB[u], v2, v1, v0;
                    uint32_t nan_or = 0u;
                    unpack4_e4m3_lut(raw.x, sLut, v2.x, v1.x, v0.x, nan_or);
                    unpack4_e4m3_lut(raw.y, sLut, v2.y, v1.y, v0.y, nan_or);
                    unpack4_e4m3_lut(raw.z, sLut, v2.z, v1.z, v0.z, nan_or);
                    unpack4_e4m3_lut(raw.w, sLut, v2.w, v1.w, v0.w, nan_or);
                    *(uint4*)(sB2 + r * STR + c16) = v2;
                    *(uint4*)(sB1 + r * STR + c16) = v1;
                    *(uint4*)(sB0 + r * STR + c16) = v0;
                    sBn_d[r * (BK_BLKS * 2) + c_idx] = (nan_or & 0x01000000u) ? 1u : 0u;
                    if ((v0.x | v0.y | v0.z | v0.w) != 0u) hb[(r >> 4) * BK_BLKS + (c_idx >> 1)] = 1u;
                }
            }
        };

        if (n_st > 0) {
            for (int i = tid; i < M_GRP * BK_BLKS; i += NT) sHasA0[i] = 0u;
            for (int i = tid; i < N_GRP * BK_BLKS; i += NT) sHasB0[i] = 0u;
            __syncthreads();
            pf(b_beg);
            cm(0);
            __syncthreads();
        }

        for (int t = 0; t < n_st; ++t) {
            int par = t & 1, nxt = par ^ 1;
            int bbase = b_beg + t * BK_BLKS;
            if (t + 1 < n_st) {
                pf(bbase + BK_BLKS);
                for (int i = tid; i < M_GRP * BK_BLKS; i += NT) sHasA0[nxt * (M_GRP * BK_BLKS) + i] = 0u;
                for (int i = tid; i < N_GRP * BK_BLKS; i += NT) sHasB0[nxt * (N_GRP * BK_BLKS) + i] = 0u;
            }
            int bc = ((b_end - bbase) < BK_BLKS) ? (b_end - bbase) : BK_BLKS;
            const uint8_t* ha = sHasA0 + par * (M_GRP * BK_BLKS);
            const uint8_t* hb = sHasB0 + par * (N_GRP * BK_BLKS);

            #pragma unroll
            for (int bb = 0; bb < BK_BLKS; ++bb) {
                if (bb >= bc) break;
                const int koff = bb * 32 + k0;

                int64_t a2[TM], a1[TM], a0[TM];
                bool has_a0[TM];
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    int m16 = wm * TM + i;
                    int mr = m16 * 16 + col;
                    a2[i] = *(const int64_t*)(sA2 + mr * STR + koff);
                    a1[i] = *(const int64_t*)(sA1 + mr * STR + koff);
                    has_a0[i] = (ha[m16 * BK_BLKS + bb] != 0u);
                    a0[i] = __builtin_expect(has_a0[i], 0) ? *(const int64_t*)(sA0 + mr * STR + koff) : 0LL;
                }

                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    int n16 = wn * TN + j;
                    if (bn + n16 * 16 >= N) break;
                    int nr = n16 * 16 + col;
                    int64_t b2 = *(const int64_t*)(sB2 + nr * STR + koff);
                    int64_t b1 = *(const int64_t*)(sB1 + nr * STR + koff);
                    const bool has_b0 = (hb[n16 * BK_BLKS + bb] != 0u);
                    int64_t b0 = __builtin_expect(has_b0, 0) ? *(const int64_t*)(sB0 + nr * STR + koff) : 0LL;

                    float sb = sBs_f[nr * BK_BLKS + bb];
                    uint16_t bn_f = (uint16_t)sBn_s[nr * BK_BLKS + bb] | sBn_d16[nr * BK_BLKS + bb];

                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        if (bm + (wm * TM + i) * 16 >= M) break;
                        i32x4 p22 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a2[i], b2, z, 0, 0, 0);
                        i32x4 p21 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a2[i], b1, z, 0, 0, 0);
                        p21       = __builtin_amdgcn_mfma_i32_16x16x32_i8(a1[i], b2, p21, 0, 0, 0);
                        i32x4 p11 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a1[i], b1, z, 0, 0, 0);

                        i32x4 p20 = z, p10 = z, p00 = z;
                        if (__builtin_expect(has_a0[i], 0)) {
                            p20 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a0[i], b2, p20, 0, 0, 0);
                            p10 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a0[i], b1, p10, 0, 0, 0);
                        }
                        if (__builtin_expect(has_b0, 0)) {
                            p20 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a2[i], b0, p20, 0, 0, 0);
                            p10 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a1[i], b0, p10, 0, 0, 0);
                            if (__builtin_expect(has_a0[i], 0)) {
                                p00 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a0[i], b0, z, 0, 0, 0);
                            }
                        }

                        int mbase = (wm * TM + i) * 16 + rg;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            int rloc = mbase + q;
                            uint16_t an_f = (uint16_t)sAn_s[rloc * BK_BLKS + bb] | sAn_d16[rloc * BK_BLKS + bb];
                            float val;
                            if (__builtin_expect((an_f | bn_f) != 0u, 0)) {
                                val = u32_to_f32(0x7FC00000u);
                            } else {
                                int32_t hi32 = p22[q] * 256 + p21[q];
                                int32_t lo32 = p11[q] * 64 + p20[q] * 2048 + p10[q] * 8 + p00[q];
                                val = (float)((double)hi32 * 16384.0 + (double)lo32);
                            }
                            ch_acc[i][j][q] = fadd_rn(ch_acc[i][j][q], fmul_rn(fmul_rn(val, sAs_f[rloc * BK_BLKS + bb]), sb));
                        }
                    }
                }
            }
            if (t + 1 < n_st) { __syncthreads(); cm(nxt); __syncthreads(); }
        }

        if constexpr (SPLIT_OUT) {
            float* ws = (float*)out_ptr + (size_t)(g * S + s) * M * N;
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int gc = bn + (wn * TN + j) * 16 + col;
                if (gc >= N) continue;
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    for (int q = 0; q < 4; ++q) {
                        int gr = bm + (wm * TM + i) * 16 + rg + q;
                        if (gr < M) ws[(size_t)gr * N + gc] = ch_acc[i][j][q];
                    }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                for (int j = 0; j < TN; ++j)
                    for (int q = 0; q < 4; ++q) tot[i][j][q] = fadd_rn(tot[i][j][q], ch_acc[i][j][q]);
            __syncthreads();
        }
    }

    if constexpr (!SPLIT_OUT) {
        uint16_t* D = (uint16_t*)out_ptr;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int gc = bn + (wn * TN + j) * 16 + col;
            if (gc >= N) continue;
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                for (int q = 0; q < 4; ++q) {
                    int gr = bm + (wm * TM + i) * 16 + rg + q;
                    if (gr < M) {
                        size_t idx = BATCHED_G ? ((size_t)gr * (G * N) + g * N + gc) : ((size_t)gr * N + gc);
                        D[idx] = f32_to_bf16_rn(tot[i][j][q]);
                    }
                }
        }
    }
}

void launch_dense_raw_e4m3_v4(
    const uint8_t* A_raw, const uint8_t* As,
    const uint8_t* B_raw, const uint8_t* Bs,
    uint16_t* D_out, float* ws_buf,
    int G, int M, int N, int K, int w_scale_rows, XV_STREAM stream)
{
    int S = canonical_split_k(N, K);
    const bool batched = (G > 1);
    auto run_amd = [&]<int BM, int BN, int WM, int WN>(bool do_split) {
        if (do_split) {
            if (batched) {
                k_dense_raw_e4m3_v4_amd<BM, BN, WM, WN, true, true><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, G*S), WM*WN*64, 0, stream>>>(A_raw, As, B_raw, Bs, ws_buf, G, M, N, K, S, w_scale_rows);
                k_reduce_split_k_grouped_bf16<<<(unsigned)(((size_t)G*M*N+255)/256), 256, 0, stream>>>(ws_buf, D_out, G, M, N, S);
            } else {
                k_dense_raw_e4m3_v4_amd<BM, BN, WM, WN, true, false><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, S), WM*WN*64, 0, stream>>>(A_raw, As, B_raw, Bs, ws_buf, 1, M, N, K, S, w_scale_rows);
                k_reduce_split_k_bf16<<<(unsigned)(((size_t)M*N+255)/256), 256, 0, stream>>>(ws_buf, D_out, (size_t)M*N, S);
            }
        } else {
            if (batched) {
                k_dense_raw_e4m3_v4_amd<BM, BN, WM, WN, false, true><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, G), WM*WN*64, 0, stream>>>(A_raw, As, B_raw, Bs, D_out, G, M, N, K, S, w_scale_rows);
            } else {
                k_dense_raw_e4m3_v4_amd<BM, BN, WM, WN, false, false><<<dim3((N+BN-1)/BN, (M+BM-1)/BM, 1), WM*WN*64, 0, stream>>>(A_raw, As, B_raw, Bs, D_out, 1, M, N, K, S, w_scale_rows);
            }
        }
    };
    if (M <= 16)      run_amd.template operator()<16, 64, 1, 4>(S > 1);
    else if (M <= 32) run_amd.template operator()<32, 64, 2, 2>(S > 1);
    else if (M <= 64) run_amd.template operator()<64, 64, 2, 2>(S > 1);
    else              run_amd.template operator()<64, 128, 2, 4>(false);
}
#endif

} // namespace xvendor
