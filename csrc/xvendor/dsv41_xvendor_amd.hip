// SPDX-License-Identifier: Apache-2.0
// AMD MI350X (gfx950) Lossless 7+7+4 Dense MXFP8 (4-MFMA + Compact CSR B0 + HW FP64 0-ULP)
// & MoE MXFP4 (3-MFMA + BK=128 Register Prefetch + 6-op v_perm_b32) Kernels.
//
// Compile: hipcc -O3 -std=c++20 --offload-arch=gfx950 -ffp-contract=off -D__HIP_PLATFORM_AMD__ -shared -fPIC

#include "dsv41_xvendor_common.cuh"
#include "dsv41_xvendor_shared_kernels.cuh"
#include "dsv41_xvendor_v2_kernels.cuh"

namespace xvendor {

typedef int i32x4 __attribute__((ext_vector_type(4)));
typedef float f32x4 __attribute__((ext_vector_type(4)));

// 6-op CDNA v_perm_b32 E2M1x4 -> int8x4 (selector 0x0C emits literal 0x00; verified 0 bit diff all 16 nibbles!)
__device__ __forceinline__ uint32_t unpack4_e2m1_amd(uint32_t p16) {
    uint32_t s_exp = (p16 & 0x000Fu) | ((p16 & 0x00F0u) << 4)
                   | ((p16 & 0x0F00u) << 8) | ((p16 & 0xF000u) << 12);
    uint32_t is_neg = (s_exp & 0x08080808u);
    uint32_t m_neg = (is_neg >> 3) * 0xFFu;
    uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, (s_exp & ~m_neg) | (0x0C0C0C0Cu & m_neg));
    uint32_t nmg = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, ((s_exp & 0x07070707u) & m_neg) | (0x0C0C0C0Cu & ~m_neg));
    return ((pos | 0x80808080u) - nmg) ^ 0x80808080u;
}

__device__ __forceinline__ int64_t unpack8_e2m1_amd(uint32_t p32) {
    return (int64_t)((uint64_t)unpack4_e2m1_amd(p32 & 0xFFFFu)
                  | ((uint64_t)unpack4_e2m1_amd(p32 >> 16) << 32));
}

// ============================================================================
// AMD MI350X Dense MXFP8 7+7+4 Lossless Kernel (4-MFMA Core + Wave-Skip A0 + Compact CSR B0 + HW FP64 0-ULP)
// Exactness: (float)((double)hi32 * 32768.0 + (double)lo32) has 12 spare mantissa bits -> 0 bit diff == NV __ll2float_rn!
// LDS sizes: BM=16,BN=64,BK=128 -> 25KB; BM=64,BN=64,BK=128 -> 45KB; BM=64,BN=128,BK=64 -> 35KB (ALL < 64KB LDS!).
// ============================================================================
template <int BM, int BN, int WM, int WN, bool SPLIT_OUT>
__global__ void __launch_bounds__(WM * WN * 64) k_dense_774_csr_amd(
    const int8_t* __restrict__ A2, const int8_t* __restrict__ A1, const int8_t* __restrict__ A0,
    const uint8_t* __restrict__ As, const uint32_t* __restrict__ A_nan,
    const int8_t* __restrict__ B2, const int8_t* __restrict__ B1,
    const uint32_t* __restrict__ B0_blk_mask,
    const int32_t* __restrict__ B0_chunk_ptr,
    const uint16_t* __restrict__ B0_entries,
    const uint8_t* __restrict__ Bs, const uint32_t* __restrict__ B_nan,
    void* __restrict__ out_ptr, int M, int N, int K, int S, int w_scale_rows)
{
    constexpr int NT = WM * WN * 64;
    constexpr int TM = (BM / WM) / 16, TN = (BN / WN) / 16;
    constexpr int BK_BLKS = (BM + BN > 160) ? 2 : 4;
    constexpr int BK = BK_BLKS * 32, STR = BK + 16, BKU4 = BK >> 4;
    constexpr float kInv2p18 = 1.0f / 262144.0f;

    __shared__ __align__(16) int8_t sA2[BM * STR], sA1[BM * STR], sA0[BM * STR];
    __shared__ __align__(16) int8_t sB2[BN * STR], sB1[BN * STR];
    __shared__ uint8_t sAs[BM * BK_BLKS], sBs[BN * BK_BLKS];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int wm = wave / WN, wn = wave % WN;
    const int col = lane & 15, kg = lane >> 4, rg = kg * 4, k0 = kg * 8;
    const int bm = blockIdx.x * BM, bn = blockIdx.y * BN;
    const int nb = K >> 5;
    const int n_chunks = (nb + 31) >> 5;
    const int s0 = SPLIT_OUT ? (int)blockIdx.z : 0;
    const int s1 = SPLIT_OUT ? (s0 + 1) : S;

    f32x4 tot[TM][TN];
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) tot[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};

    constexpr int au4 = (BM * BK) >> 4, bu4 = (BN * BK) >> 4;
    constexpr int alp = (au4 + NT - 1) / NT, blp = (bu4 + NT - 1) / NT;

    for (int s = s0; s < s1; ++s) {
        int b_beg, b_end;
        split_k_range(nb, S, s, b_beg, b_end);
        int n_st = (b_end - b_beg + BK_BLKS - 1) / BK_BLKS;
        f32x4 ch_acc[TM][TN];
        for (int i = 0; i < TM; ++i)
            for (int j = 0; j < TN; ++j) ch_acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};

        uint4 pA2[alp], pA1[alp], pA0[alp], pB2[blp], pB1[blp];
        auto pf = [&](int bbase) {
            int kb = bbase << 5, klim = b_end << 5;
            #pragma unroll
            for (int u = 0; u < alp; ++u) {
                int i = tid + u * NT;
                if (i < au4) {
                    int r = i / BKU4, c = (i % BKU4) << 4;
                    bool ok = (bm + r < M) && (kb + c < klim);
                    size_t off = (size_t)(bm + r) * K + kb + c;
                    pA2[u] = ok ? *(const uint4*)(A2 + off) : make_uint4(0, 0, 0, 0);
                    pA1[u] = ok ? *(const uint4*)(A1 + off) : make_uint4(0, 0, 0, 0);
                    pA0[u] = ok ? *(const uint4*)(A0 + off) : make_uint4(0, 0, 0, 0);
                }
            }
            #pragma unroll
            for (int u = 0; u < blp; ++u) {
                int i = tid + u * NT;
                if (i < bu4) {
                    int r = i / BKU4, c = (i % BKU4) << 4;
                    bool ok = (bn + r < N) && (kb + c < klim);
                    size_t off = (size_t)(bn + r) * K + kb + c;
                    pB2[u] = ok ? *(const uint4*)(B2 + off) : make_uint4(0, 0, 0, 0);
                    pB1[u] = ok ? *(const uint4*)(B1 + off) : make_uint4(0, 0, 0, 0);
                }
            }
        };
        auto cm = [&](int bbase) {
            int bc = (b_end - bbase < BK_BLKS) ? (b_end - bbase) : BK_BLKS;
            #pragma unroll
            for (int u = 0; u < alp; ++u) {
                int i = tid + u * NT;
                if (i < au4) {
                    int r = i / BKU4, c = (i % BKU4) << 4;
                    *(uint4*)(sA2 + r * STR + c) = pA2[u];
                    *(uint4*)(sA1 + r * STR + c) = pA1[u];
                    *(uint4*)(sA0 + r * STR + c) = pA0[u];
                }
            }
            #pragma unroll
            for (int u = 0; u < blp; ++u) {
                int i = tid + u * NT;
                if (i < bu4) {
                    int r = i / BKU4, c = (i % BKU4) << 4;
                    *(uint4*)(sB2 + r * STR + c) = pB2[u];
                    *(uint4*)(sB1 + r * STR + c) = pB1[u];
                }
            }
            for (int r = tid; r < BM; r += NT)
                for (int b = 0; b < BK_BLKS; ++b)
                    sAs[r * BK_BLKS + b] = (bm + r < M && b < bc) ? As[(size_t)(bm + r) * nb + bbase + b] : 127u;
            for (int r = tid; r < BN; r += NT)
                for (int b = 0; b < BK_BLKS; ++b)
                    sBs[r * BK_BLKS + b] = (bn + r < N && b < bc) ? Bs[(size_t)((bn + r) / w_scale_rows) * nb + bbase + b] : 127u;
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
                const int blk = bbase + bb;
                const int chunk = blk >> 5;
                const int bit = blk & 31;
                const int koff = bb * 32 + k0;

                int64_t a2[TM], a1[TM], a0[TM], b2[TN], b1[TN];
                int64_t a0_or = 0;
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    int m16 = wm * TM + i;
                    a2[i] = *(const int64_t*)(sA2 + (m16 * 16 + col) * STR + koff);
                    a1[i] = *(const int64_t*)(sA1 + (m16 * 16 + col) * STR + koff);
                    a0[i] = *(const int64_t*)(sA0 + (m16 * 16 + col) * STR + koff);
                    a0_or |= a0[i];
                }
                const bool has_a0 = (__ballot(a0_or != 0) != 0ULL);

                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    int n16 = wn * TN + j;
                    b2[j] = *(const int64_t*)(sB2 + (n16 * 16 + col) * STR + koff);
                    b1[j] = *(const int64_t*)(sB1 + (n16 * 16 + col) * STR + koff);
                }

                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    int n16 = wn * TN + j;
                    int nloc = n16 * 16 + col;
                    int gn = bn + nloc;
                    float sb = decode_ue8m0(sBs[nloc * BK_BLKS + bb]);
                    bool b_nan = (gn < N) && (((B_nan[(size_t)gn * n_chunks + chunk] >> bit) & 1u) != 0u);
                    bool hb0 = (gn < N) && (((B0_blk_mask[(size_t)gn * n_chunks + chunk] >> bit) & 1u) != 0u);

                    int32_t csr[TM][4];
                    #pragma unroll
                    for (int i = 0; i < TM; ++i)
                        for (int q = 0; q < 4; ++q) csr[i][q] = 0;

                    if (__builtin_expect(hb0, 0)) {
                        int32_t pb = B0_chunk_ptr[(size_t)gn * n_chunks + chunk];
                        int32_t pe = B0_chunk_ptr[(size_t)gn * n_chunks + chunk + 1];
                        int klo = bit << 5, khi = klo + 32;
                        for (int32_t p = pb; p < pe; ++p) {
                            uint16_t kv = B0_entries[p];
                            int kc = kv >> 4;
                            if (kc < klo) continue;
                            if (kc >= khi) break;
                            int32_t b0v = (int32_t)(kv & 15u);
                            int ks = bb * 32 + (kc & 31);
                            #pragma unroll
                            for (int i = 0; i < TM; ++i) {
                                int mbase = (wm * TM + i) * 16 + rg;
                                #pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    int ml = mbase + q;
                                    int32_t af = ((int32_t)sA2[ml * STR + ks] << 11)
                                               + ((int32_t)sA1[ml * STR + ks] << 4)
                                               + (int32_t)sA0[ml * STR + ks];
                                    csr[i][q] += af * b0v;
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        i32x4 p22 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a2[i], b2[j], z, 0, 0, 0);
                        i32x4 p21 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a2[i], b1[j], z, 0, 0, 0);
                        p21       = __builtin_amdgcn_mfma_i32_16x16x32_i8(a1[i], b2[j], p21, 0, 0, 0);
                        i32x4 p11 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a1[i], b1[j], z, 0, 0, 0);
                        i32x4 p02 = z, p01 = z;
                        if (__builtin_expect(has_a0, 0)) {
                            p02 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a0[i], b2[j], z, 0, 0, 0);
                            p01 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a0[i], b1[j], z, 0, 0, 0);
                        }
                        int mbase = (wm * TM + i) * 16 + rg;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            int ml = mbase + q;
                            int gm = bm + ml;
                            bool a_nan = (gm < M) && (((A_nan[(size_t)gm * n_chunks + chunk] >> bit) & 1u) != 0u);
                            float val;
                            if (__builtin_expect(a_nan || b_nan, 0)) {
                                val = u32_to_f32(0x7FC00000u);
                            } else {
                                int32_t hi32 = (p22[q] << 7) + p21[q];
                                int32_t lo32 = (p11[q] << 8) + (p02[q] << 11) + (p01[q] << 4) + csr[i][q];
                                // Exact hardware FP64 single rounding (12 spare bits -> 0 bit diff vs NV __ll2float_rn!)
                                val = (float)((double)hi32 * 32768.0 + (double)lo32);
                            }
                            float sa = fmul_rn(decode_ue8m0(sAs[ml * BK_BLKS + bb]), kInv2p18);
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
        for (int i = 0; i < TM; ++i)
            for (int j = 0; j < TN; ++j) {
                int gc = bn + (wn * TN + j) * 16 + col;
                if (gc < N)
                    for (int q = 0; q < 4; ++q) {
                        int gr = bm + (wm * TM + i) * 16 + rg + q;
                        if (gr < M) ws[(size_t)gr * N + gc] = tot[i][j][q];
                    }
            }
    } else {
        uint16_t* D = (uint16_t*)out_ptr;
        for (int i = 0; i < TM; ++i)
            for (int j = 0; j < TN; ++j) {
                int gc = bn + (wn * TN + j) * 16 + col;
                if (gc < N)
                    for (int q = 0; q < 4; ++q) {
                        int gr = bm + (wm * TM + i) * 16 + rg + q;
                        if (gr < M) D[(size_t)gr * N + gc] = f32_to_bf16_rn(tot[i][j][q]);
                    }
            }
    }
}

// ============================================================================
// AMD MI350X MoE MXFP4 7+7+4 Lossless Kernel (BK=128 Register Prefetch + 6-op v_perm_b32)
// Note: C2 silicon proved BK=128 beats BK=256 on MI350X due to lower VGPR pressure!
// ============================================================================
template <int BM>
__global__ void __launch_bounds__(256) k_moe_mxfp4_774_amd(
    const int8_t* __restrict__ A2, const int8_t* __restrict__ A1, const int8_t* __restrict__ A0,
    const uint8_t* __restrict__ As, const uint32_t* __restrict__ A_nan,
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws,
    const int32_t* __restrict__ offsets,
    uint16_t* __restrict__ D, int N, int K)
{
    constexpr int WAVES = 4, NT = 256, BN = 64, BK = 128, BKH = 64;
    constexpr int SW_STR = BKH + 16, SA_STR = BK + 16;
    constexpr int TM = BM / 16;
    constexpr float kInv2p10 = 1.0f / 1024.0f;

    const int e = blockIdx.z;
    const int ts = offsets[e], te = offsets[e + 1];
    const int Me = te - ts;
    const int bm = blockIdx.x * BM;
    if (bm >= Me) return;

    const int bn = blockIdx.y * BN;
    const int nb = K >> 5, Kh = K >> 1;
    const int n_chunks = (nb + 31) >> 5;
    const int n_ch = (nb + 3) >> 2;
    const uint8_t* We = W + (size_t)e * N * Kh;
    const uint8_t* Wse = Ws + (size_t)e * N * nb;

    __shared__ __align__(16) uint8_t sW[BN * SW_STR];
    __shared__ __align__(16) int8_t  sA2[BM * SA_STR], sA1[BM * SA_STR], sA0[BM * SA_STR];
    __shared__ uint8_t sAs[BM * 4], sWs[BN * 4];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int col = lane & 15, kg = lane >> 4, rg = kg * 4, k0 = kg * 8;
    f32x4 acc[TM];
    for (int i = 0; i < TM; ++i) acc[i] = {0.0f, 0.0f, 0.0f, 0.0f};

    constexpr int wu4 = (BN * BKH) >> 4, wlp = (wu4 + NT - 1) / NT;
    constexpr int au4 = (BM * BK) >> 4, alp = (au4 + NT - 1) / NT;
    uint4 pW[wlp], pA2[alp], pA1[alp], pA0[alp];

    auto pf = [&](int ch) {
        size_t kb = (size_t)ch * 128, khb = (size_t)ch * 64;
        #pragma unroll
        for (int u = 0; u < wlp; ++u) {
            int i = tid + u * NT;
            if (i < wu4) {
                int r = i >> 2, c16 = (i & 3) << 4;
                bool ok = (bn + r < N) && (khb + c16 < (size_t)Kh);
                pW[u] = ok ? *(const uint4*)(We + (size_t)(bn + r) * Kh + khb + c16) : make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int u = 0; u < alp; ++u) {
            int i = tid + u * NT;
            if (i < au4) {
                int r = i >> 3, c16 = (i & 7) << 4;
                bool ok = (bm + r < Me) && (kb + c16 < (size_t)K);
                size_t off = (size_t)(ts + bm + r) * K + kb + c16;
                pA2[u] = ok ? *(const uint4*)(A2 + off) : make_uint4(0, 0, 0, 0);
                pA1[u] = ok ? *(const uint4*)(A1 + off) : make_uint4(0, 0, 0, 0);
                pA0[u] = ok ? *(const uint4*)(A0 + off) : make_uint4(0, 0, 0, 0);
            }
        }
    };
    auto cm = [&](int ch) {
        int bc = (nb - ch * 4 < 4) ? (nb - ch * 4) : 4;
        #pragma unroll
        for (int u = 0; u < wlp; ++u) {
            int i = tid + u * NT;
            if (i < wu4) *(uint4*)(sW + (i >> 2) * SW_STR + ((i & 3) << 4)) = pW[u];
        }
        #pragma unroll
        for (int u = 0; u < alp; ++u) {
            int i = tid + u * NT;
            if (i < au4) {
                int r = i >> 3, c16 = (i & 7) << 4;
                *(uint4*)(sA2 + r * SA_STR + c16) = pA2[u];
                *(uint4*)(sA1 + r * SA_STR + c16) = pA1[u];
                *(uint4*)(sA0 + r * SA_STR + c16) = pA0[u];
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
            int blk = ch * 4 + sub;
            int chunk = blk >> 5, bit = blk & 31;
            int64_t b = unpack8_e2m1_amd(*(const uint32_t*)(sW + (wave * 16 + col) * SW_STR + sub * 16 + (k0 >> 1)));
            uint8_t ws_b = sWs[(wave * 16 + col) * 4 + sub];
            float sb = decode_ue8m0(ws_b);
            bool wn = (ws_b == 255u);

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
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
                    int gr = bm + rloc;
                    bool an = (gr < Me) && (A_nan != nullptr)
                           && (((A_nan[(size_t)(ts + gr) * n_chunks + chunk] >> bit) & 1u) != 0u);
                    float val = (an || wn) ? u32_to_f32(0x7FC00000u) : (float)((p2[q] << 11) + (p1[q] << 4) + p0[q]);
                    float sa = fmul_rn(decode_ue8m0(sAs[rloc * 4 + sub]), kInv2p10);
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

void launch_dense_774_csr(
    const int8_t* A2, const int8_t* A1, const int8_t* A0,
    const uint8_t* As, const uint32_t* A_nan,
    const int8_t* W2, const int8_t* W1,
    const uint32_t* B0_blk_mask, const int32_t* B0_chunk_ptr, const uint16_t* B0_entries,
    const uint8_t* Ws, const uint32_t* W_nan,
    uint16_t* D_out, float* ws_buf,
    int M, int N, int K, int w_scale_rows, XV_STREAM stream)
{
    int S = canonical_split_k(N, K);
    if (M <= 16) {
        constexpr int BM = 16, BN = 64;
        if (S > 1) {
            k_dense_774_csr_amd<BM, BN, 1, 4, true><<<dim3((M + BM - 1) / BM, (N + BN - 1) / BN, S), 256, 0, stream>>>(
                A2, A1, A0, As, A_nan, W2, W1, B0_blk_mask, B0_chunk_ptr, B0_entries, Ws, W_nan,
                ws_buf, M, N, K, S, w_scale_rows);
            size_t MN = (size_t)M * N;
            k_reduce_split_k_bf16<<<(unsigned int)((MN + 255) / 256), 256, 0, stream>>>(ws_buf, D_out, MN, S);
        } else {
            k_dense_774_csr_amd<BM, BN, 1, 4, false><<<dim3((M + BM - 1) / BM, (N + BN - 1) / BN, 1), 256, 0, stream>>>(
                A2, A1, A0, As, A_nan, W2, W1, B0_blk_mask, B0_chunk_ptr, B0_entries, Ws, W_nan,
                D_out, M, N, K, S, w_scale_rows);
        }
    } else if (M <= 64) {
        constexpr int BM = 64, BN = 64;
        if (S > 1) {
            k_dense_774_csr_amd<BM, BN, 2, 2, true><<<dim3((M + BM - 1) / BM, (N + BN - 1) / BN, S), 256, 0, stream>>>(
                A2, A1, A0, As, A_nan, W2, W1, B0_blk_mask, B0_chunk_ptr, B0_entries, Ws, W_nan,
                ws_buf, M, N, K, S, w_scale_rows);
            size_t MN = (size_t)M * N;
            k_reduce_split_k_bf16<<<(unsigned int)((MN + 255) / 256), 256, 0, stream>>>(ws_buf, D_out, MN, S);
        } else {
            k_dense_774_csr_amd<BM, BN, 2, 2, false><<<dim3((M + BM - 1) / BM, (N + BN - 1) / BN, 1), 256, 0, stream>>>(
                A2, A1, A0, As, A_nan, W2, W1, B0_blk_mask, B0_chunk_ptr, B0_entries, Ws, W_nan,
                D_out, M, N, K, S, w_scale_rows);
        }
    } else {
        constexpr int BM = 64, BN = 128;
        k_dense_774_csr_amd<BM, BN, 2, 2, false><<<dim3((M + BM - 1) / BM, (N + BN - 1) / BN, 1), 256, 0, stream>>>(
            A2, A1, A0, As, A_nan, W2, W1, B0_blk_mask, B0_chunk_ptr, B0_entries, Ws, W_nan,
            D_out, M, N, K, S, w_scale_rows);
    }
}

void launch_moe_mxfp4_774(
    const int8_t* A2, const int8_t* A1, const int8_t* A0,
    const uint8_t* As, const uint32_t* A_nan,
    const uint8_t* W_mxfp4, const uint8_t* Ws,
    const int32_t* offsets, uint16_t* D_out,
    int E, int T_max, int N, int K, XV_STREAM stream)
{
    if (T_max <= 512) {
        constexpr int BM = 16;
        dim3 grid((T_max + BM - 1) / BM, (N + 63) / 64, E);
        k_moe_mxfp4_774_amd<BM><<<grid, 256, 0, stream>>>(A2, A1, A0, As, A_nan, W_mxfp4, Ws, offsets, D_out, N, K);
    } else {
        constexpr int BM = 32;
        dim3 grid((T_max + BM - 1) / BM, (N + 63) / 64, E);
        k_moe_mxfp4_774_amd<BM><<<grid, 256, 0, stream>>>(A2, A1, A0, As, A_nan, W_mxfp4, Ws, offsets, D_out, N, K);
    }
}

} // namespace xvendor

#include "dsv41_xvendor_v2_amd.cuh"
#include "dsv41_xvendor_v4_mla.cuh"
#include "dsv41_xvendor_v4_dense.cuh"
#include "dsv41_xvendor_v4_moe.cuh"
#include "dsv41_xvendor_bindings.cuh"
