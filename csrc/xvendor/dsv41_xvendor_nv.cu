// SPDX-License-Identifier: Apache-2.0
// NVIDIA H200 (sm_90a) Lossless 7+7+4 Dense MXFP8 (4-IMMA + Compact CSR B0 + int64 0-ULP)
// & MoE MXFP4 (3-IMMA + BK=256 Coalesced 128B + 6-op PTX prmt.b32) Kernels.
//
// Compile: nvcc -O3 -std=c++20 -gencode arch=compute_90a,code=sm_90a --fmad=false -shared -Xcompiler -fPIC

#include "dsv41_xvendor_common.cuh"
#include "dsv41_xvendor_shared_kernels.cuh"
#include "dsv41_xvendor_v2_kernels.cuh"

namespace xvendor {

// 6-op PTX prmt.b32 E2M1x4 -> int8x4 (verified 0 bit diff on all 16 nibbles incl. -0)
__device__ __forceinline__ uint32_t unpack_e2m1x4_s8_nv(uint32_t p16) {
    uint32_t pos, nmg;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(pos) : "r"(0x03020100u), "r"(0x0C080604u), "r"(p16));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(nmg) : "r"(0x03020100u), "r"(0x0C080604u), "r"(p16 ^ 0x8888u));
    return ((pos | 0x80808080u) - nmg) ^ 0x80808080u;
}

__device__ __forceinline__ void mma_s8_nv(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void mma_s8_acc_nv(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16_nv(void* dst, const void* src, bool pred) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    if (pred) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(src));
    else      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(sa), "l"(src));
}

// ============================================================================
// NVIDIA SM90a Dense MXFP8 7+7+4 Lossless Kernel (4-IMMA Core + Warp-Skip A0 + Compact CSR B0 + int64 0-ULP)
// Transposed MMA mapping: W(B) as MMA-A (m16 = 16 output rows), X(A) as MMA-B (n8 = 8 tokens).
// Supports BOTH w_scale_rows == 32 (DS4.1) and w_scale_rows == 1, arbitrary M/N, K % 32 == 0!
// ============================================================================
template <int BN, int BM, int WARPS, int STAGES, bool SPLIT_OUT>
__global__ void __launch_bounds__(WARPS * 32) k_dense_774_csr_nv(
    const int8_t* __restrict__ A2, const int8_t* __restrict__ A1, const int8_t* __restrict__ A0,
    const uint8_t* __restrict__ As, const uint32_t* __restrict__ A_nan,
    const int8_t* __restrict__ B2, const int8_t* __restrict__ B1,
    const uint32_t* __restrict__ B0_blk_mask,
    const int32_t* __restrict__ B0_chunk_ptr,
    const uint16_t* __restrict__ B0_entries,
    const uint8_t* __restrict__ Bs, const uint32_t* __restrict__ B_nan,
    void* __restrict__ out_ptr, int M, int N, int K, int S, int w_scale_rows)
{
    constexpr int NTHREADS = WARPS * 32;
    constexpr int BK_BLKS = 4, BK = 128, STR = 144;
    constexpr int TN_W = (BN / 16) / WARPS;
    constexpr int WM = BM / 8;
    constexpr float kInv2p18 = 1.0f / 262144.0f;

    extern __shared__ __align__(128) uint8_t smem_dense_nv[];
    int8_t*  sB2 = (int8_t*)smem_dense_nv;
    int8_t*  sB1 = sB2 + STAGES * BN * STR;
    int8_t*  sA2 = sB1 + STAGES * BN * STR;
    int8_t*  sA1 = sA2 + STAGES * BM * STR;
    int8_t*  sA0 = sA1 + STAGES * BM * STR;
    uint8_t* sAs = (uint8_t*)(sA0 + STAGES * BM * STR);
    uint8_t* sBs = sAs + STAGES * BM * 4;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tid4 = lane & 3;
    const int bn = blockIdx.x * BN, bm = blockIdx.y * BM;
    const int nb = K >> 5;
    const int n_chunks = (nb + 31) >> 5;
    const int s0 = SPLIT_OUT ? (int)blockIdx.z : 0;
    const int s1 = SPLIT_OUT ? (s0 + 1) : S;

    float tot[TN_W][WM][4];
    #pragma unroll
    for (int i = 0; i < TN_W; ++i)
        for (int j = 0; j < WM; ++j)
            for (int q = 0; q < 4; ++q) tot[i][j][q] = 0.0f;

    for (int s = s0; s < s1; ++s) {
        int b_beg, b_end;
        split_k_range(nb, S, s, b_beg, b_end);
        int n_st = (b_end - b_beg + 3) >> 2;
        float ch_acc[TN_W][WM][4];
        #pragma unroll
        for (int i = 0; i < TN_W; ++i)
            for (int j = 0; j < WM; ++j)
                for (int q = 0; q < 4; ++q) ch_acc[i][j][q] = 0.0f;

        auto issue = [&](int st, int bb_base) {
            int kb = bb_base << 5, klim = b_end << 5;
            constexpr int bu4 = (BN * BK) >> 4, au4 = (BM * BK) >> 4;
            #pragma unroll
            for (int i = tid; i < bu4; i += NTHREADS) {
                int r = i >> 3, c16 = (i & 7) << 4, gn = bn + r;
                bool ok = (gn < N) && (kb + c16 < klim);
                cp_async16_nv(sB2 + (st * BN + r) * STR + c16, B2 + (size_t)gn * K + kb + c16, ok);
                cp_async16_nv(sB1 + (st * BN + r) * STR + c16, B1 + (size_t)gn * K + kb + c16, ok);
            }
            #pragma unroll
            for (int i = tid; i < au4; i += NTHREADS) {
                int r = i >> 3, c16 = (i & 7) << 4, gm = bm + r;
                bool ok = (gm < M) && (kb + c16 < klim);
                cp_async16_nv(sA2 + (st * BM + r) * STR + c16, A2 + (size_t)gm * K + kb + c16, ok);
                cp_async16_nv(sA1 + (st * BM + r) * STR + c16, A1 + (size_t)gm * K + kb + c16, ok);
                cp_async16_nv(sA0 + (st * BM + r) * STR + c16, A0 + (size_t)gm * K + kb + c16, ok);
            }
            int bc = min(4, b_end - bb_base);
            for (int r = tid; r < BM; r += NTHREADS) {
                for (int b = 0; b < 4; ++b) {
                    sAs[(st * BM + r) * 4 + b] = (bm + r < M && b < bc)
                        ? As[(size_t)(bm + r) * nb + bb_base + b] : 127u;
                }
            }
            for (int r = tid; r < BN; r += NTHREADS) {
                for (int b = 0; b < 4; ++b) {
                    sBs[(st * BN + r) * 4 + b] = (bn + r < N && b < bc)
                        ? Bs[(size_t)((bn + r) / w_scale_rows) * nb + bb_base + b] : 127u;
                }
            }
            asm volatile("cp.async.commit_group;\n");
        };

        int prime = min(STAGES - 1, n_st);
        for (int p = 0; p < prime; ++p) issue(p, b_beg + p * 4);

        for (int t = 0; t < n_st; ++t) {
            int cur = t % STAGES;
            int infl = min(STAGES - 1, n_st - t) - 1;
            if (infl >= 2)      asm volatile("cp.async.wait_group 2;\n");
            else if (infl == 1) asm volatile("cp.async.wait_group 1;\n");
            else                asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

            int bbase = b_beg + t * 4;
            int bc = min(4, b_end - bbase);
            #pragma unroll
            for (int bb = 0; bb < 4; ++bb) {
                if (bb >= bc) break;
                const int blk = bbase + bb;
                const int chunk = blk >> 5;
                const int bit = blk & 31;
                const int koff = bb * 32 + tid4 * 4;

                uint32_t x2[WM][2], x1[WM][2], x0[WM][2];
                uint32_t a0_or = 0u;
                #pragma unroll
                for (int j = 0; j < WM; ++j) {
                    int mr = j * 8 + gid;
                    x2[j][0] = *(const uint32_t*)(sA2 + (cur * BM + mr) * STR + koff);
                    x2[j][1] = *(const uint32_t*)(sA2 + (cur * BM + mr) * STR + koff + 16);
                    x1[j][0] = *(const uint32_t*)(sA1 + (cur * BM + mr) * STR + koff);
                    x1[j][1] = *(const uint32_t*)(sA1 + (cur * BM + mr) * STR + koff + 16);
                    x0[j][0] = *(const uint32_t*)(sA0 + (cur * BM + mr) * STR + koff);
                    x0[j][1] = *(const uint32_t*)(sA0 + (cur * BM + mr) * STR + koff + 16);
                    a0_or |= x0[j][0] | x0[j][1];
                }
                const bool has_a0 = (__ballot_sync(0xFFFFFFFFu, a0_or != 0u) != 0u);

                #pragma unroll
                for (int i = 0; i < TN_W; ++i) {
                    int n16 = warp * TN_W + i;
                    int nr0 = n16 * 16 + gid;
                    int nr1 = nr0 + 8;
                    int gn0 = bn + nr0, gn1 = bn + nr1;

                    uint32_t w2_0 = *(const uint32_t*)(sB2 + (cur * BN + nr0) * STR + koff);
                    uint32_t w2_1 = *(const uint32_t*)(sB2 + (cur * BN + nr1) * STR + koff);
                    uint32_t w2_2 = *(const uint32_t*)(sB2 + (cur * BN + nr0) * STR + koff + 16);
                    uint32_t w2_3 = *(const uint32_t*)(sB2 + (cur * BN + nr1) * STR + koff + 16);

                    uint32_t w1_0 = *(const uint32_t*)(sB1 + (cur * BN + nr0) * STR + koff);
                    uint32_t w1_1 = *(const uint32_t*)(sB1 + (cur * BN + nr1) * STR + koff);
                    uint32_t w1_2 = *(const uint32_t*)(sB1 + (cur * BN + nr0) * STR + koff + 16);
                    uint32_t w1_3 = *(const uint32_t*)(sB1 + (cur * BN + nr1) * STR + koff + 16);

                    float sb0 = decode_ue8m0(sBs[(cur * BN + nr0) * 4 + bb]);
                    float sb1 = decode_ue8m0(sBs[(cur * BN + nr1) * 4 + bb]);

                    bool bn0 = (gn0 < N) && (((B_nan[(size_t)gn0 * n_chunks + chunk] >> bit) & 1u) != 0u);
                    bool bn1 = (gn1 < N) && (((B_nan[(size_t)gn1 * n_chunks + chunk] >> bit) & 1u) != 0u);
                    bool hb0_0 = (gn0 < N) && (((B0_blk_mask[(size_t)gn0 * n_chunks + chunk] >> bit) & 1u) != 0u);
                    bool hb0_1 = (gn1 < N) && (((B0_blk_mask[(size_t)gn1 * n_chunks + chunk] >> bit) & 1u) != 0u);

                    // Precompute sparse CSR B0 dot products for rows gn0 & gn1 across all 2*WM tokens of this lane
                    int32_t csr0[WM][2], csr1[WM][2];
                    #pragma unroll
                    for (int j = 0; j < WM; ++j) {
                        csr0[j][0] = 0; csr0[j][1] = 0;
                        csr1[j][0] = 0; csr1[j][1] = 0;
                    }
                    if (__builtin_expect(hb0_0, 0)) {
                        int32_t pb = B0_chunk_ptr[(size_t)gn0 * n_chunks + chunk];
                        int32_t pe = B0_chunk_ptr[(size_t)gn0 * n_chunks + chunk + 1];
                        int klo = bit << 5, khi = klo + 32;
                        for (int32_t p = pb; p < pe; ++p) {
                            uint16_t kv = B0_entries[p];
                            int kc = kv >> 4;
                            if (kc < klo) continue;
                            if (kc >= khi) break;
                            int32_t b0v = (int32_t)(kv & 15u);
                            int ks = bb * 32 + (kc & 31);
                            #pragma unroll
                            for (int j = 0; j < WM; ++j) {
                                int r0 = j * 8 + tid4 * 2;
                                int32_t af0 = ((int32_t)sA2[(cur * BM + r0) * STR + ks] << 11)
                                            + ((int32_t)sA1[(cur * BM + r0) * STR + ks] << 4)
                                            + (int32_t)sA0[(cur * BM + r0) * STR + ks];
                                int32_t af1 = ((int32_t)sA2[(cur * BM + r0 + 1) * STR + ks] << 11)
                                            + ((int32_t)sA1[(cur * BM + r0 + 1) * STR + ks] << 4)
                                            + (int32_t)sA0[(cur * BM + r0 + 1) * STR + ks];
                                csr0[j][0] += af0 * b0v;
                                csr0[j][1] += af1 * b0v;
                            }
                        }
                    }
                    if (__builtin_expect(hb0_1, 0)) {
                        int32_t pb = B0_chunk_ptr[(size_t)gn1 * n_chunks + chunk];
                        int32_t pe = B0_chunk_ptr[(size_t)gn1 * n_chunks + chunk + 1];
                        int klo = bit << 5, khi = klo + 32;
                        for (int32_t p = pb; p < pe; ++p) {
                            uint16_t kv = B0_entries[p];
                            int kc = kv >> 4;
                            if (kc < klo) continue;
                            if (kc >= khi) break;
                            int32_t b0v = (int32_t)(kv & 15u);
                            int ks = bb * 32 + (kc & 31);
                            #pragma unroll
                            for (int j = 0; j < WM; ++j) {
                                int r0 = j * 8 + tid4 * 2;
                                int32_t af0 = ((int32_t)sA2[(cur * BM + r0) * STR + ks] << 11)
                                            + ((int32_t)sA1[(cur * BM + r0) * STR + ks] << 4)
                                            + (int32_t)sA0[(cur * BM + r0) * STR + ks];
                                int32_t af1 = ((int32_t)sA2[(cur * BM + r0 + 1) * STR + ks] << 11)
                                            + ((int32_t)sA1[(cur * BM + r0 + 1) * STR + ks] << 4)
                                            + (int32_t)sA0[(cur * BM + r0 + 1) * STR + ks];
                                csr1[j][0] += af0 * b0v;
                                csr1[j][1] += af1 * b0v;
                            }
                        }
                    }

                    #pragma unroll
                    for (int j = 0; j < WM; ++j) {
                        int32_t p22[4], p21[4], p11[4];
                        mma_s8_nv(p22[0], p22[1], p22[2], p22[3], w2_0, w2_1, w2_2, w2_3, x2[j][0], x2[j][1]);
                        mma_s8_nv(p21[0], p21[1], p21[2], p21[3], w2_0, w2_1, w2_2, w2_3, x1[j][0], x1[j][1]);
                        mma_s8_acc_nv(p21[0], p21[1], p21[2], p21[3], w1_0, w1_1, w1_2, w1_3, x2[j][0], x2[j][1]);
                        mma_s8_nv(p11[0], p11[1], p11[2], p11[3], w1_0, w1_1, w1_2, w1_3, x1[j][0], x1[j][1]);

                        int32_t p02[4] = {0, 0, 0, 0}, p01[4] = {0, 0, 0, 0};
                        if (__builtin_expect(has_a0, 0)) {
                            mma_s8_nv(p02[0], p02[1], p02[2], p02[3], w2_0, w2_1, w2_2, w2_3, x0[j][0], x0[j][1]);
                            mma_s8_nv(p01[0], p01[1], p01[2], p01[3], w1_0, w1_1, w1_2, w1_3, x0[j][0], x0[j][1]);
                        }

                        int r0 = j * 8 + tid4 * 2;
                        int gm0 = bm + r0, gm1 = bm + r0 + 1;
                        float sa0 = fmul_rn(decode_ue8m0(sAs[(cur * BM + r0) * 4 + bb]), kInv2p18);
                        float sa1 = fmul_rn(decode_ue8m0(sAs[(cur * BM + r0 + 1) * 4 + bb]), kInv2p18);
                        bool an0 = (gm0 < M) && (((A_nan[(size_t)gm0 * n_chunks + chunk] >> bit) & 1u) != 0u);
                        bool an1 = (gm1 < M) && (((A_nan[(size_t)gm1 * n_chunks + chunk] >> bit) & 1u) != 0u);

                        int32_t csrs[4] = {csr0[j][0], csr0[j][1], csr1[j][0], csr1[j][1]};
                        float sas[4] = {sa0, sa1, sa0, sa1};
                        float sbs[4] = {sb0, sb0, sb1, sb1};
                        bool nans[4] = {an0 || bn0, an1 || bn0, an0 || bn1, an1 || bn1};

                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            float val;
                            if (__builtin_expect(nans[q], 0)) {
                                val = u32_to_f32(0x7FC00000u);
                            } else {
                                int32_t hi32 = (p22[q] << 7) + p21[q];
                                int32_t lo32 = (p11[q] << 8) + (p02[q] << 11) + (p01[q] << 4) + csrs[q];
                                int64_t s64 = ((int64_t)hi32 << 15) + (int64_t)lo32;
                                val = __ll2float_rn(s64);
                            }
                            ch_acc[i][j][q] = fadd_rn(ch_acc[i][j][q], fmul_rn(fmul_rn(val, sas[q]), sbs[q]));
                        }
                    }
                }
            }
            int nxt = t + (STAGES - 1);
            if (nxt < n_st) {
                __syncthreads();
                issue(nxt % STAGES, b_beg + nxt * 4);
            }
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
        #pragma unroll
        for (int i = 0; i < TN_W; ++i) {
            int gn0 = bn + (warp * TN_W + i) * 16 + gid, gn1 = gn0 + 8;
            #pragma unroll
            for (int j = 0; j < WM; ++j) {
                int gm0 = bm + j * 8 + tid4 * 2, gm1 = gm0 + 1;
                if (gn0 < N && gm0 < M) D[(size_t)gm0 * N + gn0] = f32_to_bf16_rn(tot[i][j][0]);
                if (gn0 < N && gm1 < M) D[(size_t)gm1 * N + gn0] = f32_to_bf16_rn(tot[i][j][1]);
                if (gn1 < N && gm0 < M) D[(size_t)gm0 * N + gn1] = f32_to_bf16_rn(tot[i][j][2]);
                if (gn1 < N && gm1 < M) D[(size_t)gm1 * N + gn1] = f32_to_bf16_rn(tot[i][j][3]);
            }
        }
    }
}

// ============================================================================
// NVIDIA SM90a MoE MXFP4 7+7+4 Lossless Kernel (BK=256 Coalesced 128B cp.async + 6-op PTX prmt.b32)
// Supports arbitrary K % 32 == 0, arbitrary N, Me >= 0 (graph-safe!), NaN propagation!
// ============================================================================
template <int BM>
__global__ void __launch_bounds__(128) k_moe_mxfp4_774_nv(
    const int8_t* __restrict__ A2, const int8_t* __restrict__ A1, const int8_t* __restrict__ A0,
    const uint8_t* __restrict__ As, const uint32_t* __restrict__ A_nan,
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws,
    const int32_t* __restrict__ offsets,
    uint16_t* __restrict__ D, int N, int K)
{
    constexpr int STAGES = 3, BN = 64, BK = 256, BKH = 128;
    constexpr int SW_STR = BKH + 16, SA_STR = BK + 16;
    constexpr int WM = BM / 8;
    constexpr float kInv2p10 = 1.0f / 1024.0f;

    const int e = blockIdx.z;
    const int ts = offsets[e], te = offsets[e + 1];
    const int Me = te - ts;
    const int bm_loc = blockIdx.x * BM;
    if (bm_loc >= Me) return;

    const int bn = blockIdx.y * BN;
    const int nb = K >> 5, Kh = K >> 1;
    const int n_chunks = (nb + 31) >> 5;
    const int n_ch = (nb + 7) >> 3;
    const uint8_t* We = W + (size_t)e * N * Kh;
    const uint8_t* Wse = Ws + (size_t)e * N * nb;

    extern __shared__ __align__(128) uint8_t smem_moe_nv[];
    uint8_t* sW  = smem_moe_nv;
    int8_t*  sA2 = (int8_t*)(sW + STAGES * BN * SW_STR);
    int8_t*  sA1 = sA2 + STAGES * BM * SA_STR;
    int8_t*  sA0 = sA1 + STAGES * BM * SA_STR;
    uint8_t* sAs = (uint8_t*)(sA0 + STAGES * BM * SA_STR);
    uint8_t* sWs = sAs + STAGES * BM * 8;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tid4 = lane & 3;
    const int m_valid = min(BM, Me - bm_loc);
    const int wr0 = warp * 16 + gid;

    float acc[WM][4];
    #pragma unroll
    for (int j = 0; j < WM; ++j)
        for (int q = 0; q < 4; ++q) acc[j][q] = 0.0f;

    auto issue = [&](int st, int ch) {
        size_t kb = (size_t)ch * 256, khb = (size_t)ch * 128;
        int bc = min(8, nb - ch * 8);
        // sW: BN x 128B -> 512 x uint4
        int c16 = (tid & 7) << 4, r0 = tid >> 3;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int r = r0 + u * 16;
            bool ok = (bn + r < N) && (khb + c16 < (size_t)Kh);
            cp_async16_nv(sW + (st * BN + r) * SW_STR + c16, We + (size_t)(bn + r) * Kh + khb + c16, ok);
        }
        // sA: BM x 256B -> BM*16 x uint4
        constexpr int au4 = (BM * BK) >> 4;
        for (int i = tid; i < au4; i += 128) {
            int ra = i >> 4, ca = (i & 15) << 4;
            bool ok = (ra < m_valid) && (kb + ca < (size_t)K);
            size_t off = (size_t)(ts + bm_loc + ra) * K + kb + ca;
            cp_async16_nv(sA2 + (st * BM + ra) * SA_STR + ca, A2 + off, ok);
            cp_async16_nv(sA1 + (st * BM + ra) * SA_STR + ca, A1 + off, ok);
            cp_async16_nv(sA0 + (st * BM + ra) * SA_STR + ca, A0 + off, ok);
        }
        for (int r = tid; r < BM; r += 128) {
            for (int b = 0; b < 8; ++b) {
                sAs[(st * BM + r) * 8 + b] = (r < m_valid && b < bc)
                    ? As[(size_t)(ts + bm_loc + r) * nb + ch * 8 + b] : 127u;
            }
        }
        for (int r = tid; r < BN; r += 128) {
            for (int b = 0; b < 8; ++b) {
                sWs[(st * BN + r) * 8 + b] = (bn + r < N && b < bc)
                    ? Wse[(size_t)(bn + r) * nb + ch * 8 + b] : 127u;
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    int prime = min(STAGES - 1, n_ch);
    for (int p = 0; p < prime; ++p) issue(p, p);

    for (int ch = 0; ch < n_ch; ++ch) {
        int cur = ch % STAGES;
        int infl = min(STAGES - 1, n_ch - ch) - 1;
        if (infl >= 1) asm volatile("cp.async.wait_group 1;\n");
        else           asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        int bc = min(8, nb - ch * 8);
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            if (sub >= bc) break;
            int blk = ch * 8 + sub;
            int chunk = blk >> 5, bit = blk & 31;
            int woff = sub * 16 + tid4 * 2;
            uint32_t w0 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW + (cur * BN + wr0) * SW_STR + woff));
            uint32_t w1 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW + (cur * BN + wr0 + 8) * SW_STR + woff));
            uint32_t w2 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW + (cur * BN + wr0) * SW_STR + woff + 8));
            uint32_t w3 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW + (cur * BN + wr0 + 8) * SW_STR + woff + 8));

            uint8_t ws0_b = sWs[(cur * BN + wr0) * 8 + sub];
            uint8_t ws1_b = sWs[(cur * BN + wr0 + 8) * 8 + sub];
            float sb0 = decode_ue8m0(ws0_b);
            float sb1 = decode_ue8m0(ws1_b);
            bool wn0 = (ws0_b == 255u), wn1 = (ws1_b == 255u);

            int aoff = sub * 32 + tid4 * 4;
            #pragma unroll
            for (int j = 0; j < WM; ++j) {
                int mr = j * 8 + gid;
                uint32_t x2_0 = *(const uint32_t*)(sA2 + (cur * BM + mr) * SA_STR + aoff);
                uint32_t x2_1 = *(const uint32_t*)(sA2 + (cur * BM + mr) * SA_STR + aoff + 16);
                uint32_t x1_0 = *(const uint32_t*)(sA1 + (cur * BM + mr) * SA_STR + aoff);
                uint32_t x1_1 = *(const uint32_t*)(sA1 + (cur * BM + mr) * SA_STR + aoff + 16);
                uint32_t x0_0 = *(const uint32_t*)(sA0 + (cur * BM + mr) * SA_STR + aoff);
                uint32_t x0_1 = *(const uint32_t*)(sA0 + (cur * BM + mr) * SA_STR + aoff + 16);

                bool has_a0 = (__ballot_sync(0xFFFFFFFFu, (x0_0 | x0_1) != 0u) != 0u);
                int32_t p2[4], p1[4], p0[4] = {0, 0, 0, 0};
                mma_s8_nv(p2[0], p2[1], p2[2], p2[3], w0, w1, w2, w3, x2_0, x2_1);
                mma_s8_nv(p1[0], p1[1], p1[2], p1[3], w0, w1, w2, w3, x1_0, x1_1);
                if (__builtin_expect(has_a0, 0)) {
                    mma_s8_nv(p0[0], p0[1], p0[2], p0[3], w0, w1, w2, w3, x0_0, x0_1);
                }

                int r0 = j * 8 + tid4 * 2;
                int g0 = ts + bm_loc + r0, g1 = g0 + 1;
                float sa0 = fmul_rn(decode_ue8m0(sAs[(cur * BM + r0) * 8 + sub]), kInv2p10);
                float sa1 = fmul_rn(decode_ue8m0(sAs[(cur * BM + r0 + 1) * 8 + sub]), kInv2p10);
                bool an0 = (r0 < m_valid) && (A_nan != nullptr) && (((A_nan[(size_t)g0 * n_chunks + chunk] >> bit) & 1u) != 0u);
                bool an1 = (r0 + 1 < m_valid) && (A_nan != nullptr) && (((A_nan[(size_t)g1 * n_chunks + chunk] >> bit) & 1u) != 0u);

                float v0 = (an0 || wn0) ? u32_to_f32(0x7FC00000u) : __int2float_rn((p2[0] << 11) + (p1[0] << 4) + p0[0]);
                float v1 = (an1 || wn0) ? u32_to_f32(0x7FC00000u) : __int2float_rn((p2[1] << 11) + (p1[1] << 4) + p0[1]);
                float v2 = (an0 || wn1) ? u32_to_f32(0x7FC00000u) : __int2float_rn((p2[2] << 11) + (p1[2] << 4) + p0[2]);
                float v3 = (an1 || wn1) ? u32_to_f32(0x7FC00000u) : __int2float_rn((p2[3] << 11) + (p1[3] << 4) + p0[3]);

                acc[j][0] = fadd_rn(acc[j][0], fmul_rn(fmul_rn(v0, sa0), sb0));
                acc[j][1] = fadd_rn(acc[j][1], fmul_rn(fmul_rn(v1, sa1), sb0));
                acc[j][2] = fadd_rn(acc[j][2], fmul_rn(fmul_rn(v2, sa0), sb1));
                acc[j][3] = fadd_rn(acc[j][3], fmul_rn(fmul_rn(v3, sa1), sb1));
            }
        }
        int nxt = ch + (STAGES - 1);
        if (nxt < n_ch) { __syncthreads(); issue(nxt % STAGES, nxt); }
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

template <typename Fn>
static void ensure_smem_nv(Fn fn, size_t bytes) {
    if (bytes > 48 * 1024) {
        cudaFuncSetAttribute((const void*)fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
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
    auto smem_sz = [](int BN, int BM, int ST) -> size_t {
        return (size_t)ST * (2 * BN * 144 + 3 * BM * 144 + BM * 4 + BN * 4);
    };
    if (M <= 16) {
        constexpr int BN = 64, BM = 16, W = 4, ST = 3;
        size_t sm = smem_sz(BN, BM, ST);
        if (S > 1) {
            ensure_smem_nv(k_dense_774_csr_nv<BN, BM, W, ST, true>, sm);
            k_dense_774_csr_nv<BN, BM, W, ST, true><<<dim3((N + BN - 1) / BN, (M + BM - 1) / BM, S), W * 32, sm, stream>>>(
                A2, A1, A0, As, A_nan, W2, W1, B0_blk_mask, B0_chunk_ptr, B0_entries, Ws, W_nan,
                ws_buf, M, N, K, S, w_scale_rows);
            size_t MN = (size_t)M * N;
            k_reduce_split_k_bf16<<<(unsigned int)((MN + 255) / 256), 256, 0, stream>>>(ws_buf, D_out, MN, S);
        } else {
            ensure_smem_nv(k_dense_774_csr_nv<BN, BM, W, ST, false>, sm);
            k_dense_774_csr_nv<BN, BM, W, ST, false><<<dim3((N + BN - 1) / BN, (M + BM - 1) / BM, 1), W * 32, sm, stream>>>(
                A2, A1, A0, As, A_nan, W2, W1, B0_blk_mask, B0_chunk_ptr, B0_entries, Ws, W_nan,
                D_out, M, N, K, S, w_scale_rows);
        }
    } else if (M <= 64) {
        constexpr int BN = 64, BM = 64, W = 4, ST = 3;
        size_t sm = smem_sz(BN, BM, ST);
        if (S > 1) {
            ensure_smem_nv(k_dense_774_csr_nv<BN, BM, W, ST, true>, sm);
            k_dense_774_csr_nv<BN, BM, W, ST, true><<<dim3((N + BN - 1) / BN, (M + BM - 1) / BM, S), W * 32, sm, stream>>>(
                A2, A1, A0, As, A_nan, W2, W1, B0_blk_mask, B0_chunk_ptr, B0_entries, Ws, W_nan,
                ws_buf, M, N, K, S, w_scale_rows);
            size_t MN = (size_t)M * N;
            k_reduce_split_k_bf16<<<(unsigned int)((MN + 255) / 256), 256, 0, stream>>>(ws_buf, D_out, MN, S);
        } else {
            ensure_smem_nv(k_dense_774_csr_nv<BN, BM, W, ST, false>, sm);
            k_dense_774_csr_nv<BN, BM, W, ST, false><<<dim3((N + BN - 1) / BN, (M + BM - 1) / BM, 1), W * 32, sm, stream>>>(
                A2, A1, A0, As, A_nan, W2, W1, B0_blk_mask, B0_chunk_ptr, B0_entries, Ws, W_nan,
                D_out, M, N, K, S, w_scale_rows);
        }
    } else {
        constexpr int BN = 128, BM = 64, W = 8, ST = 2;
        size_t sm = smem_sz(BN, BM, ST);
        ensure_smem_nv(k_dense_774_csr_nv<BN, BM, W, ST, false>, sm);
        k_dense_774_csr_nv<BN, BM, W, ST, false><<<dim3((N + BN - 1) / BN, (M + BM - 1) / BM, 1), W * 32, sm, stream>>>(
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
    auto moe_sm = [](int BM) -> size_t {
        return (size_t)3 * (64 * 144 + 3 * BM * 272 + BM * 8 + 64 * 8);
    };
    if (T_max <= 512) {
        constexpr int BM = 8;
        size_t sm = moe_sm(BM);
        ensure_smem_nv(k_moe_mxfp4_774_nv<BM>, sm);
        dim3 grid((T_max + BM - 1) / BM, (N + 63) / 64, E);
        k_moe_mxfp4_774_nv<BM><<<grid, 128, sm, stream>>>(A2, A1, A0, As, A_nan, W_mxfp4, Ws, offsets, D_out, N, K);
    } else {
        constexpr int BM = 32;
        size_t sm = moe_sm(BM);
        ensure_smem_nv(k_moe_mxfp4_774_nv<BM>, sm);
        dim3 grid((T_max + BM - 1) / BM, (N + 63) / 64, E);
        k_moe_mxfp4_774_nv<BM><<<grid, 128, sm, stream>>>(A2, A1, A0, As, A_nan, W_mxfp4, Ws, offsets, D_out, N, K);
    }
}

} // namespace xvendor

#include "dsv41_xvendor_v2_nv.cuh"
#include "dsv41_xvendor_v4_mla.cuh"
#include "dsv41_xvendor_v4_dense.cuh"
#include "dsv41_xvendor_v4_moe.cuh"
#include "dsv41_xvendor_bindings.cuh"
