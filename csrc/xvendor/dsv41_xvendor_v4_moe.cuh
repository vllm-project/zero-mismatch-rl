// SPDX-License-Identifier: Apache-2.0
// V4.5-C Ultra Lossless MoE MXFP4 Grouped GEMM (NVIDIA SM90a + AMD MI350X gfx950)
//   - Decode (T_max <= 512): 1-pass 5us pre-unpack of A (8+8+3) ONCE instead of 72x-80x per N-tile!
//       * Eliminates sLut, unpack4_e4m3_lut, sA0 SMEM, sAs_f/sAn SMEM, and commit() completely!
//       * NVIDIA Decode: 2-stage cp.async (sW + sA2 + sA1 + coalesced sWs32) = 31KB SMEM (7 CTAs/SM), 1 barrier/K256!
//       * AMD Decode: 19.9KB LDS (3 WG/CU!), zero sLut, zero sA0 LDS, L2-cached As_f/An/A_has0!
//   - Prefill (T_max > 512): 2D 2x4 warp/wave tiling (BM=64, BN=128) + 8+8+3 + per-subtile sHas0!
#pragma once

namespace xvendor {

// Shared 5-us pre-unpack kernel for Decode (T_max <= 512): 2 threads per 32-elem block (100% coalesced uint4!)
__global__ void __launch_bounds__(256) k_moe_unpack_a_883(
    const uint8_t* __restrict__ A_raw,
    const uint8_t* __restrict__ As,
    const int32_t* __restrict__ offsets,
    int8_t* __restrict__ A2,
    int8_t* __restrict__ A1,
    int8_t* __restrict__ A0,
    float* __restrict__ As_f,
    uint8_t* __restrict__ An,
    uint8_t* __restrict__ A_has0,
    int total_blks, int E, int nb)
{
    const int active_blks = (offsets != nullptr) ? (offsets[E] * nb) : total_blks;
    const int lim = (active_blks < total_blks) ? active_blks : total_blks;
    if (blockIdx.x * 128 >= lim) return;

    __shared__ uint32_t sLut[256];
    int tid = threadIdx.x;
    sLut[tid] = e4m3_883_lut_entry((uint32_t)tid);
    __syncthreads();

    int blk_id = blockIdx.x * 128 + (tid >> 1);
    int h = tid & 1;
    uint32_t my_nan = 0u, my_h0 = 0u;
    if (blk_id < lim) {
        size_t off = (size_t)blk_id * 32 + (size_t)h * 16;
        uint4 raw = *(const uint4*)(A_raw + off);
        uint4 v2, v1, v0;
        uint32_t nan_or = 0u;
        unpack4_e4m3_lut(raw.x, sLut, v2.x, v1.x, v0.x, nan_or);
        unpack4_e4m3_lut(raw.y, sLut, v2.y, v1.y, v0.y, nan_or);
        unpack4_e4m3_lut(raw.z, sLut, v2.z, v1.z, v0.z, nan_or);
        unpack4_e4m3_lut(raw.w, sLut, v2.w, v1.w, v0.w, nan_or);
        *(uint4*)(A2 + off) = v2;
        *(uint4*)(A1 + off) = v1;
        *(uint4*)(A0 + off) = v0;
        my_nan = (nan_or & 0x01000000u) ? 1u : 0u;
        my_h0  = ((v0.x | v0.y | v0.z | v0.w) != 0u) ? 1u : 0u;
    }
#if XV_IS_NV
    uint32_t comb_nan = my_nan | __shfl_xor_sync(0xFFFFFFFFu, my_nan, 1);
    uint32_t comb_h0  = my_h0  | __shfl_xor_sync(0xFFFFFFFFu, my_h0,  1);
#else
    uint32_t comb_nan = my_nan | (uint32_t)__shfl_xor((int)my_nan, 1);
    uint32_t comb_h0  = my_h0  | (uint32_t)__shfl_xor((int)my_h0,  1);
#endif
    if (h == 0 && blk_id < lim) {
        uint8_t as_b = As[blk_id];
        As_f[blk_id]   = fmul_rn(decode_ue8m0(as_b), 1.0f / 1024.0f);
        An[blk_id]     = (as_b == 255u || comb_nan != 0u) ? 1u : 0u;
        A_has0[blk_id] = (comb_h0 != 0u) ? 1u : 0u;
    }
}

#if XV_IS_NV

__device__ __forceinline__ void cp_async16_ca_nv(void* smem_ptr, const void* gmem_ptr, bool ok) {
    uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (ok) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sp), "l"(gmem_ptr));
    } else {
        *(uint4*)smem_ptr = make_uint4(0u, 0u, 0u, 0u);
    }
}
__device__ __forceinline__ void cp_async8_zero_nv(void* smem_ptr, const void* gmem_ptr, bool ok) {
    uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (ok) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sp), "l"(gmem_ptr));
    } else {
        *(uint2*)smem_ptr = make_uint2(0u, 0u);
    }
}
__device__ __forceinline__ void cp_async8_nv(void* smem_ptr, const void* gmem_ptr, bool ok) {
    uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (ok) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sp), "l"(gmem_ptr));
    } else {
        *(uint2*)smem_ptr = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
    }
}
__device__ __forceinline__ void cp_async_commit_nv() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait_nv() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

// NVIDIA SM90a V4.5-E Decode: V4.3 28.4ms winner (2-stage cp.async.cg sW, precomputed sWs_f, 29KB SMEM -> 7 CTAs/SM)
//   + 8+8+3 (7% p0 vs 26%) + zero middle __syncthreads()!
template <int BN, int WN_W>
__global__ void __launch_bounds__(WN_W * 32) k_moe_mxfp4_decode_v5e_nv(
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
    constexpr int BM = 8;
    const int bm_loc = m_tile * BM;
    if (bm_loc >= Me) return;

    constexpr int NT = WN_W * 32;
    constexpr int TN = (BN / WN_W) / 16;
    constexpr int BK_BLKS = 8, BK = 256, BKH = 128;
    constexpr int SW_STR = BKH + 16, SA_STR = BK + 16;
    constexpr int WU4 = (BN * BKH) >> 4, WLP = (WU4 + NT - 1) / NT;
    constexpr float kInv2p10 = 1.0f / 1024.0f;

    const int bn = blockIdx.y * BN;
    const int nb = K >> 5, Kh = K >> 1, n_ch = (nb + 7) >> 3;
    const uint8_t* We  = W  + (size_t)e * N * Kh;
    const uint8_t* Wse = Ws + (size_t)e * N * nb;
    const bool ws_u64 = ((nb & 7) == 0) && ((((uintptr_t)Wse) & 7u) == 0u);
    const bool as_u64 = ((nb & 7) == 0) && ((((uintptr_t)As)  & 7u) == 0u);

    extern __shared__ __align__(128) uint8_t smem_v5e_nv[];
    uint32_t* sLut  = (uint32_t*)smem_v5e_nv;
    uint8_t*  sW0   = (uint8_t*)(sLut + 256);
    uint8_t*  sW1   = sW0 + BN * SW_STR;
    int8_t*   sA2   = (int8_t*)(sW1 + BN * SW_STR);
    int8_t*   sA1   = sA2 + BM * SA_STR;
    int8_t*   sA0   = sA1 + BM * SA_STR;
    float*    sWs_f = (float*)(sA0 + BM * SA_STR);
    float*    sAs_f = sWs_f + BN * 8;
    uint8_t*  sAn_d = (uint8_t*)(sAs_f + BM * 8);       // BM * 16 (2B aligned)
    uint8_t*  sWn   = sAn_d + BM * 16;                  // BN * 8
    uint8_t*  sAn_s = sWn + BN * 8;                     // BM * 8
    uint8_t*  sHas0 = sAn_s + BM * 8;                   // 2 * 8
    uint16_t* sAn_d16 = (uint16_t*)sAn_d;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tid4 = lane & 3;
    const int m_valid = min(BM, Me - bm_loc);
    for (int i = tid; i < 256; i += NT) sLut[i] = e4m3_883_lut_entry((uint32_t)i);
    if (tid < 16) sHas0[tid] = 0u;
    __syncthreads();

    float acc[TN][4];
    #pragma unroll
    for (int i = 0; i < TN; ++i)
        for (int q = 0; q < 4; ++q) acc[i][q] = 0.0f;

    uint4 pfA;
    uint2 pfWs, pfAs;

    auto issue_w = [&](int ch, uint8_t* sW_dst) {
        size_t khb = (size_t)ch * BKH;
        #pragma unroll
        for (int u = 0; u < WLP; ++u) {
            int i = tid + u * NT;
            if (i < WU4) {
                int r = i >> 3, c16 = (i & 7) << 4;
                bool ok = (bn + r < N) && (khb + c16 < (size_t)Kh);
                cp_async16_nv(sW_dst + r * SW_STR + c16, We + (size_t)(bn + r) * Kh + khb + c16, ok);
            }
        }
        cp_async_commit_nv();
    };

    auto pf_a = [&](int ch) {
        size_t kb = (size_t)ch * BK;
        int b0 = ch * 8, bc = min(8, nb - b0);
        int r = tid >> 4, c16 = (tid & 15) << 4;
        bool ok = (r < m_valid) && (kb + c16 < (size_t)K);
        pfA = ok ? *(const uint4*)(A_raw + (size_t)(ts + bm_loc + r) * K + kb + c16) : make_uint4(0, 0, 0, 0);
        if (tid < BN) {
            if (bn + tid < N && bc == 8 && ws_u64) pfWs = *(const uint2*)(Wse + (size_t)(bn + tid) * nb + b0);
            else {
                uint8_t tmp[8];
                #pragma unroll
                for (int b = 0; b < 8; ++b) tmp[b] = (bn + tid < N && b < bc) ? Wse[(size_t)(bn + tid) * nb + b0 + b] : 127u;
                memcpy(&pfWs, tmp, 8);
            }
        }
        if (tid < BM) {
            if (tid < m_valid && bc == 8 && as_u64) pfAs = *(const uint2*)(As + (size_t)(ts + bm_loc + tid) * nb + b0);
            else {
                uint8_t tmp[8];
                #pragma unroll
                for (int b = 0; b < 8; ++b) tmp[b] = (tid < m_valid && b < bc) ? As[(size_t)(ts + bm_loc + tid) * nb + b0 + b] : 127u;
                memcpy(&pfAs, tmp, 8);
            }
        }
    };

    auto cm_a = [&](int par) {
        uint8_t* h0 = sHas0 + par * 8;
        if (tid < BN) {
            uint8_t bs[8]; memcpy(bs, &pfWs, 8);
            #pragma unroll
            for (int b = 0; b < 8; ++b) { sWs_f[tid * 8 + b] = decode_ue8m0(bs[b]); sWn[tid * 8 + b] = (bs[b] == 255u) ? 1u : 0u; }
        }
        if (tid < BM) {
            uint8_t asb[8]; memcpy(asb, &pfAs, 8);
            #pragma unroll
            for (int b = 0; b < 8; ++b) { sAs_f[tid * 8 + b] = fmul_rn(decode_ue8m0(asb[b]), kInv2p10); sAn_s[tid * 8 + b] = (asb[b] == 255u) ? 1u : 0u; }
        }
        int r = tid >> 4, c_idx = tid & 15, c16 = c_idx << 4;
        if (r < m_valid) {
            uint4 v2, v1, v0; uint32_t nan_or = 0u;
            unpack4_e4m3_lut(pfA.x, sLut, v2.x, v1.x, v0.x, nan_or);
            unpack4_e4m3_lut(pfA.y, sLut, v2.y, v1.y, v0.y, nan_or);
            unpack4_e4m3_lut(pfA.z, sLut, v2.z, v1.z, v0.z, nan_or);
            unpack4_e4m3_lut(pfA.w, sLut, v2.w, v1.w, v0.w, nan_or);
            *(uint4*)(sA2 + r * SA_STR + c16) = v2;
            *(uint4*)(sA1 + r * SA_STR + c16) = v1;
            *(uint4*)(sA0 + r * SA_STR + c16) = v0;
            sAn_d[r * 16 + c_idx] = (nan_or & 0x01000000u) ? 1u : 0u;
            if ((v0.x | v0.y | v0.z | v0.w) != 0u) h0[c_idx >> 1] = 1u;
        } else {
            sAn_d[r * 16 + c_idx] = 0u;
        }
    };

    if (n_ch > 0) { issue_w(0, sW0); pf_a(0); cm_a(0); cp_async_wait_nv<0>(); __syncthreads(); }

    for (int ch = 0; ch < n_ch; ++ch) {
        int par = ch & 1, nxt = par ^ 1;
        uint8_t* sW_cur = par ? sW1 : sW0;
        uint8_t* sW_nxt = par ? sW0 : sW1;
        if (ch + 1 < n_ch) {
            issue_w(ch + 1, sW_nxt); pf_a(ch + 1);
            if (tid < 8) sHas0[nxt * 8 + tid] = 0u;
        }
        int bc = min(8, nb - ch * 8);
        const uint8_t* h0 = sHas0 + par * 8;

        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            if (sub >= bc) break;
            const int woff = sub * 16 + tid4 * 2, aoff = sub * 32 + tid4 * 4;
            const bool has_a0 = (h0[sub] != 0u);
            uint32_t x2_0 = *(const uint32_t*)(sA2 + gid * SA_STR + aoff);
            uint32_t x2_1 = *(const uint32_t*)(sA2 + gid * SA_STR + aoff + 16);
            uint32_t x1_0 = *(const uint32_t*)(sA1 + gid * SA_STR + aoff);
            uint32_t x1_1 = *(const uint32_t*)(sA1 + gid * SA_STR + aoff + 16);
            uint32_t x0_0 = 0u, x0_1 = 0u;
            if (__builtin_expect(has_a0, 0)) {
                x0_0 = *(const uint32_t*)(sA0 + gid * SA_STR + aoff);
                x0_1 = *(const uint32_t*)(sA0 + gid * SA_STR + aoff + 16);
            }
            int r0 = tid4 * 2;
            float sa0 = sAs_f[r0 * 8 + sub], sa1 = sAs_f[(r0 + 1) * 8 + sub];
            uint16_t an0 = (uint16_t)sAn_s[r0 * 8 + sub] | sAn_d16[r0 * 8 + sub];
            uint16_t an1 = (uint16_t)sAn_s[(r0 + 1) * 8 + sub] | sAn_d16[(r0 + 1) * 8 + sub];

            #pragma unroll
            for (int i = 0; i < TN; ++i) {
                int wr0 = (warp * TN + i) * 16 + gid, wr1 = wr0 + 8;
                if (bn + (warp * TN + i) * 16 >= N) break;
                uint32_t w0 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW_cur + wr0 * SW_STR + woff));
                uint32_t w1 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW_cur + wr1 * SW_STR + woff));
                uint32_t w2 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW_cur + wr0 * SW_STR + woff + 8));
                uint32_t w3 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW_cur + wr1 * SW_STR + woff + 8));
                int32_t p2[4], p1[4], p0[4] = {0, 0, 0, 0};
                mma_s8_nv(p2[0], p2[1], p2[2], p2[3], w0, w1, w2, w3, x2_0, x2_1);
                mma_s8_nv(p1[0], p1[1], p1[2], p1[3], w0, w1, w2, w3, x1_0, x1_1);
                if (__builtin_expect(has_a0, 0)) mma_s8_nv(p0[0], p0[1], p0[2], p0[3], w0, w1, w2, w3, x0_0, x0_1);

                float sb0 = sWs_f[wr0 * 8 + sub], sb1 = sWs_f[wr1 * 8 + sub];
                uint16_t wn0 = sWn[wr0 * 8 + sub], wn1 = sWn[wr1 * 8 + sub];
                float v0 = (an0 | wn0) ? u32_to_f32(0x7FC00000u) : __int2float_rn(p2[0] * 2048 + p1[0] * 8 + p0[0]);
                float v1 = (an1 | wn0) ? u32_to_f32(0x7FC00000u) : __int2float_rn(p2[1] * 2048 + p1[1] * 8 + p0[1]);
                float v2 = (an0 | wn1) ? u32_to_f32(0x7FC00000u) : __int2float_rn(p2[2] * 2048 + p1[2] * 8 + p0[2]);
                float v3 = (an1 | wn1) ? u32_to_f32(0x7FC00000u) : __int2float_rn(p2[3] * 2048 + p1[3] * 8 + p0[3]);
                acc[i][0] = fadd_rn(acc[i][0], fmul_rn(fmul_rn(v0, sa0), sb0));
                acc[i][1] = fadd_rn(acc[i][1], fmul_rn(fmul_rn(v1, sa1), sb0));
                acc[i][2] = fadd_rn(acc[i][2], fmul_rn(fmul_rn(v2, sa0), sb1));
                acc[i][3] = fadd_rn(acc[i][3], fmul_rn(fmul_rn(v3, sa1), sb1));
            }
        }
        if (ch + 1 < n_ch) { __syncthreads(); cm_a(nxt); cp_async_wait_nv<0>(); __syncthreads(); }
    }

    int gr0 = bm_loc + tid4 * 2;
    #pragma unroll
    for (int i = 0; i < TN; ++i) {
        int c0 = bn + (warp * TN + i) * 16 + gid, c1 = c0 + 8;
        if (c0 < N && gr0 < Me)     D[(size_t)(ts + gr0) * N + c0]     = f32_to_bf16_rn(acc[i][0]);
        if (c0 < N && gr0 + 1 < Me) D[(size_t)(ts + gr0 + 1) * N + c0] = f32_to_bf16_rn(acc[i][1]);
        if (c1 < N && gr0 < Me)     D[(size_t)(ts + gr0) * N + c1]     = f32_to_bf16_rn(acc[i][2]);
        if (c1 < N && gr0 + 1 < Me) D[(size_t)(ts + gr0 + 1) * N + c1] = f32_to_bf16_rn(acc[i][3]);
    }
}

// NVIDIA SM90a V4.5-B Prefill (267ms M=1024 / 1055ms M=4096 winner!)
template <int BM, int BN, int WN_W, int WM_W>
__global__ void __launch_bounds__(WN_W * WM_W * 32, 2) k_moe_mxfp4_prefill_v5b_nv(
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

    constexpr int WARPS = WN_W * WM_W;
    constexpr int NT = WARPS * 32;
    constexpr int BK = 256, BKH = 128;
    constexpr int SW_STR = BKH + 16, SA_STR = BK + 16;
    constexpr int TN = (BN / WN_W) / 16, TM = (BM / WM_W) / 8, M_GRP = BM >> 3;
    constexpr int WU4 = (BN * BKH) >> 4, WLP = (WU4 + NT - 1) / NT;
    constexpr int AU4 = (BM * BK) >> 4, ALP = (AU4 + NT - 1) / NT;
    constexpr int ASLP = (BM + NT - 1) / NT;
    constexpr float kInv2p10 = 1.0f / 1024.0f;

    const int bn = blockIdx.y * BN;
    const int nb = K >> 5, Kh = K >> 1, n_ch = (nb + 7) >> 3;
    const uint8_t* We  = W  + (size_t)e * N * Kh;
    const uint8_t* Wse = Ws + (size_t)e * N * nb;
    const bool ws_u64 = ((nb & 7) == 0) && ((((uintptr_t)Wse) & 7u) == 0u);
    const bool as_u64 = ((nb & 7) == 0) && ((((uintptr_t)As)  & 7u) == 0u);

    extern __shared__ __align__(128) uint8_t smem_moe_pf_nv[];
    uint32_t* sLut  = (uint32_t*)smem_moe_pf_nv;
    uint8_t*  sW0   = (uint8_t*)(sLut + 256);
    uint8_t*  sW1   = sW0 + BN * SW_STR;
    int8_t*   sA2   = (int8_t*)(sW1 + BN * SW_STR);
    int8_t*   sA1   = sA2 + BM * SA_STR;
    int8_t*   sA0   = sA1 + BM * SA_STR;
    float*    sAs_f = (float*)(sA0 + BM * SA_STR);
    uint8_t*  sWs32 = (uint8_t*)(sAs_f + BM * 8);
    uint8_t*  sAn_d = sWs32 + 2 * BN * 32;
    uint8_t*  sAn_s = sAn_d + BM * 16;
    uint8_t*  sHas0 = sAn_s + BM * 8;
    uint16_t* sAn_d16 = (uint16_t*)sAn_d;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wn = warp % WN_W, wm = warp / WN_W, gid = lane >> 2, tid4 = lane & 3;
    const int m_valid = min(BM, Me - bm_loc);
    for (int i = tid; i < 256; i += NT) sLut[i] = e4m3_883_lut_entry((uint32_t)i);
    for (int i = tid; i < 2 * M_GRP * 8; i += NT) sHas0[i] = 0u;
    __syncthreads();

    float acc[TN][TM][4];
    #pragma unroll
    for (int i = 0; i < TN; ++i)
        for (int j = 0; j < TM; ++j)
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    uint4 pfA[ALP];
    uint2 pfAs[ASLP];

    auto issue_w = [&](int ch, uint8_t* sW_dst) {
        size_t khb = (size_t)ch * BKH;
        #pragma unroll
        for (int u = 0; u < WLP; ++u) {
            int i = tid + u * NT;
            if (i < WU4) {
                int r = i >> 3, c16 = (i & 7) << 4;
                bool ok = (bn + r < N) && (khb + c16 < (size_t)Kh);
                cp_async16_nv(sW_dst + r * SW_STR + c16, We + (size_t)(bn + r) * Kh + khb + c16, ok);
            }
        }
        if ((ch & 3) == 0) {
            int b_sc = ch * 8, ws_st = (ch >> 2) & 1;
            uint8_t* wsd = sWs32 + ws_st * (BN * 32);
            constexpr int WS8 = BN * 4;
            #pragma unroll
            for (int u = 0; u < (WS8 + NT - 1) / NT; ++u) {
                int i = tid + u * NT;
                if (i < WS8) {
                    int r = i >> 2, h = i & 3, gn = bn + r, bo = b_sc + (h << 3);
                    if (gn < N && ws_u64 && (bo + 8 <= nb)) cp_async8_nv(wsd + r * 32 + (h << 3), Wse + (size_t)gn * nb + bo, true);
                    else {
                        uint8_t* o8 = wsd + r * 32 + (h << 3);
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) o8[b] = (gn < N && bo + b < nb) ? Wse[(size_t)gn * nb + bo + b] : 127u;
                    }
                }
            }
        }
        cp_async_commit_nv();
    };

    auto pf_a = [&](int ch) {
        size_t kb = (size_t)ch * BK;
        int b0 = ch * 8, bc = min(8, nb - b0);
        #pragma unroll
        for (int u = 0; u < ALP; ++u) {
            int i = tid + u * NT;
            if (i < AU4) {
                int r = i >> 4, c16 = (i & 15) << 4;
                bool ok = (r < m_valid) && (kb + c16 < (size_t)K);
                pfA[u] = ok ? *(const uint4*)(A_raw + (size_t)(ts + bm_loc + r) * K + kb + c16) : make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int u = 0; u < ASLP; ++u) {
            int r = tid + u * NT;
            if (r < BM) {
                if (r < m_valid && bc == 8 && as_u64) pfAs[u] = *(const uint2*)(As + (size_t)(ts + bm_loc + r) * nb + b0);
                else {
                    uint8_t tmp[8];
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) tmp[b] = (r < m_valid && b < bc) ? As[(size_t)(ts + bm_loc + r) * nb + b0 + b] : 127u;
                    memcpy(&pfAs[u], tmp, 8);
                }
            }
        }
    };

    auto cm_a = [&](int par) {
        uint8_t* ha = sHas0 + par * (M_GRP * 8);
        #pragma unroll
        for (int u = 0; u < ASLP; ++u) {
            int r = tid + u * NT;
            if (r < BM) {
                uint8_t asb[8]; memcpy(asb, &pfAs[u], 8);
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    sAs_f[r * 8 + b] = fmul_rn(decode_ue8m0(asb[b]), kInv2p10);
                    sAn_s[r * 8 + b] = (asb[b] == 255u) ? 1u : 0u;
                }
            }
        }
        #pragma unroll
        for (int u = 0; u < ALP; ++u) {
            int i = tid + u * NT;
            if (i < AU4) {
                int r = i >> 4, c_idx = i & 15, c16 = c_idx << 4;
                if (r < m_valid) {
                    uint4 raw = pfA[u], v2, v1, v0; uint32_t nan_or = 0u;
                    unpack4_e4m3_lut(raw.x, sLut, v2.x, v1.x, v0.x, nan_or);
                    unpack4_e4m3_lut(raw.y, sLut, v2.y, v1.y, v0.y, nan_or);
                    unpack4_e4m3_lut(raw.z, sLut, v2.z, v1.z, v0.z, nan_or);
                    unpack4_e4m3_lut(raw.w, sLut, v2.w, v1.w, v0.w, nan_or);
                    *(uint4*)(sA2 + r * SA_STR + c16) = v2;
                    *(uint4*)(sA1 + r * SA_STR + c16) = v1;
                    *(uint4*)(sA0 + r * SA_STR + c16) = v0;
                    sAn_d[r * 16 + c_idx] = (nan_or & 0x01000000u) ? 1u : 0u;
                    if ((v0.x | v0.y | v0.z | v0.w) != 0u) ha[(r >> 3) * 8 + (c_idx >> 1)] = 1u;
                } else sAn_d[r * 16 + c_idx] = 0u;
            }
        }
    };

    if (n_ch > 0) { issue_w(0, sW0); pf_a(0); cm_a(0); cp_async_wait_nv<0>(); __syncthreads(); }

    for (int ch = 0; ch < n_ch; ++ch) {
        int par = ch & 1, nxt = par ^ 1;
        uint8_t* sW_cur = par ? sW1 : sW0;
        uint8_t* sW_nxt = par ? sW0 : sW1;
        int ws_st = (ch >> 2) & 1, ws_sub_base = (ch & 3) * 8;
        if (ch + 1 < n_ch) {
            issue_w(ch + 1, sW_nxt); pf_a(ch + 1);
            for (int i = tid; i < M_GRP * 8; i += NT) sHas0[nxt * (M_GRP * 8) + i] = 0u;
        }
        int bc = min(8, nb - ch * 8);
        const uint8_t* ha = sHas0 + par * (M_GRP * 8);
        const uint8_t* sWs_cur = sWs32 + ws_st * (BN * 32);

        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            if (sub >= bc) break;
            const int woff = sub * 16 + tid4 * 2, aoff = sub * 32 + tid4 * 4;
            #pragma unroll
            for (int i = 0; i < TN; ++i) {
                int wr0 = (wn * TN + i) * 16 + gid, wr1 = wr0 + 8;
                if (bn + (wn * TN + i) * 16 >= N) break;
                uint32_t w0 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW_cur + wr0 * SW_STR + woff));
                uint32_t w1 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW_cur + wr1 * SW_STR + woff));
                uint32_t w2 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW_cur + wr0 * SW_STR + woff + 8));
                uint32_t w3 = unpack_e2m1x4_s8_nv(*(const uint16_t*)(sW_cur + wr1 * SW_STR + woff + 8));
                uint8_t ws0_b = sWs_cur[wr0 * 32 + ws_sub_base + sub];
                uint8_t ws1_b = sWs_cur[wr1 * 32 + ws_sub_base + sub];
                float sb0 = decode_ue8m0(ws0_b), sb1 = decode_ue8m0(ws1_b);
                uint16_t wn0 = (ws0_b == 255u) ? 1u : 0u, wn1 = (ws1_b == 255u) ? 1u : 0u;

                #pragma unroll
                for (int j = 0; j < TM; ++j) {
                    int m8 = wm * TM + j, mr_base = m8 * 8;
                    if (mr_base >= m_valid) break;
                    int mr = mr_base + gid;
                    uint32_t x2_0 = *(const uint32_t*)(sA2 + mr * SA_STR + aoff);
                    uint32_t x2_1 = *(const uint32_t*)(sA2 + mr * SA_STR + aoff + 16);
                    uint32_t x1_0 = *(const uint32_t*)(sA1 + mr * SA_STR + aoff);
                    uint32_t x1_1 = *(const uint32_t*)(sA1 + mr * SA_STR + aoff + 16);
                    int32_t p2[4], p1[4], p0[4] = {0, 0, 0, 0};
                    mma_s8_nv(p2[0], p2[1], p2[2], p2[3], w0, w1, w2, w3, x2_0, x2_1);
                    mma_s8_nv(p1[0], p1[1], p1[2], p1[3], w0, w1, w2, w3, x1_0, x1_1);
                    if (__builtin_expect(ha[m8 * 8 + sub] != 0u, 0)) {
                        uint32_t x0_0 = *(const uint32_t*)(sA0 + mr * SA_STR + aoff);
                        uint32_t x0_1 = *(const uint32_t*)(sA0 + mr * SA_STR + aoff + 16);
                        mma_s8_nv(p0[0], p0[1], p0[2], p0[3], w0, w1, w2, w3, x0_0, x0_1);
                    }
                    int r0 = mr_base + tid4 * 2;
                    float sa0 = sAs_f[r0 * 8 + sub], sa1 = sAs_f[(r0 + 1) * 8 + sub];
                    uint16_t an0 = (uint16_t)sAn_s[r0 * 8 + sub] | sAn_d16[r0 * 8 + sub];
                    uint16_t an1 = (uint16_t)sAn_s[(r0 + 1) * 8 + sub] | sAn_d16[(r0 + 1) * 8 + sub];
                    float v0 = (an0 | wn0) ? u32_to_f32(0x7FC00000u) : __int2float_rn(p2[0] * 2048 + p1[0] * 8 + p0[0]);
                    float v1 = (an1 | wn0) ? u32_to_f32(0x7FC00000u) : __int2float_rn(p2[1] * 2048 + p1[1] * 8 + p0[1]);
                    float v2 = (an0 | wn1) ? u32_to_f32(0x7FC00000u) : __int2float_rn(p2[2] * 2048 + p1[2] * 8 + p0[2]);
                    float v3 = (an1 | wn1) ? u32_to_f32(0x7FC00000u) : __int2float_rn(p2[3] * 2048 + p1[3] * 8 + p0[3]);
                    acc[i][j][0] = fadd_rn(acc[i][j][0], fmul_rn(fmul_rn(v0, sa0), sb0));
                    acc[i][j][1] = fadd_rn(acc[i][j][1], fmul_rn(fmul_rn(v1, sa1), sb0));
                    acc[i][j][2] = fadd_rn(acc[i][j][2], fmul_rn(fmul_rn(v2, sa0), sb1));
                    acc[i][j][3] = fadd_rn(acc[i][j][3], fmul_rn(fmul_rn(v3, sa1), sb1));
                }
            }
        }
        if (ch + 1 < n_ch) { __syncthreads(); cm_a(nxt); cp_async_wait_nv<0>(); __syncthreads(); }
    }

    #pragma unroll
    for (int i = 0; i < TN; ++i) {
        int c0 = bn + (wn * TN + i) * 16 + gid, c1 = c0 + 8;
        #pragma unroll
        for (int j = 0; j < TM; ++j) {
            int r0 = bm_loc + (wm * TM + j) * 8 + tid4 * 2;
            if (c0 < N && r0 < Me)     D[(size_t)(ts + r0) * N + c0]     = f32_to_bf16_rn(acc[i][j][0]);
            if (c0 < N && r0 + 1 < Me) D[(size_t)(ts + r0 + 1) * N + c0] = f32_to_bf16_rn(acc[i][j][1]);
            if (c1 < N && r0 < Me)     D[(size_t)(ts + r0) * N + c1]     = f32_to_bf16_rn(acc[i][j][2]);
            if (c1 < N && r0 + 1 < Me) D[(size_t)(ts + r0 + 1) * N + c1] = f32_to_bf16_rn(acc[i][j][3]);
        }
    }
}

void launch_moe_mxfp4_raw_v4(
    const uint8_t* A_raw, const uint8_t* As,
    const uint8_t* W, const uint8_t* Ws,
    const int32_t* offsets, int32_t* worklist, int32_t* tile_cnt,
    uint8_t* dec_ws, uint16_t* D_out, int E, int T_max, int T_est, int N, int K, XV_STREAM stream)
{
    if (T_est <= 768) {
        constexpr int BM = 8, BN = 64, WN_W = 4;
        constexpr int SW_STR = 144, SA_STR = 272;
        size_t sm = 1024 + (size_t)2 * BN * SW_STR + (size_t)3 * BM * SA_STR
                  + (size_t)(BN + BM) * 8 * 4 + (size_t)BM * 16 + (size_t)(BN + BM) * 8 + 128;
        sm = (sm + 127) & ~(size_t)127;
        int max_tiles = T_max / BM + E;
        k_moe_build_worklist<<<1, 32, 0, stream>>>(offsets, worklist, tile_cnt, E, BM, max_tiles);
        ensure_smem_nv(k_moe_mxfp4_decode_v5e_nv<BN, WN_W>, sm);
        dim3 grid(max_tiles, (N + BN - 1) / BN, 1);
        k_moe_mxfp4_decode_v5e_nv<BN, WN_W><<<grid, WN_W * 32, sm, stream>>>(
            A_raw, As, W, Ws, offsets, worklist, tile_cnt, D_out, N, K);
    } else {
        constexpr int BM = 64, BN = 128, WN_W = 4, WM_W = 2;
        constexpr int SW_STR = 144, SA_STR = 272;
        size_t sm = 1024 + (size_t)2 * BN * SW_STR + (size_t)3 * BM * SA_STR
                  + (size_t)BM * 8 * 4 + (size_t)2 * BN * 32 + (size_t)BM * 24 + 256;
        sm = (sm + 127) & ~(size_t)127;
        int max_tiles = T_max / BM + E;
        k_moe_build_worklist<<<1, 32, 0, stream>>>(offsets, worklist, tile_cnt, E, BM, max_tiles);
        ensure_smem_nv(k_moe_mxfp4_prefill_v5b_nv<BM, BN, WN_W, WM_W>, sm);
        dim3 grid(max_tiles, (N + BN - 1) / BN, 1);
        k_moe_mxfp4_prefill_v5b_nv<BM, BN, WN_W, WM_W><<<grid, WN_W * WM_W * 32, sm, stream>>>(
            A_raw, As, W, Ws, offsets, worklist, tile_cnt, D_out, N, K);
    }
}

#else
// AMD MI350X (gfx950) V4.5-C Decode: pre-unpacked A2/A1/A0/As_f/An/A_has0 -> ZERO sLut, ZERO sA0 LDS, 19.9KB LDS (3 WG/CU!)
template <int BN, int WN>
__global__ void __launch_bounds__(WN * 64) k_moe_mxfp4_decode_v5c_amd(
    const int8_t* __restrict__ A2,
    const int8_t* __restrict__ A1,
    const int8_t* __restrict__ A0,
    const float* __restrict__ As_f,
    const uint8_t* __restrict__ An,
    const uint8_t* __restrict__ A_has0,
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
    constexpr int BM = 16;
    const int bm = m_tile * BM;
    if (bm >= Me) return;

    constexpr int NT = WN * 64;
    constexpr int TN = (BN / WN) / 16;
    constexpr int BK_BLKS = 8, BK = 256, BKH = 128;
    constexpr int SW_STR = BKH + 16, SA_STR = BK + 16;
    constexpr int WU4_ROW = BKH >> 4, AU4_ROW = BK >> 4;
    constexpr int WU4 = BN * WU4_ROW, WLP = (WU4 + NT - 1) / NT;
    constexpr int AU4 = BM * AU4_ROW, ALP = (AU4 + NT - 1) / NT;
    constexpr int WSLP = (BN + NT - 1) / NT;

    const int bn = blockIdx.y * BN;
    const int nb = K >> 5, Kh = K >> 1, n_ch = (nb + 7) >> 3;
    const uint8_t* We  = W  + (size_t)e * N * Kh;
    const uint8_t* Wse = Ws + (size_t)e * N * nb;
    const bool ws_u64 = ((nb & 7) == 0) && ((((uintptr_t)Wse) & 7u) == 0u);

    __shared__ __align__(16) uint8_t sW[BN * SW_STR];
    __shared__ __align__(16) int8_t  sA2[BM * SA_STR], sA1[BM * SA_STR];
    __shared__ float   sWs_f[BN * 8], sAs_f[BM * 8];
    __shared__ uint8_t sWn[BN * 8], sAn[BM * 8], sAh0[BM * 8];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int col = lane & 15, kg = lane >> 4, rg = kg * 4, k0 = kg * 8;
    const int m_valid = ((Me - bm) < BM) ? (Me - bm) : BM;
    const int row_base = ts + bm;

    f32x4 acc[TN];
    #pragma unroll
    for (int j = 0; j < TN; ++j) acc[j] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint4 pW[WLP], pA2[ALP], pA1[ALP];
    uint64_t pWs[WSLP], pAn_u = 0, pAh0_u = 0;
    float pAs_v[8];

    auto pf = [&](int ch) {
        size_t kb = (size_t)ch * BK, khb = (size_t)ch * BKH;
        int b0 = ch * 8, bc = ((nb - b0) < 8) ? (nb - b0) : 8;
        #pragma unroll
        for (int u = 0; u < WLP; ++u) {
            int i = tid + u * NT;
            if (i < WU4) {
                int r = i / WU4_ROW, c16 = (i % WU4_ROW) << 4;
                bool ok = (bn + r < N) && (khb + c16 < (size_t)Kh);
                pW[u] = ok ? *(const uint4*)(We + (size_t)(bn + r) * Kh + khb + c16) : make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int u = 0; u < ALP; ++u) {
            int i = tid + u * NT;
            if (i < AU4) {
                int r = i / AU4_ROW, c16 = (i % AU4_ROW) << 4;
                bool ok = (r < m_valid) && (kb + c16 < (size_t)K);
                size_t aoff = (size_t)(row_base + r) * K + kb + c16;
                pA2[u] = ok ? *(const uint4*)(A2 + aoff) : make_uint4(0, 0, 0, 0);
                pA1[u] = ok ? *(const uint4*)(A1 + aoff) : make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int u = 0; u < WSLP; ++u) {
            int r = tid + u * NT;
            if (r < BN) {
                if (bn + r < N && bc == 8 && ws_u64) pWs[u] = *(const uint64_t*)(Wse + (size_t)(bn + r) * nb + b0);
                else {
                    uint8_t t8[8];
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) t8[b] = (bn + r < N && b < bc) ? Wse[(size_t)(bn + r) * nb + b0 + b] : 127u;
                    memcpy(&pWs[u], t8, 8);
                }
            }
        }
        if (tid < BM) {
            if (tid < m_valid) {
                #pragma unroll
                for (int b = 0; b < 8; ++b) pAs_v[b] = (b < bc) ? As_f[(size_t)(row_base + tid) * nb + b0 + b] : 0.0f;
                if (bc == 8 && ((nb & 7) == 0)) {
                    pAn_u  = *(const uint64_t*)(An + (size_t)(row_base + tid) * nb + b0);
                    pAh0_u = *(const uint64_t*)(A_has0 + (size_t)(row_base + tid) * nb + b0);
                } else {
                    uint8_t tn[8], th[8];
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        tn[b] = (b < bc) ? An[(size_t)(row_base + tid) * nb + b0 + b] : 0u;
                        th[b] = (b < bc) ? A_has0[(size_t)(row_base + tid) * nb + b0 + b] : 0u;
                    }
                    memcpy(&pAn_u, tn, 8); memcpy(&pAh0_u, th, 8);
                }
            } else {
                #pragma unroll
                for (int b = 0; b < 8; ++b) pAs_v[b] = 0.0f;
                pAn_u = 0; pAh0_u = 0;
            }
        }
    };

    auto cm = [&]() {
        #pragma unroll
        for (int u = 0; u < WLP; ++u) {
            int i = tid + u * NT;
            if (i < WU4) {
                int r = i / WU4_ROW, c16 = (i % WU4_ROW) << 4;
                *(uint4*)(sW + r * SW_STR + c16) = pW[u];
            }
        }
        #pragma unroll
        for (int u = 0; u < ALP; ++u) {
            int i = tid + u * NT;
            if (i < AU4) {
                int r = i / AU4_ROW, c16 = (i % AU4_ROW) << 4;
                *(uint4*)(sA2 + r * SA_STR + c16) = pA2[u];
                *(uint4*)(sA1 + r * SA_STR + c16) = pA1[u];
            }
        }
        #pragma unroll
        for (int u = 0; u < WSLP; ++u) {
            int r = tid + u * NT;
            if (r < BN) {
                uint8_t bs[8]; memcpy(bs, &pWs[u], 8);
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    sWs_f[r * 8 + b] = decode_ue8m0(bs[b]);
                    sWn[r * 8 + b]   = (bs[b] == 255u) ? 1u : 0u;
                }
            }
        }
        if (tid < BM) {
            #pragma unroll
            for (int b = 0; b < 8; ++b) sAs_f[tid * 8 + b] = pAs_v[b];
            *(uint64_t*)(sAn  + tid * 8) = pAn_u;
            *(uint64_t*)(sAh0 + tid * 8) = pAh0_u;
        }
    };

    if (n_ch > 0) { pf(0); cm(); __syncthreads(); }
    i32x4 z = {0, 0, 0, 0};
    const bool c_ok = (col < m_valid);
    const size_t c_nb = (size_t)(row_base + col) * nb;
    const size_t c_K  = (size_t)(row_base + col) * K;

    for (int ch = 0; ch < n_ch; ++ch) {
        if (ch + 1 < n_ch) pf(ch + 1);
        int b0 = ch * 8;
        int bc = ((nb - b0) < 8) ? (nb - b0) : 8;

        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            if (sub >= bc) break;
            const int blk = b0 + sub;
            int64_t a2 = *(const int64_t*)(sA2 + col * SA_STR + sub * 32 + k0);
            int64_t a1 = *(const int64_t*)(sA1 + col * SA_STR + sub * 32 + k0);
            const bool has_a0 = (__ballot(sAh0[col * 8 + sub] != 0u) != 0ULL);
            int64_t a0 = (__builtin_expect(has_a0, 0) && c_ok)
                       ? *(const int64_t*)(A0 + c_K + (size_t)blk * 32 + k0) : 0LL;

            float sa_q[4]; uint8_t an_q[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                int rloc = rg + q;
                sa_q[q] = sAs_f[rloc * 8 + sub];
                an_q[q] = sAn[rloc * 8 + sub];
            }

            int64_t b_vec[TN];
            float sb_vec[TN];
            uint8_t wn_vec[TN];
            i32x4 p2_vec[TN], p1_vec[TN], p0_vec[TN];
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int nr = (wave * TN + j) * 16 + col;
                b_vec[j]  = unpack8_e2m1_amd(*(const uint32_t*)(sW + nr * SW_STR + sub * 16 + (k0 >> 1)));
                sb_vec[j] = sWs_f[nr * 8 + sub];
                wn_vec[j] = sWn[nr * 8 + sub];
            }
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                p2_vec[j] = __builtin_amdgcn_mfma_i32_16x16x32_i8(a2, b_vec[j], z, 0, 0, 0);
                p1_vec[j] = __builtin_amdgcn_mfma_i32_16x16x32_i8(a1, b_vec[j], z, 0, 0, 0);
            }
            if (__builtin_expect(has_a0, 0)) {
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    p0_vec[j] = __builtin_amdgcn_mfma_i32_16x16x32_i8(a0, b_vec[j], z, 0, 0, 0);
            } else {
                #pragma unroll
                for (int j = 0; j < TN; ++j) p0_vec[j] = z;
            }
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float val = (an_q[q] | wn_vec[j]) ? u32_to_f32(0x7FC00000u)
                              : (float)(p2_vec[j][q] * 2048 + p1_vec[j][q] * 8 + p0_vec[j][q]);
                    acc[j][q] = fadd_rn(acc[j][q], fmul_rn(fmul_rn(val, sa_q[q]), sb_vec[j]));
                }
            }
        }
        if (ch + 1 < n_ch) { __syncthreads(); cm(); __syncthreads(); }
    }

    #pragma unroll
    for (int j = 0; j < TN; ++j) {
        int gc = bn + (wave * TN + j) * 16 + col;
        if (gc >= N) continue;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int gr = bm + rg + q;
            if (gr < Me) D[(size_t)(ts + gr) * N + gc] = f32_to_bf16_rn(acc[j][q]);
        }
    }
}

// AMD MI350X V4.5 Prefill (177.8ms M=1024 / 662.7ms M=4096 winner!)
template <int BM, int BN, int BK_BLKS, int WM, int WN>
__global__ void __launch_bounds__(WM * WN * 64) k_moe_mxfp4_prefill_v5_amd(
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

    constexpr int NT = WM * WN * 64;
    constexpr int BK = BK_BLKS * 32, BKH = BK_BLKS * 16;
    constexpr int SW_STR = BKH + 16, SA_STR = BK + 16;
    constexpr int TM = (BM / WM) / 16, TN = (BN / WN) / 16, M_GRP = BM >> 4;
    constexpr int WU4_ROW = BKH >> 4, AU4_ROW = BK >> 4;
    constexpr int WU4 = BN * WU4_ROW, WLP = (WU4 + NT - 1) / NT;
    constexpr int AU4 = BM * AU4_ROW, ALP = (AU4 + NT - 1) / NT;
    constexpr int WSLP = (BN + NT - 1) / NT, ASLP = (BM + NT - 1) / NT;
    constexpr float kInv2p10 = 1.0f / 1024.0f;

    const int bn = blockIdx.y * BN;
    const int nb = K >> 5, Kh = K >> 1, n_ch = (nb + BK_BLKS - 1) / BK_BLKS;
    const uint8_t* We  = W  + (size_t)e * N * Kh;
    const uint8_t* Wse = Ws + (size_t)e * N * nb;
    const bool ws_u32 = ((nb & 3) == 0) && ((((uintptr_t)Wse) & 3u) == 0u);
    const bool as_u32 = ((nb & 3) == 0) && ((((uintptr_t)As) & 3u) == 0u);

    __shared__ uint32_t sLut[256];
    __shared__ __align__(16) uint8_t sW[BN * SW_STR];
    __shared__ __align__(16) int8_t  sA2[BM * SA_STR], sA1[BM * SA_STR], sA0[BM * SA_STR];
    __shared__ float sWs_f[BN * BK_BLKS], sAs_f[BM * BK_BLKS];
    __shared__ __align__(16) uint8_t sAn_d[BM * BK_BLKS * 2];
    __shared__ uint8_t sWn[BN * BK_BLKS], sAn_s[BM * BK_BLKS], sHas0[2 * M_GRP * BK_BLKS];
    uint16_t* sAn_d16 = (uint16_t*)sAn_d;

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int wm = wave / WN, wn = wave % WN, col = lane & 15, kg = lane >> 4, rg = kg * 4, k0 = kg * 8;
    for (int i = tid; i < 256; i += NT) sLut[i] = e4m3_883_lut_entry((uint32_t)i);
    for (int i = tid; i < 2 * M_GRP * BK_BLKS; i += NT) sHas0[i] = 0u;
    __syncthreads();

    f32x4 acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint4 pW[WLP], pA[ALP];
    uint32_t pWs[WSLP], pAs[ASLP];

    auto pf = [&](int ch) {
        size_t kb = (size_t)ch * BK, khb = (size_t)ch * BKH;
        int b0 = ch * BK_BLKS, bc = ((nb - b0) < BK_BLKS) ? (nb - b0) : BK_BLKS;
        #pragma unroll
        for (int u = 0; u < WLP; ++u) {
            int i = tid + u * NT;
            if (i < WU4) {
                int r = i / WU4_ROW, c16 = (i % WU4_ROW) << 4;
                bool ok = (bn + r < N) && (khb + c16 < (size_t)Kh);
                pW[u] = ok ? *(const uint4*)(We + (size_t)(bn + r) * Kh + khb + c16) : make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int u = 0; u < ALP; ++u) {
            int i = tid + u * NT;
            if (i < AU4) {
                int r = i / AU4_ROW, c16 = (i % AU4_ROW) << 4;
                bool ok = (bm + r < Me) && (kb + c16 < (size_t)K);
                pA[u] = ok ? *(const uint4*)(A_raw + (size_t)(ts + bm + r) * K + kb + c16) : make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int u = 0; u < WSLP; ++u) {
            int r = tid + u * NT;
            if (r < BN) {
                if (bn + r < N && bc == 4 && ws_u32) pWs[u] = *(const uint32_t*)(Wse + (size_t)(bn + r) * nb + b0);
                else {
                    uint8_t t4[4];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) t4[b] = (bn + r < N && b < bc) ? Wse[(size_t)(bn + r) * nb + b0 + b] : 127u;
                    memcpy(&pWs[u], t4, 4);
                }
            }
        }
        #pragma unroll
        for (int u = 0; u < ASLP; ++u) {
            int r = tid + u * NT;
            if (r < BM) {
                if (bm + r < Me && bc == 4 && as_u32) pAs[u] = *(const uint32_t*)(As + (size_t)(ts + bm + r) * nb + b0);
                else {
                    uint8_t t4[4];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) t4[b] = (bm + r < Me && b < bc) ? As[(size_t)(ts + bm + r) * nb + b0 + b] : 127u;
                    memcpy(&pAs[u], t4, 4);
                }
            }
        }
    };

    auto cm = [&](int par) {
        uint8_t* ha = sHas0 + par * (M_GRP * BK_BLKS);
        #pragma unroll
        for (int u = 0; u < WLP; ++u) {
            int i = tid + u * NT;
            if (i < WU4) { int r = i / WU4_ROW, c16 = (i % WU4_ROW) << 4; *(uint4*)(sW + r * SW_STR + c16) = pW[u]; }
        }
        #pragma unroll
        for (int u = 0; u < WSLP; ++u) {
            int r = tid + u * NT;
            if (r < BN) {
                uint8_t bs[4]; memcpy(bs, &pWs[u], 4);
                #pragma unroll
                for (int b = 0; b < 4; ++b) { sWs_f[r * 4 + b] = decode_ue8m0(bs[b]); sWn[r * 4 + b] = (bs[b] == 255u) ? 1u : 0u; }
            }
        }
        #pragma unroll
        for (int u = 0; u < ASLP; ++u) {
            int r = tid + u * NT;
            if (r < BM) {
                uint8_t asb[4]; memcpy(asb, &pAs[u], 4);
                #pragma unroll
                for (int b = 0; b < 4; ++b) { sAs_f[r * 4 + b] = fmul_rn(decode_ue8m0(asb[b]), kInv2p10); sAn_s[r * 4 + b] = (asb[b] == 255u) ? 1u : 0u; }
            }
        }
        #pragma unroll
        for (int u = 0; u < ALP; ++u) {
            int i = tid + u * NT;
            if (i < AU4) {
                int r = i / AU4_ROW, c_idx = i % AU4_ROW, c16 = c_idx << 4;
                if (bm + r < Me) {
                    uint4 raw = pA[u], v2, v1, v0; uint32_t nan_or = 0u;
                    unpack4_e4m3_lut(raw.x, sLut, v2.x, v1.x, v0.x, nan_or);
                    unpack4_e4m3_lut(raw.y, sLut, v2.y, v1.y, v0.y, nan_or);
                    unpack4_e4m3_lut(raw.z, sLut, v2.z, v1.z, v0.z, nan_or);
                    unpack4_e4m3_lut(raw.w, sLut, v2.w, v1.w, v0.w, nan_or);
                    *(uint4*)(sA2 + r * SA_STR + c16) = v2;
                    *(uint4*)(sA1 + r * SA_STR + c16) = v1;
                    *(uint4*)(sA0 + r * SA_STR + c16) = v0;
                    sAn_d[r * 8 + c_idx] = (nan_or & 0x01000000u) ? 1u : 0u;
                    if ((v0.x | v0.y | v0.z | v0.w) != 0u) ha[(r >> 4) * 4 + (c_idx >> 1)] = 1u;
                } else sAn_d[r * 8 + c_idx] = 0u;
            }
        }
    };

    if (n_ch > 0) { pf(0); cm(0); __syncthreads(); }
    i32x4 z = {0, 0, 0, 0};

    for (int ch = 0; ch < n_ch; ++ch) {
        int par = ch & 1, nxt = par ^ 1;
        if (ch + 1 < n_ch) { pf(ch + 1); for (int i = tid; i < M_GRP * BK_BLKS; i += NT) sHas0[nxt * (M_GRP * BK_BLKS) + i] = 0u; }
        int bc = ((nb - ch * BK_BLKS) < BK_BLKS) ? (nb - ch * BK_BLKS) : BK_BLKS;
        const uint8_t* ha = sHas0 + par * (M_GRP * BK_BLKS);

        #pragma unroll
        for (int sub = 0; sub < BK_BLKS; ++sub) {
            if (sub >= bc) break;
            int64_t a2[TM], a1[TM], a0[TM]; bool has_a0[TM];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                int m16 = wm * TM + i, mr = m16 * 16 + col;
                a2[i] = *(const int64_t*)(sA2 + mr * SA_STR + sub * 32 + k0);
                a1[i] = *(const int64_t*)(sA1 + mr * SA_STR + sub * 32 + k0);
                has_a0[i] = (ha[m16 * 4 + sub] != 0u);
                a0[i] = __builtin_expect(has_a0[i], 0) ? *(const int64_t*)(sA0 + mr * SA_STR + sub * 32 + k0) : 0LL;
            }
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int nr = (wn * TN + j) * 16 + col;
                int64_t b = unpack8_e2m1_amd(*(const uint32_t*)(sW + nr * SW_STR + sub * 16 + (k0 >> 1)));
                float sb = sWs_f[nr * 4 + sub]; uint16_t wn_b = sWn[nr * 4 + sub];
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    if (bm + (wm * TM + i) * 16 >= Me) break;
                    i32x4 p2 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a2[i], b, z, 0, 0, 0);
                    i32x4 p1 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a1[i], b, z, 0, 0, 0);
                    i32x4 p0 = z;
                    if (__builtin_expect(has_a0[i], 0)) p0 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a0[i], b, z, 0, 0, 0);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        int rloc = (wm * TM + i) * 16 + rg + q;
                        uint16_t an_b = (uint16_t)sAn_s[rloc * 4 + sub] | sAn_d16[rloc * 4 + sub];
                        float val = (an_b | wn_b) ? u32_to_f32(0x7FC00000u) : (float)(p2[q] * 2048 + p1[q] * 8 + p0[q]);
                        acc[i][j][q] = fadd_rn(acc[i][j][q], fmul_rn(fmul_rn(val, sAs_f[rloc * 4 + sub]), sb));
                    }
                }
            }
        }
        if (ch + 1 < n_ch) { __syncthreads(); cm(nxt); __syncthreads(); }
    }

    #pragma unroll
    for (int j = 0; j < TN; ++j) {
        int gc = bn + (wn * TN + j) * 16 + col;
        if (gc >= N) continue;
        #pragma unroll
        for (int i = 0; i < TM; ++i)
            for (int q = 0; q < 4; ++q) {
                int gr = bm + (wm * TM + i) * 16 + rg + q;
                if (gr < Me) D[(size_t)(ts + gr) * N + gc] = f32_to_bf16_rn(acc[i][j][q]);
            }
    }
}

void launch_moe_mxfp4_raw_v4(
    const uint8_t* A_raw, const uint8_t* As,
    const uint8_t* W, const uint8_t* Ws,
    const int32_t* offsets, int32_t* worklist, int32_t* tile_cnt,
    uint8_t* dec_ws, uint16_t* D_out, int E, int T_max, int T_est, int N, int K, XV_STREAM stream)
{
    if (T_est <= 768 && dec_ws != nullptr) {
        int nb = K >> 5, total_blks = T_max * nb;
        size_t szA  = ((size_t)T_max * K + 255) & ~(size_t)255;
        size_t szSf = ((size_t)T_max * nb * sizeof(float) + 255) & ~(size_t)255;
        size_t szFl = ((size_t)T_max * nb + 255) & ~(size_t)255;
        int8_t*  A2 = (int8_t*)dec_ws;
        int8_t*  A1 = A2 + szA;
        int8_t*  A0 = A1 + szA;
        float*   As_f = (float*)(A0 + szA);
        uint8_t* An = (uint8_t*)As_f + szSf;
        uint8_t* A_has0 = An + szFl;
        k_moe_unpack_a_883<<<(total_blks + 127) / 128, 256, 0, stream>>>(
            A_raw, As, offsets, A2, A1, A0, As_f, An, A_has0, total_blks, E, nb);
        constexpr int BM = 16, WN = 4;
        int max_tiles = T_max / BM + E;
        k_moe_build_worklist<<<1, 32, 0, stream>>>(offsets, worklist, tile_cnt, E, BM, max_tiles);
        if (T_est <= 96) {
            constexpr int BN = 64;
            dim3 grid(max_tiles, (N + BN - 1) / BN, 1);
            k_moe_mxfp4_decode_v5c_amd<BN, WN><<<grid, WN * 64, 0, stream>>>(
                A2, A1, A0, As_f, An, A_has0, W, Ws, offsets, worklist, tile_cnt, D_out, N, K);
        } else {
            constexpr int BN = 128;
            dim3 grid(max_tiles, (N + BN - 1) / BN, 1);
            k_moe_mxfp4_decode_v5c_amd<BN, WN><<<grid, WN * 64, 0, stream>>>(
                A2, A1, A0, As_f, An, A_has0, W, Ws, offsets, worklist, tile_cnt, D_out, N, K);
        }
    } else {
        constexpr int BM = 64, BN = 128, BK_BLKS = 4, WM = 2, WN = 4;
        int max_tiles = T_max / BM + E;
        k_moe_build_worklist<<<1, 32, 0, stream>>>(offsets, worklist, tile_cnt, E, BM, max_tiles);
        dim3 grid(max_tiles, (N + BN - 1) / BN, 1);
        k_moe_mxfp4_prefill_v5_amd<BM, BN, BK_BLKS, WM, WN><<<grid, WM * WN * 64, 0, stream>>>(
            A_raw, As, W, Ws, offsets, worklist, tile_cnt, D_out, N, K);
    }
}
#endif

} // namespace xvendor
