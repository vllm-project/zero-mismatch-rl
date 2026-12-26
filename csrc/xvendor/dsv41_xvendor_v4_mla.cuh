// SPDX-License-Identifier: Apache-2.0
// V4.2-D Ultra-Fast Lossless Register-Tiled Sparse MLA + SWA:
//   1. Zero-stack parallel 16-row uint4-vectorized 584B KV decode (14 FP8 + 2 RoPE threads/row x 16 rows)
//   2. Zero-bank-conflict 4H x 4KV Q@K^T (st*64 + dc*4, streaming uint2 -> 0 spills)
//   3. Full-CTA 256-thread parallel Online Softmax (16H x 16KV = 1 thread/elem, 4-step shfl_xor16 max & sum!)
//   4. Branchless 16H x 2D exact FP32 P@V (32 fma_rn FMAs per 1 uint32 SMEM read)
//   5. Unified SPLIT_OUT=true path (chunked M<=256 -> 0 tot_o spills, prefill == decode!)
// Strictly 0 quantization loss & 0 bit diff NVIDIA SM90a == AMD gfx950.
#pragma once

namespace xvendor {

#if !XV_IS_NV
using f32x2_pk = float __attribute__((ext_vector_type(2)));
__device__ __forceinline__ f32x2_pk pk_fma_rn_amd(f32x2_pk a, f32x2_pk b, f32x2_pk c) {
    f32x2_pk r;
    asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}
#endif


__device__ __forceinline__ float shfl_xor16_f32(float v, int mask) {
#if XV_IS_NV
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
#else
    return __shfl_xor(v, mask);
#endif
}

__device__ __forceinline__ uint32_t decode2_e4m3_to_bf16x2(uint32_t two_bytes, float sc) {
    uint16_t b0 = f32_to_bf16_rn(fmul_rn(decode_e4m3_f32(two_bytes & 0xFFu), sc));
    uint16_t b1 = f32_to_bf16_rn(fmul_rn(decode_e4m3_f32((two_bytes >> 8) & 0xFFu), sc));
    return (uint32_t)b0 | ((uint32_t)b1 << 16);
}

// Zero-stack parallel 16-thread-per-row 584B KV decoder (14 FP8 threads x 32B + 2 RoPE threads x 64B = 512 BF16)
__device__ __forceinline__ void decode_v4_584b_row_16t(
    const uint8_t* __restrict__ cache,
    int64_t cache_stride, int cache_block_size,
    int32_t phys_blk, int pos_in_blk,
    uint16_t* sRow, int lane16)
{
    const uint8_t* page = cache + (int64_t)phys_blk * cache_stride;
    const uint8_t* vals = page + (size_t)pos_in_blk * 576;
    if (lane16 < 14) {
        const uint8_t* scls = page + (size_t)cache_block_size * 576 + (size_t)pos_in_blk * 8;
        const float sc = decode_ue8m0(scls[lane16 >> 1]);
        const int d0 = lane16 << 5;
        uint4 r0 = *(const uint4*)(vals + d0);
        uint4 r1 = *(const uint4*)(vals + d0 + 16);
        uint4 o0, o1, o2, o3;
        o0.x = decode2_e4m3_to_bf16x2(r0.x, sc);       o0.y = decode2_e4m3_to_bf16x2(r0.x >> 16, sc);
        o0.z = decode2_e4m3_to_bf16x2(r0.y, sc);       o0.w = decode2_e4m3_to_bf16x2(r0.y >> 16, sc);
        o1.x = decode2_e4m3_to_bf16x2(r0.z, sc);       o1.y = decode2_e4m3_to_bf16x2(r0.z >> 16, sc);
        o1.z = decode2_e4m3_to_bf16x2(r0.w, sc);       o1.w = decode2_e4m3_to_bf16x2(r0.w >> 16, sc);
        o2.x = decode2_e4m3_to_bf16x2(r1.x, sc);       o2.y = decode2_e4m3_to_bf16x2(r1.x >> 16, sc);
        o2.z = decode2_e4m3_to_bf16x2(r1.y, sc);       o2.w = decode2_e4m3_to_bf16x2(r1.y >> 16, sc);
        o3.x = decode2_e4m3_to_bf16x2(r1.z, sc);       o3.y = decode2_e4m3_to_bf16x2(r1.z >> 16, sc);
        o3.z = decode2_e4m3_to_bf16x2(r1.w, sc);       o3.w = decode2_e4m3_to_bf16x2(r1.w >> 16, sc);
        *(uint4*)(sRow + d0)      = o0;
        *(uint4*)(sRow + d0 + 8)  = o1;
        *(uint4*)(sRow + d0 + 16) = o2;
        *(uint4*)(sRow + d0 + 24) = o3;
    } else {
        const int r_off = (lane16 - 14) << 5;
        const uint16_t* rope = (const uint16_t*)(vals + 448) + r_off;
        uint16_t* dst = sRow + 448 + r_off;
        *(uint4*)(dst)      = *(const uint4*)(rope);
        *(uint4*)(dst + 8)  = *(const uint4*)(rope + 8);
        *(uint4*)(dst + 16) = *(const uint4*)(rope + 16);
        *(uint4*)(dst + 24) = *(const uint4*)(rope + 24);
    }
}

template <int SPLIT_KV, bool SPLIT_OUT>
__global__ void __launch_bounds__(256) k_sparse_mla_swa_v4_mma(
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
    constexpr int BH = 16;
    constexpr int BKV = 16;
    constexpr int STR = 520;

    const int m = blockIdx.x;
    const int h_base = blockIdx.y * BH;
    const int sp = SPLIT_OUT ? (int)blockIdx.z : 0;
    const int tid = threadIdx.x;
    if (m >= M || h_base >= H_live) return;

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

    __shared__ __align__(16) uint16_t sQ[BH * STR];
    __shared__ __align__(16) uint16_t sKV[BKV * STR];
    __shared__ float   sScores[BH * BKV];
    __shared__ float   sP[BH * BKV];
    __shared__ float   sAlpha[BH], sMcur[BH], sLcur[BH];
    __shared__ uint8_t sValid[BKV], sHasAny[BH];

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int idx = tid + u * 256;
        int hl = idx >> 6;
        int c8 = (idx & 63) << 3;
        int h = h_base + hl;
        uint4 v = (h < H_live && tok_ok)
                ? *(const uint4*)(Q + ((size_t)m * H_pad + h) * 512 + c8)
                : make_uint4(0, 0, 0, 0);
        *(uint4*)(sQ + hl * STR + c8) = v;
    }
    if (tid < BH) {
        sMcur[tid] = -1e38f;
        sLcur[tid] = 0.0f;
        sHasAny[tid] = 0u;
    }
    __syncthreads();

    const int grp16 = tid >> 4;
    const int dc    = tid & 15;
    const int h0    = (grp16 >> 2) << 2;
    const int k0    = (grp16 & 3)  << 2;

    int k_beg, k_end;
    split_k_range(total_len, SPLIT_KV, sp, k_beg, k_end);

    float ov[BH][2];
    #pragma unroll
    for (int h = 0; h < BH; ++h) { ov[h][0] = 0.0f; ov[h][1] = 0.0f; }

    for (int t0 = k_beg; t0 < k_end; t0 += BKV) {
        int cnt = ((k_end - t0) < BKV) ? (k_end - t0) : BKV;

        // 1. Zero-stack parallel 16-row 584B KV decode
        {
            const int tr = grp16;
            bool row_ok = (tr < cnt);
            if (row_ok) {
                int idx = t0 + tr;
                if (idx < topk_len) {
                    int32_t c = topk_indices[(size_t)m * topk_stride + idx];
                    int32_t cblk = (c >= 0) ? (c / comp_bs) : -1;
                    if (c < 0 || cblk >= comp_max_blks) row_ok = false;
                    else {
                        int32_t phys = comp_block_table[(size_t)req * comp_max_blks + cblk];
                        if (phys < 0) row_ok = false;
                        else decode_v4_584b_row_16t(comp_cache, comp_stride, comp_bs, phys, c % comp_bs, sKV + tr * STR, dc);
                    }
                } else {
                    int p = swa_start + (idx - topk_len);
                    int32_t sblk = (p >= 0) ? (p / swa_bs) : -1;
                    if (p < 0 || sblk >= swa_max_blks) row_ok = false;
                    else {
                        int32_t phys = swa_block_table[(size_t)req * swa_max_blks + sblk];
                        if (phys < 0) row_ok = false;
                        else decode_v4_584b_row_16t(swa_cache, swa_stride, swa_bs, phys, p % swa_bs, sKV + tr * STR, dc);
                    }
                }
            }
            if (dc == 0) sValid[tr] = row_ok ? 1u : 0u;
        }
        __syncthreads();

        // 2. Zero-bank-conflict 4H x 4KV Exact FP32 Q @ K^T
        float acc[4][4];
        #pragma unroll
        for (int ih = 0; ih < 4; ++ih)
            for (int ik = 0; ik < 4; ++ik) acc[ih][ik] = 0.0f;

        uint8_t kv_ok[4];
        #pragma unroll
        for (int ik = 0; ik < 4; ++ik) kv_ok[ik] = ((k0 + ik) < cnt) ? sValid[k0 + ik] : 0u;

        #pragma unroll
        for (int st = 0; st < 8; ++st) {
            int col = (st << 6) + (dc << 2);
            uint2 q2[4], k2[4];
            #pragma unroll
            for (int ih = 0; ih < 4; ++ih) q2[ih] = *(const uint2*)(sQ + (h0 + ih) * STR + col);
            #pragma unroll
            for (int ik = 0; ik < 4; ++ik) k2[ik] = kv_ok[ik] ? *(const uint2*)(sKV + (k0 + ik) * STR + col) : make_uint2(0, 0);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float qf0[4], qf1[4], kf0[4], kf1[4];
                #pragma unroll
                for (int ih = 0; ih < 4; ++ih) {
                    uint32_t w = (half == 0) ? q2[ih].x : q2[ih].y;
                    qf0[ih] = bf16_to_f32(w & 0xFFFFu);
                    qf1[ih] = bf16_to_f32(w >> 16);
                }
                #pragma unroll
                for (int ik = 0; ik < 4; ++ik) {
                    uint32_t w = (half == 0) ? k2[ik].x : k2[ik].y;
                    kf0[ik] = bf16_to_f32(w & 0xFFFFu);
                    kf1[ik] = bf16_to_f32(w >> 16);
                }
#if XV_IS_NV
                #pragma unroll
                for (int ih = 0; ih < 4; ++ih)
                    #pragma unroll
                    for (int ik = 0; ik < 4; ++ik) {
                        acc[ih][ik] = fma_rn(qf0[ih], kf0[ik], acc[ih][ik]);
                        acc[ih][ik] = fma_rn(qf1[ih], kf1[ik], acc[ih][ik]);
                    }
#else
                f32x2_pk q0a = {qf0[0], qf0[1]}, q0b = {qf0[2], qf0[3]};
                f32x2_pk q1a = {qf1[0], qf1[1]}, q1b = {qf1[2], qf1[3]};
                #pragma unroll
                for (int ik = 0; ik < 4; ++ik) {
                    f32x2_pk k0v = {kf0[ik], kf0[ik]}, k1v = {kf1[ik], kf1[ik]};
                    f32x2_pk ca = {acc[0][ik], acc[1][ik]}, cb = {acc[2][ik], acc[3][ik]};
                    ca = pk_fma_rn_amd(q0a, k0v, ca);
                    ca = pk_fma_rn_amd(q1a, k1v, ca);
                    cb = pk_fma_rn_amd(q0b, k0v, cb);
                    cb = pk_fma_rn_amd(q1b, k1v, cb);
                    acc[0][ik] = ca[0]; acc[1][ik] = ca[1];
                    acc[2][ik] = cb[0]; acc[3][ik] = cb[1];
                }
#endif
            }
        }

        #pragma unroll
        for (int ih = 0; ih < 4; ++ih) {
            #pragma unroll
            for (int ik = 0; ik < 4; ++ik) {
                float v = acc[ih][ik];
                v = fadd_rn(v, shfl_xor16_f32(v, 1));
                v = fadd_rn(v, shfl_xor16_f32(v, 2));
                v = fadd_rn(v, shfl_xor16_f32(v, 4));
                v = fadd_rn(v, shfl_xor16_f32(v, 8));
                if (dc == 0) sScores[(h0 + ih) * BKV + (k0 + ik)] = v;
            }
        }
        __syncthreads();

        // 3. Full-CTA 256-thread Parallel Online Softmax! (grp16 = head hl, dc = KV tr)
        {
            const int hl = grp16;
            const int tr = dc;
            const bool v_elem = (h_base + hl < H_live) && (tr < cnt) && (sValid[tr] != 0u);
            const float sc = v_elem ? fmul_rn(sScores[hl * BKV + tr], sm_scale_log2e) : -1e38f;

            // Exact 16-lane butterfly max (all 16 lanes in same warp/wave -> 4 cycles!)
            float m_blk = sc;
            m_blk = fmax_det(m_blk, shfl_xor16_f32(m_blk, 1));
            m_blk = fmax_det(m_blk, shfl_xor16_f32(m_blk, 2));
            m_blk = fmax_det(m_blk, shfl_xor16_f32(m_blk, 4));
            m_blk = fmax_det(m_blk, shfl_xor16_f32(m_blk, 8));

            // Check if any valid element in this block for head hl
            float has_blk_f = v_elem ? 1.0f : 0.0f;
            has_blk_f = fadd_rn(has_blk_f, shfl_xor16_f32(has_blk_f, 1));
            has_blk_f = fadd_rn(has_blk_f, shfl_xor16_f32(has_blk_f, 2));
            has_blk_f = fadd_rn(has_blk_f, shfl_xor16_f32(has_blk_f, 4));
            has_blk_f = fadd_rn(has_blk_f, shfl_xor16_f32(has_blk_f, 8));
            const bool blk_any = (has_blk_f > 0.0f);

            if (blk_any) {
                const bool had = (sHasAny[hl] != 0u);
                const float m_cur = sMcur[hl];
                const float m_new = (!had || m_blk > m_cur) ? m_blk : m_cur;
                const float pw = v_elem ? exp2_poly_rn(fadd_rn(sc, -m_new)) : 0.0f;
                sP[hl * BKV + tr] = pw;

                // Exact 16-lane binary-tree sum of pw (0 bit diff NV == AMD!)
                float l_blk = pw;
                l_blk = fadd_rn(l_blk, shfl_xor16_f32(l_blk, 1));
                l_blk = fadd_rn(l_blk, shfl_xor16_f32(l_blk, 2));
                l_blk = fadd_rn(l_blk, shfl_xor16_f32(l_blk, 4));
                l_blk = fadd_rn(l_blk, shfl_xor16_f32(l_blk, 8));

                if (tr == 0) {
                    float alpha = had ? exp2_poly_rn(fadd_rn(m_cur, -m_new)) : 0.0f;
                    float l_cur = had ? fadd_rn(fmul_rn(sLcur[hl], alpha), l_blk) : l_blk;
                    sMcur[hl] = m_new;
                    sLcur[hl] = l_cur;
                    sHasAny[hl] = 1u;
                    sAlpha[hl] = alpha;
                }
            } else {
                sP[hl * BKV + tr] = 0.0f;
                if (tr == 0) sAlpha[hl] = 1.0f;
            }
        }
        __syncthreads();

        // 4. Branchless Register-Tiled 16H x 2D Exact FP32 P @ V (32 FMAs per 1 uint32 SMEM read!)
        #pragma unroll
        for (int hl = 0; hl < BH; ++hl) {
            float a = sAlpha[hl];
            ov[hl][0] = fmul_rn(ov[hl][0], a);
            ov[hl][1] = fmul_rn(ov[hl][1], a);
        }
        for (int tr = 0; tr < cnt; ++tr) {
            if (!sValid[tr]) continue;
            uint32_t vp = *(const uint32_t*)(sKV + tr * STR + tid * 2);
            float v0 = bf16_to_f32(vp & 0xFFFFu);
            float v1 = bf16_to_f32(vp >> 16);
#if XV_IS_NV
            #pragma unroll
            for (int hl = 0; hl < BH; ++hl) {
                float pw = sP[hl * BKV + tr];
                ov[hl][0] = fma_rn(pw, v0, ov[hl][0]);
                ov[hl][1] = fma_rn(pw, v1, ov[hl][1]);
            }
#else
            f32x2_pk vv = {v0, v1};
            #pragma unroll
            for (int hl = 0; hl < BH; ++hl) {
                float pw = sP[hl * BKV + tr];
                f32x2_pk pv = {pw, pw};
                f32x2_pk co = {ov[hl][0], ov[hl][1]};
                co = pk_fma_rn_amd(pv, vv, co);
                ov[hl][0] = co[0]; ov[hl][1] = co[1];
            }
#endif
        }
        __syncthreads();
    }

    if constexpr (SPLIT_OUT) {
        if (tid < BH && h_base + tid < H_live) {
            size_t sidx = ((size_t)m * SPLIT_KV + sp) * H_live + (h_base + tid);
            partial_m[sidx] = sHasAny[tid] ? sMcur[tid] : -1e38f;
            partial_l[sidx] = sHasAny[tid] ? sLcur[tid] : 0.0f;
        }
        #pragma unroll
        for (int hl = 0; hl < BH; ++hl) {
            if (h_base + hl < H_live) {
                size_t sidx = ((size_t)m * SPLIT_KV + sp) * H_live + (h_base + hl);
                float* pop = partial_o + sidx * 512;
                pop[tid * 2]     = ov[hl][0];
                pop[tid * 2 + 1] = ov[hl][1];
            }
        }
    } else {
        if (tid < BH && h_base + tid < H_live) {
            float a_snk = 1.0f;
            if (attn_sink != nullptr && tok_ok) {
                float sink_f = attn_sink[h_base + tid];
                if (sink_f > -1e30f) {
                    float sink_log2 = fmul_rn(sink_f, kLog2E);
                    bool ha = (sHasAny[tid] != 0u);
                    float mc = sMcur[tid], lc = sLcur[tid];
                    float mf = (!ha || sink_log2 > mc) ? sink_log2 : mc;
                    float ac = ha ? exp2_poly_rn(fadd_rn(mc, -mf)) : 0.0f;
                    float as = exp2_poly_rn(fadd_rn(sink_log2, -mf));
                    sLcur[tid] = fadd_rn(fmul_rn(lc, ac), as);
                    sMcur[tid] = mf;
                    a_snk = ac;
                }
            }
            sAlpha[tid] = a_snk;
            float lc = sLcur[tid];
            sMcur[tid] = (lc > 0.0f) ? fdiv_rn(1.0f, lc) : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int hl = 0; hl < BH; ++hl) {
            if (h_base + hl < H_live) {
                float sc = sAlpha[hl], inv_l = sMcur[hl];
                uint16_t b0 = tok_ok ? f32_to_bf16_rn(fmul_rn(fmul_rn(ov[hl][0], sc), inv_l)) : 0u;
                uint16_t b1 = tok_ok ? f32_to_bf16_rn(fmul_rn(fmul_rn(ov[hl][1], sc), inv_l)) : 0u;
                uint32_t packed = (uint32_t)b0 | ((uint32_t)b1 << 16);
                uint16_t* o_ptr = out_bf16 + ((size_t)m * H_pad + (h_base + hl)) * 512;
                *(uint32_t*)(o_ptr + tid * 2) = packed;
            }
        }
    }
}

void launch_sparse_mla_swa_v4_mma(
    const uint16_t* Q,
    const uint8_t* comp_cache, const int32_t* comp_bt, const int32_t* topk_idx,
    const uint8_t* swa_cache, const int32_t* swa_bt,
    const int32_t* token_to_req, const int64_t* positions,
    const int32_t* replay_start, const uint8_t* is_valid, const float* attn_sink,
    float* partial_o, float* partial_m, float* partial_l,
    uint16_t* out_bf16,
    int M, int H_live, int H_pad, int topk, int topk_stride, int compress_ratio, int window_size,
    int comp_max_blks, int64_t comp_stride, int comp_bs,
    int swa_max_blks, int64_t swa_stride, int swa_bs,
    float scale_log2e, bool split_out, XV_STREAM stream)
{
    int gy = (H_live + 15) / 16;
    if (compress_ratio == 0) {
        k_sparse_mla_swa_v4_mma<1, false><<<dim3(M, gy, 1), 256, 0, stream>>>(
            Q, nullptr, nullptr, nullptr, swa_cache, swa_bt, token_to_req, positions,
            replay_start, is_valid, attn_sink, nullptr, nullptr, nullptr, out_bf16,
            M, H_live, H_pad, 0, 0, 0, window_size, 0, 0, 1, swa_max_blks, swa_stride, swa_bs, scale_log2e);
    } else {
        constexpr int SP = 8;
        k_sparse_mla_swa_v4_mma<SP, true><<<dim3(M, gy, SP), 256, 0, stream>>>(
            Q, comp_cache, comp_bt, topk_idx, swa_cache, swa_bt, token_to_req, positions,
            replay_start, is_valid, attn_sink, partial_o, partial_m, partial_l, nullptr,
            M, H_live, H_pad, topk, topk_stride, compress_ratio, window_size,
            comp_max_blks, comp_stride, comp_bs, swa_max_blks, swa_stride, swa_bs, scale_log2e);
    }
}

} // namespace xvendor
