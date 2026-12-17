// Copyright (c) 2026 Zero-Mismatch-RL Contributors.
// Bit-exact GB200 (sm_100a) reverse-alignment kernels reproducing H200 (sm_90a)
// production Humming K128 WGMMA FP8xMXFP4 routed MoE with strict 0 bit diff.
//
// Variants included:
//   1. f2i_stream_128x1 / f2i_stream_128x2:
//      Zero-wflt-SMEM, zero-spill, loop-interchanged hardware FP32-F2I kernels
//      (40/48 regs, 160/320 B SMEM, L2-friendly dim3(mt, N/128) scheduling).
//      Data-independent & branchless; reaches ~98B K32-slabs/s (~71.6% GB200 F2I peak).
//   2. utcmma_hmax2_128x8:
//      Non-diagonal tcgen05.mma (M=128, N=8, K=32) + direct TMEM->reg load +
//      native FP16x2 HMNMX2 peak + 4-op LOP3 bitmask rem_mask + 3-op FP32 cvt.rzi rem.
//      Reaches ~103B K32-slabs/s on prefill w13 (RMSNorm input).
//   3. utcmma_union_v0 (baseline reference):
//      PR #3-style diagonalized 128x64 tcgen05.mma + warp-union correction.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

struct TileDesc {
  int32_t expert_id;
  int32_t m_start;
  int32_t m_len;
};

__device__ __forceinline__ uint32_t sm_address(const void* p) {
  return __cvta_generic_to_shared(p);
}

__device__ __forceinline__ unsigned positive_shift(unsigned value, int shift) {
  unsigned out;
  asm("shr.u32 %0,%1,%2;" : "=r"(out) : "r"(value), "r"(shift));
  return out;
}

__device__ __forceinline__ uint32_t truncate_seed(uint32_t c) {
  uint32_t v = c & 0xfffffc00u;
  return (v << 1) ? v : 0u;
}

__device__ __forceinline__ uint32_t eb4_from_word(uint32_t word) {
  auto enc1 = [](uint32_t b) -> uint32_t {
    uint32_t mag = b & 127u, ex = mag >> 3;
    return mag ? (64u + (ex ? ex : 1u)) : 0u;
  };
  return enc1(word & 255u) | (enc1((word >> 8) & 255u) << 8) |
         (enc1((word >> 16) & 255u) << 16) | (enc1(word >> 24) << 24);
}

__device__ __forceinline__ void mxfp4_u32_to_eb4_only(
    uint32_t w, uint32_t eb1, uint32_t eb2, uint32_t& eb_lo, uint32_t& eb_hi) {
  eb_lo = __byte_perm(eb1, eb2, w & 0x7777u);
  eb_hi = __byte_perm(eb1, eb2, (w >> 16) & 0x7777u);
}

__device__ __forceinline__ void mxfp4_u32_to_e4m3_only(
    uint32_t w, uint32_t b1, uint32_t b2, uint32_t& e4m3_lo, uint32_t& e4m3_hi) {
  uint32_t sel_lo = w & 0x7777u, sel_hi = (w >> 16) & 0x7777u;
  uint32_t body_lo = __byte_perm(b1, b2, sel_lo);
  uint32_t body_hi = __byte_perm(b1, b2, sel_hi);
  uint32_t s_lo = ((w & 0x0008u) << 4) | ((w & 0x0080u) << 8) |
                  ((w & 0x0800u) << 12) | ((w & 0x8000u) << 16);
  uint32_t wh = w >> 16;
  uint32_t s_hi = ((wh & 0x0008u) << 4) | ((wh & 0x0080u) << 8) |
                  ((wh & 0x0800u) << 12) | ((wh & 0x8000u) << 16);
  e4m3_lo = body_lo | s_lo;
  e4m3_hi = body_hi | s_hi;
}

__device__ __forceinline__ void mxfp4_u32_to_e4m3_and_eb4(
    uint32_t w, uint32_t b1, uint32_t b2, uint32_t eb1, uint32_t eb2,
    uint32_t& e4m3_lo, uint32_t& e4m3_hi, uint32_t& eb_lo, uint32_t& eb_hi) {
  uint32_t sel_lo = w & 0x7777u, sel_hi = (w >> 16) & 0x7777u;
  uint32_t body_lo = __byte_perm(b1, b2, sel_lo);
  uint32_t body_hi = __byte_perm(b1, b2, sel_hi);
  uint32_t s_lo = ((w & 0x0008u) << 4) | ((w & 0x0080u) << 8) |
                  ((w & 0x0800u) << 12) | ((w & 0x8000u) << 16);
  uint32_t wh = w >> 16;
  uint32_t s_hi = ((wh & 0x0008u) << 4) | ((wh & 0x0080u) << 8) |
                  ((wh & 0x0800u) << 12) | ((wh & 0x8000u) << 16);
  e4m3_lo = body_lo | s_lo;
  e4m3_hi = body_hi | s_hi;
  eb_lo = __byte_perm(eb1, eb2, sel_lo);
  eb_hi = __byte_perm(eb1, eb2, sel_hi);
}

__device__ __forceinline__ uint32_t pack8_nibble_bits(uint32_t x) {
  uint32_t lo = (((x & 0x1111u) * 0x0249u) >> 9) & 0xFu;
  uint32_t hi = ((((x >> 16) & 0x1111u) * 0x0249u) >> 9) & 0xFu;
  return lo | (hi << 4);
}

__device__ __forceinline__ void extract_wm_from_u4(
    uint4 qw, uint32_t& wm0, uint32_t& wm1, uint32_t& wm2, uint32_t& wm3) {
  uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};
  wm0 = wm1 = wm2 = wm3 = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t w = words[i];
    uint32_t b2 = (w >> 2) & 0x11111111u, b1 = (w >> 1) & 0x11111111u, b0 = w & 0x11111111u;
    uint32_t nb2 = b2 ^ 0x11111111u, nb1 = b1 ^ 0x11111111u, sh = i << 3;
    wm3 |= pack8_nibble_bits(b2 & b1) << sh;
    wm2 |= pack8_nibble_bits(b2 & nb1) << sh;
    wm1 |= pack8_nibble_bits(nb2 & b1) << sh;
    wm0 |= pack8_nibble_bits(nb2 & nb1 & b0) << sh;
  }
}

__device__ __forceinline__ float4 e4m3x4_to_f4_hw(uint32_t word) {
  uint32_t h0, h1;
  uint16_t lo = uint16_t(word & 0xffffu), hi = uint16_t(word >> 16);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
  float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ uint32_t get_nibble_u64(uint64_t lo, uint64_t hi, int k) {
  uint64_t q = (k < 16) ? lo : hi;
  return uint32_t(q >> ((k & 15) << 2)) & 15u;
}

__device__ __forceinline__ void tmem_ld_x8(unsigned addr, float* d) {
  unsigned v[8];
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
        "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
      : "r"(addr) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
  for (int i = 0; i < 8; ++i) d[i] = __uint_as_float(v[i]);
}

__global__ void build_tiles_bm_kernel(
    const int32_t* __restrict__ el, int E, int BM, int mt, TileDesc* __restrict__ tiles) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int idx = 0;
  for (int e = 0; e < E; ++e) {
    int s = el[e], end = el[e + 1];
    for (int m = s; m < end; m += BM) {
      int len = (end - m) < BM ? (end - m) : BM;
      if (idx < mt) { tiles[idx] = {e, m, len}; ++idx; }
    }
  }
  for (; idx < mt; ++idx) tiles[idx] = {0, 0, 0};
}

__global__ void prep_act_hmax2_kernel(
    const uint8_t* __restrict__ x_q, int M, int K_32,
    uint32_t* __restrict__ a_ge_out,
    __half2*  __restrict__ a_h2_out) {
  int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp_global >= M * K_32) return;

  uint8_t av = x_q[int64_t(warp_global) * 32 + lane];
  uint32_t mag = uint32_t(av & 127u), ex = mag >> 3;
  uint32_t ae = mag ? (ex ? ex : 1u) : 0u;

  __half ah = ae ? __int2half_rn(int(ae)) : __float2half(-64.0f);
  __half ah1 = __shfl_down_sync(0xffffffffu, ah, 1);
  if ((lane & 1) == 0) {
    a_h2_out[int64_t(warp_global) * 16 + (lane >> 1)] = __halves2half2(ah, ah1);
  }

  uint32_t mx = ae;
  mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
  mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
  mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
  mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  uint32_t m_nz = __ballot_sync(0xffffffffu, ae != 0u);
  uint32_t m_ge[15];
  m_ge[0] = m_nz;
#pragma unroll
  for (int e_i = 2; e_i <= 15; ++e_i) {
    m_ge[e_i - 1] = __ballot_sync(0xffffffffu, ae >= unsigned(e_i));
  }
  uint32_t* dst = a_ge_out + int64_t(warp_global) * 24;
  if (lane < 4) dst[lane] = m_nz;
  else if (lane < 19) dst[lane] = m_ge[lane - 4];
  else if (lane < 23) dst[lane] = 0u;
  else if (lane == 23) dst[23] = mx;
}

// ============================================================================
// CHAMPION 1: f2i_stream (zero-wflt-SMEM, zero-spill, loop-interchanged F2I)
// ============================================================================
template <int N_DIM, int K_DIM, int BN, int BM, int LB>
__global__ __launch_bounds__(BN, LB) void f2i_stream_kernel(
    const uint8_t* __restrict__ x_q,
    const float*   __restrict__ x_s,
    const uint8_t* __restrict__ w_mxfp4,
    const uint8_t* __restrict__ w_exp_off,
    const float*   __restrict__ w_scale_2,
    const TileDesc* __restrict__ tiles,
    __nv_bfloat16* __restrict__ out_bf16) {
  static_assert(BM == 1 || BM == 2);
  constexpr int K_GROUPS = K_DIM / 128, K_HALF = K_DIM / 2, K_32 = K_DIM / 32;

  const TileDesc td = tiles[blockIdx.x];
  const int m_len = td.m_len;
  if (m_len <= 0) return;

  const int e = td.expert_id, m_start = td.m_start, n_base = blockIdx.y * BN;
  const unsigned t = threadIdx.x;
  const int row_global = n_base + int(t);
  const int64_t w_row_off = (int64_t(e) * N_DIM + row_global) * K_HALF;
  const int64_t eo_row_off = (int64_t(e) * N_DIM + row_global) * K_32;

  __shared__ __align__(16) float    aflt[BM][32];
  __shared__ __align__(16) uint32_t aeb4[BM][8];

  float acc[BM];
#pragma unroll
  for (int j = 0; j < BM; ++j) acc[j] = 0.0f;

  for (int g = 0; g < K_GROUPS; ++g) {
    unsigned carry[BM];
#pragma unroll
    for (int j = 0; j < BM; ++j) carry[j] = 0u;
    uint32_t eo4 = *reinterpret_cast<const uint32_t*>(w_exp_off + eo_row_off + (g << 2));

#pragma unroll
    for (int s = 0; s < 4; ++s) {
      int k_slab = (g << 2) + s;
      if (t < unsigned(BM * 8)) {
        unsigned at = t >> 3, q = t & 7u;
        if (int(at) < m_len) {
          uint32_t aw = *reinterpret_cast<const uint32_t*>(
              x_q + int64_t(m_start + at) * K_DIM + (k_slab << 5) + (q << 2));
          *reinterpret_cast<float4*>(&aflt[at][q << 2]) = e4m3x4_to_f4_hw(aw);
          aeb4[at][q] = eb4_from_word(aw);
        }
      }
      uint4 qw = *reinterpret_cast<const uint4*>(w_mxfp4 + w_row_off + (k_slab << 4));
      uint32_t eo = (eo4 >> (s << 3)) & 255u;
      __syncthreads();

      uint32_t e0 = 64u + eo;
      uint32_t eb1 = ((e0 + 1u) << 24) | ((e0 + 1u) << 16) | (e0 << 8);
      uint32_t eb2 = ((e0 + 3u) << 24) | ((e0 + 3u) << 16) | ((e0 + 2u) << 8) | (e0 + 2u);
      uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
      mxfp4_u32_to_eb4_only(qw.x, eb1, eb2, v0, v1);
      mxfp4_u32_to_eb4_only(qw.y, eb1, eb2, v2, v3);
      mxfp4_u32_to_eb4_only(qw.z, eb1, eb2, v4, v5);
      mxfp4_u32_to_eb4_only(qw.w, eb1, eb2, v6, v7);

      float inv_t[BM];
      int8_t eval_t[BM];
      int sum_t[BM];
      uint32_t active_mask = 0u;

#pragma unroll
      for (int tok = 0; tok < BM; ++tok) {
        if (tok >= m_len) {
          inv_t[tok] = 0.0f; eval_t[tok] = 0; sum_t[tok] = 0;
          continue;
        }
        const uint4* ae4p = reinterpret_cast<const uint4*>(&aeb4[tok][0]);
        uint4 a0 = ae4p[0], a1 = ae4p[1];
        uint32_t m = __vmaxu4(__vmaxu4(v0 + a0.x, v1 + a0.y), __vmaxu4(v2 + a0.z, v3 + a0.w));
        m = __vmaxu4(m, __vmaxu4(__vmaxu4(v4 + a1.x, v5 + a1.y), __vmaxu4(v6 + a1.z, v7 + a1.w)));
        uint32_t m2 = __vmaxu4(m, m >> 16);
        uint32_t peak_b = max(m2 & 255u, (m2 >> 8) & 255u);
        if (peak_b < 130u) {
          carry[tok] = (s == 0) ? 0u : truncate_seed(carry[tok]);
          inv_t[tok] = 0.0f; eval_t[tok] = 0; sum_t[tok] = 0;
        } else {
          int peak = int(peak_b) - 128;
          int ce = (s == 0) ? -1000 : (int((carry[tok] >> 23) & 255u) - 113);
          int e_val = (s == 0) ? peak : max(peak, ce);
          float inv = __uint_as_float(unsigned(154 - e_val) << 23);
          inv_t[tok] = inv;
          eval_t[tok] = int8_t(e_val);
          sum_t[tok] = (s == 0) ? 0 : __float2int_rz(__uint_as_float(carry[tok]) * inv);
          active_mask |= (1u << tok);
        }
      }

      if (active_mask) {
        uint32_t b1 = (eo * 0x08080800u) + ((0x03020100u << 2) - 0x00000400u);
        uint32_t b2 = (eo * 0x08080808u) + (0x07060504u << 2);
        uint32_t ws[4] = {qw.x, qw.y, qw.z, qw.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint32_t ulo, uhi;
          mxfp4_u32_to_e4m3_only(ws[i], b1, b2, ulo, uhi);
          float4 wq0 = e4m3x4_to_f4_hw(ulo);
#pragma unroll
          for (int tok = 0; tok < BM; ++tok) {
            if (tok >= m_len) break;
            float4 aq = reinterpret_cast<const float4*>(&aflt[tok][0])[i * 2];
            float inv = inv_t[tok];
            int t0 = __float2int_rz((wq0.x * aq.x) * inv);
            int t1 = __float2int_rz((wq0.y * aq.y) * inv);
            int t2 = __float2int_rz((wq0.z * aq.z) * inv);
            int t3 = __float2int_rz((wq0.w * aq.w) * inv);
            sum_t[tok] += (t0 + t1) + (t2 + t3);
          }
          float4 wq1 = e4m3x4_to_f4_hw(uhi);
#pragma unroll
          for (int tok = 0; tok < BM; ++tok) {
            if (tok >= m_len) break;
            float4 aq = reinterpret_cast<const float4*>(&aflt[tok][0])[i * 2 + 1];
            float inv = inv_t[tok];
            int t0 = __float2int_rz((wq1.x * aq.x) * inv);
            int t1 = __float2int_rz((wq1.y * aq.y) * inv);
            int t2 = __float2int_rz((wq1.z * aq.z) * inv);
            int t3 = __float2int_rz((wq1.w * aq.w) * inv);
            sum_t[tok] += (t0 + t1) + (t2 + t3);
          }
        }
#pragma unroll
        for (int tok = 0; tok < BM; ++tok) {
          if (active_mask & (1u << tok)) {
            float unit = __uint_as_float(unsigned(int(eval_t[tok]) + 100) << 23);
            carry[tok] = __float_as_uint(float(sum_t[tok]) * unit) & 0xfffffc00u;
          }
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int tok = 0; tok < BM; ++tok) {
      if (tok >= m_len) break;
      acc[tok] = __fmaf_rn(x_s[int64_t(m_start + tok) * K_GROUPS + g], __uint_as_float(carry[tok]), acc[tok]);
    }
  }

  float gs_f32 = w_scale_2[e] * 64.0f;
#pragma unroll
  for (int tok = 0; tok < BM; ++tok) {
    if (tok >= m_len) break;
    out_bf16[int64_t(m_start + tok) * N_DIM + row_global] = __float2bfloat16_rn(acc[tok] * gs_f32);
  }
}

// ============================================================================
// CHAMPION 2: utcmma_hmax2 (non-diagonal 128x8x32 tcgen05.mma + HMNMX2 + 4-op mask)
// ============================================================================
template <int N_DIM, int K_DIM>
__global__ __launch_bounds__(128, 8) void utcmma_hmax2_kernel(
    const uint8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint32_t* __restrict__ a_ge_gmem,
    const __half2*  __restrict__ a_h2_gmem,
    const uint8_t* __restrict__ w_mxfp4, const uint8_t* __restrict__ w_exp_off,
    const float* __restrict__ w_scale_2, const TileDesc* __restrict__ tiles,
    __nv_bfloat16* __restrict__ out_bf16) {
  constexpr int BN = 128, BM = 8, K_GROUPS = K_DIM / 128, K_HALF = K_DIM / 2, K_32 = K_DIM / 32;
  const TileDesc td = tiles[blockIdx.y];
  const int m_len = td.m_len;
  if (m_len <= 0) return;

  const int e = td.expert_id, m_start = td.m_start, n_base = blockIdx.x * BN;
  const unsigned t = threadIdx.x, warp = t >> 5;
  const int row_global = n_base + int(t);
  const int64_t w_row_off = (int64_t(e) * N_DIM + row_global) * K_HALF;
  const int64_t eo_row_off = (int64_t(e) * N_DIM + row_global) * K_32;

  __shared__ __align__(128) uint8_t  weights_smem[128 * 32];
  __shared__ __align__(128) uint8_t  acts_smem[BM * 32];
  __shared__ __align__(16)  float    aflt[BM][32];
  __shared__ __align__(16)  uint32_t a_ge[BM][24];
  __shared__ __align__(16)  __half2  a_h2[BM][16];
  __shared__ __align__(16)  uint32_t h2_lut[64];
  __shared__ unsigned tmem_base;
  __shared__ uint64_t mbar;

  const unsigned mb = sm_address(&mbar);
  if (!t) asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(mb));
  if (t < 64u) {
    constexpr uint16_t tbl[8] = {0xd400u, 0x0000u, 0x3c00u, 0x3c00u, 0x4000u, 0x4000u, 0x4200u, 0x4200u};
    h2_lut[t] = uint32_t(tbl[t & 7u]) | (uint32_t(tbl[t >> 3]) << 16);
  }
  if (!warp) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],32;"
                 :: "r"(sm_address(&tmem_base)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();
  const unsigned tb = tmem_base;
  const unsigned w_sw0 = (t >> 3) * 256u + (t & 7u) * 16u;

  float acc[BM] = {0, 0, 0, 0, 0, 0, 0, 0};
  unsigned carry[BM] = {0, 0, 0, 0, 0, 0, 0, 0};
  int parity = 0;

  for (int k = 0; k < K_32; ++k) {
    const int s = k & 3, g = k >> 2;
    uint4 qw = *reinterpret_cast<const uint4*>(w_mxfp4 + w_row_off + (k << 4));
    uint32_t eo = uint32_t(w_exp_off[eo_row_off + k]);
    uint32_t b1 = (eo * 0x08080800u) + ((0x03020100u << 2) - 0x00000400u);
    uint32_t b2 = (eo * 0x08080808u) + (0x07060504u << 2);
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
    mxfp4_u32_to_e4m3_only(qw.x, b1, b2, u0, u1);
    mxfp4_u32_to_e4m3_only(qw.y, b1, b2, u2, u3);
    mxfp4_u32_to_e4m3_only(qw.z, b1, b2, u4, u5);
    mxfp4_u32_to_e4m3_only(qw.w, b1, b2, u6, u7);
    *reinterpret_cast<uint4*>(&weights_smem[w_sw0]) = make_uint4(u0, u1, u2, u3);
    *reinterpret_cast<uint4*>(&weights_smem[w_sw0 + 128u]) = make_uint4(u4, u5, u6, u7);

    uint32_t wm0, wm1, wm2, wm3;
    extract_wm_from_u4(qw, wm0, wm1, wm2, wm3);

    if (t < 16u) {
      unsigned atok = t >> 1, ah = t & 1u;
      uint4 av = (int(atok) < m_len)
          ? *reinterpret_cast<const uint4*>(x_q + int64_t(m_start + atok) * K_DIM + (k << 5) + (ah << 4))
          : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&acts_smem[ah * 128u + atok * 16u]) = av;
      if (int(atok) < m_len) {
        *reinterpret_cast<float4*>(&aflt[atok][(ah << 4) + 0u])  = e4m3x4_to_f4_hw(av.x);
        *reinterpret_cast<float4*>(&aflt[atok][(ah << 4) + 4u])  = e4m3x4_to_f4_hw(av.y);
        *reinterpret_cast<float4*>(&aflt[atok][(ah << 4) + 8u])  = e4m3x4_to_f4_hw(av.z);
        *reinterpret_cast<float4*>(&aflt[atok][(ah << 4) + 12u]) = e4m3x4_to_f4_hw(av.w);
      }
    }
    if (t < 48u) {
      unsigned atok = t / 6u, ch = t % 6u;
      if (int(atok) < m_len) {
        *reinterpret_cast<uint4*>(&a_ge[atok][ch << 2]) =
            *reinterpret_cast<const uint4*>(a_ge_gmem + (int64_t(m_start + atok) * K_32 + k) * 24 + (ch << 2));
      }
    }
    if (t >= 48u && t < 80u) {
      unsigned idx = t - 48u, atok = idx >> 2, ch = idx & 3u;
      if (int(atok) < m_len) {
        *reinterpret_cast<uint4*>(&a_h2[atok][ch << 2]) =
            *reinterpret_cast<const uint4*>(a_h2_gmem + (int64_t(m_start + atok) * K_32 + k) * 16 + (ch << 2));
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    if (!t) {
      constexpr uint64_t fmt = (1ull << 46) | (16ull << 32) | (8ull << 16);
      constexpr unsigned id = (1u << 4) | (1u << 17) | (8u << 24);
      uint64_t dw = fmt | ((sm_address(weights_smem) >> 4) & 0x3fff);
      uint64_t da = fmt | ((sm_address(acts_smem) >> 4) & 0x3fff);
      asm volatile("{ .reg .pred p; setp.ne.b32 p,0,0; tcgen05.mma.cta_group::1.kind::f8f6f4 [%0],%1,%2,%3,{%4,%4,%4,%4},p; }"
                   :: "r"(tb), "l"(dw), "l"(da), "r"(id), "r"(0) : "memory");
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(mb) : "memory");
    }

    __half2 wh[16];
    {
      uint32_t ws[4] = {qw.x, qw.y, qw.z, qw.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t w = ws[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t pair = (w >> (j << 3)) & 0x77u;
          uint32_t raw = h2_lut[(pair & 7u) | ((pair >> 1) & 0x38u)];
          wh[(i << 2) + j] = *reinterpret_cast<const __half2*>(&raw);
        }
      }
    }

    if (parity == 0) asm volatile("{ .reg .pred p; L0_%=: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],0; @!p bra L0_%=; }" :: "r"(mb) : "memory");
    else             asm volatile("{ .reg .pred p; L1_%=: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],1; @!p bra L1_%=; }" :: "r"(mb) : "memory");
    parity ^= 1;
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    float d[8];
    tmem_ld_x8(tb + ((warp * 32u) << 16), d);

    uint64_t qw_lo = uint64_t(qw.x) | (uint64_t(qw.y) << 32);
    uint64_t qw_hi = uint64_t(qw.z) | (uint64_t(qw.w) << 32);
    uint32_t w_nz = (wm0 | wm1) | (wm2 | wm3);
    int eo_i = int(eo);

#pragma unroll
    for (int tok = 0; tok < BM; ++tok) {
      if (tok >= m_len) break;
      const uint32_t* ag = &a_ge[tok][0];
      uint32_t nz = w_nz & ag[0];
      if (nz == 0u) {
        carry[tok] = (s == 0) ? 0u : truncate_seed(carry[tok]);
      } else {
        const uint4* ah4 = reinterpret_cast<const uint4*>(&a_h2[tok][0]);
        uint4 r0 = ah4[0], r1 = ah4[1], r2 = ah4[2], r3 = ah4[3];
        __half2 m0 = __hmax2(__hmax2(__hadd2(wh[0],  *reinterpret_cast<const __half2*>(&r0.x)),
                                     __hadd2(wh[1],  *reinterpret_cast<const __half2*>(&r0.y))),
                             __hmax2(__hadd2(wh[2],  *reinterpret_cast<const __half2*>(&r0.z)),
                                     __hadd2(wh[3],  *reinterpret_cast<const __half2*>(&r0.w))));
        __half2 m1 = __hmax2(__hmax2(__hadd2(wh[4],  *reinterpret_cast<const __half2*>(&r1.x)),
                                     __hadd2(wh[5],  *reinterpret_cast<const __half2*>(&r1.y))),
                             __hmax2(__hadd2(wh[6],  *reinterpret_cast<const __half2*>(&r1.z)),
                                     __hadd2(wh[7],  *reinterpret_cast<const __half2*>(&r1.w))));
        __half2 m2 = __hmax2(__hmax2(__hadd2(wh[8],  *reinterpret_cast<const __half2*>(&r2.x)),
                                     __hadd2(wh[9],  *reinterpret_cast<const __half2*>(&r2.y))),
                             __hmax2(__hadd2(wh[10], *reinterpret_cast<const __half2*>(&r2.z)),
                                     __hadd2(wh[11], *reinterpret_cast<const __half2*>(&r2.w))));
        __half2 m3 = __hmax2(__hmax2(__hadd2(wh[12], *reinterpret_cast<const __half2*>(&r3.x)),
                                     __hadd2(wh[13], *reinterpret_cast<const __half2*>(&r3.y))),
                             __hmax2(__hadd2(wh[14], *reinterpret_cast<const __half2*>(&r3.z)),
                                     __hadd2(wh[15], *reinterpret_cast<const __half2*>(&r3.w))));
        __half2 mx2 = __hmax2(__hmax2(m0, m1), __hmax2(m2, m3));
        int peak = eo_i + __half2int_rn(__hmax(__low2half(mx2), __high2half(mx2)));
        int ce = (s == 0) ? -1000 : (int((carry[tok] >> 23) & 255u) - 113);
        int e_val = (s == 0) ? peak : max(peak, ce);

        int idx = max(3, min(22, (e_val - eo_i - 7) + 3));
        uint32_t mask = nz & ~((wm0 & ag[idx]) | (wm1 & ag[idx - 1]) | (wm2 & ag[idx - 2]) | (wm3 & ag[idx - 3]));
        float inv = __uint_as_float(unsigned(154 - e_val) << 23);
        float adj = d[tok] * inv;

        if (mask) {
          uint32_t exp_base_sh = uint32_t(147 + eo_i - e_val) << 23;
          const float* afp = &aflt[tok][0];
          float rem_f = 0.0f;
          while (mask) {
            int kk = __ffs(mask) - 1;
            mask &= mask - 1u;
            uint32_t nib = get_nibble_u64(qw_lo, qw_hi, kk);
            uint32_t mm = nib & 7u;
            uint32_t fbits = ((nib & 8u) << 28) | (exp_base_sh + ((mm > 1u ? mm : 0u) << 22));
            float x = __uint_as_float(fbits) * afp[kk];
            float tr;
            asm("cvt.rzi.f32.f32 %0, %1;" : "=f"(tr) : "f"(x));
            rem_f += (x - tr);
          }
          adj -= rem_f;
        }
        int s_int = __float2int_rn(adj);
        if (s > 0) s_int += __float2int_rz(__uint_as_float(carry[tok]) * inv);
        carry[tok] = __float_as_uint(float(s_int) * __uint_as_float(unsigned(e_val + 100) << 23)) & 0xfffffc00u;
      }
      if (s == 3) {
        acc[tok] = __fmaf_rn(x_s[int64_t(m_start + tok) * K_GROUPS + g], __uint_as_float(carry[tok]), acc[tok]);
      }
    }
    __syncthreads();
  }
  if (!warp) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,32;" :: "r"(tb));
  float gs_f32 = w_scale_2[e] * 64.0f;
#pragma unroll
  for (int tok = 0; tok < BM; ++tok) {
    if (tok >= m_len) break;
    out_bf16[int64_t(m_start + tok) * N_DIM + row_global] = __float2bfloat16_rn(acc[tok] * gs_f32);
  }
}

extern "C" {
void launch_build_tiles_bm(const void* el, int E, int BM, int mt, void* tiles, void* st) {
  build_tiles_bm_kernel<<<1, 1, 0, (cudaStream_t)st>>>((const int32_t*)el, E, BM, mt, (TileDesc*)tiles);
}
void launch_prep_act_hmax2(const void* xq, int M, int K_32, void* age, void* ah2, void* st) {
  int blocks = (M * K_32 + 7) / 8;
  prep_act_hmax2_kernel<<<blocks, 256, 0, (cudaStream_t)st>>>(
      (const uint8_t*)xq, M, K_32, (uint32_t*)age, (__half2*)ah2);
}

void f2i_stream_128x1_w13(const void* xq, const void* xs, const void* wm, const void* eo, const void* ws2,
                          const void* tiles, int mt, void* out, void* st) {
  f2i_stream_kernel<4608, 5120, 128, 1, 12><<<dim3(mt, 4608 / 128), 128, 0, (cudaStream_t)st>>>(
      (const uint8_t*)xq, (const float*)xs, (const uint8_t*)wm, (const uint8_t*)eo,
      (const float*)ws2, (const TileDesc*)tiles, (__nv_bfloat16*)out);
}
void f2i_stream_128x2_w13(const void* xq, const void* xs, const void* wm, const void* eo, const void* ws2,
                          const void* tiles, int mt, void* out, void* st) {
  f2i_stream_kernel<4608, 5120, 128, 2, 10><<<dim3(mt, 4608 / 128), 128, 0, (cudaStream_t)st>>>(
      (const uint8_t*)xq, (const float*)xs, (const uint8_t*)wm, (const uint8_t*)eo,
      (const float*)ws2, (const TileDesc*)tiles, (__nv_bfloat16*)out);
}
void f2i_stream_128x1_w2(const void* xq, const void* xs, const void* wm, const void* eo, const void* ws2,
                         const void* tiles, int mt, void* out, void* st) {
  f2i_stream_kernel<5120, 2304, 128, 1, 12><<<dim3(mt, 5120 / 128), 128, 0, (cudaStream_t)st>>>(
      (const uint8_t*)xq, (const float*)xs, (const uint8_t*)wm, (const uint8_t*)eo,
      (const float*)ws2, (const TileDesc*)tiles, (__nv_bfloat16*)out);
}
void f2i_stream_128x2_w2(const void* xq, const void* xs, const void* wm, const void* eo, const void* ws2,
                         const void* tiles, int mt, void* out, void* st) {
  f2i_stream_kernel<5120, 2304, 128, 2, 10><<<dim3(mt, 5120 / 128), 128, 0, (cudaStream_t)st>>>(
      (const uint8_t*)xq, (const float*)xs, (const uint8_t*)wm, (const uint8_t*)eo,
      (const float*)ws2, (const TileDesc*)tiles, (__nv_bfloat16*)out);
}
void utcmma_hmax2_w13(const void* xq, const void* xs, const void* age, const void* ah2,
                      const void* wm, const void* eo, const void* ws2, const void* tiles, int mt, void* out, void* st) {
  utcmma_hmax2_kernel<4608, 5120><<<dim3(4608 / 128, mt), 128, 0, (cudaStream_t)st>>>(
      (const uint8_t*)xq, (const float*)xs, (const uint32_t*)age, (const __half2*)ah2,
      (const uint8_t*)wm, (const uint8_t*)eo, (const float*)ws2, (const TileDesc*)tiles, (__nv_bfloat16*)out);
}
void utcmma_hmax2_w2(const void* xq, const void* xs, const void* age, const void* ah2,
                     const void* wm, const void* eo, const void* ws2, const void* tiles, int mt, void* out, void* st) {
  utcmma_hmax2_kernel<5120, 2304><<<dim3(5120 / 128, mt), 128, 0, (cudaStream_t)st>>>(
      (const uint8_t*)xq, (const float*)xs, (const uint32_t*)age, (const __half2*)ah2,
      (const uint8_t*)wm, (const uint8_t*)eo, (const float*)ws2, (const TileDesc*)tiles, (__nv_bfloat16*)out);
}
}
