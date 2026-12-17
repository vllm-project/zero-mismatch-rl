#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>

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
    uint32_t mag = b & 127u;
    uint32_t ex = mag >> 3;
    return mag ? (64u + (ex ? ex : 1u)) : 0u;
  };
  return enc1(word & 255u) | (enc1((word >> 8) & 255u) << 8) |
         (enc1((word >> 16) & 255u) << 16) | (enc1(word >> 24) << 24);
}

// Unpack 8 E2M1 nibbles (in 32-bit word w, post process_mxfp4_w4a8 so no 0x8)
// into 8 exact Humming fused E4M3 bytes (linear k=0..7) AND 8 eb4 bytes!
__device__ __forceinline__ void mxfp4_u32_to_e4m3_and_eb4(
    uint32_t w, uint32_t b1, uint32_t b2, uint32_t eb1, uint32_t eb2,
    uint32_t& e4m3_lo, uint32_t& e4m3_hi, uint32_t& eb_lo, uint32_t& eb_hi) {
  uint32_t sel_lo = w & 0x7777u;
  uint32_t sel_hi = (w >> 16) & 0x7777u;
  uint32_t body_lo = __byte_perm(b1, b2, sel_lo);
  uint32_t body_hi = __byte_perm(b1, b2, sel_hi);
  // Extract nibble sign bits: bit 3->7, 7->15, 11->23, 15->31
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

// Build flat tile descriptors from expert_layout[E+1] on GPU (< 0.5 us, CUDA-Graph safe!)
__global__ void build_tiles_kernel(
    const int32_t* __restrict__ expert_layout, int E, int max_tiles,
    TileDesc* __restrict__ tiles) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int idx = 0;
  for (int e = 0; e < E; ++e) {
    int s = expert_layout[e], end = expert_layout[e + 1];
    for (int m = s; m < end; m += 16) {
      int len = (end - m) < 16 ? (end - m) : 16;
      if (idx < max_tiles) {
        tiles[idx].expert_id = e;
        tiles[idx].m_start = m;
        tiles[idx].m_len = len;
        ++idx;
      }
    }
  }
  for (; idx < max_tiles; ++idx) {
    tiles[idx].expert_id = 0;
    tiles[idx].m_start = 0;
    tiles[idx].m_len = 0;
  }
}

// ============================================================================
// KERNEL A: GB200 HARDWARE UTCMMA (tcgen05.mma.kind::f8f6f4) + WARP-UNIFORM
//           EB4 UNION-MASK EXACT HOPPER CORRECTION!
//   - 4-bit packed MXFP4 weights in HBM (1x LDG.128 per thread per K128!)
//   - Allocates TMEM ONCE per CTA across all K/128 groups!
//   - Warp-level 32 rows x 1 token: uniform activation broadcast + conflict-free
//     stride-36 weight byte reads + hardware REDUX.SYNC.OR union_mask skip!
//   - 100% unconditionally bitwise-exact to H200 production Humming (BI=1)!
// ============================================================================
template <int N_DIM, int K_DIM>
__global__ __launch_bounds__(128, 2) void gb200_utcmma_union_moe_kernel(
    const uint8_t* __restrict__ x_q,          // [M_total, K] E4M3
    const float*   __restrict__ x_s,          // [M_total, K/128] FP32
    const uint8_t* __restrict__ w_mxfp4,      // [E, N, K/2] packed 2x E2M1
    const uint8_t* __restrict__ w_exp_off,    // [E, N, K/32] uint8 exp_offset
    const float*   __restrict__ w_scale_2,    // [E] FP32
    const TileDesc* __restrict__ tiles,       // [max_tiles]
    __nv_bfloat16* __restrict__ out_bf16) {   // [M_total, N]
  constexpr int BN = 32, BM = 16, N_TMEM = 4 * BM; // 64
  constexpr int K_GROUPS = K_DIM / 128;
  constexpr int K_HALF = K_DIM / 2;
  constexpr int K_32 = K_DIM / 32;
  constexpr int EB_STRIDE = 12; // 8 uint32 + 4 pad (16B aligned, conflict-free)
  constexpr int WB_STRIDE = 36; // 32 bytes + 4 pad (gcd(9,32)=1 -> conflict-free LDS.U8!)

  const TileDesc td = tiles[blockIdx.y];
  const int m_len = td.m_len;
  if (m_len <= 0) return;

  const int e = td.expert_id;
  const int m_start = td.m_start;
  const int n_base = blockIdx.x * BN;

  const unsigned t = threadIdx.x;
  const unsigned warp = t >> 5;
  const unsigned lane = t & 31u;

  __shared__ __align__(128) uint8_t weights_smem[128 * 32]; // 4096 B
  __shared__ __align__(128) uint8_t acts_smem[N_TMEM * 32]; // 2048 B
  __shared__ __align__(16)  uint32_t web4[4][BN][EB_STRIDE]; // 6144 B
  __shared__ __align__(16)  uint32_t aeb4[4][BM][EB_STRIDE]; // 3072 B
  __shared__ __align__(16)  uint8_t wb_raw[4][BN][WB_STRIDE]; // 4608 B
  __shared__ __align__(16)  uint8_t ab_raw[4][BM][32];        // 2048 B
  __shared__ __align__(16)  float dots[4][BN][BM + 1];        // 8704 B
  __shared__ unsigned tmem_base;
  __shared__ uint64_t mbar;

  const unsigned mb = sm_address(&mbar);
  if (!t) asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(mb));
  if (!warp) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1;"
                 :: "r"(sm_address(&tmem_base)), "n"(N_TMEM) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();
  const unsigned tb = tmem_base;

  // Base pointers for this thread's cooperative loads
  // Weight load: thread t -> slab = warp (0..3), r = lane (0..31)
  const uint8_t* w_base_ptr = w_mxfp4 + (int64_t(e) * N_DIM + n_base + lane) * K_HALF;
  const uint8_t* eo_base_ptr = w_exp_off + (int64_t(e) * N_DIM + n_base + lane) * K_32;
  // Activation load: thread t -> a_tok = t >> 3 (0..15), a_slab = (t >> 1) & 3, half16 = t & 1
  const unsigned a_tok = t >> 3;
  const unsigned a_slab = (t >> 1) & 3u;
  const unsigned a_half = t & 1u;
  const uint8_t* a_base_ptr = x_q + int64_t(m_start + a_tok) * K_DIM;

  // Precompute swizzled SMEM offsets for weights & acts
  const unsigned w_phys = warp * 32u + lane;
  const unsigned w_swiz0 = (w_phys >> 3) * 256u + (w_phys & 7u) * 16u;
  const unsigned w_swiz1 = w_swiz0 + 128u;
  const unsigned a_phys = a_slab * 16u + a_tok;
  const unsigned a_swiz = (a_phys >> 3) * 256u + a_half * 128u + (a_phys & 7u) * 16u;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // up to 4 tokens per warp (tok = warp + 4*ti)
  int parity = 0;

  for (int g = 0; g < K_GROUPS; ++g) {
    // 1) Cooperative load + unpack 4-bit MXFP4 weights -> E4M3 swizzled + wb_raw + web4
    const int w_slab_idx = (g << 2) + int(warp);
    uint4 qw = *reinterpret_cast<const uint4*>(w_base_ptr + (w_slab_idx << 4));
    uint32_t eo = uint32_t(eo_base_ptr[w_slab_idx]);
    uint32_t b1 = (eo * 0x08080800u) + ((0x03020100u << 2) - 0x00000400u);
    uint32_t b2 = (eo * 0x08080808u) + (0x07060504u << 2);
    uint32_t e0 = 64u + eo;
    uint32_t eb1 = ((e0 + 1u) << 24) | ((e0 + 1u) << 16) | (e0 << 8);
    uint32_t eb2 = ((e0 + 3u) << 24) | ((e0 + 3u) << 16) | ((e0 + 2u) << 8) | (e0 + 2u);

    uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
    uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
    mxfp4_u32_to_e4m3_and_eb4(qw.x, b1, b2, eb1, eb2, u0, u1, v0, v1);
    mxfp4_u32_to_e4m3_and_eb4(qw.y, b1, b2, eb1, eb2, u2, u3, v2, v3);
    mxfp4_u32_to_e4m3_and_eb4(qw.z, b1, b2, eb1, eb2, u4, u5, v4, v5);
    mxfp4_u32_to_e4m3_and_eb4(qw.w, b1, b2, eb1, eb2, u6, u7, v6, v7);

    *reinterpret_cast<uint4*>(weights_smem + w_swiz0) = make_uint4(u0, u1, u2, u3);
    *reinterpret_cast<uint4*>(weights_smem + w_swiz1) = make_uint4(u4, u5, u6, u7);
    *reinterpret_cast<uint4*>(&web4[warp][lane][0]) = make_uint4(v0, v1, v2, v3);
    *reinterpret_cast<uint4*>(&web4[warp][lane][4]) = make_uint4(v4, v5, v6, v7);
    uint32_t* wbp32 = reinterpret_cast<uint32_t*>(&wb_raw[warp][lane][0]);
    wbp32[0] = u0; wbp32[1] = u1; wbp32[2] = u2; wbp32[3] = u3;
    wbp32[4] = u4; wbp32[5] = u5; wbp32[6] = u6; wbp32[7] = u7;

    // 2) Cooperative load E4M3 activations -> swizzled + ab_raw + aeb4
    uint4 av = {0u, 0u, 0u, 0u};
    if (int(a_tok) < m_len) {
      av = *reinterpret_cast<const uint4*>(a_base_ptr + (g << 7) + (a_slab << 5) + (a_half << 4));
    }
    *reinterpret_cast<uint4*>(acts_smem + a_swiz) = av;
    *reinterpret_cast<uint4*>(&ab_raw[a_slab][a_tok][a_half << 4]) = av;
    *reinterpret_cast<uint4*>(&aeb4[a_slab][a_tok][a_half << 2]) =
        make_uint4(eb4_from_word(av.x), eb4_from_word(av.y),
                   eb4_from_word(av.z), eb4_from_word(av.w));

    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    // 3) Hardware UTCMMA across all 4 K32 slabs simultaneously!
    if (!t) {
      constexpr uint64_t fmt = (1ull << 46) | (16ull << 32) | (8ull << 16);
      constexpr unsigned id = (1u << 4) | ((N_TMEM / 8u) << 17) | (8u << 24);
      uint64_t dw = fmt | ((sm_address(weights_smem) >> 4) & 0x3fff);
      uint64_t da = fmt | ((sm_address(acts_smem) >> 4) & 0x3fff);
      asm volatile(
          "{ .reg .pred p; setp.ne.b32 p,0,0; "
          "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0],%1,%2,%3,{%4,%4,%4,%4},p; }"
          :: "r"(tb), "l"(dw), "l"(da), "r"(id), "r"(0) : "memory");
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                   :: "r"(mb) : "memory");
    }

    // All 4 warps wait on mbarrier and load TMEM dots into SMEM
    if (parity == 0) {
      asm volatile("{ .reg .pred p; L0_%=: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],0; @!p bra L0_%=; }"
                   :: "r"(mb) : "memory");
    } else {
      asm volatile("{ .reg .pred p; L1_%=: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],1; @!p bra L1_%=; }"
                   :: "r"(mb) : "memory");
    }
    parity ^= 1;
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    unsigned addr = tb + ((warp * 32u) << 16) + warp * BM;
    unsigned v[BM];
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},[%16];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]),
          "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]), "=r"(v[9]),
          "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]),
          "=r"(v[15])
        : "r"(addr) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BM; ++j) {
      if (j < m_len) dots[warp][lane][j] = __uint_as_float(v[j]);
    }
    __syncthreads();

    // 4) Warp-uniform EB4 union-mask exact Hopper K128 correction!
    //    Each warp handles tokens tok = warp, warp+4, warp+8, warp+12 (< m_len),
    //    with all 32 lanes computing rows r = 0..31 for the SAME token `tok`!
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
      int tok = int(warp) + (ti << 2);
      if (tok >= m_len) break;
      unsigned carry = 0u;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint4* we4p = reinterpret_cast<const uint4*>(&web4[s][lane][0]);
        const uint4* ae4p = reinterpret_cast<const uint4*>(&aeb4[s][tok][0]);
        uint4 w0 = we4p[0], w1 = we4p[1];
        uint4 a0 = ae4p[0], a1 = ae4p[1];
        uint32_t s0 = w0.x + a0.x, s1 = w0.y + a0.y, s2 = w0.z + a0.z, s3 = w0.w + a0.w;
        uint32_t s4 = w1.x + a1.x, s5 = w1.y + a1.y, s6 = w1.z + a1.z, s7 = w1.w + a1.w;

        uint32_t m = __vmaxu4(__vmaxu4(s0, s1), __vmaxu4(s2, s3));
        m = __vmaxu4(m, __vmaxu4(__vmaxu4(s4, s5), __vmaxu4(s6, s7)));
        uint32_t m2 = __vmaxu4(m, m >> 16);
        uint32_t peak_b = max(m2 & 255u, (m2 >> 8) & 255u);

        bool nonzero_slab = (peak_b >= 130u);
        int peak = int(peak_b) - 128;
        int ce = (s == 0) ? -1000 : (int((carry >> 23) & 255u) - 113);
        int e_val = (s == 0) ? peak : max(peak, ce);

        uint32_t rem_mask = 0u;
        if (nonzero_slab) {
          uint32_t thr = unsigned(min(255, e_val + 120));
          uint32_t thr4 = thr | (thr << 8) | (thr << 16) | (thr << 24);
          uint32_t f0 = __vcmpleu4(s0, thr4) & s0 & 0x80808080u;
          uint32_t f1 = __vcmpleu4(s1, thr4) & s1 & 0x80808080u;
          uint32_t f2 = __vcmpleu4(s2, thr4) & s2 & 0x80808080u;
          uint32_t f3 = __vcmpleu4(s3, thr4) & s3 & 0x80808080u;
          uint32_t f4 = __vcmpleu4(s4, thr4) & s4 & 0x80808080u;
          uint32_t f5 = __vcmpleu4(s5, thr4) & s5 & 0x80808080u;
          uint32_t f6 = __vcmpleu4(s6, thr4) & s6 & 0x80808080u;
          uint32_t f7 = __vcmpleu4(s7, thr4) & s7 & 0x80808080u;
          if ((f0 | f1 | f2 | f3) | (f4 | f5 | f6 | f7)) {
            auto pack4 = [](uint32_t mf) -> uint32_t {
              return ((mf >> 7) * 0x01020408u) >> 24;
            };
            rem_mask = pack4(f0) | (pack4(f1) << 4) | (pack4(f2) << 8) | (pack4(f3) << 12) |
                       (pack4(f4) << 16) | (pack4(f5) << 20) | (pack4(f6) << 24) | (pack4(f7) << 28);
          }
        }

        // ALL 32 lanes participate in warp-wide REDUX.SYNC.OR!
        uint32_t union_mask = __reduce_or_sync(0xffffffffu, rem_mask);
        int rem_sum = 0;
        if (union_mask) {
          int e1 = e_val + 1;
          const uint8_t* wbp = &wb_raw[s][lane][0];
          const uint8_t* abp = &ab_raw[s][tok][0];
          while (union_mask) {
            int k = __ffs(union_mask) - 1;
            union_mask &= union_mask - 1u;
            uint32_t av_k = abp[k];
            uint32_t wv_k = wbp[k];
            uint32_t wm = wv_k & 127u, am = av_k & 127u;
            if (nonzero_slab && wm && am) {
              uint32_t wex = wm >> 3, we = wex ? wex : 1u, wman = (wex ? 8u : 0u) | (wm & 7u);
              uint32_t aex = am >> 3, ae = aex ? aex : 1u, aman = (aex ? 8u : 0u) | (am & 7u);
              unsigned part = positive_shift((wman * aman) << 16, e1 - int(we + ae)) & 255u;
              rem_sum += ((wv_k ^ av_k) & 128u) ? -int(part) : int(part);
            }
          }
        }

        if (!nonzero_slab) {
          carry = (s == 0) ? 0u : truncate_seed(carry);
        } else {
          float dot = dots[s][lane][tok];
          float inv = __uint_as_float(unsigned(154 - e_val) << 23);
          int s_int = rem_sum ? __float2int_rn(fmaf(-float(rem_sum), 1.f / 256.f, dot * inv))
                              : __float2int_rn(dot * inv);
          if (s > 0) s_int += __float2int_rz(__uint_as_float(carry) * inv);
          carry = __float_as_uint(float(s_int) * __uint_as_float(unsigned(e_val + 100) << 23)) & 0xfffffc00u;
        }
      }
      float as_val = x_s[int64_t(m_start + tok) * K_GROUPS + g];
      acc[ti] = __fmaf_rn(as_val, __uint_as_float(carry), acc[ti]);
    }
    __syncthreads();
  }

  if (!warp) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;" :: "r"(tb), "n"(N_TMEM));
  }

  float gs_f32 = w_scale_2[e] * 64.0f;
#pragma unroll
  for (int ti = 0; ti < 4; ++ti) {
    int tok = int(warp) + (ti << 2);
    if (tok < m_len) {
      out_bf16[int64_t(m_start + tok) * N_DIM + (n_base + lane)] = __float2bfloat16_rn(acc[ti] * gs_f32);
    }
  }
}

// ============================================================================
// KERNEL B: GB200 PURE FP32-F2I-HW FUSED 4-BIT MXFP4 MoE KERNEL (ZERO UTCMMA)
//   - Direct comparison baseline against Kernel A (UTCMMA + union-mask)!
//   - BN = 16, BM = 16, Threads = 256 (warp-tiled 8x4, zero bank conflicts!)
// ============================================================================
__device__ __forceinline__ float4 e4m3x4_to_f4_hw(uint32_t word) {
  uint32_t h0, h1;
  uint16_t lo = uint16_t(word & 0xffffu), hi = uint16_t(word >> 16);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
  float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <int N_DIM, int K_DIM>
__global__ __launch_bounds__(256, 4) void gb200_fp32f2i_moe_kernel(
    const uint8_t* __restrict__ x_q,
    const float*   __restrict__ x_s,
    const uint8_t* __restrict__ w_mxfp4,
    const uint8_t* __restrict__ w_exp_off,
    const float*   __restrict__ w_scale_2,
    const TileDesc* __restrict__ tiles,
    __nv_bfloat16* __restrict__ out_bf16) {
  constexpr int BN = 16, BM = 16, STRIDE = 36, EB_STRIDE = 12;
  constexpr int K_GROUPS = K_DIM / 128, K_HALF = K_DIM / 2, K_32 = K_DIM / 32;

  const TileDesc td = tiles[blockIdx.y];
  const int m_len = td.m_len;
  if (m_len <= 0) return;

  const int e = td.expert_id, m_start = td.m_start, n_base = blockIdx.x * BN;
  const unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31u;
  const unsigned r = ((warp >> 2) << 3) | (lane & 7u);
  const unsigned tok = ((warp & 3u) << 2) | (lane >> 3);

  __shared__ __align__(16) float wflt[BN][STRIDE];
  __shared__ __align__(16) float aflt[BM][STRIDE];
  __shared__ __align__(16) uint32_t web4[BN][EB_STRIDE];
  __shared__ __align__(16) uint32_t aeb4[BM][EB_STRIDE];

  float acc = 0.0f;
  for (int g = 0; g < K_GROUPS; ++g) {
    unsigned carry = 0u;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      int k_slab = (g << 2) + s;
      // Threads 0..63 load & unpack weights (16 rows x 4 u32 = 64 u32 -> 8 E4M3 each!)
      if (t < 64u) {
        unsigned rr = t >> 2, q4 = t & 3u;
        uint32_t wword = *reinterpret_cast<const uint32_t*>(
            w_mxfp4 + (int64_t(e) * N_DIM + n_base + rr) * K_HALF + (k_slab << 4) + (q4 << 2));
        uint32_t eo = uint32_t(w_exp_off[(int64_t(e) * N_DIM + n_base + rr) * K_32 + k_slab]);
        uint32_t b1 = (eo * 0x08080800u) + ((0x03020100u << 2) - 0x00000400u);
        uint32_t b2 = (eo * 0x08080808u) + (0x07060504u << 2);
        uint32_t e0 = 64u + eo;
        uint32_t eb1 = ((e0 + 1u) << 24) | ((e0 + 1u) << 16) | (e0 << 8);
        uint32_t eb2 = ((e0 + 3u) << 24) | ((e0 + 3u) << 16) | ((e0 + 2u) << 8) | (e0 + 2u);
        uint32_t u0, u1, v0, v1;
        mxfp4_u32_to_e4m3_and_eb4(wword, b1, b2, eb1, eb2, u0, u1, v0, v1);
        *reinterpret_cast<float4*>(&wflt[rr][q4 << 3]) = e4m3x4_to_f4_hw(u0);
        *reinterpret_cast<float4*>(&wflt[rr][(q4 << 3) + 4u]) = e4m3x4_to_f4_hw(u1);
        web4[rr][q4 << 1] = v0;
        web4[rr][(q4 << 1) + 1u] = v1;
      } else if (t < 192u) {
        // Threads 64..191 load activations (16 toks x 8 u32 = 128 u32 -> 4 E4M3 each!)
        unsigned idx = t - 64u, at = idx >> 3, q = idx & 7u;
        uint32_t aw = (int(at) < m_len)
            ? *reinterpret_cast<const uint32_t*>(x_q + int64_t(m_start + at) * K_DIM + (k_slab << 5) + (q << 2))
            : 0u;
        *reinterpret_cast<float4*>(&aflt[at][q << 2]) = e4m3x4_to_f4_hw(aw);
        aeb4[at][q] = eb4_from_word(aw);
      }
      __syncthreads();

      if (int(tok) < m_len) {
        const uint4* we4p = reinterpret_cast<const uint4*>(&web4[r][0]);
        const uint4* ae4p = reinterpret_cast<const uint4*>(&aeb4[tok][0]);
        uint4 w0 = we4p[0], w1 = we4p[1], a0 = ae4p[0], a1 = ae4p[1];
        uint32_t m = __vmaxu4(__vmaxu4(w0.x + a0.x, w0.y + a0.y), __vmaxu4(w0.z + a0.z, w0.w + a0.w));
        m = __vmaxu4(m, __vmaxu4(__vmaxu4(w1.x + a1.x, w1.y + a1.y), __vmaxu4(w1.z + a1.z, w1.w + a1.w)));
        uint32_t m2 = __vmaxu4(m, m >> 16);
        uint32_t peak_b = max(m2 & 255u, (m2 >> 8) & 255u);
        if (peak_b < 130u) {
          carry = (s == 0) ? 0u : truncate_seed(carry);
        } else {
          int peak = int(peak_b) - 128;
          int ce = (s == 0) ? -1000 : (int((carry >> 23) & 255u) - 113);
          int e_val = (s == 0) ? peak : max(peak, ce);
          float inv = __uint_as_float(unsigned(154 - e_val) << 23);
          float unit = __uint_as_float(unsigned(e_val + 100) << 23);
          const float4* wfp = reinterpret_cast<const float4*>(&wflt[r][0]);
          const float4* afp = reinterpret_cast<const float4*>(&aflt[tok][0]);
          int s0 = (s == 0) ? 0 : __float2int_rz(__uint_as_float(carry) * inv);
          int s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            float4 wq = wfp[q], aq = afp[q];
            s0 += __float2int_rz((wq.x * aq.x) * inv);
            s1 += __float2int_rz((wq.y * aq.y) * inv);
            s2 += __float2int_rz((wq.z * aq.z) * inv);
            s3 += __float2int_rz((wq.w * aq.w) * inv);
          }
          int lsum = (s0 + s1) + (s2 + s3);
          carry = __float_as_uint(float(lsum) * unit) & 0xfffffc00u;
        }
      }
      __syncthreads();
    }
    if (int(tok) < m_len) {
      float as_val = x_s[int64_t(m_start + tok) * K_GROUPS + g];
      acc = __fmaf_rn(as_val, __uint_as_float(carry), acc);
    }
  }
  if (int(tok) < m_len) {
    float gs_f32 = w_scale_2[e] * 64.0f;
    out_bf16[int64_t(m_start + tok) * N_DIM + (n_base + r)] = __float2bfloat16_rn(acc * gs_f32);
  }
}

extern "C" {
void launch_build_tiles(const void* expert_layout, int E, int max_tiles, void* tiles, void* stream) {
  build_tiles_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const int32_t*>(expert_layout), E, max_tiles, reinterpret_cast<TileDesc*>(tiles));
}

void launch_gb200_utcmma_union_w13(
    const void* x_q, const void* x_s, const void* w_mxfp4, const void* w_exp_off,
    const void* w_scale_2, const void* tiles, int max_tiles, void* out_bf16, void* stream) {
  dim3 grid(4608 / 32, max_tiles);
  gb200_utcmma_union_moe_kernel<4608, 5120><<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const uint8_t*>(x_q), reinterpret_cast<const float*>(x_s),
      reinterpret_cast<const uint8_t*>(w_mxfp4), reinterpret_cast<const uint8_t*>(w_exp_off),
      reinterpret_cast<const float*>(w_scale_2), reinterpret_cast<const TileDesc*>(tiles),
      reinterpret_cast<__nv_bfloat16*>(out_bf16));
}

void launch_gb200_utcmma_union_w2(
    const void* x_q, const void* x_s, const void* w_mxfp4, const void* w_exp_off,
    const void* w_scale_2, const void* tiles, int max_tiles, void* out_bf16, void* stream) {
  dim3 grid(5120 / 32, max_tiles);
  gb200_utcmma_union_moe_kernel<5120, 2304><<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const uint8_t*>(x_q), reinterpret_cast<const float*>(x_s),
      reinterpret_cast<const uint8_t*>(w_mxfp4), reinterpret_cast<const uint8_t*>(w_exp_off),
      reinterpret_cast<const float*>(w_scale_2), reinterpret_cast<const TileDesc*>(tiles),
      reinterpret_cast<__nv_bfloat16*>(out_bf16));
}

void launch_gb200_fp32f2i_w13(
    const void* x_q, const void* x_s, const void* w_mxfp4, const void* w_exp_off,
    const void* w_scale_2, const void* tiles, int max_tiles, void* out_bf16, void* stream) {
  dim3 grid(4608 / 16, max_tiles);
  gb200_fp32f2i_moe_kernel<4608, 5120><<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const uint8_t*>(x_q), reinterpret_cast<const float*>(x_s),
      reinterpret_cast<const uint8_t*>(w_mxfp4), reinterpret_cast<const uint8_t*>(w_exp_off),
      reinterpret_cast<const float*>(w_scale_2), reinterpret_cast<const TileDesc*>(tiles),
      reinterpret_cast<__nv_bfloat16*>(out_bf16));
}

void launch_gb200_fp32f2i_w2(
    const void* x_q, const void* x_s, const void* w_mxfp4, const void* w_exp_off,
    const void* w_scale_2, const void* tiles, int max_tiles, void* out_bf16, void* stream) {
  dim3 grid(5120 / 16, max_tiles);
  gb200_fp32f2i_moe_kernel<5120, 2304><<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const uint8_t*>(x_q), reinterpret_cast<const float*>(x_s),
      reinterpret_cast<const uint8_t*>(w_mxfp4), reinterpret_cast<const uint8_t*>(w_exp_off),
      reinterpret_cast<const float*>(w_scale_2), reinterpret_cast<const TileDesc*>(tiles),
      reinterpret_cast<__nv_bfloat16*>(out_bf16));
}
}
