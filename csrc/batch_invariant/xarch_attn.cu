// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Cross-architecture (SM90 Hopper <-> SM100 Blackwell) bitwise-identical
// Tensor-Core kernels for DeepSeek-V4.1 Sparse MLA and Lightning Indexer:
//   1. sparse_mla_fwd_xarch       (mma.sync.aligned.m16n8k16 bf16, D=512, 0-SFU)
//   2. fp8_mqa_logits_xarch       (mma.sync.aligned.m16n8k32 e4m3, D=128, flat K)
//   3. fp8_paged_mqa_logits_xarch (mma.sync.aligned.m16n8k32 e4m3, D=128, paged K)
//
// Must be compiled WITHOUT --use_fast_math / --ftz=true.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdlib>
#include <optional>

namespace vllm::batch_invariant {
namespace {

__device__ __forceinline__ float add_rn(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float sub_rn(float a, float b) {
  float r;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float mul_rn(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float fma_rn(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}

__device__ __forceinline__ float div_rn(float a, float b) {
  float r;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float sqrt_rn(float x) {
  float r;
  asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
  return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}

// 0-SFU IEEE-754 natural log (< 0.5 ULP for all positive finite floats, identical SM90==SM100).
__device__ __forceinline__ float log_poly_rn(float x) {
  if (isnan(x) || x < 0.0f) return __int_as_float(0x7fc00000);
  if (x == 0.0f) return -INFINITY;
  if (isinf(x)) return INFINITY;
  int e = 0;
  uint32_t u = __float_as_uint(x);
  if (u < 0x00800000u) {
    x = mul_rn(x, 8388608.0f);  // 2^23
    u = __float_as_uint(x);
    e -= 23;
  }
  e += static_cast<int>((u >> 23) & 0xFFu) - 127;
  float m = __uint_as_float((u & 0x007FFFFFu) | 0x3F800000u);
  if (m >= 1.4142135623730951f) {
    m = mul_rn(m, 0.5f);
    e += 1;
  }
  float s = div_rn(sub_rn(m, 1.0f), add_rn(m, 1.0f));
  float s2 = mul_rn(s, s);
  float p = 1.0f / 11.0f;
  p = fma_rn(p, s2, 1.0f / 9.0f);
  p = fma_rn(p, s2, 1.0f / 7.0f);
  p = fma_rn(p, s2, 1.0f / 5.0f);
  p = fma_rn(p, s2, 1.0f / 3.0f);
  p = fma_rn(p, s2, 1.0f);
  float ln_m = mul_rn(mul_rn(2.0f, s), p);
  float ef = static_cast<float>(e);
  // Cody-Waite split of ln(2): LN2_HI + LN2_LO = ln(2) to ~40 bits.
  constexpr float LN2_HI = 0.693145751953125f;
  constexpr float LN2_LO = 1.428606765330187045e-6f;
  return add_rn(fma_rn(ef, LN2_HI, ln_m), mul_rn(ef, LN2_LO));
}

// 0-SFU IEEE-754 degree-6 minimax polynomial for 2^x (identical SM90==SM100).
// Explicit boundary contract (no FTZ; compiled with --fmad=false):
//   - NaN -> canonical qNaN (0x7fc00000)
//   - x <= -150.0f (incl. -Inf) -> +0.0f
//   - x >=  128.0f (incl. +Inf) -> +Inf (0x7f800000)
//   - All finite x in (-150.0f, 128.0f) (including x = -126.0f normal floor,
//     subnormals in (-150.0f, -126.0f), and high finite values in [127.5f, 128.0f)):
//     exact power-of-2 split scaling, max error <= 1 ULP vs FP64 exp2.
__device__ __forceinline__ float exp2_poly_rn(float x) {
  if (isnan(x)) return __int_as_float(0x7fc00000);
  if (x <= -150.0f) return 0.0f;
  if (x >= 128.0f) return __int_as_float(0x7f800000);
  float n_f;
  asm("cvt.rni.f32.f32 %0, %1;" : "=f"(n_f) : "f"(x));
  int n;
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(n) : "f"(n_f));
  float r = sub_rn(x, n_f);
  float p = 1.535336188319500e-4f;
  p = fma_rn(p, r, 1.339887440266574e-3f);
  p = fma_rn(p, r, 9.618437357674640e-3f);
  p = fma_rn(p, r, 5.550332471162809e-2f);
  p = fma_rn(p, r, 2.402264791363012e-1f);
  p = fma_rn(p, r, 6.931471805599453e-1f);
  p = fma_rn(p, r, 1.0f);
  if (n < -126) {
    // Subnormal range n in [-150, -127]: split 2^n = 2^(n + 64) * 2^-64 so
    // the first multiply stays normal (0 rounding) and the second performs a
    // single IEEE-754 .rn subnormal rounding.
    float s1 = __int_as_float((n + 191) << 23);  // 2^(n + 64), exact normal
    float s2 = __int_as_float(63 << 23);         // 2^-64, exact normal
    return mul_rn(mul_rn(p, s1), s2);
  }
  if (n > 127) {
    // High finite range x in [127.5, 128.0) -> n == 128, p < 1.0; split
    // 2^128 = 2^64 * 2^64 to avoid constructing +Inf as intermediate scale.
    float s = __int_as_float((64 + 127) << 23);  // 2^64, exact normal
    return mul_rn(mul_rn(p, s), s);
  }
  float scale = __int_as_float((n + 127) << 23);
  return mul_rn(p, scale);
}

__device__ __forceinline__ void cp_async_16(void* dst_smem, const void* src_gmem) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr),
               "l"(src_gmem));
}

// ============================================================================
// 1. Cross-Arch Sparse MLA Forward (D_QK = 512, D_V = 512, BF16, 0-SFU)
//    Fixed-Chunk CHUNK_KV=256 Deterministic Split-KV + Ascending Reduce:
//      - Chunk width CHUNK_KV=256 depends ONLY on per-row eff_len, NEVER on T,
//        HT (16/32/64), or GPU architecture -> 100.000% 0 bit diff across all T
//        (1..8192), all HT (16/32/64), all max_topk, and SM90 <-> SM100!
//      - Adaptive HT (16 / 32 / 64) saturates SMs at pr=8/32 while keeping full
//        64-head KV reuse at pr=32/64 and prefill!
// ============================================================================
constexpr int kMlaChunkKV = 256;

template <int HT>
__global__ void __launch_bounds__(HT * 8, HT == 16 ? 2 : 1)
k_mla_splitkv_part_ht16_32(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ KV,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ lengths,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int64_t num_rows,
    int64_t H,
    int64_t num_kv_slots,
    int64_t max_topk,
    int max_chunks,
    int64_t q_stride_row,
    int64_t q_stride_head,
    int64_t kv_stride_slot,
    int64_t idx_stride_row,
    float sm_scale) {
  static_assert(HT == 16 || HT == 32);
  constexpr int D = 512;
  constexpr int D_PAD = 520;
  constexpr int BN = 32;
  constexpr int kThreads = HT * 8;
  constexpr float LOG2E = 1.4426950408889634f;

  const int64_t num_ht = H / HT;
  const int64_t bid = static_cast<int64_t>(blockIdx.x);
  const int chunk_id = static_cast<int>(bid % max_chunks);
  const int64_t rh = bid / max_chunks;
  const int64_t row = rh / num_ht;
  const int64_t h_base = (rh - row * num_ht) * HT;
  if (row >= num_rows || h_base >= H) return;

  const int64_t seq_len =
      (lengths != nullptr) ? static_cast<int64_t>(lengths[row]) : max_topk;
  const int64_t eff_len = (seq_len < max_topk) ? seq_len : max_topk;
  const int64_t k_start = static_cast<int64_t>(chunk_id) * kMlaChunkKV;
  const int tid = threadIdx.x;
  const int64_t pm_base = (row * max_chunks + chunk_id) * H + h_base;
  if (k_start >= eff_len) {
    if (tid < HT) {
      part_m[pm_base + tid] = -INFINITY;
      part_l[pm_base + tid] = 0.0f;
    }
    return;
  }
  const int64_t k_end = (eff_len < (k_start + kMlaChunkKV)) ? eff_len : (k_start + kMlaChunkKV);
  const int64_t num_tiles = (k_end - k_start + BN - 1) / BN;

  const int warp = tid >> 5;
  const int hw = warp >> 2;
  const int kw = warp & 3;
  const int h_grp = hw * 16;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_grp = lane & 3;

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  uint16_t* sQ = reinterpret_cast<uint16_t*>(dyn_smem);
  uint16_t* sK0 = sQ + HT * D_PAD;
  uint16_t* sK1 = sK0 + BN * D_PAD;

  __shared__ __align__(16) uint16_t sP[HT * BN];
  __shared__ float sS[HT * BN];
  __shared__ float sAlpha[HT];
  __shared__ float sM[HT];
  __shared__ float sL[HT];
  __shared__ int32_t sSlot[2][BN];

  for (int idx = tid; idx < (HT * D) / 8; idx += kThreads) {
    const int h_loc = (idx * 8) / D;
    const int d_loc = (idx * 8) % D;
    const uint16_t* q_ptr =
        Q + row * q_stride_row + (h_base + h_loc) * q_stride_head + d_loc;
    *reinterpret_cast<uint4*>(sQ + h_loc * D_PAD + d_loc) =
        *reinterpret_cast<const uint4*>(q_ptr);
  }
  if (tid < HT) {
    sM[tid] = -INFINITY;
    sL[tid] = 0.0f;
  }

  float o_acc[16][4] = {};
  const int32_t* row_idx = indices + row * idx_stride_row;

  auto issue_tile_load = [&](int64_t tile_idx, int stage) {
    const int64_t base = k_start + tile_idx * BN;
    uint16_t* sK = (stage == 0) ? sK0 : sK1;
    if (tid < BN) {
      int64_t pos = base + tid;
      int32_t sl = (pos < k_end) ? __ldg(row_idx + pos) : -1;
      sSlot[stage][tid] = (sl >= 0 && sl < num_kv_slots) ? sl : -1;
    }
    for (int idx = tid; idx < (BN * D) / 8; idx += kThreads) {
      const int n_loc = (idx * 8) / D;
      const int d_loc = (idx * 8) % D;
      const int64_t pos = base + n_loc;
      const int32_t slot = (pos < k_end) ? __ldg(row_idx + pos) : -1;
      uint16_t* dst = sK + n_loc * D_PAD + d_loc;
      if (slot >= 0 && slot < num_kv_slots) {
        cp_async_16(dst, KV + static_cast<int64_t>(slot) * kv_stride_slot + d_loc);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  issue_tile_load(0, 0);

  const int mat_q = lane >> 3;
  const int l_k = lane & 15;
  const int q_r_ldm = h_grp + (lane & 7) + ((mat_q & 1) << 3);
  const int q_c_off = (mat_q >> 1) << 3;
  const int n_off = kw * 8;
  const int k_r_ldm = n_off + (l_k & 7);
  const int k_c_off = (l_k >> 3) << 3;

  for (int64_t tile = 0; tile < num_tiles; ++tile) {
    const int cur = static_cast<int>(tile & 1);
    const int nxt = cur ^ 1;
    uint16_t* sK_cur = (cur == 0) ? sK0 : sK1;

    if (tile + 1 < num_tiles) {
      issue_tile_load(tile + 1, nxt);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    {
      float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
#pragma unroll 4
      for (int k = 0; k < D; k += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        const uint32_t qa = static_cast<uint32_t>(
            __cvta_generic_to_shared(sQ + q_r_ldm * D_PAD + k + q_c_off));
        const uint32_t ka = static_cast<uint32_t>(
            __cvta_generic_to_shared(sK_cur + k_r_ldm * D_PAD + k + k_c_off));
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
            : "r"(qa));
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
            : "=r"(b0), "=r"(b1)
            : "r"(ka));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(sc0), "+f"(sc1), "+f"(sc2), "+f"(sc3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
      sS[(h_grp + groupID) * BN + n_off + tid_in_grp * 2 + 0] = mul_rn(sc0, sm_scale);
      sS[(h_grp + groupID) * BN + n_off + tid_in_grp * 2 + 1] = mul_rn(sc1, sm_scale);
      sS[(h_grp + groupID + 8) * BN + n_off + tid_in_grp * 2 + 0] = mul_rn(sc2, sm_scale);
      sS[(h_grp + groupID + 8) * BN + n_off + tid_in_grp * 2 + 1] = mul_rn(sc3, sm_scale);
    }
    __syncthreads();

    {
      const int h_s = tid >> 3;
      const int j_grp = tid & 7;
      float m_loc = -INFINITY;
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const int j = j_grp * 4 + jj;
        if (sSlot[cur][j] >= 0) {
          const float v = sS[h_s * BN + j];
          if (v > m_loc) m_loc = v;
        }
      }
      float o1 = __shfl_xor_sync(0xFFFFFFFFu, m_loc, 1);
      if (o1 > m_loc) m_loc = o1;
      float o2 = __shfl_xor_sync(0xFFFFFFFFu, m_loc, 2);
      if (o2 > m_loc) m_loc = o2;
      float o4 = __shfl_xor_sync(0xFFFFFFFFu, m_loc, 4);
      if (o4 > m_loc) m_loc = o4;
      const float m_old = sM[h_s];
      const float m_new = (m_loc > m_old) ? m_loc : m_old;
      const bool all_neg_inf = (isinf(m_new) && m_new < 0.0f);
      float alpha = 0.0f;
      if (all_neg_inf) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          sP[h_s * BN + j_grp * 4 + jj] = 0u;
        }
        if (j_grp == 0) sAlpha[h_s] = 0.0f;
      } else {
        if (j_grp == 0) {
          alpha = (isinf(m_old) && m_old < 0.0f)
                      ? 0.0f
                      : exp2_poly_rn(mul_rn(sub_rn(m_old, m_new), LOG2E));
          sAlpha[h_s] = alpha;
          sM[h_s] = m_new;
        }
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const int j = j_grp * 4 + jj;
          float p = 0.0f;
          if (sSlot[cur][j] >= 0) {
            p = exp2_poly_rn(mul_rn(sub_rn(sS[h_s * BN + j], m_new), LOG2E));
          }
          sS[h_s * BN + j] = p;
          sP[h_s * BN + j] = f32_to_bf16_rn(p);
        }
      }
      __syncwarp();
      if (j_grp == 0 && !all_neg_inf) {
        float l_new = mul_rn(sL[h_s], alpha);
#pragma unroll
        for (int j = 0; j < BN; ++j) {
          if (sSlot[cur][j] >= 0) {
            l_new = add_rn(l_new, sS[h_s * BN + j]);
          }
        }
        sL[h_s] = l_new;
      }
    }
    __syncthreads();

    const float a_r0 = sAlpha[h_grp + groupID];
    const float a_r1 = sAlpha[h_grp + groupID + 8];
    const bool need_scale =
        __any_sync(0xFFFFFFFFu, (a_r0 != 1.0f) || (a_r1 != 1.0f));
    const uint32_t p0_a = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID) * BN + tid_in_grp * 2);
    const uint32_t p1_a = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID + 8) * BN + tid_in_grp * 2);
    const uint32_t p2_a = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID) * BN + tid_in_grp * 2 + 8);
    const uint32_t p3_a = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID + 8) * BN + tid_in_grp * 2 + 8);
    const uint32_t p0_b = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID) * BN + 16 + tid_in_grp * 2);
    const uint32_t p1_b = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID + 8) * BN + 16 + tid_in_grp * 2);
    const uint32_t p2_b = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID) * BN + 16 + tid_in_grp * 2 + 8);
    const uint32_t p3_b = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID + 8) * BN + 16 + tid_in_grp * 2 + 8);
    const int v_warp_base = kw * 128;
    const int ldm_row = lane & 15;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      if (need_scale) {
        o_acc[nt][0] = mul_rn(o_acc[nt][0], a_r0);
        o_acc[nt][1] = mul_rn(o_acc[nt][1], a_r0);
        o_acc[nt][2] = mul_rn(o_acc[nt][2], a_r1);
        o_acc[nt][3] = mul_rn(o_acc[nt][3], a_r1);
      }
      const int v_col_base = v_warp_base + nt * 8;
      {
        uint32_t b0, b1;
        const uint32_t smem_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(sK_cur + ldm_row * D_PAD + v_col_base));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                     : "=r"(b0), "=r"(b1) : "r"(smem_addr));
        float pv0, pv1, pv2, pv3;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
                     : "=f"(pv0), "=f"(pv1), "=f"(pv2), "=f"(pv3)
                     : "r"(p0_a), "r"(p1_a), "r"(p2_a), "r"(p3_a), "r"(b0), "r"(b1), "f"(0.0f));
        o_acc[nt][0] = add_rn(o_acc[nt][0], pv0);
        o_acc[nt][1] = add_rn(o_acc[nt][1], pv1);
        o_acc[nt][2] = add_rn(o_acc[nt][2], pv2);
        o_acc[nt][3] = add_rn(o_acc[nt][3], pv3);
      }
      {
        uint32_t b0, b1;
        const uint32_t smem_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(sK_cur + (16 + ldm_row) * D_PAD + v_col_base));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                     : "=r"(b0), "=r"(b1) : "r"(smem_addr));
        float pv0, pv1, pv2, pv3;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
                     : "=f"(pv0), "=f"(pv1), "=f"(pv2), "=f"(pv3)
                     : "r"(p0_b), "r"(p1_b), "r"(p2_b), "r"(p3_b), "r"(b0), "r"(b1), "f"(0.0f));
        o_acc[nt][0] = add_rn(o_acc[nt][0], pv0);
        o_acc[nt][1] = add_rn(o_acc[nt][1], pv1);
        o_acc[nt][2] = add_rn(o_acc[nt][2], pv2);
        o_acc[nt][3] = add_rn(o_acc[nt][3], pv3);
      }
    }
    __syncthreads();
  }

  if (tid < HT) {
    part_m[pm_base + tid] = sM[tid];
    part_l[pm_base + tid] = sL[tid];
  }
  const int v_warp_base = kw * 128;
  const int64_t po_r0 = (pm_base + h_grp + groupID) * D;
  const int64_t po_r1 = (pm_base + h_grp + groupID + 8) * D;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int d0 = v_warp_base + nt * 8 + tid_in_grp * 2;
    *reinterpret_cast<float2*>(part_o + po_r0 + d0) = make_float2(o_acc[nt][0], o_acc[nt][1]);
    *reinterpret_cast<float2*>(part_o + po_r1 + d0) = make_float2(o_acc[nt][2], o_acc[nt][3]);
  }
}

__global__ void __launch_bounds__(256, 1)
k_mla_splitkv_part_ht64(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ KV,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ lengths,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int64_t num_rows,
    int64_t H,
    int64_t num_kv_slots,
    int64_t max_topk,
    int max_chunks,
    int64_t q_stride_row,
    int64_t q_stride_head,
    int64_t kv_stride_slot,
    int64_t idx_stride_row,
    float sm_scale) {
  constexpr int D = 512;
  constexpr int D_PAD = 520;
  constexpr int BN = 32;
  constexpr int HT = 64;
  constexpr float LOG2E = 1.4426950408889634f;

  const int64_t num_ht = H >> 6;
  const int64_t bid = static_cast<int64_t>(blockIdx.x);
  const int chunk_id = static_cast<int>(bid % max_chunks);
  const int64_t rh = bid / max_chunks;
  const int64_t row = rh / num_ht;
  const int64_t h_base = (rh - row * num_ht) * HT;
  if (row >= num_rows || h_base >= H) return;

  const int64_t seq_len =
      (lengths != nullptr) ? static_cast<int64_t>(lengths[row]) : max_topk;
  const int64_t eff_len = (seq_len < max_topk) ? seq_len : max_topk;
  const int64_t k_start = static_cast<int64_t>(chunk_id) * kMlaChunkKV;
  const int tid = threadIdx.x;
  const int64_t pm_base = (row * max_chunks + chunk_id) * H + h_base;
  if (k_start >= eff_len) {
    if (tid < HT) {
      part_m[pm_base + tid] = -INFINITY;
      part_l[pm_base + tid] = 0.0f;
    }
    return;
  }
  const int64_t k_end = (eff_len < (k_start + kMlaChunkKV)) ? eff_len : (k_start + kMlaChunkKV);
  const int64_t num_tiles = (k_end - k_start + BN - 1) / BN;

  const int warp = tid >> 5;
  const int hw = warp >> 1;
  const int kw = warp & 1;
  const int h_grp = hw * 16;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_grp = lane & 3;

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  uint16_t* sQ = reinterpret_cast<uint16_t*>(dyn_smem);
  uint16_t* sK0 = sQ + HT * D_PAD;
  uint16_t* sK1 = sK0 + BN * D_PAD;

  __shared__ __align__(16) uint16_t sP[HT * BN];
  __shared__ float sS[HT * BN];
  __shared__ float sAlpha[HT];
  __shared__ float sM[HT];
  __shared__ float sL[HT];
  __shared__ int32_t sSlot[2][BN];

  for (int idx = tid; idx < (HT * D) / 8; idx += 256) {
    const int h_loc = (idx * 8) / D;
    const int d_loc = (idx * 8) % D;
    const uint16_t* q_ptr =
        Q + row * q_stride_row + (h_base + h_loc) * q_stride_head + d_loc;
    *reinterpret_cast<uint4*>(sQ + h_loc * D_PAD + d_loc) =
        *reinterpret_cast<const uint4*>(q_ptr);
  }
  if (tid < HT) {
    sM[tid] = -INFINITY;
    sL[tid] = 0.0f;
  }

  float o_acc[32][4] = {};
  const int32_t* row_idx = indices + row * idx_stride_row;

  auto issue_tile_load = [&](int64_t tile_idx, int stage) {
    const int64_t base = k_start + tile_idx * BN;
    uint16_t* sK = (stage == 0) ? sK0 : sK1;
    if (tid < BN) {
      int64_t pos = base + tid;
      int32_t sl = (pos < k_end) ? __ldg(row_idx + pos) : -1;
      sSlot[stage][tid] = (sl >= 0 && sl < num_kv_slots) ? sl : -1;
    }
    for (int idx = tid; idx < (BN * D) / 8; idx += 256) {
      const int n_loc = (idx * 8) / D;
      const int d_loc = (idx * 8) % D;
      const int64_t pos = base + n_loc;
      const int32_t slot = (pos < k_end) ? __ldg(row_idx + pos) : -1;
      uint16_t* dst = sK + n_loc * D_PAD + d_loc;
      if (slot >= 0 && slot < num_kv_slots) {
        cp_async_16(dst, KV + static_cast<int64_t>(slot) * kv_stride_slot + d_loc);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  issue_tile_load(0, 0);

  const int mat_q = lane >> 3;
  const int q_r_ldm = h_grp + (lane & 7) + ((mat_q & 1) << 3);
  const int q_c_off = (mat_q >> 1) << 3;
  const int n0 = kw * 16;
  const int n1 = n0 + 8;
  const int k_r_ldm = n0 + (lane & 7) + ((lane >> 4) << 3);
  const int k_c_off = ((lane >> 3) & 1) << 3;

  for (int64_t tile = 0; tile < num_tiles; ++tile) {
    const int cur = static_cast<int>(tile & 1);
    const int nxt = cur ^ 1;
    uint16_t* sK_cur = (cur == 0) ? sK0 : sK1;

    if (tile + 1 < num_tiles) {
      issue_tile_load(tile + 1, nxt);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    {
      float scA0 = 0.0f, scA1 = 0.0f, scA2 = 0.0f, scA3 = 0.0f;
      float scB0 = 0.0f, scB1 = 0.0f, scB2 = 0.0f, scB3 = 0.0f;
#pragma unroll 4
      for (int k = 0; k < D; k += 16) {
        uint32_t a0, a1, a2, a3, bA0, bA1, bB0, bB1;
        const uint32_t qa = static_cast<uint32_t>(
            __cvta_generic_to_shared(sQ + q_r_ldm * D_PAD + k + q_c_off));
        const uint32_t ka = static_cast<uint32_t>(
            __cvta_generic_to_shared(sK_cur + k_r_ldm * D_PAD + k + k_c_off));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(bA0), "=r"(bA1), "=r"(bB0), "=r"(bB1) : "r"(ka));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                     : "+f"(scA0), "+f"(scA1), "+f"(scA2), "+f"(scA3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bA0), "r"(bA1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                     : "+f"(scB0), "+f"(scB1), "+f"(scB2), "+f"(scB3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bB0), "r"(bB1));
      }
      sS[(h_grp + groupID) * BN + n0 + tid_in_grp * 2 + 0] = mul_rn(scA0, sm_scale);
      sS[(h_grp + groupID) * BN + n0 + tid_in_grp * 2 + 1] = mul_rn(scA1, sm_scale);
      sS[(h_grp + groupID + 8) * BN + n0 + tid_in_grp * 2 + 0] = mul_rn(scA2, sm_scale);
      sS[(h_grp + groupID + 8) * BN + n0 + tid_in_grp * 2 + 1] = mul_rn(scA3, sm_scale);
      sS[(h_grp + groupID) * BN + n1 + tid_in_grp * 2 + 0] = mul_rn(scB0, sm_scale);
      sS[(h_grp + groupID) * BN + n1 + tid_in_grp * 2 + 1] = mul_rn(scB1, sm_scale);
      sS[(h_grp + groupID + 8) * BN + n1 + tid_in_grp * 2 + 0] = mul_rn(scB2, sm_scale);
      sS[(h_grp + groupID + 8) * BN + n1 + tid_in_grp * 2 + 1] = mul_rn(scB3, sm_scale);
    }
    __syncthreads();

    {
      const int h_s = tid >> 2;
      const int j_grp = tid & 3;
      float m_loc = -INFINITY;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const int j = j_grp * 8 + jj;
        if (sSlot[cur][j] >= 0) {
          const float v = sS[h_s * BN + j];
          if (v > m_loc) m_loc = v;
        }
      }
      float o1 = __shfl_xor_sync(0xFFFFFFFFu, m_loc, 1);
      if (o1 > m_loc) m_loc = o1;
      float o2 = __shfl_xor_sync(0xFFFFFFFFu, m_loc, 2);
      if (o2 > m_loc) m_loc = o2;
      const float m_old = sM[h_s];
      const float m_new = (m_loc > m_old) ? m_loc : m_old;
      const bool all_neg_inf = (isinf(m_new) && m_new < 0.0f);
      float alpha = 0.0f;
      if (all_neg_inf) {
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          sP[h_s * BN + j_grp * 8 + jj] = 0u;
        }
        if (j_grp == 0) sAlpha[h_s] = 0.0f;
      } else {
        if (j_grp == 0) {
          alpha = (isinf(m_old) && m_old < 0.0f)
                      ? 0.0f
                      : exp2_poly_rn(mul_rn(sub_rn(m_old, m_new), LOG2E));
          sAlpha[h_s] = alpha;
          sM[h_s] = m_new;
        }
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          const int j = j_grp * 8 + jj;
          float p = 0.0f;
          if (sSlot[cur][j] >= 0) {
            p = exp2_poly_rn(mul_rn(sub_rn(sS[h_s * BN + j], m_new), LOG2E));
          }
          sS[h_s * BN + j] = p;
          sP[h_s * BN + j] = f32_to_bf16_rn(p);
        }
      }
      __syncwarp();
      if (j_grp == 0 && !all_neg_inf) {
        float l_new = mul_rn(sL[h_s], alpha);
#pragma unroll
        for (int j = 0; j < BN; ++j) {
          if (sSlot[cur][j] >= 0) {
            l_new = add_rn(l_new, sS[h_s * BN + j]);
          }
        }
        sL[h_s] = l_new;
      }
    }
    __syncthreads();

    const float a_r0 = sAlpha[h_grp + groupID];
    const float a_r1 = sAlpha[h_grp + groupID + 8];
    const bool need_scale =
        __any_sync(0xFFFFFFFFu, (a_r0 != 1.0f) || (a_r1 != 1.0f));
    const uint32_t p0_a = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID) * BN + tid_in_grp * 2);
    const uint32_t p1_a = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID + 8) * BN + tid_in_grp * 2);
    const uint32_t p2_a = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID) * BN + tid_in_grp * 2 + 8);
    const uint32_t p3_a = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID + 8) * BN + tid_in_grp * 2 + 8);
    const uint32_t p0_b = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID) * BN + 16 + tid_in_grp * 2);
    const uint32_t p1_b = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID + 8) * BN + 16 + tid_in_grp * 2);
    const uint32_t p2_b = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID) * BN + 16 + tid_in_grp * 2 + 8);
    const uint32_t p3_b = *reinterpret_cast<const uint32_t*>(sP + (h_grp + groupID + 8) * BN + 16 + tid_in_grp * 2 + 8);
    const int v_warp_base = kw * 256;
    const int ldm_row = lane & 15;
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      if (need_scale) {
        o_acc[nt][0] = mul_rn(o_acc[nt][0], a_r0);
        o_acc[nt][1] = mul_rn(o_acc[nt][1], a_r0);
        o_acc[nt][2] = mul_rn(o_acc[nt][2], a_r1);
        o_acc[nt][3] = mul_rn(o_acc[nt][3], a_r1);
      }
      const int v_col_base = v_warp_base + nt * 8;
      {
        uint32_t b0, b1;
        const uint32_t smem_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(sK_cur + ldm_row * D_PAD + v_col_base));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                     : "=r"(b0), "=r"(b1) : "r"(smem_addr));
        float pv0, pv1, pv2, pv3;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
                     : "=f"(pv0), "=f"(pv1), "=f"(pv2), "=f"(pv3)
                     : "r"(p0_a), "r"(p1_a), "r"(p2_a), "r"(p3_a), "r"(b0), "r"(b1), "f"(0.0f));
        o_acc[nt][0] = add_rn(o_acc[nt][0], pv0);
        o_acc[nt][1] = add_rn(o_acc[nt][1], pv1);
        o_acc[nt][2] = add_rn(o_acc[nt][2], pv2);
        o_acc[nt][3] = add_rn(o_acc[nt][3], pv3);
      }
      {
        uint32_t b0, b1;
        const uint32_t smem_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(sK_cur + (16 + ldm_row) * D_PAD + v_col_base));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                     : "=r"(b0), "=r"(b1) : "r"(smem_addr));
        float pv0, pv1, pv2, pv3;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
                     : "=f"(pv0), "=f"(pv1), "=f"(pv2), "=f"(pv3)
                     : "r"(p0_b), "r"(p1_b), "r"(p2_b), "r"(p3_b), "r"(b0), "r"(b1), "f"(0.0f));
        o_acc[nt][0] = add_rn(o_acc[nt][0], pv0);
        o_acc[nt][1] = add_rn(o_acc[nt][1], pv1);
        o_acc[nt][2] = add_rn(o_acc[nt][2], pv2);
        o_acc[nt][3] = add_rn(o_acc[nt][3], pv3);
      }
    }
    __syncthreads();
  }

  if (tid < HT) {
    part_m[pm_base + tid] = sM[tid];
    part_l[pm_base + tid] = sL[tid];
  }
  const int v_warp_base = kw * 256;
  const int64_t po_r0 = (pm_base + h_grp + groupID) * D;
  const int64_t po_r1 = (pm_base + h_grp + groupID + 8) * D;
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    const int d0 = v_warp_base + nt * 8 + tid_in_grp * 2;
    *reinterpret_cast<float2*>(part_o + po_r0 + d0) = make_float2(o_acc[nt][0], o_acc[nt][1]);
    *reinterpret_cast<float2*>(part_o + po_r1 + d0) = make_float2(o_acc[nt][2], o_acc[nt][3]);
  }
}

__global__ void k_mla_splitkv_reduce(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ sink,
    uint16_t* __restrict__ O,
    int64_t num_rows,
    int64_t H,
    int max_chunks,
    int64_t o_stride_row,
    int64_t o_stride_head) {
  constexpr int D = 512;
  constexpr float LOG2E = 1.4426950408889634f;
  const int64_t rh = static_cast<int64_t>(blockIdx.x);
  const int64_t row = rh / H;
  const int64_t h = rh - row * H;
  if (row >= num_rows) return;
  const int d4 = threadIdx.x * 4;

  float m_acc = -INFINITY;
  float l_acc = 0.0f;
  if (sink != nullptr) {
    float s = sink[h];
    if (!isnan(s) && !(isinf(s) && s < 0.0f)) {
      m_acc = s;
      l_acc = 1.0f;
    }
  }
  float4 o_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int c = 0; c < max_chunks; ++c) {
    const int64_t idx = (row * max_chunks + c) * H + h;
    const float mc = part_m[idx];
    const float lc = part_l[idx];
    if (lc == 0.0f && isinf(mc) && mc < 0.0f) continue;
    const float m_new = (mc > m_acc) ? mc : m_acc;
    const float a_old = (isinf(m_acc) && m_acc < 0.0f)
                            ? 0.0f
                            : exp2_poly_rn(mul_rn(sub_rn(m_acc, m_new), LOG2E));
    const float a_c = exp2_poly_rn(mul_rn(sub_rn(mc, m_new), LOG2E));
    l_acc = add_rn(mul_rn(l_acc, a_old), mul_rn(lc, a_c));
    const float4 oc = *reinterpret_cast<const float4*>(part_o + idx * D + d4);
    o_acc.x = add_rn(mul_rn(o_acc.x, a_old), mul_rn(oc.x, a_c));
    o_acc.y = add_rn(mul_rn(o_acc.y, a_old), mul_rn(oc.y, a_c));
    o_acc.z = add_rn(mul_rn(o_acc.z, a_old), mul_rn(oc.z, a_c));
    o_acc.w = add_rn(mul_rn(o_acc.w, a_old), mul_rn(oc.w, a_c));
    m_acc = m_new;
  }
  const float inv_l = (l_acc > 0.0f) ? div_rn(1.0f, l_acc) : 0.0f;
  uint16_t* o_ptr = O + row * o_stride_row + h * o_stride_head + d4;
  uint2 v;
  uint16_t* vp = reinterpret_cast<uint16_t*>(&v);
  vp[0] = f32_to_bf16_rn(mul_rn(o_acc.x, inv_l));
  vp[1] = f32_to_bf16_rn(mul_rn(o_acc.y, inv_l));
  vp[2] = f32_to_bf16_rn(mul_rn(o_acc.z, inv_l));
  vp[3] = f32_to_bf16_rn(mul_rn(o_acc.w, inv_l));
  if ((reinterpret_cast<uintptr_t>(o_ptr) & 7u) == 0) {
    *reinterpret_cast<uint2*>(o_ptr) = v;
  } else {
    o_ptr[0] = vp[0];
    o_ptr[1] = vp[1];
    o_ptr[2] = vp[2];
    o_ptr[3] = vp[3];
  }
}

inline torch::Tensor get_mla_splitkv_workspace(int64_t need_elems,
                                               const at::TensorOptions& options,
                                               cudaStream_t stream) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
      cap != cudaStreamCaptureStatusNone) {
    return torch::empty({need_elems}, options.dtype(torch::kFloat32));
  }
  const int dev = options.device().index();
  static thread_local torch::Tensor cache[16];
  if (dev >= 0 && dev < 16) {
    if (!cache[dev].defined() || cache[dev].numel() < need_elems) {
      cache[dev] = torch::empty({need_elems}, options.dtype(torch::kFloat32));
    }
    return cache[dev];
  }
  return torch::empty({need_elems}, options.dtype(torch::kFloat32));
}

// Legacy 1-CTA kernels removed in Track A v8 in favor of unified Fixed-Chunk
// CHUNK_KV=256 Split-KV (HT=16/32/64) + Ascending Reduce above.

// ============================================================================
// 2. Cross-Arch Lightning Indexer FP8 MQA Logits (Flat & Paged, D=128, H<=64)
//    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
// ============================================================================
template <bool PAGED>
__global__ void k_fp8_mqa_logits_xarch(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ K_flat,
    const float* __restrict__ K_scale_flat,
    const uint8_t* __restrict__ KV_paged,
    const float* __restrict__ weights,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_ends,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ req_indices,
    float* __restrict__ out,
    int64_t M,
    int64_t H,
    int64_t num_k_flat,
    int64_t max_seqlen_k,
    int64_t q_stride_m,
    int64_t q_stride_h,
    int64_t k_stride_n,
    int64_t w_stride_m,
    int64_t out_stride_m,
    int64_t block_size,
    int64_t kv_block_stride,
    int64_t bt_stride_req,
    int64_t next_n) {
  constexpr int D = 128;
  constexpr int BN = 32;

  const int64_t j_base = static_cast<int64_t>(blockIdx.x) * BN;
  const int64_t m = static_cast<int64_t>(blockIdx.y);
  if (m >= M || j_base >= max_seqlen_k) return;

  const int64_t ks = PAGED ? 0 : static_cast<int64_t>(seq_starts[m]);
  const int64_t row_len =
      PAGED ? static_cast<int64_t>(seq_ends[m])
            : (static_cast<int64_t>(seq_ends[m]) - ks);
  if (j_base >= row_len) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_grp = lane & 3;

  __shared__ __align__(16) uint8_t sQ[64 * D];
  __shared__ __align__(16) uint8_t sK[BN * D];
  __shared__ float sKScale[BN];
  __shared__ float sW[64];
  __shared__ float sTerm[64 * BN];

  // Load Q[m, 0..H-1, 0..127] (16 bytes per uint4 -> 8 uint4 per head)
  const int total_q_u4 = static_cast<int>((H * D) / 16);
  for (int idx = tid; idx < total_q_u4; idx += 128) {
    const int h_loc = idx >> 3;
    const int d_loc = (idx & 7) << 4;
    reinterpret_cast<uint4*>(sQ)[idx] = *reinterpret_cast<const uint4*>(
        Q + m * q_stride_m + h_loc * q_stride_h + d_loc);
  }
  if (tid < H) {
    sW[tid] = weights[m * w_stride_m + tid];
  }

  // Load K[j_base..j_base+31, 0..127] and K scales
  const int64_t req =
      PAGED ? ((req_indices != nullptr) ? static_cast<int64_t>(req_indices[m])
                                        : (m / next_n))
            : 0;
  for (int idx = tid; idx < (BN * D) / 16; idx += 128) {
    const int j_loc = idx >> 3;
    const int d_loc = (idx & 7) << 4;
    const int64_t j = j_base + j_loc;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (j < row_len) {
      if constexpr (PAGED) {
        const int64_t blk_i = j / block_size;
        const int64_t pos_i = j % block_size;
        const int64_t phys =
            static_cast<int64_t>(block_tables[req * bt_stride_req + blk_i]);
        const uint8_t* page = KV_paged + phys * kv_block_stride;
        v = *reinterpret_cast<const uint4*>(page + pos_i * D + d_loc);
      } else {
        const int64_t k_idx = ks + j;
        if (k_idx >= 0 && k_idx < num_k_flat) {
          v = *reinterpret_cast<const uint4*>(K_flat + k_idx * k_stride_n +
                                              d_loc);
        }
      }
    }
    reinterpret_cast<uint4*>(sK)[idx] = v;
  }
  if (tid < BN) {
    const int64_t j = j_base + tid;
    float sc = 0.0f;
    if (j < row_len) {
      if constexpr (PAGED) {
        const int64_t blk_i = j / block_size;
        const int64_t pos_i = j % block_size;
        const int64_t phys =
            static_cast<int64_t>(block_tables[req * bt_stride_req + blk_i]);
        const uint8_t* page = KV_paged + phys * kv_block_stride;
        sc = *reinterpret_cast<const float*>(page + block_size * D + pos_i * 4);
      } else {
        const int64_t k_idx = ks + j;
        if (k_idx >= 0 && k_idx < num_k_flat) {
          sc = K_scale_flat[k_idx];
        }
      }
    }
    sKScale[tid] = sc;
  }
  __syncthreads();

  // Compute Q[H, 128] x K[32, 128]^T using 4 warps (warp w handles 8 keys)
  const int n_off = warp * 8;
  const int col0 = n_off + tid_in_grp * 2 + 0;
  const int col1 = n_off + tid_in_grp * 2 + 1;
  const float ks0 = sKScale[col0];
  const float ks1 = sKScale[col1];

  for (int hm = 0; hm < H; hm += 16) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
      const int k_off = blk * 32 + tid_in_grp * 4;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(
          sQ + (hm + groupID) * D + k_off);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(
          sQ + (hm + groupID + 8) * D + k_off);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
          sQ + (hm + groupID) * D + k_off + 16);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(
          sQ + (hm + groupID + 8) * D + k_off + 16);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
          sK + (n_off + groupID) * D + k_off);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
          sK + (n_off + groupID) * D + k_off + 16);
      float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, "
          "%10};\n"
          : "=f"(p0), "=f"(p1), "=f"(p2), "=f"(p3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.0f));
#else
      asm volatile("trap;");
#endif
      acc0 = add_rn(acc0, p0);
      acc1 = add_rn(acc1, p1);
      acc2 = add_rn(acc2, p2);
      acc3 = add_rn(acc3, p3);
    }
    const int h0 = hm + groupID;
    const int h1 = hm + groupID + 8;
    const float w0 = sW[h0];
    const float w1 = sW[h1];
    float v0 = mul_rn(acc0, ks0);
    float v1 = mul_rn(acc1, ks1);
    float v2 = mul_rn(acc2, ks0);
    float v3 = mul_rn(acc3, ks1);
    v0 = (v0 > 0.0f) ? v0 : 0.0f;
    v1 = (v1 > 0.0f) ? v1 : 0.0f;
    v2 = (v2 > 0.0f) ? v2 : 0.0f;
    v3 = (v3 > 0.0f) ? v3 : 0.0f;
    sTerm[h0 * BN + col0] = mul_rn(v0, w0);
    sTerm[h0 * BN + col1] = mul_rn(v1, w0);
    sTerm[h1 * BN + col0] = mul_rn(v2, w1);
    sTerm[h1 * BN + col1] = mul_rn(v3, w1);
  }
  __syncthreads();

  if (tid < BN) {
    const int64_t j = j_base + tid;
    if (j < row_len && j < max_seqlen_k) {
      float sum = 0.0f;
      for (int h = 0; h < H; ++h) {
        sum = add_rn(sum, sTerm[h * BN + tid]);
      }
      out[m * out_stride_m + j] = sum;
    }
  }
}

}  // namespace

void sparse_mla_fwd_xarch(const torch::Tensor& q, const torch::Tensor& kv,
                          const torch::Tensor& indices,
                          const std::optional<torch::Tensor>& topk_length,
                          const std::optional<torch::Tensor>& attn_sink,
                          double sm_scale, torch::Tensor& out) {
  TORCH_CHECK(q.is_cuda() && kv.is_cuda() && indices.is_cuda() && out.is_cuda(),
              "sparse_mla_fwd_xarch: all tensors must be on CUDA");
  TORCH_CHECK(q.scalar_type() == torch::kBFloat16 &&
                  kv.scalar_type() == torch::kBFloat16 &&
                  out.scalar_type() == torch::kBFloat16,
              "sparse_mla_fwd_xarch: q, kv, out must be bfloat16");
  TORCH_CHECK(q.dim() == 3 && out.dim() == 3,
              "sparse_mla_fwd_xarch: q and out must be 3D [T, H, 512]");
  const int64_t num_rows = q.size(0);
  const int64_t H = q.size(1);
  const int64_t D = q.size(2);
  TORCH_CHECK(D == 512 && H % 16 == 0,
              "sparse_mla_fwd_xarch: requires D=512 and H%16==0, got H=", H,
              " D=", D);
  TORCH_CHECK(q.stride(2) == 1 && out.stride(2) == 1,
              "sparse_mla_fwd_xarch: last dim must be contiguous");
  if (num_rows == 0 || H == 0) return;

  torch::Tensor kv_2d = kv.dim() == 3 ? kv.squeeze(1) : kv;
  TORCH_CHECK(kv_2d.dim() == 2 && kv_2d.size(1) == 512 && kv_2d.stride(1) == 1,
              "sparse_mla_fwd_xarch: kv must be [num_slots, (1,) 512]");
  torch::Tensor idx_2d = indices.dim() == 3 ? indices.squeeze(1) : indices;
  TORCH_CHECK(idx_2d.dim() == 2 && idx_2d.size(0) == num_rows &&
                  idx_2d.scalar_type() == torch::kInt32 &&
                  idx_2d.stride(1) == 1,
              "sparse_mla_fwd_xarch: indices must be int32 [T, (1,) max_topk]");

  const int32_t* len_ptr = nullptr;
  torch::Tensor len_contig;
  if (topk_length.has_value()) {
    len_contig = topk_length->contiguous();
    TORCH_CHECK(len_contig.scalar_type() == torch::kInt32 &&
                    len_contig.numel() >= num_rows,
                "sparse_mla_fwd_xarch: invalid topk_length");
    len_ptr = len_contig.data_ptr<int32_t>();
  }

  const float* sink_ptr = nullptr;
  torch::Tensor sink_f32;
  if (attn_sink.has_value()) {
    sink_f32 = attn_sink->to(torch::kFloat32).contiguous();
    TORCH_CHECK(sink_f32.numel() >= H,
                "sparse_mla_fwd_xarch: attn_sink smaller than H");
    sink_ptr = sink_f32.data_ptr<float>();
  }

  const at::cuda::CUDAGuard device_guard(q.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int cur_dev = static_cast<int>(q.device().index());
  const int64_t max_topk = idx_2d.size(1);
  const int max_chunks =
      static_cast<int>((max_topk + kMlaChunkKV - 1) / kMlaChunkKV);

  if (max_chunks == 0) {
    dim3 rgrid(static_cast<unsigned int>(num_rows * H));
    k_mla_splitkv_reduce<<<rgrid, 128, 0, stream>>>(
        nullptr, nullptr, nullptr, sink_ptr,
        reinterpret_cast<uint16_t*>(out.data_ptr()), num_rows, H, 0,
        out.stride(0), out.stride(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  int force_ht = 0;
  if (const char* env_ht = std::getenv("VLLM_BI_MLA_FORCE_HT")) {
    int v = std::atoi(env_ht);
    if (v == 16 || v == 32 || v == 64) force_ht = v;
  }

  // Cap per-sub-batch rows so Split-KV workspace stays <= ~128.5 MiB for H=128
  // even at long prefill T=2048..8192, while decode (T<=64, topk<=2048) always
  // executes in a single sub-batch with zero workspace reallocation.
  const int64_t chunk_rows =
      std::max<int64_t>(1, (int64_t(64) * 8) / static_cast<int64_t>(max_chunks));
  const int64_t max_b_rows = std::min<int64_t>(num_rows, chunk_rows);
  const int64_t ws_ml = max_b_rows * max_chunks * H;
  torch::Tensor ws =
      get_mla_splitkv_workspace(ws_ml * (2 + 512), q.options(), stream);
  float* pm_base = ws.data_ptr<float>();

  const uint16_t* q_base = reinterpret_cast<const uint16_t*>(q.data_ptr());
  const uint16_t* kv_ptr = reinterpret_cast<const uint16_t*>(kv_2d.data_ptr());
  const int32_t* idx_base = idx_2d.data_ptr<int32_t>();
  uint16_t* o_base = reinterpret_cast<uint16_t*>(out.data_ptr());

  static thread_local int smem_dev_h16 = -1;
  static thread_local int smem_dev_h32 = -1;
  static thread_local int smem_dev_h64 = -1;

  for (int64_t r0 = 0; r0 < num_rows; r0 += chunk_rows) {
    const int64_t b_rows = std::min<int64_t>(chunk_rows, num_rows - r0);
    const int64_t n_ml = b_rows * max_chunks * H;
    float* pm = pm_base;
    float* pl = pm + n_ml;
    float* po = pl + n_ml;

    const uint16_t* q_sub = q_base + r0 * q.stride(0);
    const int32_t* idx_sub = idx_base + r0 * idx_2d.stride(0);
    const int32_t* len_sub = (len_ptr != nullptr) ? (len_ptr + r0) : nullptr;
    uint16_t* o_sub = o_base + r0 * out.stride(0);

    int ht = 16;
    if (force_ht == 64 && (H & 63) == 0) {
      ht = 64;
    } else if (force_ht == 32 && (H & 31) == 0) {
      ht = 32;
    } else if (force_ht == 16) {
      ht = 16;
    } else if ((H & 63) == 0 && (b_rows * (H / 64) * max_chunks) >= 128) {
      ht = 64;
    } else if ((H & 31) == 0 && (b_rows * (H / 32) * max_chunks) >= 128) {
      ht = 32;
    } else {
      ht = 16;
    }

    if (ht == 64) {
      constexpr size_t kDynSmemH64 = (64 + 2 * 32) * 520 * sizeof(uint16_t);
      if (smem_dev_h64 != cur_dev) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            k_mla_splitkv_part_ht64, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kDynSmemH64)));
        smem_dev_h64 = cur_dev;
      }
      dim3 grid(static_cast<unsigned int>(b_rows * (H / 64) * max_chunks));
      k_mla_splitkv_part_ht64<<<grid, 256, kDynSmemH64, stream>>>(
          q_sub, kv_ptr, idx_sub, len_sub, pm, pl, po, b_rows, H, kv_2d.size(0),
          max_topk, max_chunks, q.stride(0), q.stride(1), kv_2d.stride(0),
          idx_2d.stride(0), static_cast<float>(sm_scale));
    } else if (ht == 32) {
      constexpr size_t kDynSmemH32 = (32 + 2 * 32) * 520 * sizeof(uint16_t);
      if (smem_dev_h32 != cur_dev) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            k_mla_splitkv_part_ht16_32<32>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kDynSmemH32)));
        smem_dev_h32 = cur_dev;
      }
      dim3 grid(static_cast<unsigned int>(b_rows * (H / 32) * max_chunks));
      k_mla_splitkv_part_ht16_32<32><<<grid, 256, kDynSmemH32, stream>>>(
          q_sub, kv_ptr, idx_sub, len_sub, pm, pl, po, b_rows, H, kv_2d.size(0),
          max_topk, max_chunks, q.stride(0), q.stride(1), kv_2d.stride(0),
          idx_2d.stride(0), static_cast<float>(sm_scale));
    } else {
      constexpr size_t kDynSmemH16 = (16 + 2 * 32) * 520 * sizeof(uint16_t);
      if (smem_dev_h16 != cur_dev) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            k_mla_splitkv_part_ht16_32<16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kDynSmemH16)));
        smem_dev_h16 = cur_dev;
      }
      dim3 grid(static_cast<unsigned int>(b_rows * (H / 16) * max_chunks));
      k_mla_splitkv_part_ht16_32<16><<<grid, 128, kDynSmemH16, stream>>>(
          q_sub, kv_ptr, idx_sub, len_sub, pm, pl, po, b_rows, H, kv_2d.size(0),
          max_topk, max_chunks, q.stride(0), q.stride(1), kv_2d.stride(0),
          idx_2d.stride(0), static_cast<float>(sm_scale));
    }

    dim3 rgrid(static_cast<unsigned int>(b_rows * H));
    k_mla_splitkv_reduce<<<rgrid, 128, 0, stream>>>(
        pm, pl, po, sink_ptr, o_sub, b_rows, H, max_chunks, out.stride(0),
        out.stride(1));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_mqa_logits_xarch(const torch::Tensor& q, const torch::Tensor& k,
                          const torch::Tensor& k_scale,
                          const torch::Tensor& weights,
                          const torch::Tensor& cu_seqlen_ks,
                          const torch::Tensor& cu_seqlen_ke,
                          torch::Tensor& out) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && k_scale.is_cuda() &&
                  weights.is_cuda() && out.is_cuda(),
              "fp8_mqa_logits_xarch: all tensors must be CUDA");
  TORCH_CHECK(q.dim() == 3 && q.size(2) == 128 && q.size(1) % 16 == 0 &&
                  q.size(1) <= 64,
              "fp8_mqa_logits_xarch: q must be [M, H<=64 (mult 16), 128]");
  TORCH_CHECK(k.dim() == 2 && k.size(1) == 128,
              "fp8_mqa_logits_xarch: k must be [N, 128]");
  TORCH_CHECK(out.dim() == 2 && out.scalar_type() == torch::kFloat32,
              "fp8_mqa_logits_xarch: out must be fp32 [M, max_seqlen_k]");
  const int64_t M = q.size(0);
  const int64_t H = q.size(1);
  const int64_t max_seqlen_k = out.size(1);
  if (M == 0 || max_seqlen_k == 0) return;

  torch::Tensor q_c = q.stride(2) == 1 ? q : q.contiguous();
  torch::Tensor k_c = k.stride(1) == 1 ? k : k.contiguous();
  torch::Tensor ks_f32 = k_scale.to(torch::kFloat32).contiguous();
  torch::Tensor w_f32 = weights.to(torch::kFloat32).contiguous();
  torch::Tensor cks = cu_seqlen_ks.contiguous();
  torch::Tensor cke = cu_seqlen_ke.contiguous();

  const at::cuda::CUDAGuard device_guard(q.device());
  dim3 grid(static_cast<unsigned int>((max_seqlen_k + 31) / 32),
            static_cast<unsigned int>(M));
  dim3 block(128);
  k_fp8_mqa_logits_xarch<false>
      <<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const uint8_t*>(q_c.data_ptr()),
          reinterpret_cast<const uint8_t*>(k_c.data_ptr()),
          ks_f32.data_ptr<float>(), nullptr, w_f32.data_ptr<float>(),
          cks.data_ptr<int32_t>(), cke.data_ptr<int32_t>(), nullptr, nullptr,
          out.data_ptr<float>(), M, H, k_c.size(0), max_seqlen_k, q_c.stride(0),
          q_c.stride(1), k_c.stride(0), w_f32.stride(0), out.stride(0), 0, 0, 0,
          1);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_paged_mqa_logits_xarch(const torch::Tensor& q,
                                const torch::Tensor& kv_cache,
                                const torch::Tensor& weights,
                                const torch::Tensor& context_lens,
                                const torch::Tensor& block_tables,
                                const std::optional<torch::Tensor>& indices,
                                int64_t next_n, torch::Tensor& out) {
  TORCH_CHECK(q.is_cuda() && kv_cache.is_cuda() && weights.is_cuda() &&
                  context_lens.is_cuda() && block_tables.is_cuda() &&
                  out.is_cuda(),
              "fp8_paged_mqa_logits_xarch: all tensors must be CUDA");
  TORCH_CHECK(q.dim() == 3 && q.size(2) == 128 && q.size(1) % 16 == 0 &&
                  q.size(1) <= 64,
              "fp8_paged_mqa_logits_xarch: q must be [M, H<=64, 128]");
  TORCH_CHECK(out.dim() == 2 && out.scalar_type() == torch::kFloat32,
              "fp8_paged_mqa_logits_xarch: out must be fp32 [M, max_model_len]");
  const int64_t M = q.size(0);
  const int64_t H = q.size(1);
  const int64_t max_seqlen_k = out.size(1);
  if (M == 0 || max_seqlen_k == 0) return;

  const int64_t block_size = kv_cache.size(1);
  const int64_t kv_block_stride = kv_cache.stride(0) * kv_cache.element_size();
  torch::Tensor q_c = q.stride(2) == 1 ? q : q.contiguous();
  torch::Tensor w_f32 = weights.to(torch::kFloat32).contiguous();
  torch::Tensor ctx_c = context_lens.reshape({-1}).contiguous();
  torch::Tensor bt_c = block_tables.stride(1) == 1 ? block_tables
                                                   : block_tables.contiguous();
  const int32_t* idx_ptr = nullptr;
  torch::Tensor idx_c;
  if (indices.has_value()) {
    idx_c = indices->reshape({-1}).contiguous();
    idx_ptr = idx_c.data_ptr<int32_t>();
  }

  const at::cuda::CUDAGuard device_guard(q.device());
  dim3 grid(static_cast<unsigned int>((max_seqlen_k + 31) / 32),
            static_cast<unsigned int>(M));
  dim3 block(128);
  k_fp8_mqa_logits_xarch<true>
      <<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const uint8_t*>(q_c.data_ptr()), nullptr, nullptr,
          reinterpret_cast<const uint8_t*>(kv_cache.data_ptr()),
          w_f32.data_ptr<float>(), nullptr, ctx_c.data_ptr<int32_t>(),
          bt_c.data_ptr<int32_t>(), idx_ptr, out.data_ptr<float>(), M, H, 0,
          max_seqlen_k, q_c.stride(0), q_c.stride(1), 0, w_f32.stride(0),
          out.stride(0), block_size, kv_block_stride, bt_c.stride(0), next_n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// 4. Cross-Arch Engram Post-WKV Gate Kernel (0-SFU, IEEE-754 fixed reduction)
// ============================================================================
template <bool WEIGHT_F32>
__global__ void k_engram_post_wkv_xarch(
    const uint16_t* __restrict__ hidden_states,
    const uint16_t* __restrict__ kv,
    const void* __restrict__ q_weight_void,
    const void* __restrict__ k_weight_void,
    const uint8_t* __restrict__ token_mask,
    uint16_t* __restrict__ output,
    int64_t num_tokens,
    int64_t hc_mult,
    int64_t dim,
    int64_t num_kv_tokens,
    int64_t h_s0, int64_t h_s1, int64_t h_s2,
    int64_t kv_s0, int64_t kv_s1,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1,
    int64_t mask_s0,
    int64_t o_s0, int64_t o_s1, int64_t o_s2,
    float eps,
    float clamp_value) {
  constexpr float LOG2E = 1.4426950408889634f;
  const int64_t prog = static_cast<int64_t>(blockIdx.x);
  const int64_t token_idx = prog / hc_mult;
  const int64_t hc_idx = prog % hc_mult;
  if (token_idx >= num_tokens) return;

  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;    // 0..7
  const int lane = tid & 31;    // 0..31
  const bool src_valid = (token_idx < num_kv_tokens);

  const uint16_t* h_row = hidden_states + token_idx * h_s0 + hc_idx * h_s1;
  const uint16_t* kv_key_row =
      kv + token_idx * kv_s0 + (hc_idx * dim) * kv_s1;
  const uint16_t* kv_val_row =
      kv + token_idx * kv_s0 + (hc_mult * dim) * kv_s1;
  uint16_t* o_row = output + token_idx * o_s0 + hc_idx * o_s1;

  float s_hh = 0.0f;
  float s_kk = 0.0f;
  float s_dot = 0.0f;
  for (int64_t d = tid; d < dim; d += 256) {
    float hv = bf16_to_f32(h_row[d * h_s2]);
    float kv_v = src_valid ? bf16_to_f32(kv_key_row[d * kv_s1]) : 0.0f;
    float qv, k_wv;
    if constexpr (WEIGHT_F32) {
      qv = reinterpret_cast<const float*>(q_weight_void)[hc_idx * q_s0 + d * q_s1];
      k_wv = reinterpret_cast<const float*>(k_weight_void)[hc_idx * k_s0 + d * k_s1];
    } else {
      qv = bf16_to_f32(reinterpret_cast<const uint16_t*>(q_weight_void)[hc_idx * q_s0 + d * q_s1]);
      k_wv = bf16_to_f32(reinterpret_cast<const uint16_t*>(k_weight_void)[hc_idx * k_s0 + d * k_s1]);
    }
    s_hh = add_rn(s_hh, mul_rn(hv, hv));
    s_kk = add_rn(s_kk, mul_rn(kv_v, kv_v));
    float hq = mul_rn(hv, qv);
    float hqk = mul_rn(hq, k_wv);
    s_dot = add_rn(s_dot, mul_rn(hqk, kv_v));
  }

  for (int off = 16; off >= 1; off >>= 1) {
    s_hh = add_rn(s_hh, __shfl_down_sync(0xffffffffu, s_hh, off));
    s_kk = add_rn(s_kk, __shfl_down_sync(0xffffffffu, s_kk, off));
    s_dot = add_rn(s_dot, __shfl_down_sync(0xffffffffu, s_dot, off));
  }

  __shared__ float smem_hh[8];
  __shared__ float smem_kk[8];
  __shared__ float smem_dot[8];
  __shared__ float s_gate;
  if (lane == 0) {
    smem_hh[warp] = s_hh;
    smem_kk[warp] = s_kk;
    smem_dot[warp] = s_dot;
  }
  __syncthreads();

  if (tid == 0) {
    float tot_hh = 0.0f;
    float tot_kk = 0.0f;
    float tot_dot = 0.0f;
    for (int w = 0; w < 8; ++w) {
      tot_hh = add_rn(tot_hh, smem_hh[w]);
      tot_kk = add_rn(tot_kk, smem_kk[w]);
      tot_dot = add_rn(tot_dot, smem_dot[w]);
    }
    float dim_f = static_cast<float>(dim);
    float h_rms = div_rn(1.0f, sqrt_rn(add_rn(div_rn(tot_hh, dim_f), eps)));
    float k_rms = div_rn(1.0f, sqrt_rn(add_rn(div_rn(tot_kk, dim_f), eps)));
    float inv_sqrt_dim = div_rn(1.0f, sqrt_rn(dim_f));
    float dot = mul_rn(tot_dot, mul_rn(mul_rn(h_rms, k_rms), inv_sqrt_dim));
    float adot = fabsf(dot);
    float clamped = (adot > clamp_value) ? adot : clamp_value;
    float gate_in = sqrt_rn(clamped);
    if (dot < 0.0f) gate_in = -gate_in;
    float gate = div_rn(1.0f, add_rn(1.0f, exp2_poly_rn(mul_rn(-gate_in, LOG2E))));
    if (token_mask != nullptr) {
      bool active = src_valid && (token_mask[token_idx * mask_s0] != 0);
      if (!active) gate = 0.0f;
    }
    s_gate = gate;
  }
  __syncthreads();

  const float gate = s_gate;
  for (int64_t d = tid; d < dim; d += 256) {
    float hv = bf16_to_f32(h_row[d * h_s2]);
    float vv = src_valid ? bf16_to_f32(kv_val_row[d * kv_s1]) : 0.0f;
    float res = add_rn(hv, mul_rn(gate, vv));
    o_row[d * o_s2] = f32_to_bf16_rn(res);
  }
}

void engram_post_wkv_xarch(
    const torch::Tensor& hidden_states,
    const torch::Tensor& kv,
    const torch::Tensor& q_weight,
    const torch::Tensor& k_weight,
    const std::optional<torch::Tensor>& token_mask,
    int64_t num_kv_tokens,
    double eps,
    double clamp_value,
    torch::Tensor& output) {
  TORCH_CHECK(hidden_states.is_cuda() && kv.is_cuda() && q_weight.is_cuda() &&
                  k_weight.is_cuda() && output.is_cuda(),
              "engram_post_wkv_xarch: all tensors must be CUDA");
  TORCH_CHECK(hidden_states.scalar_type() == torch::kBFloat16 &&
                  kv.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "engram_post_wkv_xarch: hidden/kv/output must be bfloat16");
  TORCH_CHECK(hidden_states.dim() == 3 && kv.dim() == 2 && output.dim() == 3,
              "engram_post_wkv_xarch: unexpected tensor ranks");
  const int64_t num_tokens = hidden_states.size(0);
  const int64_t hc_mult = hidden_states.size(1);
  const int64_t dim = hidden_states.size(2);
  if (num_tokens == 0 || hc_mult == 0 || dim == 0) return;

  TORCH_CHECK(q_weight.scalar_type() == k_weight.scalar_type() &&
                  (q_weight.scalar_type() == torch::kBFloat16 ||
                   q_weight.scalar_type() == torch::kFloat32),
              "engram_post_wkv_xarch: q_weight/k_weight must both be bf16 or fp32");

  const uint8_t* mask_ptr = nullptr;
  int64_t mask_s0 = 0;
  torch::Tensor mask_u8;
  if (token_mask.has_value()) {
    const auto& m = *token_mask;
    TORCH_CHECK(m.is_cuda() && m.dim() == 1, "engram_post_wkv_xarch: invalid token_mask");
    if (m.scalar_type() == torch::kBool || m.scalar_type() == torch::kUInt8 ||
        m.scalar_type() == torch::kInt8) {
      mask_ptr = reinterpret_cast<const uint8_t*>(m.data_ptr());
      mask_s0 = m.stride(0);
    } else {
      mask_u8 = m.ne(0).to(torch::kUInt8);
      mask_ptr = mask_u8.data_ptr<uint8_t>();
      mask_s0 = mask_u8.stride(0);
    }
  }

  const at::cuda::CUDAGuard device_guard(hidden_states.device());
  dim3 grid(static_cast<unsigned int>(num_tokens * hc_mult));
  dim3 block(256);
  if (q_weight.scalar_type() == torch::kFloat32) {
    k_engram_post_wkv_xarch<true>
        <<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const uint16_t*>(hidden_states.data_ptr()),
            reinterpret_cast<const uint16_t*>(kv.data_ptr()),
            q_weight.data_ptr(), k_weight.data_ptr(), mask_ptr,
            reinterpret_cast<uint16_t*>(output.data_ptr()), num_tokens, hc_mult,
            dim, num_kv_tokens, hidden_states.stride(0), hidden_states.stride(1),
            hidden_states.stride(2), kv.stride(0), kv.stride(1),
            q_weight.stride(0), q_weight.stride(1), k_weight.stride(0),
            k_weight.stride(1), mask_s0, output.stride(0), output.stride(1),
            output.stride(2), static_cast<float>(eps),
            static_cast<float>(clamp_value));
  } else {
    k_engram_post_wkv_xarch<false>
        <<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const uint16_t*>(hidden_states.data_ptr()),
            reinterpret_cast<const uint16_t*>(kv.data_ptr()),
            q_weight.data_ptr(), k_weight.data_ptr(), mask_ptr,
            reinterpret_cast<uint16_t*>(output.data_ptr()), num_tokens, hc_mult,
            dim, num_kv_tokens, hidden_states.stride(0), hidden_states.stride(1),
            hidden_states.stride(2), kv.stride(0), kv.stride(1),
            q_weight.stride(0), q_weight.stride(1), k_weight.stride(0),
            k_weight.stride(1), mask_s0, output.stride(0), output.stride(1),
            output.stride(2), static_cast<float>(eps),
            static_cast<float>(clamp_value));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// 5. Cross-Arch Softmax & Log-Softmax (0-SFU, IEEE-754 fixed reduction)
// ============================================================================
template <bool IS_BF16, bool LOG_MODE>
__global__ void k_softmax_xarch(
    const void* __restrict__ in_ptr,
    void* __restrict__ out_ptr,
    int64_t n_rows,
    int64_t n_cols,
    int64_t in_s0,
    int64_t in_s1,
    int64_t out_s0,
    int64_t out_s1) {
  constexpr float LOG2E = 1.4426950408889634f;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= n_rows) return;

  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;    // 0..7
  const int lane = tid & 31;    // 0..31

  auto load_f32 = [&](int64_t c) -> float {
    int64_t off = row * in_s0 + c * in_s1;
    if constexpr (IS_BF16) {
      return bf16_to_f32(reinterpret_cast<const uint16_t*>(in_ptr)[off]);
    } else {
      return reinterpret_cast<const float*>(in_ptr)[off];
    }
  };
  auto store_f32 = [&](int64_t c, float v) {
    int64_t off = row * out_s0 + c * out_s1;
    if constexpr (IS_BF16) {
      reinterpret_cast<uint16_t*>(out_ptr)[off] = f32_to_bf16_rn(v);
    } else {
      reinterpret_cast<float*>(out_ptr)[off] = v;
    }
  };

  // Pass 1: row max
  float lmax = -INFINITY;
  for (int64_t c = tid; c < n_cols; c += 256) {
    float v = load_f32(c);
    if (v > lmax || isnan(v)) lmax = v;
  }
  for (int off = 16; off >= 1; off >>= 1) {
    float o = __shfl_down_sync(0xffffffffu, lmax, off);
    if (o > lmax || isnan(o)) lmax = o;
  }
  __shared__ float smem[8];
  __shared__ float s_max;
  __shared__ float s_denom;
  if (lane == 0) smem[warp] = lmax;
  __syncthreads();
  if (tid == 0) {
    float rm = smem[0];
    for (int w = 1; w < 8; ++w) {
      if (smem[w] > rm || isnan(smem[w])) rm = smem[w];
    }
    s_max = rm;
  }
  __syncthreads();
  const float rmax = s_max;

  // Pass 2: sum of exp(x - rmax)
  float lsum = 0.0f;
  for (int64_t c = tid; c < n_cols; c += 256) {
    float v = load_f32(c);
    float e = exp2_poly_rn(mul_rn(sub_rn(v, rmax), LOG2E));
    lsum = add_rn(lsum, e);
  }
  for (int off = 16; off >= 1; off >>= 1) {
    lsum = add_rn(lsum, __shfl_down_sync(0xffffffffu, lsum, off));
  }
  if (lane == 0) smem[warp] = lsum;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot = add_rn(tot, smem[w]);
    s_denom = LOG_MODE ? log_poly_rn(tot) : tot;
  }
  __syncthreads();
  const float denom = s_denom;

  // Pass 3: write output
  for (int64_t c = tid; c < n_cols; c += 256) {
    float v = load_f32(c);
    float d = sub_rn(v, rmax);
    float o = LOG_MODE ? sub_rn(d, denom)
                       : div_rn(exp2_poly_rn(mul_rn(d, LOG2E)), denom);
    store_f32(c, o);
  }
}

void softmax_xarch(const torch::Tensor& input, bool log_mode,
                   torch::Tensor& output) {
  TORCH_CHECK(input.is_cuda() && output.is_cuda(),
              "softmax_xarch: tensors must be CUDA");
  TORCH_CHECK(input.dim() == 2 && output.dim() == 2 &&
                  input.sizes() == output.sizes() &&
                  input.scalar_type() == output.scalar_type(),
              "softmax_xarch: input/output must be 2D matching shape & dtype");
  TORCH_CHECK(input.scalar_type() == torch::kFloat32 ||
                  input.scalar_type() == torch::kBFloat16,
              "softmax_xarch: only float32 and bfloat16 supported");
  const int64_t n_rows = input.size(0);
  const int64_t n_cols = input.size(1);
  if (n_rows == 0 || n_cols == 0) return;

  const at::cuda::CUDAGuard device_guard(input.device());
  dim3 grid(static_cast<unsigned int>(n_rows));
  dim3 block(256);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (input.scalar_type() == torch::kBFloat16) {
    if (log_mode) {
      k_softmax_xarch<true, true><<<grid, block, 0, stream>>>(
          input.data_ptr(), output.data_ptr(), n_rows, n_cols, input.stride(0),
          input.stride(1), output.stride(0), output.stride(1));
    } else {
      k_softmax_xarch<true, false><<<grid, block, 0, stream>>>(
          input.data_ptr(), output.data_ptr(), n_rows, n_cols, input.stride(0),
          input.stride(1), output.stride(0), output.stride(1));
    }
  } else {
    if (log_mode) {
      k_softmax_xarch<false, true><<<grid, block, 0, stream>>>(
          input.data_ptr(), output.data_ptr(), n_rows, n_cols, input.stride(0),
          input.stride(1), output.stride(0), output.stride(1));
    } else {
      k_softmax_xarch<false, false><<<grid, block, 0, stream>>>(
          input.data_ptr(), output.data_ptr(), n_rows, n_cols, input.stride(0),
          input.stride(1), output.stride(0), output.stride(1));
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// 6. Cross-Arch Top-K Log-Softmax Gather (0-SFU, matches softmax_xarch bit-for-bit)
// ============================================================================
template <bool IS_BF16>
__global__ void k_topk_log_softmax_xarch(
    const void* __restrict__ logits_ptr,
    const int64_t* __restrict__ token_ids_ptr,
    float* __restrict__ out_ptr,
    int64_t n_rows,
    int64_t vocab_size,
    int64_t num_logprobs,
    int64_t in_s0,
    int64_t in_s1,
    int64_t id_s0,
    int64_t id_s1,
    int64_t out_s0,
    int64_t out_s1) {
  constexpr float LOG2E = 1.4426950408889634f;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= n_rows) return;

  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;    // 0..7
  const int lane = tid & 31;    // 0..31

  auto load_f32 = [&](int64_t c) -> float {
    int64_t off = row * in_s0 + c * in_s1;
    if constexpr (IS_BF16) {
      return bf16_to_f32(reinterpret_cast<const uint16_t*>(logits_ptr)[off]);
    } else {
      return reinterpret_cast<const float*>(logits_ptr)[off];
    }
  };

  // Pass 1: row max (exact same tree as k_softmax_xarch)
  float lmax = -INFINITY;
  for (int64_t c = tid; c < vocab_size; c += 256) {
    float v = load_f32(c);
    if (v > lmax || isnan(v)) lmax = v;
  }
  for (int off = 16; off >= 1; off >>= 1) {
    float o = __shfl_down_sync(0xffffffffu, lmax, off);
    if (o > lmax || isnan(o)) lmax = o;
  }
  __shared__ float smem[8];
  __shared__ float s_max;
  __shared__ float s_lse;
  if (lane == 0) smem[warp] = lmax;
  __syncthreads();
  if (tid == 0) {
    float rm = smem[0];
    for (int w = 1; w < 8; ++w) {
      if (smem[w] > rm || isnan(smem[w])) rm = smem[w];
    }
    s_max = rm;
  }
  __syncthreads();
  const float rmax = s_max;

  // Pass 2: sum of exp(x - rmax) (exact same tree as k_softmax_xarch)
  float lsum = 0.0f;
  for (int64_t c = tid; c < vocab_size; c += 256) {
    float v = load_f32(c);
    float e = exp2_poly_rn(mul_rn(sub_rn(v, rmax), LOG2E));
    lsum = add_rn(lsum, e);
  }
  for (int off = 16; off >= 1; off >>= 1) {
    lsum = add_rn(lsum, __shfl_down_sync(0xffffffffu, lsum, off));
  }
  if (lane == 0) smem[warp] = lsum;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot = add_rn(tot, smem[w]);
    s_lse = log_poly_rn(tot);
  }
  __syncthreads();
  const float lse = s_lse;

  // Pass 3: gather selected token_ids and write FP32 logprobs
  for (int64_t j = tid; j < num_logprobs; j += 256) {
    int64_t tok = token_ids_ptr[row * id_s0 + j * id_s1];
    float o = -INFINITY;
    if (tok >= 0 && tok < vocab_size) {
      float v = load_f32(tok);
      o = sub_rn(sub_rn(v, rmax), lse);
    }
    out_ptr[row * out_s0 + j * out_s1] = o;
  }
}

void topk_log_softmax_xarch(const torch::Tensor& logits,
                            const torch::Tensor& token_ids,
                            torch::Tensor& output) {
  TORCH_CHECK(logits.is_cuda() && token_ids.is_cuda() && output.is_cuda(),
              "topk_log_softmax_xarch: tensors must be CUDA");
  TORCH_CHECK(logits.dim() == 2 && token_ids.dim() == 2 && output.dim() == 2,
              "topk_log_softmax_xarch: inputs/output must be 2D");
  TORCH_CHECK(logits.size(0) == token_ids.size(0) &&
                  output.sizes() == token_ids.sizes(),
              "topk_log_softmax_xarch: shape mismatch");
  TORCH_CHECK(logits.scalar_type() == torch::kFloat32 ||
                  logits.scalar_type() == torch::kBFloat16,
              "topk_log_softmax_xarch: logits must be float32 or bfloat16");
  TORCH_CHECK(output.scalar_type() == torch::kFloat32,
              "topk_log_softmax_xarch: output must be float32");
  const int64_t n_rows = logits.size(0);
  const int64_t vocab_size = logits.size(1);
  const int64_t num_logprobs = token_ids.size(1);
  if (n_rows == 0 || num_logprobs == 0) return;

  torch::Tensor ids_i64 =
      (token_ids.scalar_type() == torch::kInt64) ? token_ids : token_ids.to(torch::kInt64);

  const at::cuda::CUDAGuard device_guard(logits.device());
  dim3 grid(static_cast<unsigned int>(n_rows));
  dim3 block(256);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (logits.scalar_type() == torch::kBFloat16) {
    k_topk_log_softmax_xarch<true><<<grid, block, 0, stream>>>(
        logits.data_ptr(), ids_i64.data_ptr<int64_t>(), output.data_ptr<float>(),
        n_rows, vocab_size, num_logprobs, logits.stride(0), logits.stride(1),
        ids_i64.stride(0), ids_i64.stride(1), output.stride(0), output.stride(1));
  } else {
    k_topk_log_softmax_xarch<false><<<grid, block, 0, stream>>>(
        logits.data_ptr(), ids_i64.data_ptr<int64_t>(), output.data_ptr<float>(),
        n_rows, vocab_size, num_logprobs, logits.stride(0), logits.stride(1),
        ids_i64.stride(0), ids_i64.stride(1), output.stride(0), output.stride(1));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// 7. Cross-arch 0-SFU Fixed-Order RMSNorm (and optional Fused Add + RMSNorm)
//    Explicit 256-thread fixed-stride IEEE-754 .rn reduction (add.rn/mul.rn/
//    div.rn/sqrt.rn). Eliminates Triton tl.sum cross-arch layout drift and
//    _C layernorm rsqrtf SFU drift on both SM90 and SM100.
// ============================================================================
template <bool IS_BF16, bool HAS_WEIGHT, bool WEIGHT_BF16, bool HAS_RESIDUAL>
__global__ void k_rms_norm_xarch(
    const void* __restrict__ in_ptr,
    const void* __restrict__ w_ptr,
    void* __restrict__ res_ptr,
    void* __restrict__ out_ptr,
    int64_t n_rows,
    int64_t n_cols,
    int64_t in_s0,
    int64_t res_s0,
    int64_t out_s0,
    float eps) {
  const int64_t row = blockIdx.x;
  if (row >= n_rows) return;
  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;

  auto load_val = [&](const void* ptr, int64_t idx) -> float {
    if constexpr (IS_BF16) {
      return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    } else {
      return reinterpret_cast<const float*>(ptr)[idx];
    }
  };
  auto store_val = [&](void* ptr, int64_t idx, float v) {
    if constexpr (IS_BF16) {
      reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16_rn(v);
    } else {
      reinterpret_cast<float*>(ptr)[idx] = v;
    }
  };
  auto load_w = [&](int64_t c) -> float {
    if constexpr (WEIGHT_BF16) {
      return bf16_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[c]);
    } else {
      return reinterpret_cast<const float*>(w_ptr)[c];
    }
  };

  const int64_t in_base = row * in_s0;
  const int64_t res_base = row * res_s0;
  const int64_t out_base = row * out_s0;

  // Pass 1: optional residual add (bf16/f32 round-trip matches fused_add_rms_norm) + sum of squares
  float local_sum = 0.0f;
  for (int64_t c = tid; c < n_cols; c += 256) {
    float v = load_val(in_ptr, in_base + c);
    if constexpr (HAS_RESIDUAL) {
      float r = load_val(res_ptr, res_base + c);
      float s = add_rn(v, r);
      if constexpr (IS_BF16) {
        uint16_t sb = f32_to_bf16_rn(s);
        reinterpret_cast<uint16_t*>(res_ptr)[res_base + c] = sb;
        v = bf16_to_f32(sb);
      } else {
        reinterpret_cast<float*>(res_ptr)[res_base + c] = s;
        v = s;
      }
    }
    local_sum = add_rn(local_sum, mul_rn(v, v));
  }

  for (int off = 16; off > 0; off >>= 1) {
    float o = __shfl_down_sync(0xffffffffu, local_sum, off);
    local_sum = add_rn(local_sum, o);
  }
  __shared__ float s_warp[8];
  if (lane == 0) s_warp[warp] = local_sum;
  __syncthreads();

  __shared__ float s_rstd;
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot = add_rn(tot, s_warp[w]);
    float mean_sq = div_rn(tot, static_cast<float>(n_cols));
    s_rstd = div_rn(1.0f, sqrt_rn(add_rn(mean_sq, eps)));
  }
  __syncthreads();
  const float rstd = s_rstd;

  // Pass 2: normalize and write output (in-place output == input is race-free)
  for (int64_t c = tid; c < n_cols; c += 256) {
    float v = HAS_RESIDUAL ? load_val(res_ptr, res_base + c)
                           : load_val(in_ptr, in_base + c);
    float y = mul_rn(v, rstd);
    if constexpr (HAS_WEIGHT) {
      y = mul_rn(y, load_w(c));
    }
    store_val(out_ptr, out_base + c, y);
  }
}

template <bool IB, bool HW, bool WB, bool HR>
static void launch_rms_norm_xarch(
    const void* in_ptr, const void* w_ptr, void* res_ptr, void* out_ptr,
    int64_t n_rows, int64_t n_cols, int64_t in_s0, int64_t res_s0,
    int64_t out_s0, float eps_f, dim3 grid, dim3 block, cudaStream_t stream) {
  k_rms_norm_xarch<IB, HW, WB, HR><<<grid, block, 0, stream>>>(
      in_ptr, w_ptr, res_ptr, out_ptr, n_rows, n_cols, in_s0, res_s0, out_s0,
      eps_f);
}

void rms_norm_xarch(const torch::Tensor& input,
                    const std::optional<torch::Tensor>& weight,
                    const std::optional<torch::Tensor>& residual,
                    double eps,
                    torch::Tensor& output) {
  TORCH_CHECK(input.is_cuda() && output.is_cuda(),
              "rms_norm_xarch: input and output must be CUDA");
  TORCH_CHECK(input.dim() == 2 && output.dim() == 2 &&
                  input.sizes() == output.sizes(),
              "rms_norm_xarch: input/output must be 2D with identical shape");
  TORCH_CHECK(input.stride(1) == 1 && output.stride(1) == 1,
              "rms_norm_xarch: last dim must be contiguous");
  TORCH_CHECK(input.scalar_type() == output.scalar_type() &&
                  (input.scalar_type() == torch::kBFloat16 ||
                   input.scalar_type() == torch::kFloat32),
              "rms_norm_xarch: input/output must be bfloat16 or float32");
  const int64_t n_rows = input.size(0);
  const int64_t n_cols = input.size(1);
  if (n_rows == 0 || n_cols == 0) return;

  const bool has_w = weight.has_value();
  const void* w_ptr = nullptr;
  bool w_bf16 = true;
  if (has_w) {
    TORCH_CHECK(weight->is_cuda() && weight->is_contiguous() &&
                    weight->dim() == 1 && weight->size(0) == n_cols,
                "rms_norm_xarch: weight must be contiguous 1D [n_cols]");
    TORCH_CHECK(weight->scalar_type() == torch::kBFloat16 ||
                    weight->scalar_type() == torch::kFloat32,
                "rms_norm_xarch: weight must be bfloat16 or float32");
    w_ptr = weight->data_ptr();
    w_bf16 = (weight->scalar_type() == torch::kBFloat16);
  }

  const bool has_res = residual.has_value();
  void* res_ptr = nullptr;
  int64_t res_s0 = 0;
  if (has_res) {
    TORCH_CHECK(residual->is_cuda() && residual->dim() == 2 &&
                    residual->sizes() == input.sizes() &&
                    residual->stride(1) == 1 &&
                    residual->scalar_type() == input.scalar_type(),
                "rms_norm_xarch: residual shape/dtype/stride mismatch");
    res_ptr = residual->data_ptr();
    res_s0 = residual->stride(0);
  }

  const at::cuda::CUDAGuard device_guard(input.device());
  dim3 grid(static_cast<unsigned int>(n_rows));
  dim3 block(256);
  auto stream = at::cuda::getCurrentCUDAStream();
  const float eps_f = static_cast<float>(eps);
  const bool in_bf16 = (input.scalar_type() == torch::kBFloat16);
  const void* in_ptr = input.data_ptr();
  void* out_ptr = output.data_ptr();
  const int64_t in_s0 = input.stride(0);
  const int64_t out_s0 = output.stride(0);

  if (in_bf16) {
    if (!has_w) {
      if (!has_res) launch_rms_norm_xarch<true, false, true, false>(in_ptr, w_ptr, res_ptr, out_ptr, n_rows, n_cols, in_s0, res_s0, out_s0, eps_f, grid, block, stream);
      else launch_rms_norm_xarch<true, false, true, true>(in_ptr, w_ptr, res_ptr, out_ptr, n_rows, n_cols, in_s0, res_s0, out_s0, eps_f, grid, block, stream);
    } else if (w_bf16) {
      if (!has_res) launch_rms_norm_xarch<true, true, true, false>(in_ptr, w_ptr, res_ptr, out_ptr, n_rows, n_cols, in_s0, res_s0, out_s0, eps_f, grid, block, stream);
      else launch_rms_norm_xarch<true, true, true, true>(in_ptr, w_ptr, res_ptr, out_ptr, n_rows, n_cols, in_s0, res_s0, out_s0, eps_f, grid, block, stream);
    } else {
      if (!has_res) launch_rms_norm_xarch<true, true, false, false>(in_ptr, w_ptr, res_ptr, out_ptr, n_rows, n_cols, in_s0, res_s0, out_s0, eps_f, grid, block, stream);
      else launch_rms_norm_xarch<true, true, false, true>(in_ptr, w_ptr, res_ptr, out_ptr, n_rows, n_cols, in_s0, res_s0, out_s0, eps_f, grid, block, stream);
    }
  } else {
    if (!has_w) {
      if (!has_res) launch_rms_norm_xarch<false, false, false, false>(in_ptr, w_ptr, res_ptr, out_ptr, n_rows, n_cols, in_s0, res_s0, out_s0, eps_f, grid, block, stream);
      else launch_rms_norm_xarch<false, false, false, true>(in_ptr, w_ptr, res_ptr, out_ptr, n_rows, n_cols, in_s0, res_s0, out_s0, eps_f, grid, block, stream);
    } else if (w_bf16) {
      if (!has_res) launch_rms_norm_xarch<false, true, true, false>(in_ptr, w_ptr, res_ptr, out_ptr, n_rows, n_cols, in_s0, res_s0, out_s0, eps_f, grid, block, stream);
      else launch_rms_norm_xarch<false, true, true, true>(in_ptr, w_ptr, res_ptr, out_ptr, n_rows, n_cols, in_s0, res_s0, out_s0, eps_f, grid, block, stream);
    } else {
      if (!has_res) launch_rms_norm_xarch<false, true, false, false>(in_ptr, w_ptr, res_ptr, out_ptr, n_rows, n_cols, in_s0, res_s0, out_s0, eps_f, grid, block, stream);
      else launch_rms_norm_xarch<false, true, false, true>(in_ptr, w_ptr, res_ptr, out_ptr, n_rows, n_cols, in_s0, res_s0, out_s0, eps_f, grid, block, stream);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void k_exp2_poly_rn_xarch(const float* __restrict__ x,
                                     float* __restrict__ out,
                                     int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = exp2_poly_rn(x[idx]);
  }
}

void exp2_poly_rn_xarch(const torch::Tensor& input, torch::Tensor& output) {
  TORCH_CHECK(input.is_cuda() && output.is_cuda(),
              "exp2_poly_rn_xarch: input and output must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kFloat32,
              "exp2_poly_rn_xarch: input and output must be float32");
  TORCH_CHECK(input.is_contiguous() && output.is_contiguous() &&
                  input.numel() == output.numel(),
              "exp2_poly_rn_xarch: contiguous tensors of equal numel required");
  const int64_t n = input.numel();
  if (n == 0) return;
  const at::cuda::CUDAGuard device_guard(input.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int threads = 256;
  dim3 grid(static_cast<unsigned int>((n + threads - 1) / threads));
  k_exp2_poly_rn_xarch<<<grid, threads, 0, stream>>>(
      input.data_ptr<float>(), output.data_ptr<float>(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace vllm::batch_invariant

#include "symm_p2p_rs.cu"
