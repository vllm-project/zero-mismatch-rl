#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>

__device__ __forceinline__ uint8_t mxfp4_nib_to_e4m3(uint32_t nib, uint32_t exp_off) {
  // Exact match to Humming fused_dequant_single_for_mxfp4<Float8E4M3>(qb, exp_offset):
  //   nib == 8 (-0) was mapped to 0 by process_mxfp4_w4a8.
  //   mag = nib & 7:
  //     0 -> 0x00
  //     1 -> (exp_off << 3) + 0
  //     2 -> (exp_off << 3) + 8
  //     3 -> (exp_off << 3) + 12
  //     4 -> (exp_off << 3) + 16
  //     5 -> (exp_off << 3) + 20
  //     6 -> (exp_off << 3) + 24
  //     7 -> (exp_off << 3) + 28
  if ((nib & 7u) == 0u) return 0u;
  uint32_t mag = nib & 7u;
  uint32_t sign = (nib & 8u) << 4;
  uint32_t body = (exp_off << 3) + ((mag == 1u) ? 0u : (mag << 2));
  return uint8_t(sign | body);
}

__device__ __forceinline__ float e4m3_to_f32_hw(uint8_t b) {
  uint16_t b2 = uint16_t(b);
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b2));
  return __half2float(*reinterpret_cast<const __half*>(&h2));
}

__device__ __forceinline__ uint32_t e4m3_eb1(uint8_t b) {
  uint32_t mag = uint32_t(b) & 127u;
  uint32_t ex = mag >> 3;
  return mag ? (64u + (ex ? ex : 1u)) : 0u;
}

__device__ __forceinline__ uint32_t truncate_seed(uint32_t c) {
  uint32_t v = c & 0xfffffc00u;
  return (v << 1) ? v : 0u;
}

// One K32 Hopper-exact step (matching wgmma.e4m3.f32 bit-for-bit!)
template <bool Reset>
__device__ __forceinline__ uint32_t hopper_k32_step(
    const uint8_t* __restrict__ w_bytes,
    const uint8_t* __restrict__ a_bytes,
    uint32_t carry) {
  uint32_t peak_b = 0u;
  float wf[32], af[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    uint8_t wb = w_bytes[k], ab = a_bytes[k];
    uint32_t s = e4m3_eb1(wb) + e4m3_eb1(ab);
    peak_b = max(peak_b, s);
    wf[k] = e4m3_to_f32_hw(wb);
    af[k] = e4m3_to_f32_hw(ab);
  }
  if (peak_b < 130u) return Reset ? 0u : truncate_seed(carry);
  int peak = int(peak_b) - 128;
  int ce = Reset ? -1000 : (int((carry >> 23) & 255u) - 113);
  int e = Reset ? peak : max(peak, ce);
  float inv = __uint_as_float(unsigned(154 - e) << 23);
  float unit = __uint_as_float(unsigned(e + 100) << 23);
  int lsum = Reset ? 0 : __float2int_rz(__uint_as_float(carry) * inv);
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    lsum += __float2int_rz((wf[k] * af[k]) * inv);
  }
  return __float_as_uint(float(lsum) * unit) & 0xfffffc00u;
}

// Reference verification kernel: 1 thread per output (m, n) — clean, rock-solid ground truth!
__global__ void humming_mxfp4_grouped_ref_kernel(
    const uint8_t* __restrict__ x_q,        // [M_total, K] E4M3
    const float*   __restrict__ x_s,        // [M_total, K/128] FP32
    const uint8_t* __restrict__ w_mxfp4,    // [E, N, K/2] packed 2x E2M1
    const uint8_t* __restrict__ w_exp_off,  // [E, N, K/32] uint8 exp_offset (1..12)
    const float*   __restrict__ w_scale_2,  // [E] FP32 (from process_fused_e8m0_scale)
    const int32_t* __restrict__ expert_layout, // [E+1]
    __nv_bfloat16* __restrict__ out_bf16,   // [M_total, N]
    int E, int M_total, int N, int K, int reverse_k) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y;
  if (n >= N || m >= M_total) return;

  // Binary search expert e such that expert_layout[e] <= m < expert_layout[e+1]
  int lo = 0, hi = E;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (expert_layout[mid] <= m) lo = mid; else hi = mid;
  }
  int e = lo;

  int n_groups = K >> 7; // K / 128
  int k_half = K >> 1;
  int k_32 = K >> 5;
  const uint8_t* a_row = x_q + int64_t(m) * K;
  const float*   as_row = x_s + int64_t(m) * n_groups;
  const uint8_t* w_row = w_mxfp4 + (int64_t(e) * N + n) * k_half;
  const uint8_t* eo_row = w_exp_off + (int64_t(e) * N + n) * k_32;

  float acc = 0.0f;
  for (int gi = 0; gi < n_groups; ++gi) {
    int g = reverse_k ? (n_groups - 1 - gi) : gi;
    uint32_t carry = 0u;
    for (int s = 0; s < 4; ++s) {
      int slab = (g << 2) + s;
      uint32_t exp_off = uint32_t(eo_row[slab]);
      uint8_t wb[32];
      const uint8_t* wp = w_row + (slab << 4);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        uint8_t packed = wp[i];
        wb[2*i + 0] = mxfp4_nib_to_e4m3(packed & 0x0Fu, exp_off);
        wb[2*i + 1] = mxfp4_nib_to_e4m3(packed >> 4, exp_off);
      }
      const uint8_t* ap = a_row + (slab << 5);
      carry = (s == 0) ? hopper_k32_step<true>(wb, ap, 0u)
                       : hopper_k32_step<false>(wb, ap, carry);
    }
    float part_c0 = __uint_as_float(carry);
    float as_val = as_row[g];
    acc = __fmaf_rn(as_val, part_c0, acc);
  }
  float gs_f32 = w_scale_2[e] * 64.0f;
  out_bf16[int64_t(m) * N + n] = __float2bfloat16_rn(acc * gs_f32);
}

extern "C" void launch_humming_mxfp4_ref(
    const void* x_q, const void* x_s, const void* w_mxfp4,
    const void* w_exp_off, const void* w_scale_2, const void* expert_layout,
    void* out_bf16, int E, int M_total, int N, int K, int reverse_k, void* stream) {
  dim3 block(128);
  dim3 grid((N + 127) / 128, M_total);
  humming_mxfp4_grouped_ref_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const uint8_t*>(x_q),
      reinterpret_cast<const float*>(x_s),
      reinterpret_cast<const uint8_t*>(w_mxfp4),
      reinterpret_cast<const uint8_t*>(w_exp_off),
      reinterpret_cast<const float*>(w_scale_2),
      reinterpret_cast<const int32_t*>(expert_layout),
      reinterpret_cast<__nv_bfloat16*>(out_bf16),
      E, M_total, N, K, reverse_k);
}
