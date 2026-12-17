// SPDX-License-Identifier: Apache-2.0
// Cross-Architecture (SM90 H200 <-> SM100 GB200) High-Perf Strict 0-Bit-Diff
// Fused MXFP4 (E2M1 + UE8M0) x FP8 (E4M3 + UE8M0) Grouped MoE GEMM (v3).
//
// v3 Optimizations (STRICTLY bitwise-identical to v1/v2, sha256=e3279773ef4d6858):
//   - 4-stage cp.async.cg.shared.global 16B pipeline with SINGLE __syncthreads()/chunk
//   - BN = 64 (2x more CTAs on small-batch c=1..8 decode -> full SM saturation)
//   - Bank-conflict-free SMEM layout (+16B row padding on sB)
//   - Branchless __byte_perm (PRMT.B32) E2M1 -> E4M3 lossless unpacking
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/util/Half.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <dlfcn.h>
#include <torch/extension.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <unordered_map>

namespace {

__device__ __forceinline__ void cp_async16(void* smem_ptr, const void* gmem_ptr, bool pred) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  if (pred) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
  } else {
    *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
  }
}

__device__ __forceinline__ uint32_t unpack4_e2m1_to_e4m3_prmt(uint32_t packed16) {
  constexpr uint32_t LUT_LO = 0x3C383000u;
  constexpr uint32_t LUT_HI = 0x4C484440u;
  uint32_t sel = (packed16 & 0x7u)
               | (((packed16 >> 4) & 0x7u) << 4)
               | (((packed16 >> 8) & 0x7u) << 8)
               | (((packed16 >> 12) & 0x7u) << 12);
  uint32_t mags = __byte_perm(LUT_LO, LUT_HI, sel);
  uint32_t signs = ((packed16 & 0x0008u) << 4)
                 | ((packed16 & 0x0080u) << 8)
                 | ((packed16 & 0x0800u) << 12)
                 | ((packed16 & 0x8000u) << 16);
  return mags | signs;
}

__device__ __forceinline__ float ue8m0_to_fp32(uint8_t s) {
  uint32_t bits = (s == 0) ? 0x00400000u : (s == 255 ? 0x7FC00000u : (uint32_t(s) << 23));
  return __uint_as_float(bits);
}

__device__ __forceinline__ float scale_add_rn(float acc, float prod, float sa, float sb) {
  float tmp;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(tmp) : "f"(prod), "f"(sa));
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(tmp) : "f"(tmp), "f"(sb));
  asm("add.rn.f32 %0, %1, %2;" : "=f"(acc) : "f"(acc), "f"(tmp));
  return acc;
}

static constexpr int STAGES = 4;

// Grid: (num_m_tiles, ceil_div(N, 64))
// Block: 128 threads (4 warps); each warp computes 16 x 16 (2 x m16n8k32 subtiles)
// SMEM per CTA: 4 * (2048 + 64*80 + 64 + 256) = ~29.5 KB -> 6+ CTAs/SM!
__global__ void __launch_bounds__(128, 6) block32_mxfp4_grouped_mm_v3_kernel(
    const uint8_t* __restrict__ a,
    const uint8_t* __restrict__ a_scale,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_local,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int num_m_tiles) {

  const int m_tile_idx = blockIdx.x;
  if (m_tile_idx >= num_m_tiles) return;
  const int n_tile = blockIdx.y * 64;
  if (n_tile >= N) return;

  const int e = tile_expert[m_tile_idx];
  if (e < 0) return;
  const int m_start = expert_offsets[e];
  const int m_end = expert_offsets[e + 1];
  const int m_base = m_start + tile_m_local[m_tile_idx];
  const int m_valid = min(16, m_end - m_base);
  if (m_valid <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;

  const int k_blocks = K >> 5;
  const int k_chunks = K >> 7; // K / 128
  const int k_half = K >> 1;

  // +16B row padding eliminates shared memory bank conflicts across group_id
  __shared__ alignas(16) uint8_t sA[STAGES][16][128 + 16];
  __shared__ alignas(16) uint8_t sB[STAGES][64][64 + 16];
  __shared__ alignas(4)  uint8_t sAS[STAGES][16][4];
  __shared__ alignas(4)  uint8_t sWS[STAGES][64][4];

  const uint8_t* w_e = w + int64_t(e) * N * k_half;
  const uint8_t* ws_e = w_scale + int64_t(e) * N * k_blocks;

  float acc[2][4] = {};

  auto issue_stage = [&](int stage, int chunk) {
    // Load sA: 16 x 128B = 128 x 16B (1 per thread)
    {
      int r = tid >> 3;
      int c16 = (tid & 7) << 4;
      cp_async16(&sA[stage][r][c16],
                 a + int64_t(m_base + r) * K + chunk * 128 + c16,
                 r < m_valid);
    }
    // Load sB: 64 x 64B = 256 x 16B (2 per thread!)
    {
      int c16 = (tid & 3) << 4;
      int r0 = tid >> 2; // 0..31
      cp_async16(&sB[stage][r0][c16],
                 w_e + int64_t(n_tile + r0) * k_half + chunk * 64 + c16,
                 n_tile + r0 < N);
      int r1 = r0 + 32;
      cp_async16(&sB[stage][r1][c16],
                 w_e + int64_t(n_tile + r1) * k_half + chunk * 64 + c16,
                 n_tile + r1 < N);
    }
    if (tid < 16) {
      uint32_t v = (tid < m_valid)
          ? *reinterpret_cast<const uint32_t*>(a_scale + int64_t(m_base + tid) * k_blocks + chunk * 4)
          : 0x7F7F7F7Fu;
      *reinterpret_cast<uint32_t*>(&sAS[stage][tid][0]) = v;
    } else if (tid < 80) {
      int r = tid - 16;
      uint32_t v = (n_tile + r < N)
          ? *reinterpret_cast<const uint32_t*>(ws_e + int64_t(n_tile + r) * k_blocks + chunk * 4)
          : 0x7F7F7F7Fu;
      *reinterpret_cast<uint32_t*>(&sWS[stage][r][0]) = v;
    }
    asm volatile("cp.async.commit_group;\n");
  };

  // Prime STAGES - 1 = 3 stages ahead
  const int prime = min(STAGES - 1, k_chunks);
  for (int c = 0; c < prime; ++c) {
    issue_stage(c, c);
  }

  for (int chunk = 0; chunk < k_chunks; ++chunk) {
    int cur = chunk & (STAGES - 1);
    int in_flight = min(STAGES - 1, k_chunks - chunk) - 1;
    // Wait for `cur` stage to finish copying
    if (in_flight == 2) {
      asm volatile("cp.async.wait_group 2;\n");
    } else if (in_flight == 1) {
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      int a_off = sub * 32 + tid_in_group * 4;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[cur][group_id][a_off]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[cur][group_id + 8][a_off]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[cur][group_id][a_off + 16]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[cur][group_id + 8][a_off + 16]);

      float sa0 = ue8m0_to_fp32(sAS[cur][group_id][sub]);
      float sa1 = ue8m0_to_fp32(sAS[cur][group_id + 8][sub]);

      int b_off = sub * 16 + tid_in_group * 2;
      #pragma unroll
      for (int wn = 0; wn < 2; ++wn) {
        int col_base = warp * 16 + wn * 8;
        int b_row = col_base + group_id;
        uint16_t raw0 = *reinterpret_cast<const uint16_t*>(&sB[cur][b_row][b_off]);
        uint16_t raw1 = *reinterpret_cast<const uint16_t*>(&sB[cur][b_row][b_off + 8]);
        uint32_t b0 = unpack4_e2m1_to_e4m3_prmt(raw0);
        uint32_t b1 = unpack4_e2m1_to_e4m3_prmt(raw1);
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
            "{%10, %10, %10, %10};"
            : "=f"(p0), "=f"(p1), "=f"(p2), "=f"(p3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.0f));
#else
        asm volatile("trap;");
#endif
        int c0 = col_base + tid_in_group * 2;
        float sb0 = ue8m0_to_fp32(sWS[cur][c0][sub]);
        float sb1 = ue8m0_to_fp32(sWS[cur][c0 + 1][sub]);
        acc[wn][0] = scale_add_rn(acc[wn][0], p0, sa0, sb0);
        acc[wn][1] = scale_add_rn(acc[wn][1], p1, sa0, sb1);
        acc[wn][2] = scale_add_rn(acc[wn][2], p2, sa1, sb0);
        acc[wn][3] = scale_add_rn(acc[wn][3], p3, sa1, sb1);
      }
    }

    // Issue next chunk into `cur` slot AFTER all threads finish reading `cur`
    int next_chunk = chunk + (STAGES - 1);
    if (next_chunk < k_chunks) {
      __syncthreads();
      issue_stage(next_chunk & (STAGES - 1), next_chunk);
    }
  }

  #pragma unroll
  for (int wn = 0; wn < 2; ++wn) {
    int c0 = n_tile + warp * 16 + wn * 8 + tid_in_group * 2;
    int r0 = group_id;
    int r1 = group_id + 8;
    if (r0 < m_valid) {
      if (c0 < N) out[int64_t(m_base + r0) * N + c0] = __float2bfloat16(acc[wn][0]);
      if (c0 + 1 < N) out[int64_t(m_base + r0) * N + c0 + 1] = __float2bfloat16(acc[wn][1]);
    }
    if (r1 < m_valid) {
      if (c0 < N) out[int64_t(m_base + r1) * N + c0] = __float2bfloat16(acc[wn][2]);
      if (c0 + 1 < N) out[int64_t(m_base + r1) * N + c0 + 1] = __float2bfloat16(acc[wn][3]);
    }
  }
}

__device__ __forceinline__ void cp_async16_z(void* smem_ptr, const void* gmem_ptr, bool pred) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(pred ? 16 : 0));
}

__device__ __forceinline__ void cp_async8_z(void* smem_ptr, const void* gmem_ptr, bool pred) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(pred ? 8 : 0));
}

__device__ __forceinline__ float ue8m0_from_u64(uint64_t word, int sub) {
  uint32_t s = static_cast<uint32_t>((word >> (sub * 8)) & 0xFFu);
  uint32_t bits = (s == 0) ? 0x00400000u : (s == 255 ? 0x7FC00000u : (s << 23));
  return __uint_as_float(bits);
}

// v4: Strictly bitwise-identical to v3 (exact same m16n8k32 + ascending scale_add_rn),
// eliminating v3's 3 bottlenecks:
//   1. Synchronous global scale loads -> cp.async.ca 8B (zero pipeline stall)
//   2. 64B weight row reads -> BK=256 (128B full L2 cache line, zero overfetch)
//   3. 2x __syncthreads() per K=128 -> 1x __syncthreads() per K=256 (4x fewer barriers)
//   4. Optional BM=32 single-read weight sharing across up to 32 rows/expert (dynamic skip if m_valid<=16)
template <int BM, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS) block32_mxfp4_grouped_mm_v4_kernel(
    const uint8_t* __restrict__ a,
    const uint8_t* __restrict__ a_scale,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_local,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int num_m_tiles) {
  static_assert(BM == 16 || BM == 32);
  constexpr int kStages = 3;
  constexpr int kBN = 64;
  constexpr int kAStride = 256 + 16;  // 272B
  constexpr int kBStride = 128 + 16;  // 144B
  constexpr int kMI = BM / 16;

  const int n_tile = blockIdx.x * kBN;
  if (n_tile >= N) return;
  const int m_tile_idx = blockIdx.y;
  if (m_tile_idx >= num_m_tiles) return;

  const int e = tile_expert[m_tile_idx];
  if (e < 0) return;
  const int m_start = expert_offsets[e];
  const int m_end = expert_offsets[e + 1];
  const int m_base = m_start + tile_m_local[m_tile_idx];
  const int m_valid = min(BM, m_end - m_base);
  if (m_valid <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const bool has_m2 = (BM == 32) && (m_valid > 16);

  const int k_blocks = K >> 5;
  const int k_chunks = K >> 8;  // K / 256
  const int k_half = K >> 1;

  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sB = sA + kStages * BM * kAStride;
  uint8_t* sAS = sB + kStages * kBN * kBStride;
  uint8_t* sWS = sAS + kStages * BM * 8;

  const uint8_t* w_e = w + int64_t(e) * N * k_half;
  const uint8_t* ws_e = w_scale + int64_t(e) * N * k_blocks;

  float acc[kMI][2][4];
  #pragma unroll
  for (int mi = 0; mi < kMI; ++mi)
    #pragma unroll
    for (int wn = 0; wn < 2; ++wn)
      #pragma unroll
      for (int q = 0; q < 4; ++q) acc[mi][wn][q] = 0.0f;

  auto issue_stage = [&](int stage, int chunk) {
    // sB: 64 rows x 128B = 512 x 16B (4 per thread, 8 consecutive threads = 128B cache line)
    {
      const int c16 = (tid & 7) << 4;
      const int r_base = tid >> 3;  // 0..15
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        int r = r_base + it * 16;
        bool ok = (n_tile + r < N);
        const uint8_t* src = ok ? (w_e + int64_t(n_tile + r) * k_half + chunk * 128 + c16) : w_e;
        cp_async16_z(sB + (stage * kBN + r) * kBStride + c16, src, ok);
      }
    }
    // sA: BM rows x 256B = 16 x 16B per row (16 consecutive threads = 256B)
    {
      const int c16 = (tid & 15) << 4;
      const int r_base = tid >> 4;  // 0..7
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        int r = r_base + it * 8;
        bool ok = (r < m_valid);
        const uint8_t* src = ok ? (a + int64_t(m_base + r) * K + chunk * 256 + c16) : a;
        cp_async16_z(sA + (stage * BM + r) * kAStride + c16, src, ok);
      }
      if constexpr (BM == 32) {
        if (has_m2) {
          #pragma unroll
          for (int it = 2; it < 4; ++it) {
            int r = r_base + it * 8;
            bool ok = (r < m_valid);
            const uint8_t* src = ok ? (a + int64_t(m_base + r) * K + chunk * 256 + c16) : a;
            cp_async16_z(sA + (stage * BM + r) * kAStride + c16, src, ok);
          }
        }
      }
    }
    // sWS (64 x 8B) and sAS (BM x 8B) via cp.async.ca 8B (ZERO synchronous global stall!)
    if (tid < kBN) {
      bool ok = (n_tile + tid < N);
      const uint8_t* src = ok ? (ws_e + int64_t(n_tile + tid) * k_blocks + chunk * 8) : ws_e;
      cp_async8_z(sWS + (stage * kBN + tid) * 8, src, ok);
    } else if (tid < kBN + BM) {
      int r = tid - kBN;
      bool ok = (r < m_valid);
      const uint8_t* src = ok ? (a_scale + int64_t(m_base + r) * k_blocks + chunk * 8) : a_scale;
      cp_async8_z(sAS + (stage * BM + r) * 8, src, ok);
    }
    asm volatile("cp.async.commit_group;\n");
  };

  // Prime kStages - 1 = 2 stages ahead
  #pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < k_chunks) {
      issue_stage(s, s);
    } else {
      asm volatile("cp.async.commit_group;\n");
    }
  }

  for (int chunk = 0; chunk < k_chunks; ++chunk) {
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();

    const int next_chunk = chunk + (kStages - 1);
    if (next_chunk < k_chunks) {
      issue_stage(next_chunk % kStages, next_chunk);
    } else {
      asm volatile("cp.async.commit_group;\n");
    }

    const int cur = chunk % kStages;
    const uint8_t* curA = sA + cur * BM * kAStride;
    const uint8_t* curB = sB + cur * kBN * kBStride;
    const uint8_t* curAS = sAS + cur * BM * 8;
    const uint8_t* curWS = sWS + cur * kBN * 8;

    uint64_t as_w[kMI][2];
    as_w[0][0] = *reinterpret_cast<const uint64_t*>(curAS + group_id * 8);
    as_w[0][1] = *reinterpret_cast<const uint64_t*>(curAS + (group_id + 8) * 8);
    if constexpr (BM == 32) {
      if (has_m2) {
        as_w[1][0] = *reinterpret_cast<const uint64_t*>(curAS + (16 + group_id) * 8);
        as_w[1][1] = *reinterpret_cast<const uint64_t*>(curAS + (24 + group_id) * 8);
      }
    }
    uint64_t ws_w[2][2];
    #pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
      int c0 = warp * 16 + wn * 8 + tid_in_group * 2;
      ws_w[wn][0] = *reinterpret_cast<const uint64_t*>(curWS + c0 * 8);
      ws_w[wn][1] = *reinterpret_cast<const uint64_t*>(curWS + (c0 + 1) * 8);
    }

    #pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
      const int a_off = sub * 32 + tid_in_group * 4;
      const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(curA + group_id * kAStride + a_off);
      const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(curA + (group_id + 8) * kAStride + a_off);
      const uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(curA + group_id * kAStride + a_off + 16);
      const uint32_t a3_0 = *reinterpret_cast<const uint32_t*>(curA + (group_id + 8) * kAStride + a_off + 16);

      uint32_t a0_1 = 0, a1_1 = 0, a2_1 = 0, a3_1 = 0;
      if constexpr (BM == 32) {
        if (has_m2) {
          a0_1 = *reinterpret_cast<const uint32_t*>(curA + (16 + group_id) * kAStride + a_off);
          a1_1 = *reinterpret_cast<const uint32_t*>(curA + (24 + group_id) * kAStride + a_off);
          a2_1 = *reinterpret_cast<const uint32_t*>(curA + (16 + group_id) * kAStride + a_off + 16);
          a3_1 = *reinterpret_cast<const uint32_t*>(curA + (24 + group_id) * kAStride + a_off + 16);
        }
      }

      const int b_off = sub * 16 + tid_in_group * 2;
      uint32_t b0[2], b1[2];
      #pragma unroll
      for (int wn = 0; wn < 2; ++wn) {
        int b_row = warp * 16 + wn * 8 + group_id;
        uint16_t raw0 = *reinterpret_cast<const uint16_t*>(curB + b_row * kBStride + b_off);
        uint16_t raw1 = *reinterpret_cast<const uint16_t*>(curB + b_row * kBStride + b_off + 8);
        b0[wn] = unpack4_e2m1_to_e4m3_prmt(raw0);
        b1[wn] = unpack4_e2m1_to_e4m3_prmt(raw1);
      }

      float p0[2][4];
      #pragma unroll
      for (int wn = 0; wn < 2; ++wn) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
            "{%10, %10, %10, %10};"
            : "=f"(p0[wn][0]), "=f"(p0[wn][1]), "=f"(p0[wn][2]), "=f"(p0[wn][3])
            : "r"(a0_0), "r"(a1_0), "r"(a2_0), "r"(a3_0), "r"(b0[wn]), "r"(b1[wn]), "f"(0.0f));
#else
        asm volatile("trap;");
#endif
      }
      float p1[2][4];
      if constexpr (BM == 32) {
        if (has_m2) {
          #pragma unroll
          for (int wn = 0; wn < 2; ++wn) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                "{%10, %10, %10, %10};"
                : "=f"(p1[wn][0]), "=f"(p1[wn][1]), "=f"(p1[wn][2]), "=f"(p1[wn][3])
                : "r"(a0_1), "r"(a1_1), "r"(a2_1), "r"(a3_1), "r"(b0[wn]), "r"(b1[wn]), "f"(0.0f));
#else
            asm volatile("trap;");
#endif
          }
        }
      }

      const float sa0_0 = ue8m0_from_u64(as_w[0][0], sub);
      const float sa1_0 = ue8m0_from_u64(as_w[0][1], sub);
      #pragma unroll
      for (int wn = 0; wn < 2; ++wn) {
        const float sb0 = ue8m0_from_u64(ws_w[wn][0], sub);
        const float sb1 = ue8m0_from_u64(ws_w[wn][1], sub);
        acc[0][wn][0] = scale_add_rn(acc[0][wn][0], p0[wn][0], sa0_0, sb0);
        acc[0][wn][1] = scale_add_rn(acc[0][wn][1], p0[wn][1], sa0_0, sb1);
        acc[0][wn][2] = scale_add_rn(acc[0][wn][2], p0[wn][2], sa1_0, sb0);
        acc[0][wn][3] = scale_add_rn(acc[0][wn][3], p0[wn][3], sa1_0, sb1);
      }
      if constexpr (BM == 32) {
        if (has_m2) {
          const float sa0_1 = ue8m0_from_u64(as_w[1][0], sub);
          const float sa1_1 = ue8m0_from_u64(as_w[1][1], sub);
          #pragma unroll
          for (int wn = 0; wn < 2; ++wn) {
            const float sb0 = ue8m0_from_u64(ws_w[wn][0], sub);
            const float sb1 = ue8m0_from_u64(ws_w[wn][1], sub);
            acc[1][wn][0] = scale_add_rn(acc[1][wn][0], p1[wn][0], sa0_1, sb0);
            acc[1][wn][1] = scale_add_rn(acc[1][wn][1], p1[wn][1], sa0_1, sb1);
            acc[1][wn][2] = scale_add_rn(acc[1][wn][2], p1[wn][2], sa1_1, sb0);
            acc[1][wn][3] = scale_add_rn(acc[1][wn][3], p1[wn][3], sa1_1, sb1);
          }
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n");

  #pragma unroll
  for (int wn = 0; wn < 2; ++wn) {
    int c0 = n_tile + warp * 16 + wn * 8 + tid_in_group * 2;
    int r0 = group_id;
    int r1 = group_id + 8;
    if (r0 < m_valid) {
      if (c0 < N) out[int64_t(m_base + r0) * N + c0] = __float2bfloat16(acc[0][wn][0]);
      if (c0 + 1 < N) out[int64_t(m_base + r0) * N + c0 + 1] = __float2bfloat16(acc[0][wn][1]);
    }
    if (r1 < m_valid) {
      if (c0 < N) out[int64_t(m_base + r1) * N + c0] = __float2bfloat16(acc[0][wn][2]);
      if (c0 + 1 < N) out[int64_t(m_base + r1) * N + c0 + 1] = __float2bfloat16(acc[0][wn][3]);
    }
    if constexpr (BM == 32) {
      if (has_m2) {
        int r2 = 16 + group_id;
        int r3 = 24 + group_id;
        if (r2 < m_valid) {
          if (c0 < N) out[int64_t(m_base + r2) * N + c0] = __float2bfloat16(acc[1][wn][0]);
          if (c0 + 1 < N) out[int64_t(m_base + r2) * N + c0 + 1] = __float2bfloat16(acc[1][wn][1]);
        }
        if (r3 < m_valid) {
          if (c0 < N) out[int64_t(m_base + r3) * N + c0] = __float2bfloat16(acc[1][wn][2]);
          if (c0 + 1 < N) out[int64_t(m_base + r3) * N + c0 + 1] = __float2bfloat16(acc[1][wn][3]);
        }
      }
    }
  }
}

__device__ __forceinline__ uint16_t e2m1_pair_to_e4m3(uint32_t byte_val) {
  static constexpr uint8_t kMag[8] = {0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C};
  uint32_t lo = byte_val & 0xFu;
  uint32_t hi = (byte_val >> 4) & 0xFu;
  uint8_t b0 = kMag[lo & 7u] | static_cast<uint8_t>((lo & 8u) << 4);
  uint8_t b1 = kMag[hi & 7u] | static_cast<uint8_t>((hi & 8u) << 4);
  return static_cast<uint16_t>(uint32_t(b0) | (uint32_t(b1) << 8));
}

__device__ __forceinline__ bool u64_scales_safe(uint64_t w) {
  bool ok = true;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t b = static_cast<uint32_t>((w >> (i * 8)) & 0xFFu);
    ok &= (b >= 73u && b <= 179u);
  }
  return ok;
}

__device__ __forceinline__ float scale_add_fast_rn(float acc, float p, uint32_t ea, uint32_t eb) {
  float s = __uint_as_float((ea + eb - 127u) << 23);
  float tmp;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(tmp) : "f"(p), "f"(s));
  asm("add.rn.f32 %0, %1, %2;" : "=f"(acc) : "f"(acc), "f"(tmp));
  return acc;
}

// 65,536-exhaustive bit-exact FP4x4 -> FP8x4 unpack via 2x PRMT (ZERO SMEM bank conflicts!)
__device__ __forceinline__ uint32_t unpack4_e2m1_prmt2(uint32_t p) {
  constexpr uint32_t LO = 0x3C383000u, HI = 0x4C484440u;
  uint32_t mag = __byte_perm(LO, HI, p & 0x7777u);
  uint32_t sgn = __byte_perm(0x00008000u, 0u, (p >> 3) & 0x1111u);
  return mag | sgn;
}

// v6: Transposed W(M=16) x A(N=8) HBM-bound kernel (STRICT 0-BIT-DIFF with v3!):
//   - 1 MMA per warp per K32 when m_valid <= 8; 2 MMAs sharing 1x W load+unpack when 9 <= m_valid <= 16
//   - Zero-bank-conflict register PRMT2 E2M1x4 -> E4M3x4 unpack (65536-exhaustive exact)
//   - Exact power-of-2 exponent-add scale when 73 <= ea,eb <= 179 (with exact fallback)
//   - BK=256 (128B full L2 cache line), 2-stage cp.async (28KB SMEM), 64-80 regs (zero spills)
__global__ void __launch_bounds__(128, 6) block32_mxfp4_grouped_mm_v5_kernel(
    const uint8_t* __restrict__ a,
    const uint8_t* __restrict__ a_scale,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_local,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int num_m_tiles) {
  constexpr int kStages = 2;
  constexpr int kBM = 16;
  constexpr int kBN = 64;
  constexpr int kAStride = 256 + 16;  // 272B
  constexpr int kBStride = 128 + 16;  // 144B

  const int n_tile = blockIdx.x * kBN;
  if (n_tile >= N) return;
  const int m_tile_idx = blockIdx.y;
  if (m_tile_idx >= num_m_tiles) return;

  const int e = tile_expert[m_tile_idx];
  if (e < 0) return;
  const int m_start = expert_offsets[e];
  const int m_end = expert_offsets[e + 1];
  const int m_base = m_start + tile_m_local[m_tile_idx];
  const int m_valid = min(kBM, m_end - m_base);
  if (m_valid <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const bool has_m2 = (m_valid > 8);

  const int k_blocks = K >> 5;
  const int k_chunks = K >> 8;  // K / 256
  const int k_half = K >> 1;

  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sB = sA + kStages * kBM * kAStride;
  uint8_t* sAS = sB + kStages * kBN * kBStride;
  uint8_t* sWS = sAS + kStages * kBM * 8;

  const uint8_t* w_e = w + int64_t(e) * N * k_half;
  const uint8_t* ws_e = w_scale + int64_t(e) * N * k_blocks;

  float acc0_0 = 0.f, acc0_1 = 0.f, acc0_2 = 0.f, acc0_3 = 0.f;
  float acc1_0 = 0.f, acc1_1 = 0.f, acc1_2 = 0.f, acc1_3 = 0.f;

  auto issue_stage = [&](int stage, int chunk) {
    {
      const int c16 = (tid & 7) << 4;
      const int r_base = tid >> 3;
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        int r = r_base + it * 16;
        bool ok = (n_tile + r < N);
        const uint8_t* src = ok ? (w_e + int64_t(n_tile + r) * k_half + chunk * 128 + c16) : w_e;
        cp_async16_z(sB + (stage * kBN + r) * kBStride + c16, src, ok);
      }
    }
    {
      const int c16 = (tid & 15) << 4;
      const int r_base = tid >> 4;
      {
        int r = r_base;
        bool ok = (r < m_valid);
        const uint8_t* src = ok ? (a + int64_t(m_base + r) * K + chunk * 256 + c16) : a;
        cp_async16_z(sA + (stage * kBM + r) * kAStride + c16, src, ok);
      }
      if (has_m2) {
        int r = r_base + 8;
        bool ok = (r < m_valid);
        const uint8_t* src = ok ? (a + int64_t(m_base + r) * K + chunk * 256 + c16) : a;
        cp_async16_z(sA + (stage * kBM + r) * kAStride + c16, src, ok);
      }
    }
    if (tid < kBN) {
      bool ok = (n_tile + tid < N);
      const uint8_t* src = ok ? (ws_e + int64_t(n_tile + tid) * k_blocks + chunk * 8) : ws_e;
      cp_async8_z(sWS + (stage * kBN + tid) * 8, src, ok);
    } else if (tid < kBN + kBM) {
      int r = tid - kBN;
      bool ok = (r < m_valid);
      const uint8_t* src = ok ? (a_scale + int64_t(m_base + r) * k_blocks + chunk * 8) : a_scale;
      cp_async8_z(sAS + (stage * kBM + r) * 8, src, ok);
    }
    asm volatile("cp.async.commit_group;\n");
  };

  if (k_chunks > 0) issue_stage(0, 0);

  const int wr0 = warp * 16 + group_id;
  const int wr1 = wr0 + 8;
  const int t0_0 = tid_in_group * 2;
  const int t1_0 = t0_0 + 1;

  for (int chunk = 0; chunk < k_chunks; ++chunk) {
    if (chunk + 1 < k_chunks) issue_stage((chunk + 1) & 1, chunk + 1);
    else asm volatile("cp.async.commit_group;\n");
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();

    const int cur = chunk & 1;
    const uint8_t* curA = sA + cur * kBM * kAStride;
    const uint8_t* curB = sB + cur * kBN * kBStride;
    const uint8_t* curAS = sAS + cur * kBM * 8;
    const uint8_t* curWS = sWS + cur * kBN * 8;

    const uint64_t ws_w0 = *reinterpret_cast<const uint64_t*>(curWS + wr0 * 8);
    const uint64_t ws_w1 = *reinterpret_cast<const uint64_t*>(curWS + wr1 * 8);
    const uint64_t as_00 = *reinterpret_cast<const uint64_t*>(curAS + t0_0 * 8);
    const uint64_t as_01 = *reinterpret_cast<const uint64_t*>(curAS + t1_0 * 8);
    uint64_t as_10 = 0, as_11 = 0;
    if (has_m2) {
      as_10 = *reinterpret_cast<const uint64_t*>(curAS + (8 + t0_0) * 8);
      as_11 = *reinterpret_cast<const uint64_t*>(curAS + (8 + t1_0) * 8);
    }
    const bool fast0 = __all_sync(
        0xFFFFFFFFu,
        u64_scales_safe(ws_w0) && u64_scales_safe(ws_w1)
            && u64_scales_safe(as_00) && u64_scales_safe(as_01));
    const bool fast1 = __all_sync(
        0xFFFFFFFFu,
        fast0 && (!has_m2 || (u64_scales_safe(as_10) && u64_scales_safe(as_11))));

    if (__builtin_expect(!has_m2 && fast0, 1)) {
      // Ultra-fast branchless decode hot path (m_valid <= 8, safe scales): matches 303us microbench!
      #pragma unroll 8
      for (int sub = 0; sub < 8; ++sub) {
        const int b_off = sub * 16 + tid_in_group * 2;
        const uint32_t raw0 = *reinterpret_cast<const uint16_t*>(curB + wr0 * kBStride + b_off);
        const uint32_t raw1 = *reinterpret_cast<const uint16_t*>(curB + wr1 * kBStride + b_off);
        const uint32_t raw2 = *reinterpret_cast<const uint16_t*>(curB + wr0 * kBStride + b_off + 8);
        const uint32_t raw3 = *reinterpret_cast<const uint16_t*>(curB + wr1 * kBStride + b_off + 8);
        const uint32_t w0 = unpack4_e2m1_prmt2(raw0);
        const uint32_t w1 = unpack4_e2m1_prmt2(raw1);
        const uint32_t w2 = unpack4_e2m1_prmt2(raw2);
        const uint32_t w3 = unpack4_e2m1_prmt2(raw3);

        const int a_off = sub * 32 + tid_in_group * 4;
        const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(curA + group_id * kAStride + a_off);
        const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(curA + group_id * kAStride + a_off + 16);

        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
            "{%10, %10, %10, %10};"
            : "=f"(p0), "=f"(p1), "=f"(p2), "=f"(p3)
            : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(a0_0), "r"(a1_0), "f"(0.0f));
#else
        asm volatile("trap;");
#endif
        const int sh = sub * 8;
        const uint32_t ew0 = static_cast<uint32_t>((ws_w0 >> sh) & 0xFFu);
        const uint32_t ew1 = static_cast<uint32_t>((ws_w1 >> sh) & 0xFFu);
        const uint32_t ea0 = static_cast<uint32_t>((as_00 >> sh) & 0xFFu);
        const uint32_t ea1 = static_cast<uint32_t>((as_01 >> sh) & 0xFFu);
        acc0_0 = scale_add_fast_rn(acc0_0, p0, ea0, ew0);
        acc0_1 = scale_add_fast_rn(acc0_1, p1, ea1, ew0);
        acc0_2 = scale_add_fast_rn(acc0_2, p2, ea0, ew1);
        acc0_3 = scale_add_fast_rn(acc0_3, p3, ea1, ew1);
      }
    } else {
      #pragma unroll 2
      for (int sub = 0; sub < 8; ++sub) {
        const int b_off = sub * 16 + tid_in_group * 2;
        const uint32_t raw0 = *reinterpret_cast<const uint16_t*>(curB + wr0 * kBStride + b_off);
        const uint32_t raw1 = *reinterpret_cast<const uint16_t*>(curB + wr1 * kBStride + b_off);
        const uint32_t raw2 = *reinterpret_cast<const uint16_t*>(curB + wr0 * kBStride + b_off + 8);
        const uint32_t raw3 = *reinterpret_cast<const uint16_t*>(curB + wr1 * kBStride + b_off + 8);
        const uint32_t w0 = unpack4_e2m1_prmt2(raw0);
        const uint32_t w1 = unpack4_e2m1_prmt2(raw1);
        const uint32_t w2 = unpack4_e2m1_prmt2(raw2);
        const uint32_t w3 = unpack4_e2m1_prmt2(raw3);

        const int a_off = sub * 32 + tid_in_group * 4;
        const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(curA + group_id * kAStride + a_off);
        const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(curA + group_id * kAStride + a_off + 16);

        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
            "{%10, %10, %10, %10};"
            : "=f"(p0), "=f"(p1), "=f"(p2), "=f"(p3)
            : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(a0_0), "r"(a1_0), "f"(0.0f));
#else
        asm volatile("trap;");
#endif
        const int sh = sub * 8;
        const uint32_t ew0 = static_cast<uint32_t>((ws_w0 >> sh) & 0xFFu);
        const uint32_t ew1 = static_cast<uint32_t>((ws_w1 >> sh) & 0xFFu);
        const uint32_t ea0 = static_cast<uint32_t>((as_00 >> sh) & 0xFFu);
        const uint32_t ea1 = static_cast<uint32_t>((as_01 >> sh) & 0xFFu);

        if (__builtin_expect(fast0, 1)) {
          acc0_0 = scale_add_fast_rn(acc0_0, p0, ea0, ew0);
          acc0_1 = scale_add_fast_rn(acc0_1, p1, ea1, ew0);
          acc0_2 = scale_add_fast_rn(acc0_2, p2, ea0, ew1);
          acc0_3 = scale_add_fast_rn(acc0_3, p3, ea1, ew1);
        } else {
          float sw0 = ue8m0_to_fp32(uint8_t(ew0)), sw1 = ue8m0_to_fp32(uint8_t(ew1));
          float sa0 = ue8m0_to_fp32(uint8_t(ea0)), sa1 = ue8m0_to_fp32(uint8_t(ea1));
          acc0_0 = scale_add_rn(acc0_0, p0, sa0, sw0);
          acc0_1 = scale_add_rn(acc0_1, p1, sa1, sw0);
          acc0_2 = scale_add_rn(acc0_2, p2, sa0, sw1);
          acc0_3 = scale_add_rn(acc0_3, p3, sa1, sw1);
        }

        if (has_m2) {
          const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(curA + (8 + group_id) * kAStride + a_off);
          const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(curA + (8 + group_id) * kAStride + a_off + 16);
          float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
          asm(
              "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
              "{%10, %10, %10, %10};"
              : "=f"(q0), "=f"(q1), "=f"(q2), "=f"(q3)
              : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(a0_1), "r"(a1_1), "f"(0.0f));
#else
          asm volatile("trap;");
#endif
          const uint32_t eb0 = static_cast<uint32_t>((as_10 >> sh) & 0xFFu);
          const uint32_t eb1 = static_cast<uint32_t>((as_11 >> sh) & 0xFFu);
          if (__builtin_expect(fast1, 1)) {
            acc1_0 = scale_add_fast_rn(acc1_0, q0, eb0, ew0);
            acc1_1 = scale_add_fast_rn(acc1_1, q1, eb1, ew0);
            acc1_2 = scale_add_fast_rn(acc1_2, q2, eb0, ew1);
            acc1_3 = scale_add_fast_rn(acc1_3, q3, eb1, ew1);
          } else {
            float sw0 = ue8m0_to_fp32(uint8_t(ew0)), sw1 = ue8m0_to_fp32(uint8_t(ew1));
            float sb0 = ue8m0_to_fp32(uint8_t(eb0)), sb1 = ue8m0_to_fp32(uint8_t(eb1));
            acc1_0 = scale_add_rn(acc1_0, q0, sb0, sw0);
            acc1_1 = scale_add_rn(acc1_1, q1, sb1, sw0);
            acc1_2 = scale_add_rn(acc1_2, q2, sb0, sw1);
            acc1_3 = scale_add_rn(acc1_3, q3, sb1, sw1);
          }
        }
      }
    }
    if (chunk + 1 < k_chunks) __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n");

  const int c0 = n_tile + wr0;
  const int c1 = n_tile + wr1;
  if (t0_0 < m_valid) {
    if (c0 < N) out[int64_t(m_base + t0_0) * N + c0] = __float2bfloat16(acc0_0);
    if (c1 < N) out[int64_t(m_base + t0_0) * N + c1] = __float2bfloat16(acc0_2);
  }
  if (t1_0 < m_valid) {
    if (c0 < N) out[int64_t(m_base + t1_0) * N + c0] = __float2bfloat16(acc0_1);
    if (c1 < N) out[int64_t(m_base + t1_0) * N + c1] = __float2bfloat16(acc0_3);
  }
  if (has_m2) {
    const int t0_1 = 8 + t0_0;
    const int t1_1 = 8 + t1_0;
    if (t0_1 < m_valid) {
      if (c0 < N) out[int64_t(m_base + t0_1) * N + c0] = __float2bfloat16(acc1_0);
      if (c1 < N) out[int64_t(m_base + t0_1) * N + c1] = __float2bfloat16(acc1_2);
    }
    if (t1_1 < m_valid) {
      if (c0 < N) out[int64_t(m_base + t1_1) * N + c0] = __float2bfloat16(acc1_1);
      if (c1 < N) out[int64_t(m_base + t1_1) * N + c1] = __float2bfloat16(acc1_3);
    }
  }
}

__device__ __forceinline__ void fma2_exact_rn_moe(
    float& acc0, float& acc1, float p0, float p1, float s0, float s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm("{\n"
      ".reg .b64 x, s, c;\n"
      "mov.b64 x, {%2, %3};\n"
      "mov.b64 s, {%4, %5};\n"
      "mov.b64 c, {%0, %1};\n"
      "fma.rn.f32x2 c, x, s, c;\n"
      "mov.b64 {%0, %1}, c;\n"
      "}"
      : "+f"(acc0), "+f"(acc1)
      : "f"(p0), "f"(p1), "f"(s0), "f"(s1));
#else
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(acc0) : "f"(p0), "f"(s0), "f"(acc0));
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(acc1) : "f"(p1), "f"(s1), "f"(acc1));
#endif
}

// v7: Track A4 2-N-tile (BN=128, 4 warps = 128T, BK=256) transposed W(16) x A(8) kernel.
//     - Each warp computes 2 independent 16-row weight tiles (32 rows/warp), halving sA loads
//       and hiding MMA latency across 2 back-to-back mma.sync.m16n8k32 instructions.
//     - kBM=8 (LB=4, ~120 regs, 0 spills): dedicated ultra-fast decode path for bs=8..32.
//     - kBM=16 (LB=3, ~138 regs, 0 spills): clean unroll-8 fast paths for both m<=8 and 9<=m<=16.
//     - Exact power-of-2 exponent-add + fma.rn.f32 / fma.rn.f32x2 when 73 <= ea,ew <= 179,
//       with exact scale_add_rn fallback -> STRICT 0-BIT-DIFF vs v3/v5 across SM90 & SM100!
template <int kBM, int LB>
__global__ void __launch_bounds__(128, LB) block32_mxfp4_grouped_mm_v7_kernel(
    const uint8_t* __restrict__ a,
    const uint8_t* __restrict__ a_scale,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_local,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int num_m_tiles) {
  constexpr int kStages = 2;
  constexpr int kBN = 128;
  constexpr int kAStride = 256 + 16;  // 272B
  constexpr int kBStride = 128 + 16;  // 144B

  const int n_tile = blockIdx.x * kBN;
  if (n_tile >= N) return;
  const int m_tile_idx = blockIdx.y;
  if (m_tile_idx >= num_m_tiles) return;

  const int e = tile_expert[m_tile_idx];
  if (e < 0) return;
  const int m_start = expert_offsets[e];
  const int m_end = expert_offsets[e + 1];
  const int m_base = m_start + tile_m_local[m_tile_idx];
  const int m_valid = min(kBM, m_end - m_base);
  if (m_valid <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;
  const bool has_m2 = (kBM > 8) && (m_valid > 8);

  const int k_blocks = K >> 5;
  const int k_chunks = K >> 8;
  const int k_half = K >> 1;

  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sB = sA + kStages * kBM * kAStride;
  uint8_t* sAS = sB + kStages * kBN * kBStride;
  uint8_t* sWS = sAS + kStages * kBM * 8;

  const uint8_t* w_e = w + int64_t(e) * N * k_half;
  const uint8_t* ws_e = w_scale + int64_t(e) * N * k_blocks;

  float accA0 = 0.f, accA1 = 0.f, accA2 = 0.f, accA3 = 0.f;
  float accB0 = 0.f, accB1 = 0.f, accB2 = 0.f, accB3 = 0.f;
  float bccA0 = 0.f, bccA1 = 0.f, bccA2 = 0.f, bccA3 = 0.f;
  float bccB0 = 0.f, bccB1 = 0.f, bccB2 = 0.f, bccB3 = 0.f;

  auto issue_stage = [&](int stage, int chunk) {
    {
      const int c16 = (tid & 7) << 4;
      const int r_base = tid >> 3;
      #pragma unroll
      for (int it = 0; it < 8; ++it) {
        int r = r_base + it * 16;
        bool ok = (n_tile + r < N);
        const uint8_t* src = ok ? (w_e + int64_t(n_tile + r) * k_half + chunk * 128 + c16) : w_e;
        cp_async16_z(sB + (stage * kBN + r) * kBStride + c16, src, ok);
      }
    }
    {
      const int c16 = (tid & 15) << 4;
      const int r_base = tid >> 4;
      {
        int r = r_base;
        bool ok = (r < m_valid);
        const uint8_t* src = ok ? (a + int64_t(m_base + r) * K + chunk * 256 + c16) : a;
        cp_async16_z(sA + (stage * kBM + r) * kAStride + c16, src, ok);
      }
      if constexpr (kBM > 8) {
        if (has_m2) {
          int r = r_base + 8;
          bool ok = (r < m_valid);
          const uint8_t* src = ok ? (a + int64_t(m_base + r) * K + chunk * 256 + c16) : a;
          cp_async16_z(sA + (stage * kBM + r) * kAStride + c16, src, ok);
        }
      }
    }
    {
      bool ok_w = (n_tile + tid < N);
      const uint8_t* src_w = ok_w ? (ws_e + int64_t(n_tile + tid) * k_blocks + chunk * 8) : ws_e;
      cp_async8_z(sWS + (stage * kBN + tid) * 8, src_w, ok_w);
    }
    if (tid < kBM) {
      bool ok_a = (tid < m_valid);
      const uint8_t* src_a = ok_a ? (a_scale + int64_t(m_base + tid) * k_blocks + chunk * 8) : a_scale;
      cp_async8_z(sAS + (stage * kBM + tid) * 8, src_a, ok_a);
    }
    asm volatile("cp.async.commit_group;\n");
  };

  if (k_chunks > 0) issue_stage(0, 0);

  const int wr0 = warp * 32 + group_id;
  const int wr1 = wr0 + 8;
  const int wr2 = wr0 + 16;
  const int wr3 = wr0 + 24;
  const int t0_0 = tid_in_group * 2;
  const int t1_0 = t0_0 + 1;

  for (int chunk = 0; chunk < k_chunks; ++chunk) {
    if (chunk + 1 < k_chunks) issue_stage((chunk + 1) & 1, chunk + 1);
    else asm volatile("cp.async.commit_group;\n");
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();

    const int cur = chunk & 1;
    const uint8_t* curA = sA + cur * kBM * kAStride;
    const uint8_t* curB = sB + cur * kBN * kBStride;
    const uint8_t* curAS = sAS + cur * kBM * 8;
    const uint8_t* curWS = sWS + cur * kBN * 8;

    const uint64_t ws0 = *reinterpret_cast<const uint64_t*>(curWS + wr0 * 8);
    const uint64_t ws1 = *reinterpret_cast<const uint64_t*>(curWS + wr1 * 8);
    const uint64_t ws2 = *reinterpret_cast<const uint64_t*>(curWS + wr2 * 8);
    const uint64_t ws3 = *reinterpret_cast<const uint64_t*>(curWS + wr3 * 8);
    const uint64_t as0 = *reinterpret_cast<const uint64_t*>(curAS + t0_0 * 8);
    const uint64_t as1 = *reinterpret_cast<const uint64_t*>(curAS + t1_0 * 8);
    uint64_t bs0 = 0, bs1 = 0;
    if constexpr (kBM > 8) {
      if (has_m2) {
        bs0 = *reinterpret_cast<const uint64_t*>(curAS + (8 + t0_0) * 8);
        bs1 = *reinterpret_cast<const uint64_t*>(curAS + (8 + t1_0) * 8);
      }
    }

    const bool w_safe =
        ((n_tile + wr0 >= N) || u64_scales_safe(ws0)) &&
        ((n_tile + wr1 >= N) || u64_scales_safe(ws1)) &&
        ((n_tile + wr2 >= N) || u64_scales_safe(ws2)) &&
        ((n_tile + wr3 >= N) || u64_scales_safe(ws3));
    const bool a0_safe =
        ((t0_0 >= m_valid) || u64_scales_safe(as0)) &&
        ((t1_0 >= m_valid) || u64_scales_safe(as1));
    const bool fast0 = __all_sync(0xFFFFFFFFu, w_safe && a0_safe);
    bool fast1 = fast0;
    if constexpr (kBM > 8) {
      const bool a1_safe = !has_m2 || (
          ((8 + t0_0 >= m_valid) || u64_scales_safe(bs0)) &&
          ((8 + t1_0 >= m_valid) || u64_scales_safe(bs1)));
      fast1 = __all_sync(0xFFFFFFFFu, fast0 && a1_safe);
    }

    if (__builtin_expect(!has_m2 && fast0, 1)) {
      #pragma unroll 8
      for (int sub = 0; sub < 8; ++sub) {
        const int ao = sub * 32 + tid_in_group * 4;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(curA + group_id * kAStride + ao);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(curA + group_id * kAStride + ao + 16);
        const int bo = sub * 16 + tid_in_group * 2;
        const uint32_t wA0 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr0 * kBStride + bo));
        const uint32_t wA1 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr1 * kBStride + bo));
        const uint32_t wA2 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr0 * kBStride + bo + 8));
        const uint32_t wA3 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr1 * kBStride + bo + 8));
        const uint32_t wB0 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr2 * kBStride + bo));
        const uint32_t wB1 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr3 * kBStride + bo));
        const uint32_t wB2 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr2 * kBStride + bo + 8));
        const uint32_t wB3 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr3 * kBStride + bo + 8));
        float pA0, pA1, pA2, pA3, pB0, pB1, pB2, pB3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
            : "=f"(pA0), "=f"(pA1), "=f"(pA2), "=f"(pA3)
            : "r"(wA0), "r"(wA1), "r"(wA2), "r"(wA3), "r"(a0), "r"(a1), "f"(0.0f));
        asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
            : "=f"(pB0), "=f"(pB1), "=f"(pB2), "=f"(pB3)
            : "r"(wB0), "r"(wB1), "r"(wB2), "r"(wB3), "r"(a0), "r"(a1), "f"(0.0f));
#else
        asm volatile("trap;");
#endif
        const int sh = sub * 8;
        const uint32_t ea0 = static_cast<uint32_t>((as0 >> sh) & 0xFFu) << 23;
        const uint32_t ea1 = static_cast<uint32_t>((as1 >> sh) & 0xFFu) << 23;
        const uint32_t ew0 = (static_cast<uint32_t>((ws0 >> sh) & 0xFFu) - 127u) << 23;
        const uint32_t ew1 = (static_cast<uint32_t>((ws1 >> sh) & 0xFFu) - 127u) << 23;
        const uint32_t ew2 = (static_cast<uint32_t>((ws2 >> sh) & 0xFFu) - 127u) << 23;
        const uint32_t ew3 = (static_cast<uint32_t>((ws3 >> sh) & 0xFFu) - 127u) << 23;
        fma2_exact_rn_moe(accA0, accA1, pA0, pA1, __uint_as_float(ea0 + ew0), __uint_as_float(ea1 + ew0));
        fma2_exact_rn_moe(accA2, accA3, pA2, pA3, __uint_as_float(ea0 + ew1), __uint_as_float(ea1 + ew1));
        fma2_exact_rn_moe(accB0, accB1, pB0, pB1, __uint_as_float(ea0 + ew2), __uint_as_float(ea1 + ew2));
        fma2_exact_rn_moe(accB2, accB3, pB2, pB3, __uint_as_float(ea0 + ew3), __uint_as_float(ea1 + ew3));
      }
    } else if (__builtin_expect((kBM > 8) && has_m2 && fast1, 1)) {
      if constexpr (kBM > 8) {
        #pragma unroll 8
        for (int sub = 0; sub < 8; ++sub) {
          const int ao = sub * 32 + tid_in_group * 4;
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(curA + group_id * kAStride + ao);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(curA + group_id * kAStride + ao + 16);
          const int bo = sub * 16 + tid_in_group * 2;
          const uint32_t wA0 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr0 * kBStride + bo));
          const uint32_t wA1 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr1 * kBStride + bo));
          const uint32_t wA2 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr0 * kBStride + bo + 8));
          const uint32_t wA3 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr1 * kBStride + bo + 8));
          const uint32_t wB0 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr2 * kBStride + bo));
          const uint32_t wB1 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr3 * kBStride + bo));
          const uint32_t wB2 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr2 * kBStride + bo + 8));
          const uint32_t wB3 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr3 * kBStride + bo + 8));
          float pA0, pA1, pA2, pA3, pB0, pB1, pB2, pB3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
          asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
              : "=f"(pA0), "=f"(pA1), "=f"(pA2), "=f"(pA3)
              : "r"(wA0), "r"(wA1), "r"(wA2), "r"(wA3), "r"(a0), "r"(a1), "f"(0.0f));
          asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
              : "=f"(pB0), "=f"(pB1), "=f"(pB2), "=f"(pB3)
              : "r"(wB0), "r"(wB1), "r"(wB2), "r"(wB3), "r"(a0), "r"(a1), "f"(0.0f));
#else
          asm volatile("trap;");
#endif
          const int sh = sub * 8;
          const uint32_t ea0 = static_cast<uint32_t>((as0 >> sh) & 0xFFu) << 23;
          const uint32_t ea1 = static_cast<uint32_t>((as1 >> sh) & 0xFFu) << 23;
          const uint32_t ew0 = (static_cast<uint32_t>((ws0 >> sh) & 0xFFu) - 127u) << 23;
          const uint32_t ew1 = (static_cast<uint32_t>((ws1 >> sh) & 0xFFu) - 127u) << 23;
          const uint32_t ew2 = (static_cast<uint32_t>((ws2 >> sh) & 0xFFu) - 127u) << 23;
          const uint32_t ew3 = (static_cast<uint32_t>((ws3 >> sh) & 0xFFu) - 127u) << 23;
          fma2_exact_rn_moe(accA0, accA1, pA0, pA1, __uint_as_float(ea0 + ew0), __uint_as_float(ea1 + ew0));
          fma2_exact_rn_moe(accA2, accA3, pA2, pA3, __uint_as_float(ea0 + ew1), __uint_as_float(ea1 + ew1));
          fma2_exact_rn_moe(accB0, accB1, pB0, pB1, __uint_as_float(ea0 + ew2), __uint_as_float(ea1 + ew2));
          fma2_exact_rn_moe(accB2, accB3, pB2, pB3, __uint_as_float(ea0 + ew3), __uint_as_float(ea1 + ew3));

          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(curA + (8 + group_id) * kAStride + ao);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(curA + (8 + group_id) * kAStride + ao + 16);
          float qA0, qA1, qA2, qA3, qB0, qB1, qB2, qB3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
          asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
              : "=f"(qA0), "=f"(qA1), "=f"(qA2), "=f"(qA3)
              : "r"(wA0), "r"(wA1), "r"(wA2), "r"(wA3), "r"(b0), "r"(b1), "f"(0.0f));
          asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
              : "=f"(qB0), "=f"(qB1), "=f"(qB2), "=f"(qB3)
              : "r"(wB0), "r"(wB1), "r"(wB2), "r"(wB3), "r"(b0), "r"(b1), "f"(0.0f));
#else
          asm volatile("trap;");
#endif
          const uint32_t eb0 = static_cast<uint32_t>((bs0 >> sh) & 0xFFu) << 23;
          const uint32_t eb1 = static_cast<uint32_t>((bs1 >> sh) & 0xFFu) << 23;
          fma2_exact_rn_moe(bccA0, bccA1, qA0, qA1, __uint_as_float(eb0 + ew0), __uint_as_float(eb1 + ew0));
          fma2_exact_rn_moe(bccA2, bccA3, qA2, qA3, __uint_as_float(eb0 + ew1), __uint_as_float(eb1 + ew1));
          fma2_exact_rn_moe(bccB0, bccB1, qB0, qB1, __uint_as_float(eb0 + ew2), __uint_as_float(eb1 + ew2));
          fma2_exact_rn_moe(bccB2, bccB3, qB2, qB3, __uint_as_float(eb0 + ew3), __uint_as_float(eb1 + ew3));
        }
      }
    } else {
      // Exact fallback for rare extreme UE8M0 scales (<73 or >179, e.g. 0 / 255 NaN / subnormals)
      for (int sub = 0; sub < 8; ++sub) {
        const int ao = sub * 32 + tid_in_group * 4;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(curA + group_id * kAStride + ao);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(curA + group_id * kAStride + ao + 16);
        const int bo = sub * 16 + tid_in_group * 2;
        const uint32_t wA0 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr0 * kBStride + bo));
        const uint32_t wA1 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr1 * kBStride + bo));
        const uint32_t wA2 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr0 * kBStride + bo + 8));
        const uint32_t wA3 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr1 * kBStride + bo + 8));
        const uint32_t wB0 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr2 * kBStride + bo));
        const uint32_t wB1 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr3 * kBStride + bo));
        const uint32_t wB2 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr2 * kBStride + bo + 8));
        const uint32_t wB3 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curB + wr3 * kBStride + bo + 8));
        float pA0, pA1, pA2, pA3, pB0, pB1, pB2, pB3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
            : "=f"(pA0), "=f"(pA1), "=f"(pA2), "=f"(pA3)
            : "r"(wA0), "r"(wA1), "r"(wA2), "r"(wA3), "r"(a0), "r"(a1), "f"(0.0f));
        asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
            : "=f"(pB0), "=f"(pB1), "=f"(pB2), "=f"(pB3)
            : "r"(wB0), "r"(wB1), "r"(wB2), "r"(wB3), "r"(a0), "r"(a1), "f"(0.0f));
#else
        asm volatile("trap;");
#endif
        const int sh = sub * 8;
        const float sw0 = ue8m0_to_fp32(uint8_t((ws0 >> sh) & 0xFFu));
        const float sw1 = ue8m0_to_fp32(uint8_t((ws1 >> sh) & 0xFFu));
        const float sw2 = ue8m0_to_fp32(uint8_t((ws2 >> sh) & 0xFFu));
        const float sw3 = ue8m0_to_fp32(uint8_t((ws3 >> sh) & 0xFFu));
        const float sa0 = ue8m0_to_fp32(uint8_t((as0 >> sh) & 0xFFu));
        const float sa1 = ue8m0_to_fp32(uint8_t((as1 >> sh) & 0xFFu));
        accA0 = scale_add_rn(accA0, pA0, sa0, sw0);
        accA1 = scale_add_rn(accA1, pA1, sa1, sw0);
        accA2 = scale_add_rn(accA2, pA2, sa0, sw1);
        accA3 = scale_add_rn(accA3, pA3, sa1, sw1);
        accB0 = scale_add_rn(accB0, pB0, sa0, sw2);
        accB1 = scale_add_rn(accB1, pB1, sa1, sw2);
        accB2 = scale_add_rn(accB2, pB2, sa0, sw3);
        accB3 = scale_add_rn(accB3, pB3, sa1, sw3);
        if constexpr (kBM > 8) {
          if (has_m2) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(curA + (8 + group_id) * kAStride + ao);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(curA + (8 + group_id) * kAStride + ao + 16);
            float qA0, qA1, qA2, qA3, qB0, qB1, qB2, qB3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                : "=f"(qA0), "=f"(qA1), "=f"(qA2), "=f"(qA3)
                : "r"(wA0), "r"(wA1), "r"(wA2), "r"(wA3), "r"(b0), "r"(b1), "f"(0.0f));
            asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                : "=f"(qB0), "=f"(qB1), "=f"(qB2), "=f"(qB3)
                : "r"(wB0), "r"(wB1), "r"(wB2), "r"(wB3), "r"(b0), "r"(b1), "f"(0.0f));
#else
            asm volatile("trap;");
#endif
            const float sb0 = ue8m0_to_fp32(uint8_t((bs0 >> sh) & 0xFFu));
            const float sb1 = ue8m0_to_fp32(uint8_t((bs1 >> sh) & 0xFFu));
            bccA0 = scale_add_rn(bccA0, qA0, sb0, sw0);
            bccA1 = scale_add_rn(bccA1, qA1, sb1, sw0);
            bccA2 = scale_add_rn(bccA2, qA2, sb0, sw1);
            bccA3 = scale_add_rn(bccA3, qA3, sb1, sw1);
            bccB0 = scale_add_rn(bccB0, qB0, sb0, sw2);
            bccB1 = scale_add_rn(bccB1, qB1, sb1, sw2);
            bccB2 = scale_add_rn(bccB2, qB2, sb0, sw3);
            bccB3 = scale_add_rn(bccB3, qB3, sb1, sw3);
          }
        }
      }
    }
    if (chunk + 1 < k_chunks) __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n");

  const int c0 = n_tile + wr0;
  const int c1 = n_tile + wr1;
  const int c2 = n_tile + wr2;
  const int c3 = n_tile + wr3;
  if (t0_0 < m_valid) {
    if (c0 < N) out[int64_t(m_base + t0_0) * N + c0] = __float2bfloat16(accA0);
    if (c1 < N) out[int64_t(m_base + t0_0) * N + c1] = __float2bfloat16(accA2);
    if (c2 < N) out[int64_t(m_base + t0_0) * N + c2] = __float2bfloat16(accB0);
    if (c3 < N) out[int64_t(m_base + t0_0) * N + c3] = __float2bfloat16(accB2);
  }
  if (t1_0 < m_valid) {
    if (c0 < N) out[int64_t(m_base + t1_0) * N + c0] = __float2bfloat16(accA1);
    if (c1 < N) out[int64_t(m_base + t1_0) * N + c1] = __float2bfloat16(accA3);
    if (c2 < N) out[int64_t(m_base + t1_0) * N + c2] = __float2bfloat16(accB1);
    if (c3 < N) out[int64_t(m_base + t1_0) * N + c3] = __float2bfloat16(accB3);
  }
  if constexpr (kBM > 8) {
    if (has_m2) {
      const int t0_1 = 8 + t0_0;
      const int t1_1 = 8 + t1_0;
      if (t0_1 < m_valid) {
        if (c0 < N) out[int64_t(m_base + t0_1) * N + c0] = __float2bfloat16(bccA0);
        if (c1 < N) out[int64_t(m_base + t0_1) * N + c1] = __float2bfloat16(bccA2);
        if (c2 < N) out[int64_t(m_base + t0_1) * N + c2] = __float2bfloat16(bccB0);
        if (c3 < N) out[int64_t(m_base + t0_1) * N + c3] = __float2bfloat16(bccB2);
      }
      if (t1_1 < m_valid) {
        if (c0 < N) out[int64_t(m_base + t1_1) * N + c0] = __float2bfloat16(bccA1);
        if (c1 < N) out[int64_t(m_base + t1_1) * N + c1] = __float2bfloat16(bccA3);
        if (c2 < N) out[int64_t(m_base + t1_1) * N + c2] = __float2bfloat16(bccB1);
        if (c3 < N) out[int64_t(m_base + t1_1) * N + c3] = __float2bfloat16(bccB3);
      }
    }
  }
}

// ============================================================================
// Track A4 SM100 Hardware TMA (16U4_ALIGN16B) + 5th-Gen tcgen05 E2M1xE4M3 MoE (v8)
// Strictly 0-bit-diff vs Hopper SM90 v3/v7 and exact FP64 across all finite & extreme scales!
// ============================================================================
__device__ __forceinline__ bool u32_scales_safe_swar(uint32_t w) {
  uint32_t lo7 = w & 0x7F7F7F7Fu;
  uint32_t lo_bad = (~(lo7 + 0x37373737u)) & (~w) & 0x80808080u;
  uint32_t hi_bad = (lo7 + 0x4C4C4C4Cu) & w & 0x80808080u;
  return ((lo_bad | hi_bad) == 0u);
}

__device__ __forceinline__ bool tc_elect_one_sync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t pred = 0;
  asm volatile("{\n\t.reg .pred p;\n\telect.sync _|p, 0xFFFFFFFF;\n\tselp.b32 %0, 1, 0, p;\n\t}\n"
               : "=r"(pred));
  return pred != 0;
#else
  return false;
#endif
}

__device__ __forceinline__ uint64_t tc_make_sw128(uint32_t a) {
  return uint64_t((a >> 4) & 0x3FFFu) | (uint64_t(1u)<<16) | (uint64_t(64u)<<32) | (uint64_t(1u)<<46) | (uint64_t(2u)<<61);
}

__device__ __forceinline__ uint64_t tc_make_inter(uint32_t a) {
  return uint64_t((a >> 4) & 0x3FFFu) | (uint64_t(8u)<<16) | (uint64_t(16u)<<32) | (uint64_t(1u)<<46);
}

__device__ __forceinline__ void tc_mma_f8f4(uint32_t tc, uint64_t da, uint64_t db, uint32_t id) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint32_t z = 0u;
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%4,0;\n\ttcgen05.mma.cta_group::1.kind::f8f6f4 [%0],%1,%2,%3,{%4,%4,%4,%4},p;\n\t}\n"
               :: "r"(tc), "l"(da), "l"(db), "r"(id), "r"(z));
#endif
}

__device__ __forceinline__ void tc_mbar_wait(uint32_t addr, uint32_t ph) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n\t.reg .pred p;\n\tLTC8_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1;\n\t@!p bra LTC8_%=;\n\t}\n"
               :: "r"(addr), "r"(ph) : "memory");
#endif
}

__device__ __forceinline__ void cp_async16_ca_z(void* smem_ptr, const void* gmem_ptr, bool pred) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(pred ? 16 : 0));
}

__device__ __forceinline__ void cp_async8_ca_z(void* smem_ptr, const void* gmem_ptr, bool pred) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(pred ? 8 : 0));
}

__device__ __forceinline__ void tc_tmem_ld_x32(uint32_t addr, float out[32]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint32_t r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15;
  uint32_t r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31;
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
      : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3),"=r"(r4),"=r"(r5),"=r"(r6),"=r"(r7),
        "=r"(r8),"=r"(r9),"=r"(r10),"=r"(r11),"=r"(r12),"=r"(r13),"=r"(r14),"=r"(r15),
        "=r"(r16),"=r"(r17),"=r"(r18),"=r"(r19),"=r"(r20),"=r"(r21),"=r"(r22),"=r"(r23),
        "=r"(r24),"=r"(r25),"=r"(r26),"=r"(r27),"=r"(r28),"=r"(r29),"=r"(r30),"=r"(r31)
      : "r"(addr));
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
  out[0]=__uint_as_float(r0); out[1]=__uint_as_float(r1); out[2]=__uint_as_float(r2); out[3]=__uint_as_float(r3);
  out[4]=__uint_as_float(r4); out[5]=__uint_as_float(r5); out[6]=__uint_as_float(r6); out[7]=__uint_as_float(r7);
  out[8]=__uint_as_float(r8); out[9]=__uint_as_float(r9); out[10]=__uint_as_float(r10); out[11]=__uint_as_float(r11);
  out[12]=__uint_as_float(r12); out[13]=__uint_as_float(r13); out[14]=__uint_as_float(r14); out[15]=__uint_as_float(r15);
  out[16]=__uint_as_float(r16); out[17]=__uint_as_float(r17); out[18]=__uint_as_float(r18); out[19]=__uint_as_float(r19);
  out[20]=__uint_as_float(r20); out[21]=__uint_as_float(r21); out[22]=__uint_as_float(r22); out[23]=__uint_as_float(r23);
  out[24]=__uint_as_float(r24); out[25]=__uint_as_float(r25); out[26]=__uint_as_float(r26); out[27]=__uint_as_float(r27);
  out[28]=__uint_as_float(r28); out[29]=__uint_as_float(r29); out[30]=__uint_as_float(r30); out[31]=__uint_as_float(r31);
#endif
}

__device__ __forceinline__ void tc_tmem_ld_x8_nowait(uint32_t addr, uint32_t& r0, uint32_t& r1,
    uint32_t& r2, uint32_t& r3, uint32_t& r4, uint32_t& r5, uint32_t& r6, uint32_t& r7) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
               : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3),"=r"(r4),"=r"(r5),"=r"(r6),"=r"(r7) : "r"(addr));
#endif
}

__device__ __forceinline__ void tc_fma4_preshifted(
    float& a0, float& a1, float& a2, float& a3,
    float p0, float p1, float p2, float p3,
    uint4 ea, uint32_t ew) {
  fma2_exact_rn_moe(a0, a1, p0, p1, __uint_as_float(ea.x + ew), __uint_as_float(ea.y + ew));
  fma2_exact_rn_moe(a2, a3, p2, p3, __uint_as_float(ea.z + ew), __uint_as_float(ea.w + ew));
}

template <int kBM, int LB, bool kSuper32>
__global__ void __launch_bounds__(128, LB) block32_mxfp4_tcgen05_tma_v8_kernel(
    const __grid_constant__ CUtensorMap tmap_w,
    const uint8_t* __restrict__ a,
    const uint8_t* __restrict__ a_scale,
    const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_local,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int num_m_tiles, int num_n_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  static_assert(kBM == 8 || kBM == 16);
  constexpr int kBN = 128;
  constexpr int kSub = 4;
  constexpr int kStages = 3;
  constexpr int kWStageBytes = 16384;
  constexpr int kAStageBytes = kSub * (kBM * 32);
  constexpr int kTMEMColsPerBank = kSub * kBM;
  constexpr int kTotalTMEMCols = 2 * kTMEMColsPerBank;
  constexpr int kScaleBytes = kSuper32 ? 32 : 16;
  constexpr int kScaleChunks = kSuper32 ? 8 : 4;
  constexpr uint32_t kIDesc = (1u<<4) | (5u<<7) | (uint32_t(kBM >> 3) << 17) | (8u << 24);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int k_blocks = K >> 5;
  const int k_chunks = K >> 7;
  if (k_chunks <= 0) return;

  extern __shared__ __align__(256) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sA = sW + kStages * kWStageBytes;
  uint8_t* sWS = sA + kStages * kAStageBytes;
  uint32_t* sAS_sh = reinterpret_cast<uint32_t*>(sWS + 2 * kBN * kScaleBytes);
  uint8_t* sAS_raw = reinterpret_cast<uint8_t*>(sAS_sh + 2 * kScaleBytes * kBM);
  uint32_t* sAS_safe = reinterpret_cast<uint32_t*>(sAS_raw + 2 * 16 * kScaleBytes);
  uint64_t* tma_mbar = reinterpret_cast<uint64_t*>(sAS_safe + 4);
  uint64_t* mma_mbar = tma_mbar + kStages;
  uint32_t* smem_tmem = reinterpret_cast<uint32_t*>(mma_mbar + 2);

  const uint32_t tma0 = static_cast<uint32_t>(__cvta_generic_to_shared(&tma_mbar[0]));
  const uint32_t mma0 = static_cast<uint32_t>(__cvta_generic_to_shared(&mma_mbar[0]));
  const uint32_t sW0  = static_cast<uint32_t>(__cvta_generic_to_shared(sW));
  const uint32_t sA0  = static_cast<uint32_t>(__cvta_generic_to_shared(sA));

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < kStages; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(tma0 + s * 8));
    }
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mma0));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mma0 + 8));
  }
  if (warp == 0) {
    uint32_t dp = static_cast<uint32_t>(__cvta_generic_to_shared(smem_tmem));
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
                 :: "r"(dp), "r"(kTotalTMEMCols));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n");
  }
  __syncthreads();

  const uint32_t tmem_base = *smem_tmem;
  const uint32_t tmem_row = tmem_base + (uint32_t(warp * 32) << 16);

  const int c16 = tid & 7;
  const int a_sub = c16 >> 1;
  const int kh = c16 & 1;
  const int ar = tid >> 3;
  const int ag = ar >> 3;
  const int arr = ar & 7;

  uint32_t tma_ph_mask = 0u, mma_ph_mask = 0u;
  const int total_tiles = num_n_tiles * num_m_tiles;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    const int m_tile_idx = tile_id / num_n_tiles;
    const int n_tile = (tile_id - m_tile_idx * num_n_tiles) * kBN;
    const int e = tile_expert[m_tile_idx];
    if (e < 0) continue;
    const int m_base = expert_offsets[e] + tile_m_local[m_tile_idx];
    const int m_valid = min(kBM, expert_offsets[e + 1] - m_base);
    if (m_valid <= 0) continue;

    const bool has_m2 = (kBM == 16) && (m_valid > 8);
    const bool row_in_bounds = (n_tile + tid < N);
    const uint8_t* ws_e = w_scale + int64_t(e) * N * k_blocks;

    auto issue_scales_super = [&](int sbuf, int super_idx) {
      const int b_off = super_idx * kScaleBytes;
      if constexpr (kSuper32) {
        const int half = tid & 1;
        const int r0 = tid >> 1;
        const int r1 = r0 + 64;
        const bool ok0 = (n_tile + r0 < N);
        const bool ok1 = (n_tile + r1 < N);
        cp_async16_ca_z(sWS + (sbuf * kBN + r0) * 32 + half * 16,
                        ok0 ? (ws_e + int64_t(n_tile + r0) * k_blocks + b_off + half * 16) : ws_e, ok0);
        cp_async16_ca_z(sWS + (sbuf * kBN + r1) * 32 + half * 16,
                        ok1 ? (ws_e + int64_t(n_tile + r1) * k_blocks + b_off + half * 16) : ws_e, ok1);
        if (warp == 0) {
          const int ma = tid >> 1;
          const int ah = tid & 1;
          uint4 v = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
          if (ma < m_valid) {
            v = __ldg(reinterpret_cast<const uint4*>(a_scale + int64_t(m_base + ma) * k_blocks + b_off + ah * 16));
          }
          *reinterpret_cast<uint4*>(sAS_raw + (sbuf * 16 + ma) * 32 + ah * 16) = v;
          bool lane_safe = u32_scales_safe_swar(v.x) && u32_scales_safe_swar(v.y) && u32_scales_safe_swar(v.z) && u32_scales_safe_swar(v.w);
          uint32_t all_ok = __all_sync(0xFFFFFFFFu, lane_safe) ? 1u : 0u;
          if (tid == 0) sAS_safe[sbuf] = all_ok;
          if (ma < kBM) {
            uint32_t* dst = sAS_sh + sbuf * (32 * kBM) + ma;
            const int bk0 = ah * 16;
            uint32_t words[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int w_i = 0; w_i < 4; ++w_i) {
              uint32_t wd = words[w_i];
              dst[(bk0 + w_i * 4 + 0) * kBM] = (wd & 0xFFu) << 23;
              dst[(bk0 + w_i * 4 + 1) * kBM] = ((wd >> 8) & 0xFFu) << 23;
              dst[(bk0 + w_i * 4 + 2) * kBM] = ((wd >> 16) & 0xFFu) << 23;
              dst[(bk0 + w_i * 4 + 3) * kBM] = ((wd >> 24) & 0xFFu) << 23;
            }
          }
        }
      } else {
        const bool has_hi8 = (b_off + 8 < k_blocks);
        const int half = tid & 1;
        const int r0 = tid >> 1;
        const int r1 = r0 + 64;
        const bool ok0 = (n_tile + r0 < N) && (half == 0 || has_hi8);
        const bool ok1 = (n_tile + r1 < N) && (half == 0 || has_hi8);
        cp_async8_ca_z(sWS + (sbuf * kBN + r0) * 16 + half * 8,
                       ok0 ? (ws_e + int64_t(n_tile + r0) * k_blocks + b_off + half * 8) : ws_e, ok0);
        cp_async8_ca_z(sWS + (sbuf * kBN + r1) * 16 + half * 8,
                       ok1 ? (ws_e + int64_t(n_tile + r1) * k_blocks + b_off + half * 8) : ws_e, ok1);
        if (warp == 0) {
          const int ma = tid;
          uint4 v = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
          if (ma < m_valid) {
            uint2 lo = __ldg(reinterpret_cast<const uint2*>(a_scale + int64_t(m_base + ma) * k_blocks + b_off));
            uint2 hi = has_hi8
                ? __ldg(reinterpret_cast<const uint2*>(a_scale + int64_t(m_base + ma) * k_blocks + b_off + 8))
                : make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
            v = make_uint4(lo.x, lo.y, hi.x, hi.y);
          }
          if (ma < 16) *reinterpret_cast<uint4*>(sAS_raw + (sbuf * 16 + ma) * 16) = v;
          bool lane_safe = u32_scales_safe_swar(v.x) && u32_scales_safe_swar(v.y) && u32_scales_safe_swar(v.z) && u32_scales_safe_swar(v.w);
          uint32_t all_ok = __all_sync(0xFFFFFFFFu, lane_safe) ? 1u : 0u;
          if (tid == 0) sAS_safe[sbuf] = all_ok;
          if (ma < kBM) {
            uint32_t* dst = sAS_sh + sbuf * (16 * kBM) + ma;
            uint32_t words[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int w_i = 0; w_i < 4; ++w_i) {
              uint32_t wd = words[w_i];
              dst[(w_i * 4 + 0) * kBM] = (wd & 0xFFu) << 23;
              dst[(w_i * 4 + 1) * kBM] = ((wd >> 8) & 0xFFu) << 23;
              dst[(w_i * 4 + 2) * kBM] = ((wd >> 16) & 0xFFu) << 23;
              dst[(w_i * 4 + 3) * kBM] = ((wd >> 24) & 0xFFu) << 23;
            }
          }
        }
      }
    };

    auto issue_chunk = [&](int s, int ch, bool with_scales, int sbuf, int super_idx) {
      if (tid == 0) {
        uint32_t ma = tma0 + s * 8;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 8192;\n" :: "r"(ma) : "memory");
        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%3,%4,%5}], [%2];\n"
                     :: "r"(sW0 + s * kWStageBytes), "l"(&tmap_w), "r"(ma),
                        "r"(ch * 128), "r"(n_tile), "r"(e) : "memory");
      }
      if (ar < kBM) {
        bool ok_a = (ar < m_valid);
        const uint8_t* src_a = ok_a ? (a + int64_t(m_base + ar) * K + ch * 128 + c16 * 16) : a;
        cp_async16_z(sA + s * kAStageBytes + a_sub * (kBM * 32) + ag * 256 + kh * 128 + arr * 16, src_a, ok_a);
      }
      if (with_scales) issue_scales_super(sbuf, super_idx);
      asm volatile("cp.async.commit_group;\n");
    };

    auto wait_tma = [&](int s) {
      uint32_t ph = (tma_ph_mask >> s) & 1u;
      tc_mbar_wait(tma0 + s * 8, ph);
      tma_ph_mask ^= (1u << s);
    };

    auto issue_mma_4 = [&](int s, int bank) {
      if (warp == 0 && tc_elect_one_sync()) {
        const uint32_t bank_col = bank * kTMEMColsPerBank;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          tc_mma_f8f4(tmem_base + bank_col + b * kBM,
                      tc_make_sw128(sW0 + s * kWStageBytes + b * 32),
                      tc_make_inter(sA0 + s * kAStageBytes + b * (kBM * 32)),
                      kIDesc);
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                     :: "r"(mma0 + bank * 8) : "memory");
      }
    };

    __syncthreads();
    issue_chunk(0, 0, true, 0, 0);
    if (k_chunks > 1) issue_chunk(1, 1, false, 0, 0);
    else asm volatile("cp.async.commit_group;\n");

    wait_tma(0);
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();
    issue_mma_4(0, 0);

    float acc[kBM];
    #pragma unroll
    for (int m = 0; m < kBM; ++m) acc[m] = 0.0f;

    int cur_s = 0, nxt_s = 1, pref_s = 2;
    for (int ch = 0; ch < k_chunks; ++ch) {
      const int cur_b = ch & 1;
      const int nxt_b = cur_b ^ 1;

      if (ch + 2 < k_chunks) {
        const bool load_next_sc = (((ch + 2) & (kScaleChunks - 1)) == 0);
        const int next_super = (ch + 2) / kScaleChunks;
        issue_chunk(pref_s, ch + 2, load_next_sc, next_super & 1, next_super);
      } else {
        asm volatile("cp.async.commit_group;\n");
      }

      if (ch + 1 < k_chunks) {
        wait_tma(nxt_s);
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();
        issue_mma_4(nxt_s, nxt_b);
      }

      tc_mbar_wait(mma0 + cur_b * 8, (mma_ph_mask >> cur_b) & 1u);
      mma_ph_mask ^= (1u << cur_b);
      asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

      const int cur_super = ch / kScaleChunks;
      const int sbuf = cur_super & 1;
      const int sc_off = (ch & (kScaleChunks - 1)) * 4;
      const uint32_t ws_w = row_in_bounds
          ? *reinterpret_cast<const uint32_t*>(sWS + (sbuf * kBN + tid) * kScaleBytes + sc_off)
          : 0x7F7F7F7Fu;
      const bool lane_safe = (sAS_safe[sbuf] != 0u) && ((!row_in_bounds) || u32_scales_safe_swar(ws_w));
      const bool all_safe = __all_sync(0xFFFFFFFFu, lane_safe);
      const uint32_t* as_sh_base = sAS_sh + (sbuf * kScaleBytes + sc_off) * kBM;

      const uint32_t bank_addr = tmem_row + cur_b * kTMEMColsPerBank;
      if constexpr (kBM == 8) {
        float p[32];
        tc_tmem_ld_x32(bank_addr, p);
        if (__builtin_expect(all_safe, 1)) {
          #pragma unroll
          for (int b = 0; b < 4; ++b) {
            const uint32_t ew = (((ws_w >> (b * 8)) & 0xFFu) - 127u) << 23;
            const uint4 ea0 = *reinterpret_cast<const uint4*>(as_sh_base + b * 8 + 0);
            const uint4 ea1 = *reinterpret_cast<const uint4*>(as_sh_base + b * 8 + 4);
            tc_fma4_preshifted(acc[0], acc[1], acc[2], acc[3], p[b*8+0], p[b*8+1], p[b*8+2], p[b*8+3], ea0, ew);
            tc_fma4_preshifted(acc[4], acc[5], acc[6], acc[7], p[b*8+4], p[b*8+5], p[b*8+6], p[b*8+7], ea1, ew);
          }
        } else {
          const uint8_t* raw_base = sAS_raw + sbuf * 16 * kScaleBytes + sc_off;
          for (int b = 0; b < 4; ++b) {
            const float sw = ue8m0_to_fp32(uint8_t((ws_w >> (b * 8)) & 0xFFu));
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
              acc[m] = scale_add_rn(acc[m], p[b * 8 + m], ue8m0_to_fp32(raw_base[m * kScaleBytes + b]), sw);
            }
          }
        }
      } else {
        if (__builtin_expect(!has_m2 && all_safe, 1)) {
          uint32_t a0,a1,a2,a3,a4,a5,a6,a7, b0,b1,b2,b3,b4,b5,b6,b7;
          uint32_t c0,c1,c2,c3,c4,c5,c6,c7, d0,d1,d2,d3,d4,d5,d6,d7;
          tc_tmem_ld_x8_nowait(bank_addr + 0,  a0,a1,a2,a3,a4,a5,a6,a7);
          tc_tmem_ld_x8_nowait(bank_addr + 16, b0,b1,b2,b3,b4,b5,b6,b7);
          tc_tmem_ld_x8_nowait(bank_addr + 32, c0,c1,c2,c3,c4,c5,c6,c7);
          tc_tmem_ld_x8_nowait(bank_addr + 48, d0,d1,d2,d3,d4,d5,d6,d7);
          asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
          auto do_blk8 = [&](int b, uint32_t p0,uint32_t p1,uint32_t p2,uint32_t p3,
                             uint32_t p4,uint32_t p5,uint32_t p6,uint32_t p7) {
            const uint32_t ew = (((ws_w >> (b * 8)) & 0xFFu) - 127u) << 23;
            const uint4 ea0 = *reinterpret_cast<const uint4*>(as_sh_base + b * 16 + 0);
            const uint4 ea1 = *reinterpret_cast<const uint4*>(as_sh_base + b * 16 + 4);
            tc_fma4_preshifted(acc[0], acc[1], acc[2], acc[3], __uint_as_float(p0), __uint_as_float(p1), __uint_as_float(p2), __uint_as_float(p3), ea0, ew);
            tc_fma4_preshifted(acc[4], acc[5], acc[6], acc[7], __uint_as_float(p4), __uint_as_float(p5), __uint_as_float(p6), __uint_as_float(p7), ea1, ew);
          };
          do_blk8(0, a0,a1,a2,a3,a4,a5,a6,a7);
          do_blk8(1, b0,b1,b2,b3,b4,b5,b6,b7);
          do_blk8(2, c0,c1,c2,c3,c4,c5,c6,c7);
          do_blk8(3, d0,d1,d2,d3,d4,d5,d6,d7);
        } else if (__builtin_expect(all_safe, 1)) {
          #pragma unroll
          for (int pair = 0; pair < 2; ++pair) {
            float p[32];
            tc_tmem_ld_x32(bank_addr + pair * 32, p);
            #pragma unroll
            for (int bb = 0; bb < 2; ++bb) {
              const int b = pair * 2 + bb;
              const uint32_t ew = (((ws_w >> (b * 8)) & 0xFFu) - 127u) << 23;
              const uint4 ea0 = *reinterpret_cast<const uint4*>(as_sh_base + b * 16 + 0);
              const uint4 ea1 = *reinterpret_cast<const uint4*>(as_sh_base + b * 16 + 4);
              const uint4 ea2 = *reinterpret_cast<const uint4*>(as_sh_base + b * 16 + 8);
              const uint4 ea3 = *reinterpret_cast<const uint4*>(as_sh_base + b * 16 + 12);
              tc_fma4_preshifted(acc[0],  acc[1],  acc[2],  acc[3],  p[bb*16+0],  p[bb*16+1],  p[bb*16+2],  p[bb*16+3],  ea0, ew);
              tc_fma4_preshifted(acc[4],  acc[5],  acc[6],  acc[7],  p[bb*16+4],  p[bb*16+5],  p[bb*16+6],  p[bb*16+7],  ea1, ew);
              tc_fma4_preshifted(acc[8],  acc[9],  acc[10], acc[11], p[bb*16+8],  p[bb*16+9],  p[bb*16+10], p[bb*16+11], ea2, ew);
              if (m_valid > 12) {
                tc_fma4_preshifted(acc[12], acc[13], acc[14], acc[15], p[bb*16+12], p[bb*16+13], p[bb*16+14], p[bb*16+15], ea3, ew);
              }
            }
          }
        } else {
          const uint8_t* raw_base = sAS_raw + sbuf * 16 * kScaleBytes + sc_off;
          for (int pair = 0; pair < 2; ++pair) {
            float p[32];
            tc_tmem_ld_x32(bank_addr + pair * 32, p);
            for (int bb = 0; bb < 2; ++bb) {
              const int b = pair * 2 + bb;
              const float sw = ue8m0_to_fp32(uint8_t((ws_w >> (b * 8)) & 0xFFu));
              #pragma unroll
              for (int m = 0; m < 16; ++m) {
                acc[m] = scale_add_rn(acc[m], p[bb * 16 + m], ue8m0_to_fp32(raw_base[m * kScaleBytes + b]), sw);
              }
            }
          }
        }
      }
      asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
      int tmp_s = cur_s; cur_s = nxt_s; nxt_s = pref_s; pref_s = tmp_s;
    }
    asm volatile("cp.async.wait_group 0;\n");

    if (row_in_bounds) {
      const int col = n_tile + tid;
      #pragma unroll
      for (int m = 0; m < kBM; ++m) {
        if (m < m_valid) {
          out[int64_t(m_base + m) * N + col] = __float2bfloat16(acc[m]);
        }
      }
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
                 :: "r"(tmem_base), "r"(kTotalTMEMCols));
  }
#else
  asm volatile("trap;");
#endif
}

// ============================================================================
// Track A6 SM100 tcgen05 block_scale(D=0) + kSuper8 (v10c bm8 & v10b bm32) AND
// SM90 Hopper Direct PRMT-to-FP16 HMMA + 3-stage TMA Persistent MoE (v11b)
// Strictly 0-bit-diff across SM90 <-> SM100, all tile_m, all finite & extreme scales!
// ============================================================================
__device__ __forceinline__ void add2_rn_moe(float& a0, float& a1, float b0, float b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm("{\n.reg .b64 x, y;\nmov.b64 x, {%0, %1};\nmov.b64 y, {%2, %3};\nadd.rn.f32x2 x, x, y;\nmov.b64 {%0, %1}, x;\n}"
      : "+f"(a0), "+f"(a1) : "f"(b0), "f"(b1));
#else
  asm("add.rn.f32 %0, %1, %2;" : "=f"(a0) : "f"(a0), "f"(b0));
  asm("add.rn.f32 %0, %1, %2;" : "=f"(a1) : "f"(a1), "f"(b1));
#endif
}

__device__ __forceinline__ void tc_mma_mxf8f6f4_bs_moe(
    uint32_t td, uint64_t da, uint64_t db, uint32_t id, uint32_t tsfa, uint32_t tsfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint32_t z = 0u;
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p,%6,0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X "
      "[%0],%1,%2,%3,[%4],[%5],p;\n\t}\n"
      :: "r"(td), "l"(da), "l"(db), "r"(id), "r"(tsfa), "r"(tsfb), "r"(z));
#endif
}

__device__ __forceinline__ void tc_tmem_ld_x16_moe(uint32_t addr, float out[16]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint32_t r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
      : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3),"=r"(r4),"=r"(r5),"=r"(r6),"=r"(r7),
        "=r"(r8),"=r"(r9),"=r"(r10),"=r"(r11),"=r"(r12),"=r"(r13),"=r"(r14),"=r"(r15) : "r"(addr));
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
  out[0]=__uint_as_float(r0); out[1]=__uint_as_float(r1); out[2]=__uint_as_float(r2); out[3]=__uint_as_float(r3);
  out[4]=__uint_as_float(r4); out[5]=__uint_as_float(r5); out[6]=__uint_as_float(r6); out[7]=__uint_as_float(r7);
  out[8]=__uint_as_float(r8); out[9]=__uint_as_float(r9); out[10]=__uint_as_float(r10); out[11]=__uint_as_float(r11);
  out[12]=__uint_as_float(r12); out[13]=__uint_as_float(r13); out[14]=__uint_as_float(r14); out[15]=__uint_as_float(r15);
#endif
}

// SM100 v10c MoE MXFP4 (kBM=8, LB=3, 128 TMEM cols, 1 barrier/chunk, kSuper8)
__global__ void __launch_bounds__(128, 3)
block32_mxfp4_tcgen05_v10c_bm8_kernel(
    const __grid_constant__ CUtensorMap tmap_w,
    const uint8_t* __restrict__ a, const uint8_t* __restrict__ a_scale, const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_local, __nv_bfloat16* __restrict__ out,
    int N, int K, int num_m_tiles, int num_n_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  constexpr int kBM = 8, kBN = 128, kStages = 3, kWStageBytes = 16384;
  constexpr int kAStageBytes = 4 * (kBM * 32);
  constexpr int kBankCols = 32, kSFBase = 64, kTotalTMEMCols = 128;
  constexpr uint32_t kIDescBSBase = (5u << 7) | (uint32_t(kBM >> 3) << 17) | (1u << 23) | (8u << 24);
  constexpr uint32_t kIDescPlain  = (1u << 4) | (5u << 7) | (uint32_t(kBM >> 3) << 17) | (8u << 24);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int k_blocks = K >> 5, k_chunks = K >> 7;
  if (k_chunks <= 0) return;

  extern __shared__ __align__(256) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sA = sW + kStages * kWStageBytes;
  uint32_t* sWS = reinterpret_cast<uint32_t*>(sA + kStages * kAStageBytes);
  uint32_t* sAS = sWS + 2 * kBN * 2;
  uint32_t* sSafe = sAS + 2 * kBM * 2;
  uint64_t* tma_mbar = reinterpret_cast<uint64_t*>(sSafe + 16);
  uint64_t* mma_mbar = tma_mbar + kStages;
  uint32_t* smem_tmem = reinterpret_cast<uint32_t*>(mma_mbar + 2);

  const uint32_t tma0 = static_cast<uint32_t>(__cvta_generic_to_shared(&tma_mbar[0]));
  const uint32_t mma0 = static_cast<uint32_t>(__cvta_generic_to_shared(&mma_mbar[0]));
  const uint32_t sW0  = static_cast<uint32_t>(__cvta_generic_to_shared(sW));
  const uint32_t sA0  = static_cast<uint32_t>(__cvta_generic_to_shared(sA));

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < kStages; ++s) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(tma0 + s * 8));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mma0));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mma0 + 8));
  }
  if (warp == 0) {
    uint32_t dp = static_cast<uint32_t>(__cvta_generic_to_shared(smem_tmem));
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" :: "r"(dp), "r"(kTotalTMEMCols));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n");
  }
  __syncthreads();

  const uint32_t tmem_base = *smem_tmem;
  const uint32_t row_off = uint32_t(warp * 32) << 16;
  const uint32_t tmem_row = tmem_base + row_off;
  auto get_sfa = [&](int sb, int sub) -> uint32_t { return tmem_base + uint32_t(kSFBase) + uint32_t(sb)*16u + uint32_t(sub)*4u; };
  auto get_sfb = [&](int sb, int sub) -> uint32_t { return tmem_base + uint32_t(kSFBase) + uint32_t(sb)*16u + 8u + uint32_t(sub)*4u; };

  const int c16 = tid & 7, a_sub = c16 >> 1, kh = c16 & 1, r0 = tid >> 3;
  uint32_t tma_ph_mask = 0u, mma_ph_mask = 0u;
  const int total_tiles = num_n_tiles * num_m_tiles;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    const int m_tile_idx = tile_id / num_n_tiles;
    const int n_tile = (tile_id - m_tile_idx * num_n_tiles) * kBN;
    const int e = tile_expert[m_tile_idx];
    if (e < 0) continue;
    const int m_base = expert_offsets[e] + tile_m_local[m_tile_idx];
    const int m_valid = min(kBM, expert_offsets[e + 1] - m_base);
    if (m_valid <= 0) continue;

    const bool row_in_bounds = (n_tile + tid < N);
    const uint8_t* ws_e = w_scale + int64_t(e) * N * k_blocks;

    auto issue_chunk = [&](int slot, int ch, bool load_sc, int sc_slot) {
      if (tid == 0) {
        uint32_t ma = tma0 + slot * 8;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 8192;\n" :: "r"(ma) : "memory");
        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%3,%4,%5}], [%2];\n"
                     :: "r"(sW0 + slot * kWStageBytes), "l"(&tmap_w), "r"(ma),
                        "r"(ch * 128), "r"(n_tile), "r"(e) : "memory");
      }
      if (r0 < kBM) {
        const bool ok_a = (r0 < m_valid);
        cp_async16_z(sA + slot * kAStageBytes + a_sub * (kBM * 32) + kh * 128 + (r0 & 7) * 16,
                     ok_a ? (a + int64_t(m_base + r0) * K + ch * 128 + c16 * 16) : a, ok_a);
      }
      if (load_sc) {
        const uint8_t* src_ws = row_in_bounds ? (ws_e + int64_t(n_tile + tid) * k_blocks + ch * 4) : ws_e;
        cp_async8_ca_z(sWS + (sc_slot * kBN + tid) * 2, src_ws, row_in_bounds);
        if (tid < kBM) {
          const bool ok_a = (tid < m_valid);
          cp_async8_ca_z(sAS + (sc_slot * kBM + tid) * 2,
                         ok_a ? (a_scale + int64_t(m_base + tid) * k_blocks + ch * 4) : a_scale, ok_a);
        }
      }
      asm volatile("cp.async.commit_group;\n");
    };

    auto push_scales = [&](int sb, uint32_t& ws0_out, uint32_t& ws1_out) {
      uint2 w2 = row_in_bounds ? *reinterpret_cast<const uint2*>(sWS + (sb * kBN + tid) * 2) : make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
      uint2 a2 = (lane < m_valid) ? *reinterpret_cast<const uint2*>(sAS + (sb * kBM + lane) * 2) : make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
      ws0_out = w2.x; ws1_out = w2.y;
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};\n" :: "r"(get_sfa(sb, 0) + row_off + warp), "r"(w2.x));
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};\n" :: "r"(get_sfa(sb, 1) + row_off + warp), "r"(w2.y));
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};\n" :: "r"(get_sfb(sb, 0) + row_off), "r"(a2.x));
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};\n" :: "r"(get_sfb(sb, 1) + row_off), "r"(a2.y));
      asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
      asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
      bool ok0 = ((!row_in_bounds) || u32_scales_safe_swar(w2.x)) && ((lane >= m_valid) || u32_scales_safe_swar(a2.x));
      bool ok1 = ((!row_in_bounds) || u32_scales_safe_swar(w2.y)) && ((lane >= m_valid) || u32_scales_safe_swar(a2.y));
      uint32_t w0 = __all_sync(0xFFFFFFFFu, ok0) ? 1u : 0u;
      uint32_t w1 = __all_sync(0xFFFFFFFFu, ok1) ? 1u : 0u;
      if (lane == 0) { sSafe[sb * 8 + warp] = w0; sSafe[sb * 8 + 4 + warp] = w1; }
    };

    auto wait_tma = [&](int s) { uint32_t ph = (tma_ph_mask >> s) & 1u; tc_mbar_wait(tma0 + s * 8, ph); tma_ph_mask ^= (1u << s); };

    auto issue_mma = [&](int slot, int dbank, int sb, int sub, bool safe) {
      if (warp == 0 && tc_elect_one_sync()) {
        const uint32_t d_col = dbank * kBankCols;
        const uint32_t tsfa = get_sfa(sb, sub), tsfb = get_sfb(sb, sub);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          if (__builtin_expect(safe, 1)) {
            const uint32_t id = kIDescBSBase | (uint32_t(b) << 29) | (uint32_t(b) << 4);
            tc_mma_mxf8f6f4_bs_moe(tmem_base + d_col + b * kBM, tc_make_sw128(sW0 + slot * kWStageBytes + b * 32),
                                   tc_make_inter(sA0 + slot * kAStageBytes + b * (kBM * 32)), id, tsfa, tsfb);
          } else {
            tc_mma_f8f4(tmem_base + d_col + b * kBM, tc_make_sw128(sW0 + slot * kWStageBytes + b * 32),
                        tc_make_inter(sA0 + slot * kAStageBytes + b * (kBM * 32)), kIDescPlain);
          }
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                     :: "r"(mma0 + dbank * 8) : "memory");
      }
    };

    __syncthreads();
    issue_chunk(0, 0, true, 0);
    if (k_chunks > 1) issue_chunk(1, 1, false, 0);
    else asm volatile("cp.async.commit_group;\n");

    wait_tma(0);
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();
    uint32_t ws_cur0 = 0x7F7F7F7Fu, ws_cur1 = 0x7F7F7F7Fu;
    push_scales(0, ws_cur0, ws_cur1);
    __syncthreads();
    bool safe_cur0 = (sSafe[0] & sSafe[1] & sSafe[2] & sSafe[3]) != 0u;
    bool safe_cur1 = (sSafe[4] & sSafe[5] & sSafe[6] & sSafe[7]) != 0u;

    float acc[8] = {};
    int cur_s = 0, nxt_s = 1, pref_s = 2;
    uint32_t cur_ws = ws_cur0; bool cur_safe = safe_cur0;
    issue_mma(0, 0, 0, 0, cur_safe);

    for (int ch = 0; ch < k_chunks; ++ch) {
      const int cur_b = ch & 1, nxt_b = cur_b ^ 1;
      const int csb = (ch >> 1) & 1, csub = ch & 1;
      if (ch + 2 < k_chunks) issue_chunk(pref_s, ch + 2, (((ch + 2) & 1) == 0), ((ch + 2) >> 1) & 1);
      else asm volatile("cp.async.commit_group;\n");

      uint32_t n_ws = ws_cur1; bool n_safe = safe_cur1;
      if (ch + 1 < k_chunks) {
        wait_tma(nxt_s);
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();
        int nsb = ((ch + 1) >> 1) & 1, nsub = (ch + 1) & 1;
        if (nsub == 0) {
          push_scales(nsb, ws_cur0, ws_cur1);
          __syncthreads();
          safe_cur0 = (sSafe[nsb*8+0] & sSafe[nsb*8+1] & sSafe[nsb*8+2] & sSafe[nsb*8+3]) != 0u;
          safe_cur1 = (sSafe[nsb*8+4] & sSafe[nsb*8+5] & sSafe[nsb*8+6] & sSafe[nsb*8+7]) != 0u;
          n_ws = ws_cur0; n_safe = safe_cur0;
        }
        issue_mma(nxt_s, nxt_b, nsb, nsub, n_safe);
      }

      tc_mbar_wait(mma0 + cur_b * 8, (mma_ph_mask >> cur_b) & 1u);
      mma_ph_mask ^= (1u << cur_b);
      asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
      float pv[32];
      tc_tmem_ld_x32(tmem_row + cur_b * kBankCols, pv);
      if (__builtin_expect(cur_safe, 1)) {
        #pragma unroll
        for (int b = 0; b < 4; ++b)
          #pragma unroll
          for (int m = 0; m < 8; m += 2) add2_rn_moe(acc[m], acc[m+1], pv[b*8+m], pv[b*8+m+1]);
      } else {
        for (int b = 0; b < 4; ++b) {
          const float sw = ue8m0_to_fp32(uint8_t((cur_ws >> (b * 8)) & 0xFFu));
          for (int m = 0; m < 8; ++m) if (m < m_valid)
            acc[m] = scale_add_rn(acc[m], pv[b*8+m], ue8m0_to_fp32(uint8_t((sAS[(csb*8+m)*2+csub] >> (b*8)) & 0xFFu)), sw);
        }
        __syncthreads();
      }
      asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
      cur_ws = n_ws; cur_safe = n_safe;
      int tmp = cur_s; cur_s = nxt_s; nxt_s = pref_s; pref_s = tmp;
    }
    asm volatile("cp.async.wait_group 0;\n");

    if (row_in_bounds) {
      const int col = n_tile + tid;
      #pragma unroll
      for (int m = 0; m < 8; ++m) if (m < m_valid) out[int64_t(m_base + m) * N + col] = __float2bfloat16(acc[m]);
    }
  }
  __syncthreads();
  if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" :: "r"(tmem_base), "r"(kTotalTMEMCols));
#else
  asm volatile("trap;");
#endif
}

// SM100 v10c MoE MXFP4 (kBM=16, LB=3, 128 TMEM cols, kSuper8 — hardware block_scale + add.rn.f32x2)
// Replaces software-FMA v8_bm16 on Blackwell (1.13x-1.19x faster at pr=32/64, strict 0-bit-diff!).
__global__ void __launch_bounds__(128, 3)
block32_mxfp4_tcgen05_v10c_bm16_kernel(
    const __grid_constant__ CUtensorMap tmap_w,
    const uint8_t* __restrict__ a, const uint8_t* __restrict__ a_scale, const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_local, __nv_bfloat16* __restrict__ out,
    int N, int K, int num_m_tiles, int num_n_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  constexpr int kBM = 16, kBN = 128, kStages = 3, kWStageBytes = 16384;
  constexpr int kAStageBytes = 4 * (kBM * 32);
  constexpr int kBankCols = 32, kSFBase = 64, kTotalTMEMCols = 128;
  constexpr uint32_t kIDescBSBase = (5u << 7) | (uint32_t(kBM >> 3) << 17) | (1u << 23) | (8u << 24);
  constexpr uint32_t kIDescPlain  = (1u << 4) | (5u << 7) | (uint32_t(kBM >> 3) << 17) | (8u << 24);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int k_blocks = K >> 5, k_chunks = K >> 7;
  if (k_chunks <= 0) return;

  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sA = sW + kStages * kWStageBytes;
  uint32_t* sWS = reinterpret_cast<uint32_t*>(sA + kStages * kAStageBytes);
  uint32_t* sAS = sWS + 2 * kBN * 2;
  uint32_t* sSafe = sAS + 2 * kBM * 2;
  uint64_t* tma_mbar = reinterpret_cast<uint64_t*>(sSafe + 16);
  uint64_t* mma_mbar = tma_mbar + kStages;
  uint32_t* smem_tmem = reinterpret_cast<uint32_t*>(mma_mbar + 2);

  const uint32_t tma0 = static_cast<uint32_t>(__cvta_generic_to_shared(&tma_mbar[0]));
  const uint32_t mma0 = static_cast<uint32_t>(__cvta_generic_to_shared(&mma_mbar[0]));
  const uint32_t sW0  = static_cast<uint32_t>(__cvta_generic_to_shared(sW));
  const uint32_t sA0  = static_cast<uint32_t>(__cvta_generic_to_shared(sA));

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < kStages; ++s) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(tma0 + s * 8));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mma0));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mma0 + 8));
  }
  if (warp == 0) {
    uint32_t dp = static_cast<uint32_t>(__cvta_generic_to_shared(smem_tmem));
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" :: "r"(dp), "r"(kTotalTMEMCols));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n");
  }
  __syncthreads();

  const uint32_t tmem_base = *smem_tmem;
  const uint32_t row_off = uint32_t(warp * 32) << 16;
  const uint32_t tmem_row = tmem_base + row_off;
  auto get_sfa = [&](int sb, int sub) -> uint32_t { return tmem_base + uint32_t(kSFBase) + uint32_t(sb) * 16u + uint32_t(sub) * 4u; };
  auto get_sfb = [&](int sb, int sub) -> uint32_t { return tmem_base + uint32_t(kSFBase) + uint32_t(sb) * 16u + 8u + uint32_t(sub) * 4u; };

  const int c16 = tid & 7, a_sub = c16 >> 1, kh = c16 & 1, r0 = tid >> 3;
  const int ag = r0 >> 3, arr = r0 & 7;
  uint32_t tma_ph_mask = 0u, mma_ph_mask = 0u;
  const int total_tiles = num_n_tiles * num_m_tiles;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    const int m_tile_idx = tile_id / num_n_tiles;
    const int n_tile = (tile_id - m_tile_idx * num_n_tiles) * kBN;
    const int e = tile_expert[m_tile_idx];
    if (e < 0) continue;
    const int m_base = expert_offsets[e] + tile_m_local[m_tile_idx];
    const int m_valid = min(kBM, expert_offsets[e + 1] - m_base);
    if (m_valid <= 0) continue;

    const bool row_in_bounds = (n_tile + tid < N);
    const uint8_t* ws_e = w_scale + int64_t(e) * N * k_blocks;

    auto issue_chunk = [&](int slot, int ch, bool load_sc, int sc_slot) {
      if (tid == 0) {
        uint32_t ma = tma0 + slot * 8;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 8192;\n" :: "r"(ma) : "memory");
        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%3,%4,%5}], [%2];\n"
                     :: "r"(sW0 + slot * kWStageBytes), "l"(&tmap_w), "r"(ma),
                        "r"(ch * 128), "r"(n_tile), "r"(e) : "memory");
      }
      const bool ok_a = (r0 < m_valid);
      cp_async16_z(sA + slot * kAStageBytes + a_sub * (kBM * 32) + ag * 256 + kh * 128 + arr * 16,
                   ok_a ? (a + int64_t(m_base + r0) * K + ch * 128 + c16 * 16) : a, ok_a);
      if (load_sc) {
        const uint8_t* src_ws = row_in_bounds ? (ws_e + int64_t(n_tile + tid) * k_blocks + ch * 4) : ws_e;
        cp_async8_ca_z(sWS + (sc_slot * kBN + tid) * 2, src_ws, row_in_bounds);
        if (tid < kBM) {
          const bool ok_s = (tid < m_valid);
          cp_async8_ca_z(sAS + (sc_slot * kBM + tid) * 2,
                         ok_s ? (a_scale + int64_t(m_base + tid) * k_blocks + ch * 4) : a_scale, ok_s);
        }
      }
      asm volatile("cp.async.commit_group;\n");
    };

    auto push_scales = [&](int sb, uint32_t& ws0_out, uint32_t& ws1_out) {
      uint2 w2 = row_in_bounds ? *reinterpret_cast<const uint2*>(sWS + (sb * kBN + tid) * 2) : make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
      uint2 a2 = (lane < m_valid) ? *reinterpret_cast<const uint2*>(sAS + (sb * kBM + lane) * 2) : make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
      ws0_out = w2.x; ws1_out = w2.y;
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};\n" :: "r"(get_sfa(sb, 0) + row_off + warp), "r"(w2.x));
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};\n" :: "r"(get_sfa(sb, 1) + row_off + warp), "r"(w2.y));
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};\n" :: "r"(get_sfb(sb, 0) + row_off), "r"(a2.x));
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};\n" :: "r"(get_sfb(sb, 1) + row_off), "r"(a2.y));
      asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
      asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
      bool ok0 = ((!row_in_bounds) || u32_scales_safe_swar(w2.x)) && ((lane >= m_valid) || u32_scales_safe_swar(a2.x));
      bool ok1 = ((!row_in_bounds) || u32_scales_safe_swar(w2.y)) && ((lane >= m_valid) || u32_scales_safe_swar(a2.y));
      uint32_t w0 = __all_sync(0xFFFFFFFFu, ok0) ? 1u : 0u;
      uint32_t w1 = __all_sync(0xFFFFFFFFu, ok1) ? 1u : 0u;
      if (lane == 0) { sSafe[sb * 8 + warp] = w0; sSafe[sb * 8 + 4 + warp] = w1; }
    };

    auto wait_tma = [&](int s) { uint32_t ph = (tma_ph_mask >> s) & 1u; tc_mbar_wait(tma0 + s * 8, ph); tma_ph_mask ^= (1u << s); };

    auto issue_mma_range = [&](int slot, int dbank, int sb, int sub, int b0, bool safe) {
      if (warp == 0 && tc_elect_one_sync()) {
        const uint32_t d_col = dbank * kBankCols;
        const uint32_t tsfa = get_sfa(sb, sub), tsfb = get_sfb(sb, sub);
        #pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
          int b = b0 + bi;
          if (__builtin_expect(safe, 1)) {
            const uint32_t id = kIDescBSBase | (uint32_t(b) << 29) | (uint32_t(b) << 4);
            tc_mma_mxf8f6f4_bs_moe(tmem_base + d_col + bi * 16,
                                   tc_make_sw128(sW0 + slot * kWStageBytes + b * 32),
                                   tc_make_inter(sA0 + slot * kAStageBytes + b * (kBM * 32)),
                                   id, tsfa, tsfb);
          } else {
            tc_mma_f8f4(tmem_base + d_col + bi * 16,
                        tc_make_sw128(sW0 + slot * kWStageBytes + b * 32),
                        tc_make_inter(sA0 + slot * kAStageBytes + b * (kBM * 32)),
                        kIDescPlain);
          }
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                     :: "r"(mma0 + dbank * 8) : "memory");
      }
    };

    __syncthreads();
    issue_chunk(0, 0, true, 0);
    if (k_chunks > 1) issue_chunk(1, 1, false, 0);
    else asm volatile("cp.async.commit_group;\n");

    wait_tma(0);
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();
    uint32_t ws_cur0 = 0x7F7F7F7Fu, ws_cur1 = 0x7F7F7F7Fu;
    push_scales(0, ws_cur0, ws_cur1);
    __syncthreads();
    bool safe_cur0 = (sSafe[0] & sSafe[1] & sSafe[2] & sSafe[3]) != 0u;
    bool safe_cur1 = (sSafe[4] & sSafe[5] & sSafe[6] & sSafe[7]) != 0u;

    float acc[16] = {};
    int cur_s = 0, nxt_s = 1, pref_s = 2;
    uint32_t cur_ws = ws_cur0; bool cur_safe = safe_cur0;
    issue_mma_range(0, 0, 0, 0, 0, cur_safe);
    issue_mma_range(0, 1, 0, 0, 2, cur_safe);

    for (int ch = 0; ch < k_chunks; ++ch) {
      const int csb = (ch >> 1) & 1, csub = ch & 1;
      if (ch + 2 < k_chunks) issue_chunk(pref_s, ch + 2, (((ch + 2) & 1) == 0), ((ch + 2) >> 1) & 1);
      else asm volatile("cp.async.commit_group;\n");

      auto consume2 = [&](int dbank, int b0) {
        tc_mbar_wait(mma0 + dbank * 8, (mma_ph_mask >> dbank) & 1u);
        mma_ph_mask ^= (1u << dbank);
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        float p[32];
        tc_tmem_ld_x32(tmem_row + dbank * 32, p);
        if (__builtin_expect(cur_safe, 1)) {
          #pragma unroll
          for (int m = 0; m < 16; m += 2) {
            add2_rn_moe(acc[m], acc[m + 1], p[m], p[m + 1]);
            add2_rn_moe(acc[m], acc[m + 1], p[16 + m], p[16 + m + 1]);
          }
        } else {
          #pragma unroll
          for (int bi = 0; bi < 2; ++bi) {
            const int b = b0 + bi;
            const float sw = ue8m0_to_fp32(uint8_t((cur_ws >> (b * 8)) & 0xFFu));
            #pragma unroll
            for (int m = 0; m < 16; ++m) if (m < m_valid) {
              uint32_t asw = sAS[(csb * 16 + m) * 2 + csub];
              acc[m] = scale_add_rn(acc[m], p[bi * 16 + m], ue8m0_to_fp32(uint8_t((asw >> (b * 8)) & 0xFFu)), sw);
            }
          }
        }
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
      };

      consume2(0, 0);
      uint32_t n_ws = ws_cur1; bool n_safe = safe_cur1;
      int nsb = ((ch + 1) >> 1) & 1, nsub = (ch + 1) & 1;
      if (ch + 1 < k_chunks) {
        wait_tma(nxt_s);
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();
        if (nsub == 0) {
          push_scales(nsb, ws_cur0, ws_cur1);
          __syncthreads();
          safe_cur0 = (sSafe[nsb * 8 + 0] & sSafe[nsb * 8 + 1] & sSafe[nsb * 8 + 2] & sSafe[nsb * 8 + 3]) != 0u;
          safe_cur1 = (sSafe[nsb * 8 + 4] & sSafe[nsb * 8 + 5] & sSafe[nsb * 8 + 6] & sSafe[nsb * 8 + 7]) != 0u;
          n_ws = ws_cur0; n_safe = safe_cur0;
        }
        issue_mma_range(nxt_s, 0, nsb, nsub, 0, n_safe);
      }
      consume2(1, 2);
      if (ch + 1 < k_chunks) {
        __syncthreads();
        issue_mma_range(nxt_s, 1, nsb, nsub, 2, n_safe);
      }
      cur_ws = n_ws; cur_safe = n_safe;
      int tmp = cur_s; cur_s = nxt_s; nxt_s = pref_s; pref_s = tmp;
    }
    asm volatile("cp.async.wait_group 0;\n");

    if (row_in_bounds) {
      const int col = n_tile + tid;
      #pragma unroll
      for (int m = 0; m < 16; ++m) if (m < m_valid) out[int64_t(m_base + m) * N + col] = __float2bfloat16(acc[m]);
    }
  }
  __syncthreads();
  if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" :: "r"(tmem_base), "r"(kTotalTMEMCols));
#else
  asm volatile("trap;");
#endif
}

// SM100 v10b MoE MXFP4 (kBM=32, LB=3, 128 TMEM cols, kSuper8 — ~3x faster than v4 on prefill!)
__global__ void __launch_bounds__(128, 3)
block32_mxfp4_tcgen05_v10b_bm32_kernel(
    const __grid_constant__ CUtensorMap tmap_w,
    const uint8_t* __restrict__ a, const uint8_t* __restrict__ a_scale, const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_local, __nv_bfloat16* __restrict__ out,
    int N, int K, int num_m_tiles, int num_n_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  constexpr int kBM = 32, kBN = 128, kStages = 3, kWStageBytes = 16384;
  constexpr int kAStageBytes = 4 * (kBM * 32);
  constexpr int kTotalTMEMCols = 128;
  constexpr uint32_t kIDescBSBase = (5u << 7) | (uint32_t(kBM >> 3) << 17) | (1u << 23) | (8u << 24);
  constexpr uint32_t kIDescPlain  = (1u << 4) | (5u << 7) | (uint32_t(kBM >> 3) << 17) | (8u << 24);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int k_blocks = K >> 5, k_chunks = K >> 7;
  if (k_chunks <= 0) return;

  extern __shared__ __align__(256) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sA = sW + kStages * kWStageBytes;
  uint32_t* sWS = reinterpret_cast<uint32_t*>(sA + kStages * kAStageBytes);
  uint32_t* sAS = sWS + 2 * kBN * 2;
  uint32_t* sSafe = sAS + 2 * kBM * 2;
  uint64_t* tma_mbar = reinterpret_cast<uint64_t*>(sSafe + 16);
  uint64_t* mma_mbar = tma_mbar + kStages;
  uint32_t* smem_tmem = reinterpret_cast<uint32_t*>(mma_mbar + 2);

  const uint32_t tma0 = static_cast<uint32_t>(__cvta_generic_to_shared(&tma_mbar[0]));
  const uint32_t mma0 = static_cast<uint32_t>(__cvta_generic_to_shared(&mma_mbar[0]));
  const uint32_t sW0  = static_cast<uint32_t>(__cvta_generic_to_shared(sW));
  const uint32_t sA0  = static_cast<uint32_t>(__cvta_generic_to_shared(sA));

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < kStages; ++s) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(tma0 + s * 8));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mma0));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mma0 + 8));
  }
  if (warp == 0) {
    uint32_t dp = static_cast<uint32_t>(__cvta_generic_to_shared(smem_tmem));
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" :: "r"(dp), "r"(kTotalTMEMCols));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n");
  }
  __syncthreads();

  const uint32_t tmem_base = *smem_tmem;
  const uint32_t row_off = uint32_t(warp * 32) << 16;
  const uint32_t tmem_row = tmem_base + row_off;
  auto get_sfa = [&](int sb, int sub) -> uint32_t { return tmem_base + 64u + uint32_t(sb) * 16u + uint32_t(sub) * 4u; };
  auto get_sfb = [&](int sb, int sub) -> uint32_t { return tmem_base + 64u + uint32_t(sb) * 16u + 8u + uint32_t(sub) * 4u; };

  const int c16 = tid & 7, a_sub = c16 >> 1, kh = c16 & 1, r0 = tid >> 3;
  uint32_t tma_ph_mask = 0u, mma_ph_mask = 0u;
  const int total_tiles = num_n_tiles * num_m_tiles;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    const int m_tile_idx = tile_id / num_n_tiles;
    const int n_tile = (tile_id - m_tile_idx * num_n_tiles) * kBN;
    const int e = tile_expert[m_tile_idx];
    if (e < 0) continue;
    const int m_base = expert_offsets[e] + tile_m_local[m_tile_idx];
    const int m_valid = min(kBM, expert_offsets[e + 1] - m_base);
    if (m_valid <= 0) continue;

    const bool row_in_bounds = (n_tile + tid < N);
    const uint8_t* ws_e = w_scale + int64_t(e) * N * k_blocks;

    auto issue_chunk = [&](int slot, int ch, bool load_sc, int sc_slot) {
      if (tid == 0) {
        uint32_t ma = tma0 + slot * 8;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 8192;\n" :: "r"(ma) : "memory");
        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%3,%4,%5}], [%2];\n"
                     :: "r"(sW0 + slot * kWStageBytes), "l"(&tmap_w), "r"(ma),
                        "r"(ch * 128), "r"(n_tile), "r"(e) : "memory");
      }
      #pragma unroll
      for (int mr = r0; mr < kBM; mr += 16) {
        if (mr < m_valid) {
          const int ag = mr >> 3, arr = mr & 7;
          cp_async16_z(sA + slot * kAStageBytes + a_sub * (kBM * 32) + ag * 256 + kh * 128 + arr * 16,
                       a + int64_t(m_base + mr) * K + ch * 128 + c16 * 16, true);
        } else if (mr < ((m_valid + 7) & ~7)) {
          const int ag = mr >> 3, arr = mr & 7;
          cp_async16_z(sA + slot * kAStageBytes + a_sub * (kBM * 32) + ag * 256 + kh * 128 + arr * 16, a, false);
        }
      }
      if (load_sc) {
        const uint8_t* src_ws = row_in_bounds ? (ws_e + int64_t(n_tile + tid) * k_blocks + ch * 4) : ws_e;
        cp_async8_ca_z(sWS + (sc_slot * kBN + tid) * 2, src_ws, row_in_bounds);
        if (tid < kBM) {
          const bool ok_a = (tid < m_valid);
          cp_async8_ca_z(sAS + (sc_slot * kBM + tid) * 2,
                         ok_a ? (a_scale + int64_t(m_base + tid) * k_blocks + ch * 4) : a_scale, ok_a);
        }
      }
      asm volatile("cp.async.commit_group;\n");
    };

    auto push_scales = [&](int sb, uint32_t& ws0_out, uint32_t& ws1_out) {
      uint2 w2 = row_in_bounds ? *reinterpret_cast<const uint2*>(sWS + (sb * kBN + tid) * 2) : make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
      uint2 a2 = (lane < m_valid) ? *reinterpret_cast<const uint2*>(sAS + (sb * kBM + lane) * 2) : make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
      ws0_out = w2.x; ws1_out = w2.y;
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};\n" :: "r"(get_sfa(sb, 0) + row_off + warp), "r"(w2.x));
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};\n" :: "r"(get_sfa(sb, 1) + row_off + warp), "r"(w2.y));
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};\n" :: "r"(get_sfb(sb, 0) + row_off), "r"(a2.x));
      asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};\n" :: "r"(get_sfb(sb, 1) + row_off), "r"(a2.y));
      asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
      asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
      bool ok0 = ((!row_in_bounds) || u32_scales_safe_swar(w2.x)) && ((lane >= m_valid) || u32_scales_safe_swar(a2.x));
      bool ok1 = ((!row_in_bounds) || u32_scales_safe_swar(w2.y)) && ((lane >= m_valid) || u32_scales_safe_swar(a2.y));
      uint32_t w0 = __all_sync(0xFFFFFFFFu, ok0) ? 1u : 0u;
      uint32_t w1 = __all_sync(0xFFFFFFFFu, ok1) ? 1u : 0u;
      if (lane == 0) { sSafe[sb * 8 + warp] = w0; sSafe[sb * 8 + 4 + warp] = w1; }
    };

    auto wait_tma = [&](int s) { uint32_t ph = (tma_ph_mask >> s) & 1u; tc_mbar_wait(tma0 + s * 8, ph); tma_ph_mask ^= (1u << s); };

    auto issue_mma_bs = [&](int slot, int dbank, int sb, int sub, int b, bool safe) {
      if (warp == 0 && tc_elect_one_sync()) {
        const uint32_t d_col = dbank * 32;
        if (__builtin_expect(safe, 1)) {
          const uint32_t id = kIDescBSBase | (uint32_t(b) << 29) | (uint32_t(b) << 4);
          tc_mma_mxf8f6f4_bs_moe(tmem_base + d_col,
                                 tc_make_sw128(sW0 + slot * kWStageBytes + b * 32),
                                 tc_make_inter(sA0 + slot * kAStageBytes + b * (kBM * 32)),
                                 id, get_sfa(sb, sub), get_sfb(sb, sub));
        } else {
          tc_mma_f8f4(tmem_base + d_col,
                      tc_make_sw128(sW0 + slot * kWStageBytes + b * 32),
                      tc_make_inter(sA0 + slot * kAStageBytes + b * (kBM * 32)),
                      kIDescPlain);
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                     :: "r"(mma0 + dbank * 8) : "memory");
      }
    };

    __syncthreads();
    issue_chunk(0, 0, true, 0);
    if (k_chunks > 1) issue_chunk(1, 1, false, 0);
    else asm volatile("cp.async.commit_group;\n");

    wait_tma(0);
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();
    uint32_t ws_cur0 = 0x7F7F7F7Fu, ws_cur1 = 0x7F7F7F7Fu;
    push_scales(0, ws_cur0, ws_cur1);
    __syncthreads();
    bool safe_cur0 = (sSafe[0] & sSafe[1] & sSafe[2] & sSafe[3]) != 0u;
    bool safe_cur1 = (sSafe[4] & sSafe[5] & sSafe[6] & sSafe[7]) != 0u;

    float acc[32];
    #pragma unroll
    for (int m = 0; m < 32; ++m) acc[m] = 0.0f;

    issue_mma_bs(0, 0, 0, 0, 0, safe_cur0);
    issue_mma_bs(0, 1, 0, 0, 1, safe_cur0);
    int cur_s = 0, nxt_s = 1, pref_s = 2;
    uint32_t cur_ws = ws_cur0; bool cur_safe = safe_cur0;

    for (int ch = 0; ch < k_chunks; ++ch) {
      const int csb = (ch >> 1) & 1, csub = ch & 1;
      if (ch + 2 < k_chunks) {
        const bool lsc = (((ch + 2) & 1) == 0);
        issue_chunk(pref_s, ch + 2, lsc, ((ch + 2) >> 1) & 1);
      } else {
        asm volatile("cp.async.commit_group;\n");
      }

      auto consume1 = [&](int dbank, int b) {
        tc_mbar_wait(mma0 + dbank * 8, (mma_ph_mask >> dbank) & 1u);
        mma_ph_mask ^= (1u << dbank);
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        if (__builtin_expect(cur_safe && m_valid <= 8, 0)) {
          uint32_t p0,p1,p2,p3,p4,p5,p6,p7;
          tc_tmem_ld_x8_nowait(tmem_row + dbank * 32, p0,p1,p2,p3,p4,p5,p6,p7);
          asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
          add2_rn_moe(acc[0], acc[1], __uint_as_float(p0), __uint_as_float(p1));
          add2_rn_moe(acc[2], acc[3], __uint_as_float(p2), __uint_as_float(p3));
          add2_rn_moe(acc[4], acc[5], __uint_as_float(p4), __uint_as_float(p5));
          add2_rn_moe(acc[6], acc[7], __uint_as_float(p6), __uint_as_float(p7));
        } else if (__builtin_expect(cur_safe && m_valid <= 16, 0)) {
          float pv[16];
          tc_tmem_ld_x16_moe(tmem_row + dbank * 32, pv);
          #pragma unroll
          for (int m = 0; m < 16; m += 2) add2_rn_moe(acc[m], acc[m+1], pv[m], pv[m+1]);
        } else {
          float pv[32];
          tc_tmem_ld_x32(tmem_row + dbank * 32, pv);
          if (__builtin_expect(cur_safe, 1)) {
            #pragma unroll
            for (int m = 0; m < 32; m += 2) add2_rn_moe(acc[m], acc[m+1], pv[m], pv[m+1]);
          } else {
            const float sw = ue8m0_to_fp32(uint8_t((cur_ws >> (b * 8)) & 0xFFu));
            for (int m = 0; m < 32; ++m) if (m < m_valid) {
              uint32_t asw = sAS[(csb * 32 + m) * 2 + csub];
              acc[m] = scale_add_rn(acc[m], pv[m], ue8m0_to_fp32(uint8_t((asw >> (b * 8)) & 0xFFu)), sw);
            }
          }
        }
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
      };

      consume1(0, 0);
      __syncthreads();
      issue_mma_bs(cur_s, 0, csb, csub, 2, cur_safe);
      consume1(1, 1);
      __syncthreads();
      issue_mma_bs(cur_s, 1, csb, csub, 3, cur_safe);
      consume1(0, 2);
      uint32_t n_ws = ws_cur1; bool n_safe = safe_cur1;
      int nsb = ((ch + 1) >> 1) & 1, nsub = (ch + 1) & 1;
      if (ch + 1 < k_chunks) {
        wait_tma(nxt_s);
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();
        if (nsub == 0) {
          push_scales(nsb, ws_cur0, ws_cur1);
          __syncthreads();
          safe_cur0 = (sSafe[nsb*8+0] & sSafe[nsb*8+1] & sSafe[nsb*8+2] & sSafe[nsb*8+3]) != 0u;
          safe_cur1 = (sSafe[nsb*8+4] & sSafe[nsb*8+5] & sSafe[nsb*8+6] & sSafe[nsb*8+7]) != 0u;
          n_ws = ws_cur0; n_safe = safe_cur0;
        }
        issue_mma_bs(nxt_s, 0, nsb, nsub, 0, n_safe);
      }
      consume1(1, 3);
      if (ch + 1 < k_chunks) {
        __syncthreads();
        issue_mma_bs(nxt_s, 1, nsb, nsub, 1, n_safe);
      }
      cur_ws = n_ws; cur_safe = n_safe;
      int tmp = cur_s; cur_s = nxt_s; nxt_s = pref_s; pref_s = tmp;
    }
    asm volatile("cp.async.wait_group 0;\n");

    if (row_in_bounds) {
      const int col = n_tile + tid;
      #pragma unroll
      for (int m = 0; m < 32; ++m) if (m < m_valid) out[int64_t(m_base + m) * N + col] = __float2bfloat16(acc[m]);
    }
  }
  __syncthreads();
  if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" :: "r"(tmem_base), "r"(kTotalTMEMCols));
#else
  asm volatile("trap;");
#endif
}

// SM90 Hopper Direct PRMT-to-FP16 HMMA.16816 + 3-stage TMA Persistent MoE (v11b)
// Eliminates 100% of XU-pipe F2FP on W; strictly 0-bit-diff vs v3/v7 & SM100 tcgen05!
__device__ __forceinline__ bool u64_scales_safe_swar_moe(uint64_t w) {
  return u32_scales_safe_swar(static_cast<uint32_t>(w)) &&
         u32_scales_safe_swar(static_cast<uint32_t>(w >> 32));
}

__device__ __forceinline__ void unpack4_e2m1_to_f16x2_pair_moe(
    uint32_t raw16, uint32_t& p0, uint32_t& p1) {
  constexpr uint32_t LO_F16 = 0x3E3C3800u, HI_F16 = 0x46444240u;
  uint32_t h4 = __byte_perm(LO_F16, HI_F16, raw16 & 0x7777u)
              | __byte_perm(0x00008000u, 0u, (raw16 >> 3) & 0x1111u);
  p0 = __byte_perm(h4, 0u, 0x1404u);
  p1 = __byte_perm(h4, 0u, 0x3424u);
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2_moe(uint16_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(x));
  return out;
#else
  return 0u;
#endif
}

__device__ __forceinline__ void hmma_k32_pair_moe(
    float& p0, float& p1, float& p2, float& p3,
    uint32_t wa0, uint32_t wa1, uint32_t wa2, uint32_t wa3,
    uint32_t wb0, uint32_t wb1, uint32_t wb2, uint32_t wb3,
    uint32_t aa0, uint32_t aa1, uint32_t ab0, uint32_t ab1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
      : "=f"(p0), "=f"(p1), "=f"(p2), "=f"(p3)
      : "r"(wa0), "r"(wa1), "r"(wa2), "r"(wa3), "r"(aa0), "r"(aa1), "f"(0.0f));
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
      : "r"(wb0), "r"(wb1), "r"(wb2), "r"(wb3), "r"(ab0), "r"(ab1));
#endif
}

template <int kBM, int LB>
__global__ void __launch_bounds__(128, LB)
block32_mxfp4_sm90_hmma_v11b_kernel(
    const __grid_constant__ CUtensorMap tmap_w,
    const uint8_t* __restrict__ a, const uint8_t* __restrict__ a_scale, const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_local, __nv_bfloat16* __restrict__ out,
    int N, int K, int num_m_tiles, int num_n_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  static_assert(kBM == 8 || kBM == 16 || kBM == 32);
  constexpr int kBN = 128, kStages = 3, kWStageBytes = 16384;
  constexpr int kAStride = 256 + 16;
  constexpr int kMG = kBM / 8;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  const int k_blocks = K >> 5, k_chunks = K >> 8;
  if (k_chunks <= 0) return;

  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sA = sW + kStages * kWStageBytes;
  uint8_t* sWS = sA + kStages * kBM * kAStride;
  uint8_t* sAS = sWS + kStages * kBN * 8;
  uint64_t* tma_mbar = reinterpret_cast<uint64_t*>(sAS + kStages * kBM * 8);

  const uint32_t sW0 = static_cast<uint32_t>(__cvta_generic_to_shared(sW));
  const uint32_t mbar0 = static_cast<uint32_t>(__cvta_generic_to_shared(tma_mbar));
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < kStages; ++s) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mbar0 + s * 8));
  }
  __syncthreads();

  uint32_t tma_ph = 0u;
  const int total_tiles = num_n_tiles * num_m_tiles;
  const int wr0 = warp * 32 + gid;
  const int wr1 = wr0 + 8;
  const int wr2 = wr0 + 16;
  const int wr3 = wr0 + 24;
  const int t0 = t4 * 2, t1 = t0 + 1;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    const int m_tile_idx = tile_id / num_n_tiles;
    const int e = tile_expert[m_tile_idx];
    if (e < 0) continue;
    const int n_tile = (tile_id - m_tile_idx * num_n_tiles) * kBN;
    const int m_start = expert_offsets[e];
    const int m_end = expert_offsets[e + 1];
    const int m_base = m_start + tile_m_local[m_tile_idx];
    const int m_valid = min(kBM, m_end - m_base);
    if (m_valid <= 0) continue;

    const int active_mg = min(kMG, (m_valid + 7) >> 3);
    const uint8_t* ws_e = w_scale + int64_t(e) * N * k_blocks;

    auto issue_stage = [&](int slot, int chunk) {
      if (tid == 0) {
        uint32_t ma = mbar0 + slot * 8;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;\n" :: "r"(ma) : "memory");
        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%3,%4,%5}], [%2];\n"
                     :: "r"(sW0 + slot * kWStageBytes), "l"(&tmap_w), "r"(ma),
                        "r"(chunk * 128), "r"(n_tile), "r"(e) : "memory");
      }
      {
        const int c16 = (tid & 15) << 4;
        const int r_init = tid >> 4;
        #pragma unroll
        for (int r = r_init; r < kBM; r += 8) {
          if (r < m_valid) {
            cp_async16_z(sA + (slot * kBM + r) * kAStride + c16,
                         a + int64_t(m_base + r) * K + chunk * 256 + c16, true);
          } else if (r < ((m_valid + 7) & ~7)) {
            cp_async16_z(sA + (slot * kBM + r) * kAStride + c16, a, false);
          }
        }
      }
      {
        const bool ok_w = (n_tile + tid < N);
        cp_async8_ca_z(sWS + (slot * kBN + tid) * 8,
                       ok_w ? (ws_e + int64_t(n_tile + tid) * k_blocks + chunk * 8) : ws_e, ok_w);
      }
      if (tid < kBM) {
        const bool ok_a = (tid < m_valid);
        cp_async8_ca_z(sAS + (slot * kBM + tid) * 8,
                       ok_a ? (a_scale + int64_t(m_base + tid) * k_blocks + chunk * 8) : a_scale, ok_a);
      }
      asm volatile("cp.async.commit_group;\n");
    };

    __syncthreads();
    issue_stage(0, 0);
    if (k_chunks > 1) issue_stage(1, 1);
    else asm volatile("cp.async.commit_group;\n");

    float acc[kMG][8];
    #pragma unroll
    for (int mg = 0; mg < kMG; ++mg)
      #pragma unroll
      for (int q = 0; q < 8; ++q) acc[mg][q] = 0.0f;

    int cur = 0, nxt = 1, pref = 2;
    for (int chunk = 0; chunk < k_chunks; ++chunk) {
      tc_mbar_wait(mbar0 + cur * 8, (tma_ph >> cur) & 1u);
      tma_ph ^= (1u << cur);
      asm volatile("cp.async.wait_group 1;\n");
      __syncthreads();
      if (chunk + 2 < k_chunks) issue_stage(pref, chunk + 2);
      else asm volatile("cp.async.commit_group;\n");

      const uint8_t* curA = sA + cur * kBM * kAStride;
      const uint8_t* curW = sW + cur * kWStageBytes;
      const uint8_t* curAS = sAS + cur * kBM * 8;
      const uint8_t* curWS = sWS + cur * kBN * 8;

      const uint64_t ws0 = *reinterpret_cast<const uint64_t*>(curWS + wr0 * 8);
      const uint64_t ws1 = *reinterpret_cast<const uint64_t*>(curWS + wr1 * 8);
      const uint64_t ws2 = *reinterpret_cast<const uint64_t*>(curWS + wr2 * 8);
      const uint64_t ws3 = *reinterpret_cast<const uint64_t*>(curWS + wr3 * 8);
      bool safe = ((n_tile + wr0 >= N) || u64_scales_safe_swar_moe(ws0)) &&
                  ((n_tile + wr1 >= N) || u64_scales_safe_swar_moe(ws1)) &&
                  ((n_tile + wr2 >= N) || u64_scales_safe_swar_moe(ws2)) &&
                  ((n_tile + wr3 >= N) || u64_scales_safe_swar_moe(ws3));
      uint64_t as0[kMG], as1[kMG];
      #pragma unroll
      for (int mg = 0; mg < kMG; ++mg) {
        if (mg < active_mg) {
          const int r0 = mg * 8 + t0, r1 = mg * 8 + t1;
          as0[mg] = *reinterpret_cast<const uint64_t*>(curAS + r0 * 8);
          as1[mg] = *reinterpret_cast<const uint64_t*>(curAS + r1 * 8);
          safe &= ((r0 >= m_valid) || u64_scales_safe_swar_moe(as0[mg])) &&
                  ((r1 >= m_valid) || u64_scales_safe_swar_moe(as1[mg]));
        } else {
          as0[mg] = 0x7F7F7F7F7F7F7F7Full;
          as1[mg] = 0x7F7F7F7F7F7F7F7Full;
        }
      }
      const bool fast = __all_sync(0xFFFFFFFFu, safe);

      auto run_fast = [&](int n_mg) {
        #pragma unroll 8
        for (int sub = 0; sub < 8; ++sub) {
          const int bo = ((sub ^ gid) << 4) + t4 * 2;
          const uint16_t r0_lo = *reinterpret_cast<const uint16_t*>(curW + wr0 * 128 + bo);
          const uint16_t r1_lo = *reinterpret_cast<const uint16_t*>(curW + wr1 * 128 + bo);
          const uint16_t r0_hi = *reinterpret_cast<const uint16_t*>(curW + wr0 * 128 + bo + 8);
          const uint16_t r1_hi = *reinterpret_cast<const uint16_t*>(curW + wr1 * 128 + bo + 8);
          uint32_t wA0_0, wA1_0, wA2_0, wA3_0, wA0_1, wA1_1, wA2_1, wA3_1;
          unpack4_e2m1_to_f16x2_pair_moe(r0_lo, wA0_0, wA0_1);
          unpack4_e2m1_to_f16x2_pair_moe(r1_lo, wA1_0, wA1_1);
          unpack4_e2m1_to_f16x2_pair_moe(r0_hi, wA2_0, wA2_1);
          unpack4_e2m1_to_f16x2_pair_moe(r1_hi, wA3_0, wA3_1);
          const uint16_t r2_lo = *reinterpret_cast<const uint16_t*>(curW + wr2 * 128 + bo);
          const uint16_t r3_lo = *reinterpret_cast<const uint16_t*>(curW + wr3 * 128 + bo);
          const uint16_t r2_hi = *reinterpret_cast<const uint16_t*>(curW + wr2 * 128 + bo + 8);
          const uint16_t r3_hi = *reinterpret_cast<const uint16_t*>(curW + wr3 * 128 + bo + 8);
          uint32_t wB0_0, wB1_0, wB2_0, wB3_0, wB0_1, wB1_1, wB2_1, wB3_1;
          unpack4_e2m1_to_f16x2_pair_moe(r2_lo, wB0_0, wB0_1);
          unpack4_e2m1_to_f16x2_pair_moe(r3_lo, wB1_0, wB1_1);
          unpack4_e2m1_to_f16x2_pair_moe(r2_hi, wB2_0, wB2_1);
          unpack4_e2m1_to_f16x2_pair_moe(r3_hi, wB3_0, wB3_1);

          const int sh = sub * 8;
          const uint32_t ew0 = (static_cast<uint32_t>((ws0 >> sh) & 0xFFu) - 127u) << 23;
          const uint32_t ew1 = (static_cast<uint32_t>((ws1 >> sh) & 0xFFu) - 127u) << 23;
          const uint32_t ew2 = (static_cast<uint32_t>((ws2 >> sh) & 0xFFu) - 127u) << 23;
          const uint32_t ew3 = (static_cast<uint32_t>((ws3 >> sh) & 0xFFu) - 127u) << 23;
          const int ao = sub * 32 + t4 * 4;

          #pragma unroll
          for (int mg = 0; mg < kMG; ++mg) {
            if (mg < n_mg) {
              const uint32_t raw_a0 = *reinterpret_cast<const uint32_t*>(curA + (mg * 8 + gid) * kAStride + ao);
              const uint32_t raw_a1 = *reinterpret_cast<const uint32_t*>(curA + (mg * 8 + gid) * kAStride + ao + 16);
              const uint32_t aa0 = cvt_e4m3x2_to_f16x2_moe(static_cast<uint16_t>(raw_a0 & 0xFFFFu));
              const uint32_t aa1 = cvt_e4m3x2_to_f16x2_moe(static_cast<uint16_t>(raw_a1 & 0xFFFFu));
              const uint32_t ab0 = cvt_e4m3x2_to_f16x2_moe(static_cast<uint16_t>(raw_a0 >> 16));
              const uint32_t ab1 = cvt_e4m3x2_to_f16x2_moe(static_cast<uint16_t>(raw_a1 >> 16));
              const uint32_t ea0 = static_cast<uint32_t>((as0[mg] >> sh) & 0xFFu) << 23;
              const uint32_t ea1 = static_cast<uint32_t>((as1[mg] >> sh) & 0xFFu) << 23;
              float p0, p1, p2, p3, q0, q1, q2, q3;
              hmma_k32_pair_moe(p0, p1, p2, p3, wA0_0, wA1_0, wA2_0, wA3_0, wA0_1, wA1_1, wA2_1, wA3_1, aa0, aa1, ab0, ab1);
              fma2_exact_rn_moe(acc[mg][0], acc[mg][1], p0, p1, __uint_as_float(ea0 + ew0), __uint_as_float(ea1 + ew0));
              fma2_exact_rn_moe(acc[mg][2], acc[mg][3], p2, p3, __uint_as_float(ea0 + ew1), __uint_as_float(ea1 + ew1));
              hmma_k32_pair_moe(q0, q1, q2, q3, wB0_0, wB1_0, wB2_0, wB3_0, wB0_1, wB1_1, wB2_1, wB3_1, aa0, aa1, ab0, ab1);
              fma2_exact_rn_moe(acc[mg][4], acc[mg][5], q0, q1, __uint_as_float(ea0 + ew2), __uint_as_float(ea1 + ew2));
              fma2_exact_rn_moe(acc[mg][6], acc[mg][7], q2, q3, __uint_as_float(ea0 + ew3), __uint_as_float(ea1 + ew3));
            }
          }
        }
      };

      if (__builtin_expect(fast, 1)) {
        if (active_mg == 1)                  run_fast(1);
        else if (kMG > 1 && active_mg == 2)  run_fast(2);
        else if (kMG > 2 && active_mg == 3)  run_fast(3);
        else                                 run_fast(kMG);
      } else {
        for (int sub = 0; sub < 8; ++sub) {
          const int bo = ((sub ^ gid) << 4) + t4 * 2;
          const uint16_t r0_lo = *reinterpret_cast<const uint16_t*>(curW + wr0 * 128 + bo);
          const uint16_t r1_lo = *reinterpret_cast<const uint16_t*>(curW + wr1 * 128 + bo);
          const uint16_t r0_hi = *reinterpret_cast<const uint16_t*>(curW + wr0 * 128 + bo + 8);
          const uint16_t r1_hi = *reinterpret_cast<const uint16_t*>(curW + wr1 * 128 + bo + 8);
          uint32_t wA0_0, wA1_0, wA2_0, wA3_0, wA0_1, wA1_1, wA2_1, wA3_1;
          unpack4_e2m1_to_f16x2_pair_moe(r0_lo, wA0_0, wA0_1);
          unpack4_e2m1_to_f16x2_pair_moe(r1_lo, wA1_0, wA1_1);
          unpack4_e2m1_to_f16x2_pair_moe(r0_hi, wA2_0, wA2_1);
          unpack4_e2m1_to_f16x2_pair_moe(r1_hi, wA3_0, wA3_1);
          const uint16_t r2_lo = *reinterpret_cast<const uint16_t*>(curW + wr2 * 128 + bo);
          const uint16_t r3_lo = *reinterpret_cast<const uint16_t*>(curW + wr3 * 128 + bo);
          const uint16_t r2_hi = *reinterpret_cast<const uint16_t*>(curW + wr2 * 128 + bo + 8);
          const uint16_t r3_hi = *reinterpret_cast<const uint16_t*>(curW + wr3 * 128 + bo + 8);
          uint32_t wB0_0, wB1_0, wB2_0, wB3_0, wB0_1, wB1_1, wB2_1, wB3_1;
          unpack4_e2m1_to_f16x2_pair_moe(r2_lo, wB0_0, wB0_1);
          unpack4_e2m1_to_f16x2_pair_moe(r3_lo, wB1_0, wB1_1);
          unpack4_e2m1_to_f16x2_pair_moe(r2_hi, wB2_0, wB2_1);
          unpack4_e2m1_to_f16x2_pair_moe(r3_hi, wB3_0, wB3_1);

          const int sh = sub * 8;
          const float sw0 = ue8m0_to_fp32(uint8_t((ws0 >> sh) & 0xFFu));
          const float sw1 = ue8m0_to_fp32(uint8_t((ws1 >> sh) & 0xFFu));
          const float sw2 = ue8m0_to_fp32(uint8_t((ws2 >> sh) & 0xFFu));
          const float sw3 = ue8m0_to_fp32(uint8_t((ws3 >> sh) & 0xFFu));
          const int ao = sub * 32 + t4 * 4;

          for (int mg = 0; mg < active_mg; ++mg) {
            const uint32_t raw_a0 = *reinterpret_cast<const uint32_t*>(curA + (mg * 8 + gid) * kAStride + ao);
            const uint32_t raw_a1 = *reinterpret_cast<const uint32_t*>(curA + (mg * 8 + gid) * kAStride + ao + 16);
            const uint32_t aa0 = cvt_e4m3x2_to_f16x2_moe(static_cast<uint16_t>(raw_a0 & 0xFFFFu));
            const uint32_t aa1 = cvt_e4m3x2_to_f16x2_moe(static_cast<uint16_t>(raw_a1 & 0xFFFFu));
            const uint32_t ab0 = cvt_e4m3x2_to_f16x2_moe(static_cast<uint16_t>(raw_a0 >> 16));
            const uint32_t ab1 = cvt_e4m3x2_to_f16x2_moe(static_cast<uint16_t>(raw_a1 >> 16));
            const float sa0 = ue8m0_to_fp32(uint8_t((as0[mg] >> sh) & 0xFFu));
            const float sa1 = ue8m0_to_fp32(uint8_t((as1[mg] >> sh) & 0xFFu));
            float p0, p1, p2, p3, q0, q1, q2, q3;
            hmma_k32_pair_moe(p0, p1, p2, p3, wA0_0, wA1_0, wA2_0, wA3_0, wA0_1, wA1_1, wA2_1, wA3_1, aa0, aa1, ab0, ab1);
            acc[mg][0] = scale_add_rn(acc[mg][0], p0, sa0, sw0);
            acc[mg][1] = scale_add_rn(acc[mg][1], p1, sa1, sw0);
            acc[mg][2] = scale_add_rn(acc[mg][2], p2, sa0, sw1);
            acc[mg][3] = scale_add_rn(acc[mg][3], p3, sa1, sw1);
            hmma_k32_pair_moe(q0, q1, q2, q3, wB0_0, wB1_0, wB2_0, wB3_0, wB0_1, wB1_1, wB2_1, wB3_1, aa0, aa1, ab0, ab1);
            acc[mg][4] = scale_add_rn(acc[mg][4], q0, sa0, sw2);
            acc[mg][5] = scale_add_rn(acc[mg][5], q1, sa1, sw2);
            acc[mg][6] = scale_add_rn(acc[mg][6], q2, sa0, sw3);
            acc[mg][7] = scale_add_rn(acc[mg][7], q3, sa1, sw3);
          }
        }
      }
      int tmp = cur; cur = nxt; nxt = pref; pref = tmp;
    }
    asm volatile("cp.async.wait_group 0;\n");

    const int c0 = n_tile + wr0, c1 = n_tile + wr1, c2 = n_tile + wr2, c3 = n_tile + wr3;
    #pragma unroll
    for (int mg = 0; mg < kMG; ++mg) {
      if (mg < active_mg) {
        const int r0 = mg * 8 + t0, r1 = mg * 8 + t1;
        if (r0 < m_valid) {
          if (c0 < N) out[int64_t(m_base + r0) * N + c0] = __float2bfloat16(acc[mg][0]);
          if (c1 < N) out[int64_t(m_base + r0) * N + c1] = __float2bfloat16(acc[mg][2]);
          if (c2 < N) out[int64_t(m_base + r0) * N + c2] = __float2bfloat16(acc[mg][4]);
          if (c3 < N) out[int64_t(m_base + r0) * N + c3] = __float2bfloat16(acc[mg][6]);
        }
        if (r1 < m_valid) {
          if (c0 < N) out[int64_t(m_base + r1) * N + c0] = __float2bfloat16(acc[mg][1]);
          if (c1 < N) out[int64_t(m_base + r1) * N + c1] = __float2bfloat16(acc[mg][3]);
          if (c2 < N) out[int64_t(m_base + r1) * N + c2] = __float2bfloat16(acc[mg][5]);
          if (c3 < N) out[int64_t(m_base + r1) * N + c3] = __float2bfloat16(acc[mg][7]);
        }
      }
    }
  }
#else
  asm volatile("trap;");
#endif
}

// SM90 Hopper v14c: 1-pass FP8 MMA (mma.sync.m16n8k32.e4m3) + 3-stage TMA Persistent MoE
//   - Branches ONCE outside the K-loop on active_mg (m_valid<=8 vs >8) for zero branch divergence
//   - Coalesced SMEM-staged uint4 BF16 epilogue (zero strided global writes)
//   - Complete extreme UE8M0 (<73 / >179 / 0 / 255) safe fallback -> strict 0-bit-diff vs SM100!
template <int kBM, int LB>
__global__ void __launch_bounds__(128, LB)
block32_mxfp4_sm90_fp8_v14c_kernel(
    const __grid_constant__ CUtensorMap tmap_w,
    const uint8_t* __restrict__ a, const uint8_t* __restrict__ a_scale, const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_local, __nv_bfloat16* __restrict__ out,
    int N, int K, int num_m_tiles, int num_n_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  static_assert(kBM == 8 || kBM == 16 || kBM == 32);
  constexpr int kBN = 128, kStages = 3, kWStageBytes = 16384, kAStride = 272;
  constexpr int kMG = kBM / 8;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  const int k_blocks = K >> 5, k_chunks = K >> 8;
  if (k_chunks <= 0) return;

  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sA = sW + kStages * kWStageBytes;
  uint8_t* sWS = sA + kStages * kBM * kAStride;
  uint8_t* sAS = sWS + kStages * kBN * 8;
  uint64_t* tma_mbar = reinterpret_cast<uint64_t*>(sAS + kStages * kBM * 8);

  const uint32_t sW0 = static_cast<uint32_t>(__cvta_generic_to_shared(sW));
  const uint32_t mbar0 = static_cast<uint32_t>(__cvta_generic_to_shared(tma_mbar));
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < kStages; ++s) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mbar0 + s * 8));
  }
  __syncthreads();

  uint32_t tma_ph = 0u;
  const int total_tiles = num_n_tiles * num_m_tiles;
  const int wr0 = warp * 32 + gid, wr1 = wr0 + 8, wr2 = wr0 + 16, wr3 = wr0 + 24;
  const int t0 = t4 * 2, t1 = t0 + 1;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    const int m_tile_idx = tile_id / num_n_tiles;
    const int e = tile_expert[m_tile_idx];
    if (e < 0) continue;
    const int n_tile = (tile_id - m_tile_idx * num_n_tiles) * kBN;
    const int m_base = expert_offsets[e] + tile_m_local[m_tile_idx];
    const int m_valid = min(kBM, expert_offsets[e + 1] - m_base);
    if (m_valid <= 0) continue;

    const int active_mg = min(kMG, (m_valid + 7) >> 3);
    const uint8_t* ws_e = w_scale + int64_t(e) * N * k_blocks;

    auto issue_stage = [&](int slot, int chunk) {
      if (tid == 0) {
        uint32_t ma = mbar0 + slot * 8;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;\n" :: "r"(ma) : "memory");
        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%3,%4,%5}], [%2];\n"
                     :: "r"(sW0 + slot * kWStageBytes), "l"(&tmap_w), "r"(ma),
                        "r"(chunk * 128), "r"(n_tile), "r"(e) : "memory");
      }
      {
        const int c16 = (tid & 15) << 4;
        const int r_init = tid >> 4;
        #pragma unroll
        for (int r = r_init; r < kBM; r += 8) {
          if (r < m_valid) {
            cp_async16_z(sA + (slot * kBM + r) * kAStride + c16,
                         a + int64_t(m_base + r) * K + chunk * 256 + c16, true);
          } else if (r < ((m_valid + 7) & ~7)) {
            cp_async16_z(sA + (slot * kBM + r) * kAStride + c16, a, false);
          }
        }
      }
      {
        const bool ok_w = (n_tile + tid < N);
        cp_async8_ca_z(sWS + (slot * kBN + tid) * 8,
                       ok_w ? (ws_e + int64_t(n_tile + tid) * k_blocks + chunk * 8) : ws_e, ok_w);
      }
      if (tid < kBM) {
        const bool ok_a = (tid < m_valid);
        cp_async8_ca_z(sAS + (slot * kBM + tid) * 8,
                       ok_a ? (a_scale + int64_t(m_base + tid) * k_blocks + chunk * 8) : a_scale, ok_a);
      }
      asm volatile("cp.async.commit_group;\n");
    };

    __syncthreads();
    issue_stage(0, 0);
    if (k_chunks > 1) issue_stage(1, 1);
    else asm volatile("cp.async.commit_group;\n");

    float acc[kMG][8];
    #pragma unroll
    for (int mg = 0; mg < kMG; ++mg)
      #pragma unroll
      for (int q = 0; q < 8; ++q) acc[mg][q] = 0.0f;

    int cur = 0, nxt = 1, pref = 2;

    auto run_loop = [&]<int kActMG>() {
      int slow_chunk = k_chunks;
      for (int chunk = 0; chunk < k_chunks; ++chunk) {
        tc_mbar_wait(mbar0 + cur * 8, (tma_ph >> cur) & 1u);
        tma_ph ^= (1u << cur);
        asm volatile("cp.async.wait_group 1;\n");
        const uint8_t* curWS = sWS + cur * kBN * 8;
        const uint8_t* curAS = sAS + cur * kBM * 8;
        bool my_safe = (n_tile + tid >= N) ||
                       u64_scales_safe_swar_moe(*reinterpret_cast<const uint64_t*>(curWS + tid * 8));
        if (tid < m_valid) {
          my_safe &= u64_scales_safe_swar_moe(*reinterpret_cast<const uint64_t*>(curAS + tid * 8));
        }
        const bool cta_safe = __syncthreads_and(my_safe);
        if (chunk + 2 < k_chunks) issue_stage(pref, chunk + 2);
        else asm volatile("cp.async.commit_group;\n");

        if (__builtin_expect(!cta_safe, 0)) {
          slow_chunk = chunk;
          break;
        }

        const uint8_t* curW = sW + cur * kWStageBytes;
        const uint8_t* curA = sA + cur * kBM * kAStride;
        const uint64_t ws0 = *reinterpret_cast<const uint64_t*>(curWS + wr0 * 8);
        const uint64_t ws1 = *reinterpret_cast<const uint64_t*>(curWS + wr1 * 8);
        const uint64_t ws2 = *reinterpret_cast<const uint64_t*>(curWS + wr2 * 8);
        const uint64_t ws3 = *reinterpret_cast<const uint64_t*>(curWS + wr3 * 8);
        uint64_t as0[kActMG], as1[kActMG];
        #pragma unroll
        for (int mg = 0; mg < kActMG; ++mg) {
          as0[mg] = *reinterpret_cast<const uint64_t*>(curAS + (mg * 8 + t0) * 8);
          as1[mg] = *reinterpret_cast<const uint64_t*>(curAS + (mg * 8 + t1) * 8);
        }

        #pragma unroll 8
        for (int sub = 0; sub < 8; ++sub) {
          const int bo = ((sub ^ gid) << 4) + t4 * 2, sh = sub * 8, ao = sub * 32 + t4 * 4;
          const uint32_t wA0 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr0 * 128 + bo));
          const uint32_t wA1 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr1 * 128 + bo));
          const uint32_t wA2 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr0 * 128 + bo + 8));
          const uint32_t wA3 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr1 * 128 + bo + 8));
          const uint32_t wB0 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr2 * 128 + bo));
          const uint32_t wB1 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr3 * 128 + bo));
          const uint32_t wB2 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr2 * 128 + bo + 8));
          const uint32_t wB3 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr3 * 128 + bo + 8));
          const uint32_t ew0 = (static_cast<uint32_t>((ws0 >> sh) & 0xFFu) - 127u) << 23;
          const uint32_t ew1 = (static_cast<uint32_t>((ws1 >> sh) & 0xFFu) - 127u) << 23;
          const uint32_t ew2 = (static_cast<uint32_t>((ws2 >> sh) & 0xFFu) - 127u) << 23;
          const uint32_t ew3 = (static_cast<uint32_t>((ws3 >> sh) & 0xFFu) - 127u) << 23;
          #pragma unroll
          for (int mg = 0; mg < kActMG; ++mg) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(curA + (mg * 8 + gid) * kAStride + ao);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(curA + (mg * 8 + gid) * kAStride + ao + 16);
            const uint32_t ea0 = static_cast<uint32_t>((as0[mg] >> sh) & 0xFFu) << 23;
            const uint32_t ea1 = static_cast<uint32_t>((as1[mg] >> sh) & 0xFFu) << 23;
            float p0, p1, p2, p3, q0, q1, q2, q3;
            asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                : "=f"(p0), "=f"(p1), "=f"(p2), "=f"(p3)
                : "r"(wA0), "r"(wA1), "r"(wA2), "r"(wA3), "r"(a0), "r"(a1), "f"(0.0f));
            asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                : "=f"(q0), "=f"(q1), "=f"(q2), "=f"(q3)
                : "r"(wB0), "r"(wB1), "r"(wB2), "r"(wB3), "r"(a0), "r"(a1), "f"(0.0f));
            fma2_exact_rn_moe(acc[mg][0], acc[mg][1], p0, p1, __uint_as_float(ea0 + ew0), __uint_as_float(ea1 + ew0));
            fma2_exact_rn_moe(acc[mg][2], acc[mg][3], p2, p3, __uint_as_float(ea0 + ew1), __uint_as_float(ea1 + ew1));
            fma2_exact_rn_moe(acc[mg][4], acc[mg][5], q0, q1, __uint_as_float(ea0 + ew2), __uint_as_float(ea1 + ew2));
            fma2_exact_rn_moe(acc[mg][6], acc[mg][7], q2, q3, __uint_as_float(ea0 + ew3), __uint_as_float(ea1 + ew3));
          }
        }
        int tmp = cur; cur = nxt; nxt = pref; pref = tmp;
      }

      if (__builtin_expect(slow_chunk < k_chunks, 0)) {
        for (int chunk = slow_chunk; chunk < k_chunks; ++chunk) {
          if (chunk > slow_chunk) {
            tc_mbar_wait(mbar0 + cur * 8, (tma_ph >> cur) & 1u);
            tma_ph ^= (1u << cur);
            asm volatile("cp.async.wait_group 1;\n");
            __syncthreads();
            if (chunk + 2 < k_chunks) issue_stage(pref, chunk + 2);
            else asm volatile("cp.async.commit_group;\n");
          }
          const uint8_t* curW = sW + cur * kWStageBytes;
          const uint8_t* curA = sA + cur * kBM * kAStride;
          const uint8_t* curWS = sWS + cur * kBN * 8;
          const uint8_t* curAS = sAS + cur * kBM * 8;
          const uint64_t ws0 = *reinterpret_cast<const uint64_t*>(curWS + wr0 * 8);
          const uint64_t ws1 = *reinterpret_cast<const uint64_t*>(curWS + wr1 * 8);
          const uint64_t ws2 = *reinterpret_cast<const uint64_t*>(curWS + wr2 * 8);
          const uint64_t ws3 = *reinterpret_cast<const uint64_t*>(curWS + wr3 * 8);
          uint64_t as0[kActMG], as1[kActMG];
          #pragma unroll
          for (int mg = 0; mg < kActMG; ++mg) {
            as0[mg] = *reinterpret_cast<const uint64_t*>(curAS + (mg * 8 + t0) * 8);
            as1[mg] = *reinterpret_cast<const uint64_t*>(curAS + (mg * 8 + t1) * 8);
          }
          #pragma unroll 1
          for (int sub = 0; sub < 8; ++sub) {
            const int bo = ((sub ^ gid) << 4) + t4 * 2, sh = sub * 8, ao = sub * 32 + t4 * 4;
            const uint32_t wA0 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr0 * 128 + bo));
            const uint32_t wA1 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr1 * 128 + bo));
            const uint32_t wA2 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr0 * 128 + bo + 8));
            const uint32_t wA3 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr1 * 128 + bo + 8));
            const uint32_t wB0 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr2 * 128 + bo));
            const uint32_t wB1 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr3 * 128 + bo));
            const uint32_t wB2 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr2 * 128 + bo + 8));
            const uint32_t wB3 = unpack4_e2m1_prmt2(*reinterpret_cast<const uint16_t*>(curW + wr3 * 128 + bo + 8));
            const float sw0 = ue8m0_to_fp32(uint8_t((ws0 >> sh) & 0xFFu));
            const float sw1 = ue8m0_to_fp32(uint8_t((ws1 >> sh) & 0xFFu));
            const float sw2 = ue8m0_to_fp32(uint8_t((ws2 >> sh) & 0xFFu));
            const float sw3 = ue8m0_to_fp32(uint8_t((ws3 >> sh) & 0xFFu));
            #pragma unroll
            for (int mg = 0; mg < kActMG; ++mg) {
              const uint32_t a0 = *reinterpret_cast<const uint32_t*>(curA + (mg * 8 + gid) * kAStride + ao);
              const uint32_t a1 = *reinterpret_cast<const uint32_t*>(curA + (mg * 8 + gid) * kAStride + ao + 16);
              const float sa0 = ue8m0_to_fp32(uint8_t((as0[mg] >> sh) & 0xFFu));
              const float sa1 = ue8m0_to_fp32(uint8_t((as1[mg] >> sh) & 0xFFu));
              float p0, p1, p2, p3, q0, q1, q2, q3;
              asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                  : "=f"(p0), "=f"(p1), "=f"(p2), "=f"(p3)
                  : "r"(wA0), "r"(wA1), "r"(wA2), "r"(wA3), "r"(a0), "r"(a1), "f"(0.0f));
              asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                  : "=f"(q0), "=f"(q1), "=f"(q2), "=f"(q3)
                  : "r"(wB0), "r"(wB1), "r"(wB2), "r"(wB3), "r"(a0), "r"(a1), "f"(0.0f));
              acc[mg][0] = scale_add_rn(acc[mg][0], p0, sa0, sw0);
              acc[mg][1] = scale_add_rn(acc[mg][1], p1, sa1, sw0);
              acc[mg][2] = scale_add_rn(acc[mg][2], p2, sa0, sw1);
              acc[mg][3] = scale_add_rn(acc[mg][3], p3, sa1, sw1);
              acc[mg][4] = scale_add_rn(acc[mg][4], q0, sa0, sw2);
              acc[mg][5] = scale_add_rn(acc[mg][5], q1, sa1, sw2);
              acc[mg][6] = scale_add_rn(acc[mg][6], q2, sa0, sw3);
              acc[mg][7] = scale_add_rn(acc[mg][7], q3, sa1, sw3);
            }
          }
          int tmp = cur; cur = nxt; nxt = pref; pref = tmp;
        }
      }
    };

    if constexpr (kMG == 1) {
      run_loop.template operator()<1>();
    } else if constexpr (kMG == 2) {
      if (m_valid <= 8) run_loop.template operator()<1>();
      else              run_loop.template operator()<2>();
    } else {
      if (active_mg == 1)      run_loop.template operator()<1>();
      else if (active_mg == 2) run_loop.template operator()<2>();
      else if (active_mg == 3) run_loop.template operator()<3>();
      else                     run_loop.template operator()<4>();
    }
    asm volatile("cp.async.wait_group 0;\n");

    // Coalesced SMEM-staged uint4 BF16 epilogue (with safe tail for arbitrary N)
    __syncthreads();
    __nv_bfloat16* sOut = reinterpret_cast<__nv_bfloat16*>(sW);
    #pragma unroll
    for (int mg = 0; mg < kMG; ++mg) {
      if (mg < active_mg) {
        const int r0 = mg * 8 + t0, r1 = mg * 8 + t1;
        sOut[r0 * 128 + wr0] = __float2bfloat16(acc[mg][0]); sOut[r1 * 128 + wr0] = __float2bfloat16(acc[mg][1]);
        sOut[r0 * 128 + wr1] = __float2bfloat16(acc[mg][2]); sOut[r1 * 128 + wr1] = __float2bfloat16(acc[mg][3]);
        sOut[r0 * 128 + wr2] = __float2bfloat16(acc[mg][4]); sOut[r1 * 128 + wr2] = __float2bfloat16(acc[mg][5]);
        sOut[r0 * 128 + wr3] = __float2bfloat16(acc[mg][6]); sOut[r1 * 128 + wr3] = __float2bfloat16(acc[mg][7]);
      }
    }
    __syncthreads();
    for (int i = tid; i < m_valid * 16; i += 128) {
      const int r = i >> 4, col = (i & 15) << 3;
      __nv_bfloat16* dst = out + int64_t(m_base + r) * N + n_tile + col;
      if (n_tile + col + 7 < N && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0)) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(sOut + r * 128 + col);
      } else {
        for (int j = 0; j < 8; ++j) {
          if (n_tile + col + j < N) dst[j] = sOut[r * 128 + col + j];
        }
      }
    }
  }
#else
  asm volatile("trap;");
#endif
}

struct TcTmapKey {
  uintptr_t ptr; int E, N, K;
  bool operator==(const TcTmapKey& o) const { return ptr == o.ptr && E == o.E && N == o.N && K == o.K; }
};
struct TcTmapKeyHash {
  size_t operator()(const TcTmapKey& k) const {
    return std::hash<uintptr_t>()(k.ptr) ^ (size_t(k.E)<<1) ^ (size_t(k.N)<<11) ^ (size_t(k.K)<<23);
  }
};

using CuTmapEncodeFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

CuTmapEncodeFn get_moe_tmap_encode_fn() {
  static CuTmapEncodeFn encode_fn = []() -> CuTmapEncodeFn {
    void* sym = dlsym(RTLD_DEFAULT, "cuTensorMapEncodeTiled");
    if (!sym) {
      void* handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
      if (!handle) handle = dlopen("libcuda.so.1", RTLD_LAZY);
      if (handle) sym = dlsym(handle, "cuTensorMapEncodeTiled");
    }
    return reinterpret_cast<CuTmapEncodeFn>(sym);
  }();
  return encode_fn;
}

bool get_or_make_tc_tmap_w(const void* w_ptr, int E, int N, int K, CUtensorMap& out_tmap) {
  auto encode_fn = get_moe_tmap_encode_fn();
  if (!encode_fn) return false;
  static std::mutex mu;
  static std::unordered_map<TcTmapKey, CUtensorMap, TcTmapKeyHash> cache;
  TcTmapKey key{reinterpret_cast<uintptr_t>(w_ptr), E, N, K};
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) { out_tmap = it->second; return true; }
  }
  CUtensorMap tmap{};
  cuuint64_t gdim[3] = {cuuint64_t(K), cuuint64_t(N), cuuint64_t(E)};
  cuuint64_t gstride[2] = {cuuint64_t(K / 2), cuuint64_t(N) * cuuint64_t(K / 2)};
  cuuint32_t bdim[3] = {128u, 128u, 1u};
  cuuint32_t estride[3] = {1u, 1u, 1u};
  CUresult res = encode_fn(
      &tmap, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 3, const_cast<void*>(w_ptr),
      gdim, gstride, bdim, estride, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (res != CUDA_SUCCESS) return false;
  {
    std::lock_guard<std::mutex> lk(mu);
    cache[key] = tmap;
  }
  out_tmap = tmap;
  return true;
}

bool get_or_make_sm90_v11_tmap_w(const void* w_ptr, int E, int N, int K, CUtensorMap& out_tmap) {
  auto encode_fn = get_moe_tmap_encode_fn();
  if (!encode_fn) return false;
  static std::mutex mu;
  static std::unordered_map<TcTmapKey, CUtensorMap, TcTmapKeyHash> cache;
  TcTmapKey key{reinterpret_cast<uintptr_t>(w_ptr), E, N, K};
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) { out_tmap = it->second; return true; }
  }
  CUtensorMap tmap{};
  cuuint64_t gdim[3] = {cuuint64_t(K / 2), cuuint64_t(N), cuuint64_t(E)};
  cuuint64_t gstride[2] = {cuuint64_t(K / 2), cuuint64_t(N) * cuuint64_t(K / 2)};
  cuuint32_t bdim[3] = {128u, 128u, 1u};
  cuuint32_t estride[3] = {1u, 1u, 1u};
  CUresult res = encode_fn(
      &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(w_ptr),
      gdim, gstride, bdim, estride, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (res != CUDA_SUCCESS) return false;
  {
    std::lock_guard<std::mutex> lk(mu);
    cache[key] = tmap;
  }
  out_tmap = tmap;
  return true;
}

} // namespace

torch::Tensor block32_mxfp4_grouped_mm_impl(
    torch::Tensor a,
    torch::Tensor a_scale,
    torch::Tensor w,
    torch::Tensor w_scale,
    torch::Tensor expert_offsets,
    torch::Tensor tile_expert,
    torch::Tensor tile_m_local,
    int64_t tile_m) {
  c10::cuda::CUDAGuard device_guard(a.device());
  int M_total = a.size(0);
  int K = a.size(1);
  int N = w.size(1);
  int num_m_tiles = tile_expert.size(0);
  auto out = torch::empty({M_total, N}, a.options().dtype(torch::kBFloat16));
  if (num_m_tiles == 0 || M_total == 0) return out;
  auto stream = c10::cuda::getCurrentCUDAStream();
  dim3 grid(num_m_tiles, (N + 63) / 64);
  dim3 block(128);
  bool can_v4 = (K % 256 == 0)
      && ((reinterpret_cast<uintptr_t>(a.data_ptr()) & 15) == 0)
      && ((reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0)
      && ((reinterpret_cast<uintptr_t>(a_scale.data_ptr()) & 7) == 0)
      && ((reinterpret_cast<uintptr_t>(w_scale.data_ptr()) & 7) == 0);
  const int dev = a.device().index();
  const uint32_t dev_bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;

  static int cc_major_cache[32] = {};
  static int num_sms_cache[32] = {};
  static bool disable_tc = (std::getenv("VLLM_BI_MOE_DISABLE_TCGEN05") != nullptr &&
                            std::getenv("VLLM_BI_MOE_DISABLE_TCGEN05")[0] == '1');
  static bool disable_v10 = (std::getenv("VLLM_BI_MOE_DISABLE_V10") != nullptr &&
                             std::getenv("VLLM_BI_MOE_DISABLE_V10")[0] == '1');
  static bool disable_sm90_v11 = (std::getenv("VLLM_BI_MOE_DISABLE_SM90_V11") != nullptr &&
                                  std::getenv("VLLM_BI_MOE_DISABLE_SM90_V11")[0] == '1');
  static bool disable_sm90_v14 = (std::getenv("VLLM_BI_MOE_DISABLE_SM90_V14") != nullptr &&
                                  std::getenv("VLLM_BI_MOE_DISABLE_SM90_V14")[0] == '1');
  int cc_major = 0, num_sms = 148;
  if (dev >= 0 && dev < 32) {
    if (cc_major_cache[dev] == 0) {
      cudaDeviceGetAttribute(&cc_major_cache[dev], cudaDevAttrComputeCapabilityMajor, dev);
      cudaDeviceGetAttribute(&num_sms_cache[dev], cudaDevAttrMultiProcessorCount, dev);
    }
    cc_major = cc_major_cache[dev];
    num_sms = num_sms_cache[dev];
  }

  // SM100 (Blackwell): hardware TMA 16U4_ALIGN16B + tcgen05 (v10c bm8 / v8 bm16 / v10b bm32)
  bool can_tcgen05 = (cc_major >= 10) && !disable_tc
      && (tile_m == 8 || tile_m == 16 || (tile_m == 32 && !disable_v10))
      && (K % 256 == 0)
      && a.is_contiguous() && w.is_contiguous() && a_scale.is_contiguous() && w_scale.is_contiguous()
      && ((reinterpret_cast<uintptr_t>(w.data_ptr()) & 31) == 0)
      && ((reinterpret_cast<uintptr_t>(a.data_ptr()) & 15) == 0)
      && ((reinterpret_cast<uintptr_t>(a_scale.data_ptr()) & 7) == 0)
      && ((reinterpret_cast<uintptr_t>(w_scale.data_ptr()) & 7) == 0);
  if (can_tcgen05) {
    CUtensorMap tmap_w{};
    if (get_or_make_tc_tmap_w(w.data_ptr(), w.size(0), N, K, tmap_w)) {
      const int num_n_tiles = (N + 127) / 128;
      const int total_tiles = num_n_tiles * num_m_tiles;
      const int grid_x = std::min(total_tiles, num_sms * 3);
      const bool use32 = (K % 1024 == 0)
          && ((reinterpret_cast<uintptr_t>(a_scale.data_ptr()) & 15) == 0)
          && ((reinterpret_cast<uintptr_t>(w_scale.data_ptr()) & 15) == 0);
      auto launch_tc = [&](auto fn, int smem, uint32_t& mask) {
        if (!dev_bit || (mask & dev_bit) == 0) {
          C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
          mask |= dev_bit;
        }
        fn<<<grid_x, block, smem, stream>>>(
            tmap_w,
            reinterpret_cast<const uint8_t*>(a.data_ptr()),
            reinterpret_cast<const uint8_t*>(a_scale.data_ptr()),
            reinterpret_cast<const uint8_t*>(w_scale.data_ptr()),
            expert_offsets.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(),
            tile_m_local.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            N, K, num_m_tiles, num_n_tiles);
      };
      static uint32_t m8_v10c = 0, m8_32 = 0, m8_16 = 0, m16_v10c = 0, m16_32 = 0, m16_16 = 0, m32_v10b = 0;
      if (tile_m == 8) {
        if (!disable_v10) {
          launch_tc(block32_mxfp4_tcgen05_v10c_bm8_kernel, 3*16384 + 3*(4*8*32) + 2*(128+8)*8 + 64 + 256, m8_v10c);
        } else if (use32) {
          launch_tc(block32_mxfp4_tcgen05_tma_v8_kernel<8, 3, true>,  3*16384 + 3*1024 + 2*128*32 + 2*32*8*4  + 2*16*32 + 128, m8_32);
        } else {
          launch_tc(block32_mxfp4_tcgen05_tma_v8_kernel<8, 3, false>, 3*16384 + 3*1024 + 2*128*16 + 2*16*8*4  + 2*16*16 + 128, m8_16);
        }
      } else if (tile_m == 16) {
        if (!disable_v10) {
          launch_tc(block32_mxfp4_tcgen05_v10c_bm16_kernel, 3*16384 + 3*(4*16*32) + 2*(128+16)*8 + 64 + 256, m16_v10c);
        } else if (use32) {
          launch_tc(block32_mxfp4_tcgen05_tma_v8_kernel<16, 3, true>,  3*16384 + 3*2048 + 2*128*32 + 2*32*16*4 + 2*16*32 + 128, m16_32);
        } else {
          launch_tc(block32_mxfp4_tcgen05_tma_v8_kernel<16, 3, false>, 3*16384 + 3*2048 + 2*128*16 + 2*16*16*4 + 2*16*16 + 128, m16_16);
        }
      } else {
        launch_tc(block32_mxfp4_tcgen05_v10b_bm32_kernel, 3*16384 + 3*(4*32*32) + 2*(128+32)*8 + 64 + 256, m32_v10b);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return out;
    }
  }

  // SM90 (Hopper): 1-pass FP8 MMA + 3-stage TMA Persistent MoE (v14c, fallback v11b)
  bool can_sm90_v11 = (cc_major == 9) && !disable_sm90_v11 && can_v4
      && (tile_m == 8 || tile_m == 16 || tile_m == 32)
      && a.is_contiguous() && w.is_contiguous() && a_scale.is_contiguous() && w_scale.is_contiguous();
  if (can_sm90_v11) {
    CUtensorMap tmap_w{};
    if (get_or_make_sm90_v11_tmap_w(w.data_ptr(), w.size(0), N, K, tmap_w)) {
      const int num_n_tiles = (N + 127) / 128;
      const int total_tiles = num_n_tiles * num_m_tiles;
      auto launch_v11 = [&](auto fn, int BM_v, int lb, uint32_t& mask) {
        const int smem = 3 * (16384 + BM_v * 272 + 128 * 8 + BM_v * 8) + 128;
        if (!dev_bit || (mask & dev_bit) == 0) {
          C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
          mask |= dev_bit;
        }
        fn<<<std::min(total_tiles, num_sms * lb), 128, smem, stream>>>(
            tmap_w,
            reinterpret_cast<const uint8_t*>(a.data_ptr()),
            reinterpret_cast<const uint8_t*>(a_scale.data_ptr()),
            reinterpret_cast<const uint8_t*>(w_scale.data_ptr()),
            expert_offsets.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(),
            tile_m_local.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            N, K, num_m_tiles, num_n_tiles);
      };
      static uint32_t m90_v14_8 = 0, m90_v14_16 = 0, m90_v14_32 = 0;
      static uint32_t m90_8 = 0, m90_16 = 0, m90_32 = 0;
      if (!disable_sm90_v14) {
        if (tile_m == 8)       launch_v11(block32_mxfp4_sm90_fp8_v14c_kernel<8, 3>, 8, 3, m90_v14_8);
        else if (tile_m == 16) launch_v11(block32_mxfp4_sm90_fp8_v14c_kernel<16, 3>, 16, 3, m90_v14_16);
        else                   launch_v11(block32_mxfp4_sm90_fp8_v14c_kernel<32, 2>, 32, 2, m90_v14_32);
      } else {
        if (tile_m == 8)       launch_v11(block32_mxfp4_sm90_hmma_v11b_kernel<8, 3>, 8, 3, m90_8);
        else if (tile_m == 16) launch_v11(block32_mxfp4_sm90_hmma_v11b_kernel<16, 3>, 16, 3, m90_16);
        else                   launch_v11(block32_mxfp4_sm90_hmma_v11b_kernel<32, 2>, 32, 2, m90_32);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return out;
    }
  }

  if (can_v4 && tile_m == 8) {
    dim3 grid_v7((N + 127) / 128, num_m_tiles);
    constexpr int smem = 2 * (8 * 272 + 128 * 144 + 8 * 8 + 128 * 8);
    auto k = block32_mxfp4_grouped_mm_v7_kernel<8, 4>;
    static uint32_t mask_v7_8 = 0;
    if (!dev_bit || (mask_v7_8 & dev_bit) == 0) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      mask_v7_8 |= dev_bit;
    }
    k<<<grid_v7, block, smem, stream>>>(
        reinterpret_cast<const uint8_t*>(a.data_ptr()),
        reinterpret_cast<const uint8_t*>(a_scale.data_ptr()),
        reinterpret_cast<const uint8_t*>(w.data_ptr()),
        reinterpret_cast<const uint8_t*>(w_scale.data_ptr()),
        expert_offsets.data_ptr<int32_t>(),
        tile_expert.data_ptr<int32_t>(),
        tile_m_local.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        N, K, num_m_tiles);
  } else if (can_v4 && tile_m == 16) {
    dim3 grid_v7((N + 127) / 128, num_m_tiles);
    constexpr int smem = 2 * (16 * 272 + 128 * 144 + 16 * 8 + 128 * 8);
    auto k = block32_mxfp4_grouped_mm_v7_kernel<16, 3>;
    static uint32_t mask_v7_16 = 0;
    if (!dev_bit || (mask_v7_16 & dev_bit) == 0) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      mask_v7_16 |= dev_bit;
    }
    k<<<grid_v7, block, smem, stream>>>(
        reinterpret_cast<const uint8_t*>(a.data_ptr()),
        reinterpret_cast<const uint8_t*>(a_scale.data_ptr()),
        reinterpret_cast<const uint8_t*>(w.data_ptr()),
        reinterpret_cast<const uint8_t*>(w_scale.data_ptr()),
        expert_offsets.data_ptr<int32_t>(),
        tile_expert.data_ptr<int32_t>(),
        tile_m_local.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        N, K, num_m_tiles);
  } else if (can_v4 && tile_m == 32) {
    dim3 grid_v4((N + 63) / 64, num_m_tiles);
    constexpr int smem = 3 * (32 * 272 + 64 * 144 + 32 * 8 + 64 * 8);
    auto k = block32_mxfp4_grouped_mm_v4_kernel<32, 3>;
    static uint32_t mask_v4_32 = 0;
    if (!dev_bit || (mask_v4_32 & dev_bit) == 0) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      mask_v4_32 |= dev_bit;
    }
    k<<<grid_v4, block, smem, stream>>>(
        reinterpret_cast<const uint8_t*>(a.data_ptr()),
        reinterpret_cast<const uint8_t*>(a_scale.data_ptr()),
        reinterpret_cast<const uint8_t*>(w.data_ptr()),
        reinterpret_cast<const uint8_t*>(w_scale.data_ptr()),
        expert_offsets.data_ptr<int32_t>(),
        tile_expert.data_ptr<int32_t>(),
        tile_m_local.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        N, K, num_m_tiles);
  } else {
    TORCH_CHECK(tile_m == 16, "Fallback v3 kernel requires tile_m == 16");
    block32_mxfp4_grouped_mm_v3_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(a.data_ptr()),
        reinterpret_cast<const uint8_t*>(a_scale.data_ptr()),
        reinterpret_cast<const uint8_t*>(w.data_ptr()),
        reinterpret_cast<const uint8_t*>(w_scale.data_ptr()),
        expert_offsets.data_ptr<int32_t>(),
        tile_expert.data_ptr<int32_t>(),
        tile_m_local.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        N, K, num_m_tiles);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor block32_mxfp4_grouped_mm(
    torch::Tensor a,
    torch::Tensor a_scale,
    torch::Tensor w,
    torch::Tensor w_scale,
    torch::Tensor expert_offsets,
    torch::Tensor tile_expert,
    torch::Tensor tile_m_local) {
  return block32_mxfp4_grouped_mm_impl(
      a, a_scale, w, w_scale, expert_offsets, tile_expert, tile_m_local, 16);
}

torch::Tensor block32_mxfp4_grouped_mm_v4(
    torch::Tensor a,
    torch::Tensor a_scale,
    torch::Tensor w,
    torch::Tensor w_scale,
    torch::Tensor expert_offsets,
    torch::Tensor tile_expert,
    torch::Tensor tile_m_local,
    int64_t tile_m) {
  return block32_mxfp4_grouped_mm_impl(
      a, a_scale, w, w_scale, expert_offsets, tile_expert, tile_m_local, tile_m);
}

// Zero-sync, CUDA-Graph-capturable schedule builder from sorted expert IDs.
// `sorted_experts` has length `total_slots`; valid entries are in [0, E-1]
// in non-decreasing order, followed by sentinel `E` for non-local slots.
// `order` maps packed row index i -> original slot index in [0, total_slots-1].
// Outputs:
//   - expert_offsets[E + 1]
//   - tile_expert[max_tiles] (padded with -1 for unused tiles)
//   - tile_m_local[max_tiles]
//   - slot_to_packed[total_slots] (-1 for non-local slots)
__global__ void block32_count_and_invert_kernel(
    const int64_t* __restrict__ sorted_experts,
    const int64_t* __restrict__ order,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ slot_to_packed,
    int total_slots,
    int E) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total_slots) return;
  int64_t e = sorted_experts[i];
  int64_t orig_slot = order[i];
  if (e >= 0 && e < E) {
    atomicAdd(&counts[e], 1);
    slot_to_packed[orig_slot] = i;
  } else {
    slot_to_packed[orig_slot] = -1;
  }
}

__global__ void block32_build_tiles_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_local,
    int E,
    int max_tiles,
    int tile_m) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int offset = 0;
  int tile_idx = 0;
  expert_offsets[0] = 0;
  for (int e = 0; e < E; ++e) {
    int c = counts[e];
    offset += c;
    expert_offsets[e + 1] = offset;
    for (int m = 0; m < c; m += tile_m) {
      if (tile_idx < max_tiles) {
        tile_expert[tile_idx] = e;
        tile_m_local[tile_idx] = m;
        ++tile_idx;
      }
    }
  }
  for (; tile_idx < max_tiles; ++tile_idx) {
    tile_expert[tile_idx] = -1;
    tile_m_local[tile_idx] = 0;
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
block32_build_schedule_from_sorted(
    torch::Tensor sorted_experts,
    torch::Tensor order,
    int64_t E,
    int64_t max_tiles) {
  c10::cuda::CUDAGuard device_guard(sorted_experts.device());
  auto opts_i32 = sorted_experts.options().dtype(torch::kInt32);
  int total_slots = sorted_experts.size(0);
  auto counts = torch::zeros({E}, opts_i32);
  auto expert_offsets = torch::empty({E + 1}, opts_i32);
  auto tile_expert = torch::empty({max_tiles}, opts_i32);
  auto tile_m_local = torch::empty({max_tiles}, opts_i32);
  auto slot_to_packed = torch::empty({total_slots}, opts_i32);
  auto stream = c10::cuda::getCurrentCUDAStream();
  if (total_slots > 0) {
    int threads = 256;
    int blocks = (total_slots + threads - 1) / threads;
    block32_count_and_invert_kernel<<<blocks, threads, 0, stream>>>(
        sorted_experts.data_ptr<int64_t>(),
        order.data_ptr<int64_t>(),
        counts.data_ptr<int32_t>(),
        slot_to_packed.data_ptr<int32_t>(),
        total_slots,
        static_cast<int>(E));
  }
  block32_build_tiles_kernel<<<1, 1, 0, stream>>>(
      counts.data_ptr<int32_t>(),
      expert_offsets.data_ptr<int32_t>(),
      tile_expert.data_ptr<int32_t>(),
      tile_m_local.data_ptr<int32_t>(),
      static_cast<int>(E),
      static_cast<int>(max_tiles),
      16);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(expert_offsets, tile_expert, tile_m_local, slot_to_packed);
}

// Vectorized 128-bit (8 x bf16) zero-sync strict fixed-slot-order (k=0..topk-1)
// FP32 weighted finalize. Eliminates 1.875 GiB unperm allocation and host syncs.
template <typename WeightT>
__global__ void block32_mxfp4_finalize_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ mm2,
    const int32_t* __restrict__ slot_to_packed,
    const WeightT* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ output,
    int64_t num_tokens,
    int64_t H,
    int topk,
    bool apply_router_weight_on_input) {
  const int64_t num_vecs = H >> 3;
  const int64_t gvec = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total_vecs = num_tokens * num_vecs;
  if (gvec >= total_vecs) return;

  const int64_t t = gvec / num_vecs;
  const int64_t col = (gvec - t * num_vecs) << 3;
  const int64_t base_slot = t * topk;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < topk; ++k) {
    int32_t packed = slot_to_packed[base_slot + k];
    if (packed >= 0) {
      uint4 v = *reinterpret_cast<const uint4*>(
          mm2 + static_cast<int64_t>(packed) * H + col);
      const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&v);
      if (apply_router_weight_on_input) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[i] = __fadd_rn(acc[i], __bfloat162float(b[i]));
        }
      } else {
        float w;
        if constexpr (std::is_same_v<WeightT, float>) {
          w = topk_weights[base_slot + k];
        } else {
          w = __bfloat162float(topk_weights[base_slot + k]);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          float prod = __fmul_rn(__bfloat162float(b[i]), w);
          acc[i] = __fadd_rn(acc[i], prod);
        }
      }
    }
  }
  uint4 vout;
  __nv_bfloat16* bout = reinterpret_cast<__nv_bfloat16*>(&vout);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    bout[i] = __float2bfloat16_rn(acc[i]);
  }
  *reinterpret_cast<uint4*>(output + t * H + col) = vout;
}

void block32_mxfp4_finalize(
    torch::Tensor mm2,
    torch::Tensor slot_to_packed,
    torch::Tensor topk_weights,
    torch::Tensor output,
    bool apply_router_weight_on_input) {
  c10::cuda::CUDAGuard device_guard(mm2.device());
  int64_t num_tokens = output.size(0);
  int64_t H = output.size(1);
  int topk = topk_weights.size(1);
  if (num_tokens == 0) return;
  TORCH_CHECK(H % 8 == 0, "block32_mxfp4_finalize requires H % 8 == 0");
  auto w_contig = topk_weights.contiguous();
  int64_t total_vecs = num_tokens * (H >> 3);
  int threads = 256;
  int blocks = static_cast<int>((total_vecs + threads - 1) / threads);
  auto stream = c10::cuda::getCurrentCUDAStream();
  if (w_contig.scalar_type() == at::kFloat) {
    block32_mxfp4_finalize_bf16_vec8_kernel<float><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(mm2.data_ptr()),
        slot_to_packed.data_ptr<int32_t>(),
        w_contig.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
        num_tokens, H, topk, apply_router_weight_on_input);
  } else {
    auto w_bf16 = w_contig.to(torch::kBFloat16);
    block32_mxfp4_finalize_bf16_vec8_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(mm2.data_ptr()),
        slot_to_packed.data_ptr<int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
        num_tokens, H, topk, apply_router_weight_on_input);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// v5 Strict 0-Bit-Diff Fused SM90/SM100 Helpers:
//   1. mxfp8_e4m3_quantize: single-launch IEEE-754 exact replica of
//      _mxfp8_e4m3_quantize_torch(x, is_sf_swizzled_layout=False).
//   2. block32_route_and_schedule: zero-sync deterministic (local_e, slot)
//      compaction replacing ~18 PyTorch kernels + argsort per MoE layer.
//   3. block32_gather_mxfp8: zero-sync gather skipping rows >= expert_offsets[E].
//   4. block32_gather_mul_mxfp8_quant: fused router-weight-on-input gather +
//      dtype round + exact MXFP8 quant skipping rows >= expert_offsets[E].
//   5. block32_silu_mul_mxfp8_quant: fused silu_mul_bf16 (preserving exact
//      BF16 intermediate rounding & clamp_limit) + exact MXFP8 quant skipping
//      rows >= expert_offsets[E].
// ============================================================================

namespace {

__device__ __forceinline__ float max_prop_nan(float a, float b) {
  if (isnan(a)) return a;
  if (isnan(b)) return b;
  return a > b ? a : b;
}

__device__ __forceinline__ float clamp_prop_nan(float x, float lo, float hi) {
  if (isnan(x)) return x;
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}

__device__ __forceinline__ uint8_t compute_mxfp8_scale_and_descale(
    float block_amax, float& descale_out) {
  constexpr float kFltMin = 1.1754943508222875e-38f;  // torch.finfo(float32).tiny
  constexpr float kFp8Max = 448.0f;                   // torch.finfo(float8_e4m3fn).max
  float clamped_amax =
      isnan(block_amax) ? block_amax : (block_amax < kFltMin ? kFltMin : block_amax);
  float q = __fdiv_rn(clamped_amax, kFp8Max);
  float sb = ceilf(log2f(q)) + 127.0f;
  sb = clamp_prop_nan(sb, 0.0f, 254.0f);
  descale_out = exp2f(sb - 127.0f);
  return static_cast<uint8_t>(sb);
}

__device__ __forceinline__ float quad_reduce_amax(float local_amax) {
  float other1 = __shfl_xor_sync(0xffffffffu, local_amax, 1);
  local_amax = max_prop_nan(local_amax, other1);
  float other2 = __shfl_xor_sync(0xffffffffu, local_amax, 2);
  return max_prop_nan(local_amax, other2);
}

__device__ __forceinline__ uint64_t pack8_e4m3_scaled(const float vals[8],
                                                      float descale) {
  uint8_t out_b[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float s = __fdiv_rn(vals[i], descale);
    out_b[i] = c10::Float8_e4m3fn(s).x;
  }
  uint64_t packed;
  memcpy(&packed, out_b, sizeof(uint64_t));
  return packed;
}

__device__ __forceinline__ float silu_exact_contract(float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  float half = 0.5f * val;
  float t = __tanhf(half);
  return half * (1.0f + t);
#else
  return val / (1.0f + expf(-val));
#endif
}

template <typename InT, bool Aligned16>
__global__ void __launch_bounds__(256) mxfp8_e4m3_quantize_vec8_kernel(
    const InT* __restrict__ x,
    uint8_t* __restrict__ x_q,
    uint8_t* __restrict__ scales,
    int64_t total_blocks) {
  const int64_t gtid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t blk = gtid >> 2;
  const int sub = static_cast<int>(gtid & 3);
  const bool valid = (blk < total_blocks);

  float vals[8];
  float local_amax = 0.0f;
  const int64_t base = (blk << 5) + (sub << 3);

  if (valid) {
    if constexpr (std::is_same_v<InT, c10::BFloat16>) {
      if constexpr (Aligned16) {
        uint4 raw = *reinterpret_cast<const uint4*>(x + base);
        const c10::BFloat16* ptr = reinterpret_cast<const c10::BFloat16*>(&raw);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          vals[i] = static_cast<float>(ptr[i]);
          local_amax = max_prop_nan(local_amax, fabsf(vals[i]));
        }
      } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          vals[i] = static_cast<float>(x[base + i]);
          local_amax = max_prop_nan(local_amax, fabsf(vals[i]));
        }
      }
    } else if constexpr (std::is_same_v<InT, c10::Half>) {
      if constexpr (Aligned16) {
        uint4 raw = *reinterpret_cast<const uint4*>(x + base);
        const c10::Half* ptr = reinterpret_cast<const c10::Half*>(&raw);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          vals[i] = static_cast<float>(ptr[i]);
          local_amax = max_prop_nan(local_amax, fabsf(vals[i]));
        }
      } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          vals[i] = static_cast<float>(x[base + i]);
          local_amax = max_prop_nan(local_amax, fabsf(vals[i]));
        }
      }
    } else {
      if constexpr (Aligned16) {
        float4 r0 = *reinterpret_cast<const float4*>(x + base);
        float4 r1 = *reinterpret_cast<const float4*>(x + base + 4);
        vals[0] = r0.x; vals[1] = r0.y; vals[2] = r0.z; vals[3] = r0.w;
        vals[4] = r1.x; vals[5] = r1.y; vals[6] = r1.z; vals[7] = r1.w;
      } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] = x[base + i];
      }
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        local_amax = max_prop_nan(local_amax, fabsf(vals[i]));
      }
    }
  }

  float block_amax = quad_reduce_amax(local_amax);
  if (!valid) return;

  float descale;
  uint8_t sb_u8 = compute_mxfp8_scale_and_descale(block_amax, descale);
  if (sub == 0) {
    scales[blk] = sb_u8;
  }
  uint64_t packed = pack8_e4m3_scaled(vals, descale);
  *reinterpret_cast<uint64_t*>(x_q + base) = packed;
}

template <typename IdT, typename MapT>
__global__ void __launch_bounds__(256) block32_map_and_count_kernel(
    const IdT* __restrict__ topk_ids,
    const MapT* __restrict__ expert_map,
    int64_t map_len,
    int32_t* __restrict__ slot_local_e,
    int32_t* __restrict__ slot_to_packed,
    int32_t* __restrict__ counts,
    int total_slots,
    int E) {
  int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= total_slots) return;
  int64_t gid = static_cast<int64_t>(topk_ids[slot]);
  int32_t local_e = -1;
  if (gid >= 0) {
    if (expert_map != nullptr) {
      int64_t safe = gid < map_len ? gid : (map_len - 1);
      local_e = static_cast<int32_t>(expert_map[safe]);
    } else {
      local_e = static_cast<int32_t>(gid);
    }
  }
  if (local_e >= 0 && local_e < E) {
    slot_local_e[slot] = local_e;
    atomicAdd(&counts[local_e], 1);
  } else {
    slot_local_e[slot] = -1;
    slot_to_packed[slot] = -1;
  }
}

__global__ void __launch_bounds__(256) block32_compact_slots_kernel(
    const int32_t* __restrict__ slot_local_e,
    const int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ packed_to_slot,
    int32_t* __restrict__ slot_to_packed,
    int total_slots) {
  const int e = blockIdx.x;
  const int base = expert_offsets[e];
  const int end = expert_offsets[e + 1];
  if (base >= end) return;

  __shared__ int warp_cnt[8];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const unsigned lane_lt_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);

  int write_pos = base;
  for (int chunk = 0; chunk < total_slots && write_pos < end; chunk += 256) {
    int slot = chunk + tid;
    bool hit = (slot < total_slots) && (slot_local_e[slot] == e);
    unsigned mask = __ballot_sync(0xffffffffu, hit);
    if (lane == 0) warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int warp_off = 0;
    int chunk_tot = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) warp_off += warp_cnt[w];
      chunk_tot += warp_cnt[w];
    }
    if (hit) {
      int lane_off = __popc(mask & lane_lt_mask);
      int p = write_pos + warp_off + lane_off;
      packed_to_slot[p] = slot;
      slot_to_packed[slot] = p;
    }
    write_pos += chunk_tot;
    __syncthreads();
  }
}

template <bool kAligned16>
__global__ void __launch_bounds__(256) block32_gather_mxfp8_kernel(
    const uint8_t* __restrict__ tok_q,
    const uint8_t* __restrict__ tok_s,
    const int32_t* __restrict__ packed_to_slot,
    const int32_t* __restrict__ expert_offsets,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    int E,
    int topk,
    int K) {
  const int row = blockIdx.x;
  if (row >= expert_offsets[E]) return;
  const int slot = packed_to_slot[row];
  const int tok = slot / topk;
  const int k_blocks = K >> 5;

  const uint8_t* src_row = tok_q + int64_t(tok) * K;
  uint8_t* dst_row = out_q + int64_t(row) * K;
  if constexpr (kAligned16) {
    const int k16 = K >> 4;
    const uint4* src_q = reinterpret_cast<const uint4*>(src_row);
    uint4* dst_q = reinterpret_cast<uint4*>(dst_row);
    for (int i = threadIdx.x; i < k16; i += 256) {
      dst_q[i] = src_q[i];
    }
  } else {
    for (int i = threadIdx.x; i < K; i += 256) {
      dst_row[i] = src_row[i];
    }
  }
  const uint8_t* src_s = tok_s + int64_t(tok) * k_blocks;
  uint8_t* dst_s = out_s + int64_t(row) * k_blocks;
  for (int i = threadIdx.x; i < k_blocks; i += 256) {
    dst_s[i] = src_s[i];
  }
}

template <typename InT, typename WeightT>
__global__ void __launch_bounds__(256) block32_gather_mul_mxfp8_quant_kernel(
    const InT* __restrict__ hidden,
    const WeightT* __restrict__ topk_weights,
    const int32_t* __restrict__ packed_to_slot,
    const int32_t* __restrict__ expert_offsets,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    int E,
    int topk,
    int K) {
  const int row = blockIdx.x;
  if (row >= expert_offsets[E]) return;
  const int slot = packed_to_slot[row];
  const int tok = slot / topk;
  const float w_slot = static_cast<float>(topk_weights[slot]);
  const int k_blocks = K >> 5;
  const int total_quads = k_blocks << 2;

  const InT* src_row = hidden + int64_t(tok) * K;
  uint8_t* dst_q_row = out_q + int64_t(row) * K;
  uint8_t* dst_s_row = out_s + int64_t(row) * k_blocks;

  for (int qbase = 0; qbase < total_quads; qbase += 256) {
    int qid = qbase + threadIdx.x;
    int blk = qid >> 2;
    int sub = qid & 3;
    bool valid = (blk < k_blocks);
    float vals[8];
    float local_amax = 0.0f;
    int col = (blk << 5) + (sub << 3);
    if (valid) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        // Match (a_perm.float() * w_slot.float()).to(hidden_states.dtype) -> float32
        float prod = __fmul_rn(static_cast<float>(src_row[col + i]), w_slot);
        float rounded = static_cast<float>(static_cast<InT>(prod));
        vals[i] = rounded;
        local_amax = max_prop_nan(local_amax, fabsf(rounded));
      }
    }
    float block_amax = quad_reduce_amax(local_amax);
    if (valid) {
      float descale;
      uint8_t sb_u8 = compute_mxfp8_scale_and_descale(block_amax, descale);
      if (sub == 0) dst_s_row[blk] = sb_u8;
      *reinterpret_cast<uint64_t*>(dst_q_row + col) = pack8_e4m3_scaled(vals, descale);
    }
  }
}

template <bool kAligned16>
__global__ void __launch_bounds__(256) block32_silu_mul_mxfp8_quant_bf16_kernel(
    const c10::BFloat16* __restrict__ mm1,
    const int32_t* __restrict__ expert_offsets,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    int E,
    int N,
    bool clamp,
    float limit) {
  const int m_valid = expert_offsets[E];
  const int64_t blocks_per_row = N >> 5;
  const int64_t valid_blocks = static_cast<int64_t>(m_valid) * blocks_per_row;
  if (static_cast<int64_t>(blockIdx.x) * 64 >= valid_blocks) return;

  const int64_t gtid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t gblk = gtid >> 2;
  const int sub = static_cast<int>(gtid & 3);
  const bool valid = (gblk < valid_blocks);

  float vals[8];
  float local_amax = 0.0f;
  int64_t row = 0;
  int col = 0;
  if (valid) {
    row = gblk / blocks_per_row;
    int blk_in_row = static_cast<int>(gblk - row * blocks_per_row);
    col = (blk_in_row << 5) + (sub << 3);
    const int64_t row_off = row * (static_cast<int64_t>(N) << 1);
    alignas(16) c10::BFloat16 g_buf[8];
    alignas(16) c10::BFloat16 u_buf[8];
    const c10::BFloat16* g_ptr = g_buf;
    const c10::BFloat16* u_ptr = u_buf;
    if constexpr (kAligned16) {
      uint4 g_raw = *reinterpret_cast<const uint4*>(mm1 + row_off + col);
      uint4 u_raw = *reinterpret_cast<const uint4*>(mm1 + row_off + N + col);
      *reinterpret_cast<uint4*>(g_buf) = g_raw;
      *reinterpret_cast<uint4*>(u_buf) = u_raw;
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        g_buf[i] = mm1[row_off + col + i];
        u_buf[i] = mm1[row_off + N + col + i];
      }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float gate = static_cast<float>(g_ptr[i]);
      float up = static_cast<float>(u_ptr[i]);
      if (clamp) {
        gate = static_cast<float>(c10::BFloat16(fminf(gate, limit)));
        up = static_cast<float>(c10::BFloat16(fminf(fmaxf(up, -limit), limit)));
      }
      // Preserve exact BF16 rounding boundary of silu_mul_bf16 before MXFP8 quant.
      float mid_f = static_cast<float>(c10::BFloat16(silu_exact_contract(gate) * up));
      vals[i] = mid_f;
      local_amax = max_prop_nan(local_amax, fabsf(mid_f));
    }
  }

  float block_amax = quad_reduce_amax(local_amax);
  if (!valid) return;

  float descale;
  uint8_t sb_u8 = compute_mxfp8_scale_and_descale(block_amax, descale);
  if (sub == 0) {
    out_s[gblk] = sb_u8;
  }
  *reinterpret_cast<uint64_t*>(out_q + row * N + col) =
      pack8_e4m3_scaled(vals, descale);
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> mxfp8_e4m3_quantize_cuda(
    torch::Tensor x) {
  TORCH_CHECK(x.is_cuda(), "mxfp8_e4m3_quantize_cuda requires a CUDA tensor");
  TORCH_CHECK(x.dim() >= 1 && x.size(-1) % 32 == 0,
              "mxfp8_e4m3_quantize_cuda requires last dim divisible by 32");
  c10::cuda::CUDAGuard device_guard(x.device());
  auto xc = x.contiguous();
  auto out_sizes = xc.sizes().vec();
  auto scale_sizes = out_sizes;
  scale_sizes.back() = out_sizes.back() / 32;

  auto x_q = torch::empty(out_sizes, xc.options().dtype(at::kFloat8_e4m3fn));
  auto scales = torch::empty(scale_sizes, xc.options().dtype(at::kByte));
  int64_t numel = xc.numel();
  if (numel == 0) {
    return std::make_tuple(x_q, scales);
  }
  int64_t total_blocks = numel / 32;
  int64_t blocks_grid = (total_blocks + 63) / 64;
  auto stream = c10::cuda::getCurrentCUDAStream();
  bool aligned16 = (reinterpret_cast<uintptr_t>(xc.data_ptr()) & 15) == 0;
  auto* q_ptr = reinterpret_cast<uint8_t*>(x_q.data_ptr());
  auto* s_ptr = scales.data_ptr<uint8_t>();

  if (xc.scalar_type() == at::kBFloat16) {
    if (aligned16) {
      mxfp8_e4m3_quantize_vec8_kernel<c10::BFloat16, true>
          <<<blocks_grid, 256, 0, stream>>>(
              xc.data_ptr<c10::BFloat16>(), q_ptr, s_ptr, total_blocks);
    } else {
      mxfp8_e4m3_quantize_vec8_kernel<c10::BFloat16, false>
          <<<blocks_grid, 256, 0, stream>>>(
              xc.data_ptr<c10::BFloat16>(), q_ptr, s_ptr, total_blocks);
    }
  } else if (xc.scalar_type() == at::kHalf) {
    if (aligned16) {
      mxfp8_e4m3_quantize_vec8_kernel<c10::Half, true>
          <<<blocks_grid, 256, 0, stream>>>(
              xc.data_ptr<c10::Half>(), q_ptr, s_ptr, total_blocks);
    } else {
      mxfp8_e4m3_quantize_vec8_kernel<c10::Half, false>
          <<<blocks_grid, 256, 0, stream>>>(
              xc.data_ptr<c10::Half>(), q_ptr, s_ptr, total_blocks);
    }
  } else if (xc.scalar_type() == at::kFloat) {
    if (aligned16) {
      mxfp8_e4m3_quantize_vec8_kernel<float, true>
          <<<blocks_grid, 256, 0, stream>>>(
              xc.data_ptr<float>(), q_ptr, s_ptr, total_blocks);
    } else {
      mxfp8_e4m3_quantize_vec8_kernel<float, false>
          <<<blocks_grid, 256, 0, stream>>>(
              xc.data_ptr<float>(), q_ptr, s_ptr, total_blocks);
    }
  } else {
    TORCH_CHECK(false, "mxfp8_e4m3_quantize_cuda supports bf16/fp16/fp32");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(x_q, scales);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
block32_route_and_schedule_impl(
    torch::Tensor topk_ids,
    std::optional<torch::Tensor> expert_map,
    int64_t E,
    int64_t max_tiles,
    int64_t tile_m) {
  c10::cuda::CUDAGuard device_guard(topk_ids.device());
  auto flat_ids = topk_ids.reshape({-1}).contiguous();
  int total_slots = static_cast<int>(flat_ids.numel());
  auto opts_i32 = flat_ids.options().dtype(torch::kInt32);
  auto counts = torch::zeros({E}, opts_i32);
  auto slot_local_e = torch::empty({total_slots}, opts_i32);
  auto expert_offsets = torch::empty({E + 1}, opts_i32);
  auto tile_expert = torch::empty({max_tiles}, opts_i32);
  auto tile_m_local = torch::empty({max_tiles}, opts_i32);
  auto slot_to_packed = torch::empty({total_slots}, opts_i32);
  auto packed_to_slot = torch::empty({total_slots}, opts_i32);
  auto stream = c10::cuda::getCurrentCUDAStream();

  if (total_slots > 0) {
    int blocks = (total_slots + 255) / 256;
    if (expert_map.has_value()) {
      auto em = expert_map->contiguous();
      int64_t map_len = em.numel();
      if (flat_ids.scalar_type() == at::kInt && em.scalar_type() == at::kInt) {
        block32_map_and_count_kernel<int32_t, int32_t><<<blocks, 256, 0, stream>>>(
            flat_ids.data_ptr<int32_t>(), em.data_ptr<int32_t>(), map_len,
            slot_local_e.data_ptr<int32_t>(), slot_to_packed.data_ptr<int32_t>(),
            counts.data_ptr<int32_t>(), total_slots, static_cast<int>(E));
      } else {
        auto fi64 = flat_ids.to(torch::kInt64);
        auto em64 = em.to(torch::kInt64);
        block32_map_and_count_kernel<int64_t, int64_t><<<blocks, 256, 0, stream>>>(
            fi64.data_ptr<int64_t>(), em64.data_ptr<int64_t>(), map_len,
            slot_local_e.data_ptr<int32_t>(), slot_to_packed.data_ptr<int32_t>(),
            counts.data_ptr<int32_t>(), total_slots, static_cast<int>(E));
      }
    } else {
      if (flat_ids.scalar_type() == at::kInt) {
        block32_map_and_count_kernel<int32_t, int32_t><<<blocks, 256, 0, stream>>>(
            flat_ids.data_ptr<int32_t>(), nullptr, 0,
            slot_local_e.data_ptr<int32_t>(), slot_to_packed.data_ptr<int32_t>(),
            counts.data_ptr<int32_t>(), total_slots, static_cast<int>(E));
      } else {
        auto fi64 = flat_ids.to(torch::kInt64);
        block32_map_and_count_kernel<int64_t, int64_t><<<blocks, 256, 0, stream>>>(
            fi64.data_ptr<int64_t>(), nullptr, 0,
            slot_local_e.data_ptr<int32_t>(), slot_to_packed.data_ptr<int32_t>(),
            counts.data_ptr<int32_t>(), total_slots, static_cast<int>(E));
      }
    }
  }
  block32_build_tiles_kernel<<<1, 1, 0, stream>>>(
      counts.data_ptr<int32_t>(),
      expert_offsets.data_ptr<int32_t>(),
      tile_expert.data_ptr<int32_t>(),
      tile_m_local.data_ptr<int32_t>(),
      static_cast<int>(E),
      static_cast<int>(max_tiles),
      static_cast<int>(tile_m));
  if (total_slots > 0 && E > 0) {
    block32_compact_slots_kernel<<<static_cast<int>(E), 256, 0, stream>>>(
        slot_local_e.data_ptr<int32_t>(),
        expert_offsets.data_ptr<int32_t>(),
        packed_to_slot.data_ptr<int32_t>(),
        slot_to_packed.data_ptr<int32_t>(),
        total_slots);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(
      expert_offsets, tile_expert, tile_m_local, slot_to_packed, packed_to_slot);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
block32_route_and_schedule(
    torch::Tensor topk_ids,
    std::optional<torch::Tensor> expert_map,
    int64_t E,
    int64_t max_tiles) {
  return block32_route_and_schedule_impl(topk_ids, expert_map, E, max_tiles, 16);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
block32_route_and_schedule_v4(
    torch::Tensor topk_ids,
    std::optional<torch::Tensor> expert_map,
    int64_t E,
    int64_t max_tiles,
    int64_t tile_m) {
  return block32_route_and_schedule_impl(topk_ids, expert_map, E, max_tiles, tile_m);
}

std::tuple<torch::Tensor, torch::Tensor> block32_gather_mxfp8(
    torch::Tensor tok_q,
    torch::Tensor tok_s,
    torch::Tensor packed_to_slot,
    torch::Tensor expert_offsets,
    int64_t E,
    int64_t topk) {
  TORCH_CHECK(tok_q.is_cuda() && tok_s.is_cuda() && tok_q.dim() == 2 && tok_s.dim() == 2,
              "block32_gather_mxfp8 requires 2D CUDA tok_q and tok_s");
  TORCH_CHECK(tok_q.element_size() == 1 && tok_s.element_size() == 1,
              "block32_gather_mxfp8 requires 1-byte FP8/uint8 tok_q and tok_s");
  c10::cuda::CUDAGuard device_guard(tok_q.device());
  auto tqc = tok_q.contiguous();
  auto tsc = tok_s.view(at::kByte).contiguous();
  auto p2s = packed_to_slot.contiguous();
  auto eo = expert_offsets.contiguous();
  TORCH_CHECK(p2s.scalar_type() == at::kInt && eo.scalar_type() == at::kInt,
              "block32_gather_mxfp8 requires int32 packed_to_slot and expert_offsets");
  int total_slots = static_cast<int>(p2s.size(0));
  int K = static_cast<int>(tqc.size(1));
  TORCH_CHECK(K % 32 == 0, "block32_gather_mxfp8 requires K % 32 == 0");
  TORCH_CHECK(tsc.size(0) == tqc.size(0) && tsc.size(1) == K / 32,
              "block32_gather_mxfp8 tok_s shape mismatch");
  auto out_q = torch::empty({total_slots, K}, tqc.options());
  auto out_s = torch::empty({total_slots, K / 32}, tsc.options());
  if (total_slots > 0 && K > 0) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    bool aligned16 = ((reinterpret_cast<uintptr_t>(tqc.data_ptr()) |
                       reinterpret_cast<uintptr_t>(out_q.data_ptr())) &
                      15) == 0;
    if (aligned16) {
      block32_gather_mxfp8_kernel<true><<<total_slots, 256, 0, stream>>>(
          reinterpret_cast<const uint8_t*>(tqc.data_ptr()),
          tsc.data_ptr<uint8_t>(),
          p2s.data_ptr<int32_t>(),
          eo.data_ptr<int32_t>(),
          reinterpret_cast<uint8_t*>(out_q.data_ptr()),
          out_s.data_ptr<uint8_t>(),
          static_cast<int>(E),
          static_cast<int>(topk),
          K);
    } else {
      block32_gather_mxfp8_kernel<false><<<total_slots, 256, 0, stream>>>(
          reinterpret_cast<const uint8_t*>(tqc.data_ptr()),
          tsc.data_ptr<uint8_t>(),
          p2s.data_ptr<int32_t>(),
          eo.data_ptr<int32_t>(),
          reinterpret_cast<uint8_t*>(out_q.data_ptr()),
          out_s.data_ptr<uint8_t>(),
          static_cast<int>(E),
          static_cast<int>(topk),
          K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return std::make_tuple(out_q, out_s);
}

std::tuple<torch::Tensor, torch::Tensor> block32_gather_mul_mxfp8_quant(
    torch::Tensor hidden_states,
    torch::Tensor topk_weights,
    torch::Tensor packed_to_slot,
    torch::Tensor expert_offsets,
    int64_t E,
    int64_t topk) {
  c10::cuda::CUDAGuard device_guard(hidden_states.device());
  auto hc = hidden_states.contiguous();
  auto wc = topk_weights.reshape({-1}).contiguous();
  int total_slots = static_cast<int>(packed_to_slot.size(0));
  int K = static_cast<int>(hc.size(1));
  TORCH_CHECK(K % 32 == 0, "block32_gather_mul_mxfp8_quant requires K % 32 == 0");
  auto out_q = torch::empty({total_slots, K}, hc.options().dtype(at::kFloat8_e4m3fn));
  auto out_s = torch::empty({total_slots, K / 32}, hc.options().dtype(at::kByte));
  if (total_slots > 0) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto* q_ptr = reinterpret_cast<uint8_t*>(out_q.data_ptr());
    auto* s_ptr = out_s.data_ptr<uint8_t>();
    auto wf = (wc.scalar_type() == at::kFloat) ? wc : wc.to(torch::kFloat);
    if (hc.scalar_type() == at::kBFloat16) {
      block32_gather_mul_mxfp8_quant_kernel<c10::BFloat16, float>
          <<<total_slots, 256, 0, stream>>>(
              hc.data_ptr<c10::BFloat16>(), wf.data_ptr<float>(),
              packed_to_slot.data_ptr<int32_t>(), expert_offsets.data_ptr<int32_t>(),
              q_ptr, s_ptr, static_cast<int>(E), static_cast<int>(topk), K);
    } else if (hc.scalar_type() == at::kHalf) {
      block32_gather_mul_mxfp8_quant_kernel<c10::Half, float>
          <<<total_slots, 256, 0, stream>>>(
              hc.data_ptr<c10::Half>(), wf.data_ptr<float>(),
              packed_to_slot.data_ptr<int32_t>(), expert_offsets.data_ptr<int32_t>(),
              q_ptr, s_ptr, static_cast<int>(E), static_cast<int>(topk), K);
    } else if (hc.scalar_type() == at::kFloat) {
      block32_gather_mul_mxfp8_quant_kernel<float, float>
          <<<total_slots, 256, 0, stream>>>(
              hc.data_ptr<float>(), wf.data_ptr<float>(),
              packed_to_slot.data_ptr<int32_t>(), expert_offsets.data_ptr<int32_t>(),
              q_ptr, s_ptr, static_cast<int>(E), static_cast<int>(topk), K);
    } else {
      TORCH_CHECK(false, "block32_gather_mul_mxfp8_quant supports bf16/fp16/fp32");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return std::make_tuple(out_q, out_s);
}

std::tuple<torch::Tensor, torch::Tensor> block32_silu_mul_mxfp8_quant(
    torch::Tensor mm1,
    torch::Tensor expert_offsets,
    int64_t E,
    std::optional<double> clamp_limit) {
  TORCH_CHECK(mm1.is_cuda() && mm1.scalar_type() == at::kBFloat16 &&
                  mm1.dim() == 2 && mm1.is_contiguous(),
              "block32_silu_mul_mxfp8_quant requires contiguous CUDA BF16 [M, 2N]");
  TORCH_CHECK(mm1.size(1) % 64 == 0,
              "block32_silu_mul_mxfp8_quant requires 2N divisible by 64 (N % 32 == 0)");
  TORCH_CHECK(!clamp_limit || (std::isfinite(*clamp_limit) && *clamp_limit > 0),
              "SwiGLU clamp must be finite and positive");
  c10::cuda::CUDAGuard device_guard(mm1.device());
  int64_t M = mm1.size(0);
  int N = static_cast<int>(mm1.size(1) / 2);
  auto out_q = torch::empty({M, N}, mm1.options().dtype(at::kFloat8_e4m3fn));
  auto out_s = torch::empty({M, N / 32}, mm1.options().dtype(at::kByte));
  if (M > 0 && N > 0) {
    int64_t total_blocks = M * (N / 32);
    int64_t blocks_grid = (total_blocks + 63) / 64;
    auto stream = c10::cuda::getCurrentCUDAStream();
    bool aligned16 = (reinterpret_cast<uintptr_t>(mm1.data_ptr()) & 15) == 0;
    if (aligned16) {
      block32_silu_mul_mxfp8_quant_bf16_kernel<true><<<blocks_grid, 256, 0, stream>>>(
          mm1.data_ptr<c10::BFloat16>(),
          expert_offsets.data_ptr<int32_t>(),
          reinterpret_cast<uint8_t*>(out_q.data_ptr()),
          out_s.data_ptr<uint8_t>(),
          static_cast<int>(E),
          N,
          clamp_limit.has_value(),
          static_cast<float>(clamp_limit.value_or(0.0)));
    } else {
      block32_silu_mul_mxfp8_quant_bf16_kernel<false><<<blocks_grid, 256, 0, stream>>>(
          mm1.data_ptr<c10::BFloat16>(),
          expert_offsets.data_ptr<int32_t>(),
          reinterpret_cast<uint8_t*>(out_q.data_ptr()),
          out_s.data_ptr<uint8_t>(),
          static_cast<int>(E),
          N,
          clamp_limit.has_value(),
          static_cast<float>(clamp_limit.value_or(0.0)));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return std::make_tuple(out_q, out_s);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("block32_mxfp4_grouped_mm", &block32_mxfp4_grouped_mm,
        "Cross-arch SM90<->SM100 0-bit-diff MXFP4xFP8 grouped MoE GEMM (auto v4/v3)");
  m.def("block32_mxfp4_grouped_mm_v4", &block32_mxfp4_grouped_mm_v4,
        "Cross-arch SM90<->SM100 0-bit-diff MXFP4xFP8 grouped MoE GEMM v4 (tile_m=16/32)");
  m.def("block32_build_schedule_from_sorted", &block32_build_schedule_from_sorted,
        "Zero-sync CUDA-Graph-safe grouped tile schedule builder");
  m.def("block32_mxfp4_finalize", &block32_mxfp4_finalize,
        "Zero-sync vectorized strict fixed-slot-order FP32 weighted finalize");
  m.def("mxfp8_e4m3_quantize", &mxfp8_e4m3_quantize_cuda,
        "Single-launch IEEE-754 exact 0-bit-diff MXFP8 E4M3 quantize (non-swizzled)");
  m.def("block32_route_and_schedule", &block32_route_and_schedule,
        "Zero-sync deterministic (local_expert, orig_slot) schedule builder v5");
  m.def("block32_route_and_schedule_v4", &block32_route_and_schedule_v4,
        "Zero-sync deterministic schedule builder v4 with configurable tile_m");
  m.def("block32_gather_mxfp8", &block32_gather_mxfp8,
        "Zero-sync vectorized MXFP8 gather skipping non-local sentinel slots");
  m.def("block32_gather_mul_mxfp8_quant", &block32_gather_mul_mxfp8_quant,
        "Zero-sync router-weight-on-input gather + dtype round + exact MXFP8 quant");
  m.def("block32_silu_mul_mxfp8_quant", &block32_silu_mul_mxfp8_quant,
        "Zero-sync fused silu_mul_bf16 (exact BF16 round) + MXFP8 quant skipping sentinels");
}
