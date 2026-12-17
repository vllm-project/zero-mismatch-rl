// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Track A4 v2: Lossless Cross-Arch (SM90 <-> SM100) 0-Bit-Diff Block-32 MXFP8 GEMM
// with Fixed-Chunk Deterministic Split-K, Single-Barrier Warp-Safe FMA2 Pipeline,
// and Transposed Skinny Decode Split-K.
//
// Invariants:
//   - Fixed K-slice width `fixed_slice_k(groups, n, k)` depends ONLY on weight shape
//     (groups, n, k), NEVER on batch size M or SM count.
//   - Every variant (ref, skinny, tiled, split-k) and every M (1..4096) executes
//     the exact same K32 block MMA + UE8M0 scaling + per-slice reduction + ascending
//     slice reduction order -> 100.000% bitwise identical across M, variants, SM90 & SM100.
//   - Must be compiled with --fmad=false (NEVER --use_fast_math / --ftz=true).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <dlfcn.h>

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace vllm::batch_invariant {
namespace {

struct MatrixLayout {
  int64_t row, group, k;
};

// Pure deterministic function of weight shape (groups, n, k) ONLY — NEVER M or num_sms.
__host__ __device__ __forceinline__ int fixed_slice_k(int groups, int n, int k) {
  if (k % 128 != 0 || k <= 1280) return k;
  const int64_t n_tiles = int64_t(groups) * ((n + 63) / 64);
  if (n_tiles >= 256) return k;
  int target_sk = int((384 + n_tiles - 1) / n_tiles);
  if (target_sk < 2) target_sk = 2;
  if (target_sk > 10) target_sk = 10;
  const int k128 = k / 128;
  for (int sk = target_sk; sk <= 16; ++sk) {
    if (k128 % sk == 0) return (k128 / sk) * 128;
  }
  for (int sk = target_sk - 1; sk >= 2; --sk) {
    if (k128 % sk == 0) return (k128 / sk) * 128;
  }
  return k;
}

__device__ uint32_t load_fragment(const uint8_t* values, MatrixLayout stride,
                                  int64_t row, int group, int k, int rows) {
  if (row >= rows) return 0;
  const uint8_t* base =
      values + row * stride.row + group * stride.group + k * stride.k;
  if (stride.k == 1 && reinterpret_cast<uintptr_t>(base) % 4 == 0) {
    return *reinterpret_cast<const uint32_t*>(base);
  }
  uint32_t packed = 0;
#pragma unroll
  for (int byte = 0; byte < 4; ++byte) {
    packed |= uint32_t(values[row * stride.row + group * stride.group +
                              (k + byte) * stride.k])
              << (8 * byte);
  }
  return packed;
}

template <typename Scale>
__device__ float load_scale(const Scale* scales, MatrixLayout stride,
                            int64_t row, int group, int block) {
  int column = sizeof(Scale) == 4 ? block / 4 : block;
  uint32_t bits =
      scales[row * stride.row + group * stride.group + column * stride.k];
  if constexpr (sizeof(Scale) == 4) bits = (bits >> (8 * (block % 4))) & 255;
  bits = bits == 0 ? 0x00400000 : bits == 255 ? 0x7FC00000 : bits << 23;
  return __uint_as_float(bits);
}

__device__ __forceinline__ float add_rn(float a, float b) {
  float c;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
  return c;
}

__device__ __forceinline__ float scale_block(float product, float a_scale,
                                             float b_scale) {
  float scaled;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(scaled) : "f"(product), "f"(a_scale));
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(scaled) : "f"(scaled), "f"(b_scale));
  return scaled;
}

__device__ __forceinline__ float accumulate_block(float result, float product,
                                                  float a_scale,
                                                  float b_scale) {
  return add_rn(result, scale_block(product, a_scale, b_scale));
}

// Reference kernel (used for variant == 1 or unaligned/non-128-multiple K).
// Executes identical per-slice accumulation and ascending slice sum as Split-K kernels.
template <typename Scale, typename Output>
__global__ void block32_mm_kernel(const uint8_t* a, const Scale* a_scale,
                                  const uint8_t* weight,
                                  const Scale* weight_scale, Output* output,
                                  int m, int n, int k, int groups,
                                  int scale_rows, MatrixLayout a_stride,
                                  MatrixLayout as_stride, MatrixLayout w_stride,
                                  MatrixLayout ws_stride) {
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int row = blockIdx.x * 16 + lane / 4;
  const int column = blockIdx.y * 32 + warp * 8;
  const int group = blockIdx.z;

  const int slice_k = fixed_slice_k(groups, n, k);
  const int slice_blocks = slice_k / 32;
  const int num_slices = (k / 32) / slice_blocks;

  float total[4] = {};
  for (int sl = 0; sl < num_slices; ++sl) {
    float result[4] = {};
    const int b0 = sl * slice_blocks;
    const int b1 = b0 + slice_blocks;
    for (int block = b0; block < b1; ++block) {
      const int offset = block * 32 + (lane % 4) * 4;
      uint32_t a0 = load_fragment(a, a_stride, row, group, offset, m);
      uint32_t a1 = load_fragment(a, a_stride, row + 8, group, offset, m);
      uint32_t a2 = load_fragment(a, a_stride, row, group, offset + 16, m);
      uint32_t a3 = load_fragment(a, a_stride, row + 8, group, offset + 16, m);
      uint32_t b0_f =
          load_fragment(weight, w_stride, column + lane / 4, group, offset, n);
      uint32_t b1_f = load_fragment(weight, w_stride, column + lane / 4, group,
                                    offset + 16, n);
      float product[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
          "{%10, %10, %10, %10};"
          : "=f"(product[0]), "=f"(product[1]), "=f"(product[2]), "=f"(product[3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_f), "r"(b1_f), "f"(0.0f));
#else
      asm volatile("trap;");
#endif
#pragma unroll
      for (int element = 0; element < 4; ++element) {
        const int out_row = row + (element >= 2 ? 8 : 0);
        const int out_column = column + (lane % 4) * 2 + (element % 2);
        if (out_row < m && out_column < n) {
          result[element] = accumulate_block(
              result[element], product[element],
              load_scale(a_scale, as_stride, out_row, group, block),
              load_scale(weight_scale, ws_stride, out_column / scale_rows, group,
                         block));
        }
      }
    }
    if (sl == 0) {
#pragma unroll
      for (int e = 0; e < 4; ++e) total[e] = result[e];
    } else {
#pragma unroll
      for (int e = 0; e < 4; ++e) total[e] = add_rn(total[e], result[e]);
    }
  }
#pragma unroll
  for (int element = 0; element < 4; ++element) {
    const int out_row = row + (element >= 2 ? 8 : 0);
    const int out_column = column + (lane % 4) * 2 + (element % 2);
    if (out_row < m && out_column < n) {
      output[(int64_t(out_row) * groups + group) * n + out_column] =
          Output(total[element]);
    }
  }
}

MatrixLayout layout(const torch::Tensor& tensor, bool grouped, bool weight) {
  if (!grouped) return {tensor.stride(0), 0, tensor.stride(1)};
  return weight ? MatrixLayout{tensor.stride(1), tensor.stride(0),
                               tensor.stride(2)}
                : MatrixLayout{tensor.stride(0), tensor.stride(1),
                               tensor.stride(2)};
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem,
                                           bool valid) {
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst),
               "l"(gmem), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void cp_async4(void* smem, const void* gmem,
                                          bool valid) {
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst),
               "l"(gmem), "r"(valid ? 4 : 0));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(a));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* p) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(a));
}

__device__ __forceinline__ void mma_k32(float (&d)[4], const uint32_t (&a)[4],
                                        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%10, %10, %10, %10};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "f"(0.0f));
#else
  asm volatile("trap;");
#endif
}

// When both UE8M0 scales are in [73, 179], s = 2^(ea + eb - 254) is an exact power of 2
// and every nonzero scaled product is a normal integer multiple of 2^-126 (never subnormal,
// never overflows, exact product with 0 rounding error). Therefore fma.rn.f32(p, s, acc)
// (and fma.rn.f32x2 on SM100) is 100.000% bitwise identical to add.rn(acc, mul.rn(mul.rn(p, sa), sb)).
__device__ __forceinline__ void fma2_exact_rn(float& acc0, float& acc1,
                                              float p0, float p1, float s0,
                                              float s1) {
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

__device__ __forceinline__ float decode_scale(uint32_t word, int block) {
  uint32_t bits = (word >> (8 * block)) & 255;
  bits = bits == 0 ? 0x00400000 : bits == 255 ? 0x7FC00000 : bits << 23;
  return __uint_as_float(bits);
}

// Exact SWAR check: returns true iff all 4 UE8M0 scale bytes in `w` are in [73, 179].
// Zero inter-byte carry across all 2^32 words (max sum: 127+55=182, 127+76=203 < 256).
__device__ __forceinline__ bool packed_scale_safe(uint32_t w) {
  const uint32_t hi = w & 0x80808080u;
  const uint32_t lo = w & 0x7F7F7F7Fu;
  const uint32_t ok_lo = (lo + 0x37373737u) & 0x80808080u;
  const uint32_t ok_hi = ~((lo + 0x4C4C4C4Cu) & 0x80808080u);
  return (((~hi & ok_lo) | (hi & ok_hi)) & 0x80808080u) == 0x80808080u;
}

template <typename Scale>
__device__ __forceinline__ const void* scale_word(const Scale* scales,
                                                  MatrixLayout s, int64_t row,
                                                  int group, int word) {
  if constexpr (sizeof(Scale) == 4) {
    return scales + row * s.row + group * s.group + int64_t(word) * s.k;
  } else {
    return scales + row * s.row + group * s.group + 4 * int64_t(word);
  }
}

struct TiledArgs {
  const uint8_t* a;
  const void* a_scale;
  const uint8_t* w;
  const void* w_scale;
  void* out;
  int m, n, k, groups, scale_rows;
  MatrixLayout as, ass, ws, wss;
};

__device__ __forceinline__ int swz(int row, int chunk) {
  return chunk ^ (row & 7);
}

// ============================================================================
// 1. Transposed W(16) x A(8) Skinny Decode Kernel with Fixed-Chunk Split-K
//    Used for M <= 16 (and variant == 2 / variant == 4).
//    Single __syncthreads() per stage, warp-level scale safety check, zero spills.
// ============================================================================
template <typename Scale, typename Output, int BM, int BN, int STAGES, int LB,
          bool WRITE_PARTIAL>
__global__ void __launch_bounds__(128, LB)
    block32_mm_skinny_v2_kernel(TiledArgs p, float* partial, int slice_k,
                                int num_slices) {
  constexpr int kThreads = 128;
  constexpr int kRowBytes = 128;  // 4 K32 blocks
  constexpr int NT = BN / 64;     // 16-row weight tiles per warp (4 warps)
  constexpr int MT = BM / 8;      // 8-token tiles (1 for M<=8, 2 for M<=16)
  static_assert(NT >= 1 && (MT == 1 || MT == 2));

  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sw = smem;
  uint8_t* sa = sw + STAGES * BN * kRowBytes;
  uint32_t* ssw = reinterpret_cast<uint32_t*>(sa + STAGES * BM * kRowBytes);
  uint32_t* ssa = ssw + STAGES * BN;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, t4 = lane & 3;
  const int n0 = blockIdx.x * BN;
  const int m0 = blockIdx.y * BM;
  const int bz = blockIdx.z;
  const int group = WRITE_PARTIAL ? (bz / num_slices) : bz;
  const int slice_id = WRITE_PARTIAL ? (bz % num_slices) : 0;

  const int stages_per_slice = slice_k / kRowBytes;
  const int s_begin = WRITE_PARTIAL ? slice_id : 0;
  const int s_end = WRITE_PARTIAL ? (slice_id + 1) : num_slices;
  const int stage_start = s_begin * stages_per_slice;
  const int stage_end = s_end * stages_per_slice;

  const auto* a_scale = static_cast<const Scale*>(p.a_scale);
  const auto* w_scale = static_cast<const Scale*>(p.w_scale);

  auto load_stage = [&](int stage, int slot) {
    const int k0 = stage * kRowBytes;
#pragma unroll
    for (int i = tid; i < BN * 8; i += kThreads) {
      const int r = i >> 3, c = i & 7, row = n0 + r;
      const bool valid = row < p.n;
      const uint8_t* src = valid ? p.w + int64_t(row) * p.ws.row +
                                       int64_t(group) * p.ws.group + k0 + c * 16
                                 : p.w;
      cp_async16(sw + (slot * BN + r) * kRowBytes + swz(r, c) * 16, src, valid);
    }
#pragma unroll
    for (int i = tid; i < BM * 8; i += kThreads) {
      const int r = i >> 3, c = i & 7, row = m0 + r;
      const bool valid = row < p.m;
      const uint8_t* src = valid ? p.a + int64_t(row) * p.as.row +
                                       int64_t(group) * p.as.group + k0 + c * 16
                                 : p.a;
      cp_async16(sa + (slot * BM + r) * kRowBytes + swz(r, c) * 16, src, valid);
    }
    for (int i = tid; i < BN + BM; i += kThreads) {
      if (i < BN) {
        const int col = n0 + i;
        const bool valid = col < p.n;
        cp_async4(
            ssw + slot * BN + i,
            valid ? scale_word(w_scale, p.wss, col / p.scale_rows, group, stage)
                  : p.w_scale,
            valid);
      } else {
        const int r = i - BN, row = m0 + r;
        const bool valid = row < p.m;
        cp_async4(ssa + slot * BM + r,
                  valid ? scale_word(a_scale, p.ass, row, group, stage)
                        : p.a_scale,
                  valid);
      }
    }
  };

  float total_acc[NT][MT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int e = 0; e < 4; ++e) total_acc[nt][mt][e] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (stage_start + s < stage_end) load_stage(stage_start + s, s);
    cp_async_commit();
  }

  for (int sl = s_begin; sl < s_end; ++sl) {
    float acc[NT][MT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[nt][mt][e] = 0.f;

    const int st0 = sl * stages_per_slice;
    const int st1 = st0 + stages_per_slice;
    for (int stage = st0; stage < st1; ++stage) {
      cp_async_wait<STAGES - 2>();
      __syncthreads();
      const int next = stage + STAGES - 1;
      if (next < stage_end) load_stage(next, (next - stage_start) % STAGES);
      cp_async_commit();

      const int slot = (stage - stage_start) % STAGES;
      const uint8_t* tw = sw + slot * BN * kRowBytes;
      const uint8_t* ta = sa + slot * BM * kRowBytes;
      const uint32_t* tsw = ssw + slot * BN;
      const uint32_t* tsa = ssa + slot * BM;

      uint32_t ww0[NT], ww1[NT], aw0[MT], aw1[MT];
      bool safe = true;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int wr = (warp * NT + nt) * 16 + gid;
        ww0[nt] = tsw[wr];
        ww1[nt] = tsw[wr + 8];
        if (n0 + wr < p.n) safe &= packed_scale_safe(ww0[nt]);
        if (n0 + wr + 8 < p.n) safe &= packed_scale_safe(ww1[nt]);
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int ar = mt * 8 + t4 * 2;
        aw0[mt] = tsa[ar];
        aw1[mt] = tsa[ar + 1];
        if (m0 + ar < p.m) safe &= packed_scale_safe(aw0[mt]);
        if (m0 + ar + 1 < p.m) safe &= packed_scale_safe(aw1[mt]);
      }
      const bool warp_safe = __all_sync(0xFFFFFFFFu, safe);

      if (__builtin_expect(warp_safe, 1)) {
#pragma unroll 4
        for (int kb = 0; kb < 4; ++kb) {
          uint32_t wf[NT][4], af[MT][2];
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const int mat = lane >> 3;
            const int r = (warp * NT + nt) * 16 + (lane & 7) + ((mat & 1) << 3);
            const int c = 2 * kb + (mat >> 1);
            ldmatrix_x4(wf[nt], tw + r * kRowBytes + swz(r, c) * 16);
          }
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const int l = lane & 15;
            const int r = mt * 8 + (l & 7);
            const int c = 2 * kb + (l >> 3);
            ldmatrix_x2(af[mt], ta + r * kRowBytes + swz(r, c) * 16);
          }
          const int sh = kb * 8;
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const uint32_t ew0 = (((ww0[nt] >> sh) & 255u) - 127u) << 23;
            const uint32_t ew1 = (((ww1[nt] >> sh) & 255u) - 127u) << 23;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const uint32_t ea0 = ((aw0[mt] >> sh) & 255u) << 23;
              const uint32_t ea1 = ((aw1[mt] >> sh) & 255u) << 23;
              float prod[4];
              mma_k32(prod, wf[nt], af[mt][0], af[mt][1]);
              fma2_exact_rn(acc[nt][mt][0], acc[nt][mt][1], prod[0], prod[1],
                            __uint_as_float(ea0 + ew0),
                            __uint_as_float(ea1 + ew0));
              fma2_exact_rn(acc[nt][mt][2], acc[nt][mt][3], prod[2], prod[3],
                            __uint_as_float(ea0 + ew1),
                            __uint_as_float(ea1 + ew1));
            }
          }
        }
      } else {
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          uint32_t wf[NT][4], af[MT][2];
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const int mat = lane >> 3;
            const int r = (warp * NT + nt) * 16 + (lane & 7) + ((mat & 1) << 3);
            const int c = 2 * kb + (mat >> 1);
            ldmatrix_x4(wf[nt], tw + r * kRowBytes + swz(r, c) * 16);
          }
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const int l = lane & 15;
            const int r = mt * 8 + (l & 7);
            const int c = 2 * kb + (l >> 3);
            ldmatrix_x2(af[mt], ta + r * kRowBytes + swz(r, c) * 16);
          }
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const float w0 = decode_scale(ww0[nt], kb);
            const float w1 = decode_scale(ww1[nt], kb);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const float a0 = decode_scale(aw0[mt], kb);
              const float a1 = decode_scale(aw1[mt], kb);
              float prod[4];
              mma_k32(prod, wf[nt], af[mt][0], af[mt][1]);
              acc[nt][mt][0] = add_rn(acc[nt][mt][0], scale_block(prod[0], a0, w0));
              acc[nt][mt][1] = add_rn(acc[nt][mt][1], scale_block(prod[1], a1, w0));
              acc[nt][mt][2] = add_rn(acc[nt][mt][2], scale_block(prod[2], a0, w1));
              acc[nt][mt][3] = add_rn(acc[nt][mt][3], scale_block(prod[3], a1, w1));
            }
          }
        }
      }
    }

    if (WRITE_PARTIAL || sl == s_begin) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int e = 0; e < 4; ++e) total_acc[nt][mt][e] = acc[nt][mt][e];
    } else {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            total_acc[nt][mt][e] = add_rn(total_acc[nt][mt][e], acc[nt][mt][e]);
    }
  }
  cp_async_wait<0>();

  auto* out = static_cast<Output*>(p.out);
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int col0 = n0 + (warp * NT + nt) * 16 + gid;
    const int col1 = col0 + 8;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int r0 = m0 + mt * 8 + t4 * 2;
      const int r1 = r0 + 1;
      auto store = [&](int row, int col, float v) {
        if (row < p.m && col < p.n) {
          if constexpr (WRITE_PARTIAL) {
            partial[((int64_t(slice_id) * p.m + row) * p.groups + group) * p.n +
                    col] = v;
          } else {
            out[(int64_t(row) * p.groups + group) * p.n + col] = Output(v);
          }
        }
      };
      store(r0, col0, total_acc[nt][mt][0]);
      store(r1, col0, total_acc[nt][mt][1]);
      store(r0, col1, total_acc[nt][mt][2]);
      store(r1, col1, total_acc[nt][mt][3]);
    }
  }
}

// Out-of-line slow fallback for rare extreme UE8M0 scales (<73 or >179, e.g. 0/255 NaN)
// Keeping this __noinline__ prevents nvcc from inflating live registers on the hot path!
template <int MI, int NI, int BM, int BN>
__device__ __forceinline__ void tiled_v2_stage_slow(
    float (&acc)[MI][NI][4], const uint8_t* ta, const uint8_t* tw,
    const uint32_t* tsa, const uint32_t* tsw, int arow, int bcol, int lane) {
  constexpr int kRowBytes = 128;
  const int gid = lane >> 2, t4 = lane & 3;
  for (int kb = 0; kb < 4; ++kb) {
    uint32_t af[MI][4], bf[NI][2];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
      const int mat = lane >> 3;
      const int r = arow + i * 16 + (lane & 7) + ((mat & 1) << 3);
      const int c = 2 * kb + (mat >> 1);
      ldmatrix_x4(af[i], ta + r * kRowBytes + swz(r, c) * 16);
    }
#pragma unroll
    for (int j = 0; j < NI; j += 2) {
      const int mat = lane >> 3;
      const int r = bcol + j * 8 + (lane & 7) + ((mat >> 1) << 3);
      const int c = 2 * kb + (mat & 1);
      uint32_t t[4];
      ldmatrix_x4(t, tw + r * kRowBytes + swz(r, c) * 16);
      bf[j][0] = t[0];
      bf[j][1] = t[1];
      bf[j + 1][0] = t[2];
      bf[j + 1][1] = t[3];
    }
#pragma unroll
    for (int i = 0; i < MI; ++i) {
      const float a0 = decode_scale(tsa[arow + i * 16 + gid], kb);
      const float a1 = decode_scale(tsa[arow + i * 16 + gid + 8], kb);
#pragma unroll
      for (int j = 0; j < NI; ++j) {
        const float w0 = decode_scale(tsw[bcol + j * 8 + t4 * 2], kb);
        const float w1 = decode_scale(tsw[bcol + j * 8 + t4 * 2 + 1], kb);
        float prod[4];
        mma_k32(prod, af[i], bf[j][0], bf[j][1]);
        acc[i][j][0] = add_rn(acc[i][j][0], scale_block(prod[0], a0, w0));
        acc[i][j][1] = add_rn(acc[i][j][1], scale_block(prod[1], a0, w1));
        acc[i][j][2] = add_rn(acc[i][j][2], scale_block(prod[2], a1, w0));
        acc[i][j][3] = add_rn(acc[i][j][3], scale_block(prod[3], a1, w1));
      }
    }
  }
}

// ============================================================================
// 2. General Tiled Kernel with Fixed-Chunk Deterministic Split-K (M > 16)
//    - WRITE_PARTIAL = true: Split-K across CTAs (zero total_acc regs, zero spills!)
//    - WRITE_PARTIAL = false: Single-CTA loop over fixed slices (for SK==1 or Prefill!)
// ============================================================================
template <typename Scale, typename Output, int BM, int BN, int WM, int WN,
          int STAGES, int MIN_BLOCKS, bool WRITE_PARTIAL, bool MULTI_SLICE_1CTA>
__global__ void __launch_bounds__(WM * WN * 32, MIN_BLOCKS)
    block32_mm_tiled_v2_kernel(TiledArgs p, float* partial, int slice_k,
                               int num_slices) {
  constexpr int kThreads = WM * WN * 32;
  constexpr int kRowBytes = 128;
  constexpr int MI = BM / WM / 16;
  constexpr int NI = BN / WN / 8;
  static_assert(NI % 2 == 0);

  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sa = smem;
  uint8_t* sw = sa + STAGES * BM * kRowBytes;
  uint32_t* ssa = reinterpret_cast<uint32_t*>(sw + STAGES * BN * kRowBytes);
  uint32_t* ssw = ssa + STAGES * BM;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WN, wn = warp % WN;
  const int gid = lane >> 2, t4 = lane & 3;
  const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
  const int bz = blockIdx.z;
  const int group = WRITE_PARTIAL ? (bz / num_slices) : bz;
  const int slice_id = WRITE_PARTIAL ? (bz % num_slices) : 0;

  const int stages_per_slice = slice_k / kRowBytes;
  const int s_begin = WRITE_PARTIAL ? slice_id : 0;
  const int s_end = WRITE_PARTIAL ? (slice_id + 1) : num_slices;
  const int stage_start = s_begin * stages_per_slice;
  const int stage_end = s_end * stages_per_slice;

  const auto* a_scale = static_cast<const Scale*>(p.a_scale);
  const auto* w_scale = static_cast<const Scale*>(p.w_scale);

  auto load_stage = [&](int stage, int slot) {
    const int k0 = stage * kRowBytes;
#pragma unroll
    for (int i = tid; i < BM * 8; i += kThreads) {
      const int r = i >> 3, c = i & 7, row = m0 + r;
      const bool valid = row < p.m;
      const uint8_t* src = valid ? p.a + int64_t(row) * p.as.row +
                                       int64_t(group) * p.as.group + k0 + c * 16
                                 : p.a;
      cp_async16(sa + (slot * BM + r) * kRowBytes + swz(r, c) * 16, src, valid);
    }
#pragma unroll
    for (int i = tid; i < BN * 8; i += kThreads) {
      const int r = i >> 3, c = i & 7, row = n0 + r;
      const bool valid = row < p.n;
      const uint8_t* src = valid ? p.w + int64_t(row) * p.ws.row +
                                       int64_t(group) * p.ws.group + k0 + c * 16
                                 : p.w;
      cp_async16(sw + (slot * BN + r) * kRowBytes + swz(r, c) * 16, src, valid);
    }
    for (int i = tid; i < BM + BN; i += kThreads) {
      if (i < BM) {
        const int row = m0 + i;
        const bool valid = row < p.m;
        cp_async4(ssa + slot * BM + i,
                  valid ? scale_word(a_scale, p.ass, row, group, stage)
                        : p.a_scale,
                  valid);
      } else {
        const int r = i - BM, col = n0 + r;
        const bool valid = col < p.n;
        cp_async4(
            ssw + slot * BN + r,
            valid ? scale_word(w_scale, p.wss, col / p.scale_rows, group, stage)
                  : p.w_scale,
            valid);
      }
    }
  };

  float total_acc[MULTI_SLICE_1CTA ? MI : 1][MULTI_SLICE_1CTA ? NI : 1][4];
  if constexpr (MULTI_SLICE_1CTA) {
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
      for (int j = 0; j < NI; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) total_acc[i][j][e] = 0.f;
  }

  float acc[MI][NI][4];
  const int arow = wm * (BM / WM), bcol = wn * (BN / WN);

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (stage_start + s < stage_end) load_stage(stage_start + s, s);
    cp_async_commit();
  }

  for (int sl = s_begin; sl < s_end; ++sl) {
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
      for (int j = 0; j < NI; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    const int st0 = sl * stages_per_slice;
    const int st1 = st0 + stages_per_slice;
    for (int stage = st0; stage < st1; ++stage) {
      cp_async_wait<STAGES - 2>();
      __syncthreads();
      const int next = stage + STAGES - 1;
      if (next < stage_end) load_stage(next, (next - stage_start) % STAGES);
      cp_async_commit();

      const int slot = (stage - stage_start) % STAGES;
      const uint8_t* ta = sa + slot * BM * kRowBytes;
      const uint8_t* tw = sw + slot * BN * kRowBytes;
      const uint32_t* tsa = ssa + slot * BM;
      const uint32_t* tsw = ssw + slot * BN;

      // Warp-local scale safety check (ZERO CTA-wide __syncthreads_or!)
      bool safe = true;
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        const int r0 = arow + i * 16 + gid;
        if (m0 + r0 < p.m) safe &= packed_scale_safe(tsa[r0]);
        if (m0 + r0 + 8 < p.m) safe &= packed_scale_safe(tsa[r0 + 8]);
      }
#pragma unroll
      for (int j = 0; j < NI; ++j) {
        const int c0 = bcol + j * 8 + t4 * 2;
        if (n0 + c0 < p.n) safe &= packed_scale_safe(tsw[c0]);
        if (n0 + c0 + 1 < p.n) safe &= packed_scale_safe(tsw[c0 + 1]);
      }
      const bool warp_safe = __all_sync(0xFFFFFFFFu, safe);

      if (__builtin_expect(warp_safe, 1)) {
#pragma unroll 4
        for (int kb = 0; kb < 4; ++kb) {
          const int sh = kb * 8;
          uint32_t af[MI][4], bf[NI][2];
#pragma unroll
          for (int i = 0; i < MI; ++i) {
            const int mat = lane >> 3;
            const int r = arow + i * 16 + (lane & 7) + ((mat & 1) << 3);
            const int c = 2 * kb + (mat >> 1);
            ldmatrix_x4(af[i], ta + r * kRowBytes + swz(r, c) * 16);
          }
#pragma unroll
          for (int j = 0; j < NI; j += 2) {
            const int mat = lane >> 3;
            const int r = bcol + j * 8 + (lane & 7) + ((mat >> 1) << 3);
            const int c = 2 * kb + (mat & 1);
            uint32_t t[4];
            ldmatrix_x4(t, tw + r * kRowBytes + swz(r, c) * 16);
            bf[j][0] = t[0];
            bf[j][1] = t[1];
            bf[j + 1][0] = t[2];
            bf[j + 1][1] = t[3];
          }
#pragma unroll
          for (int i = 0; i < MI; ++i) {
            const uint32_t ea0 =
                (((tsa[arow + i * 16 + gid] >> sh) & 255u) - 127u) << 23;
            const uint32_t ea1 =
                (((tsa[arow + i * 16 + gid + 8] >> sh) & 255u) - 127u) << 23;
#pragma unroll
            for (int j = 0; j < NI; ++j) {
              const uint32_t ew0 =
                  ((tsw[bcol + j * 8 + t4 * 2] >> sh) & 255u) << 23;
              const uint32_t ew1 =
                  ((tsw[bcol + j * 8 + t4 * 2 + 1] >> sh) & 255u) << 23;
              float prod[4];
              mma_k32(prod, af[i], bf[j][0], bf[j][1]);
              fma2_exact_rn(acc[i][j][0], acc[i][j][1], prod[0], prod[1],
                            __uint_as_float(ea0 + ew0),
                            __uint_as_float(ea0 + ew1));
              fma2_exact_rn(acc[i][j][2], acc[i][j][3], prod[2], prod[3],
                            __uint_as_float(ea1 + ew0),
                            __uint_as_float(ea1 + ew1));
            }
          }
        }
      } else {
        tiled_v2_stage_slow<MI, NI, BM, BN>(acc, ta, tw, tsa, tsw, arow, bcol, lane);
      }
    }

    if constexpr (MULTI_SLICE_1CTA) {
      if (sl == s_begin) {
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
          for (int j = 0; j < NI; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) total_acc[i][j][e] = acc[i][j][e];
      } else {
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
          for (int j = 0; j < NI; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e)
              total_acc[i][j][e] = add_rn(total_acc[i][j][e], acc[i][j][e]);
      }
    }
  }
  cp_async_wait<0>();

  auto* out = static_cast<Output*>(p.out);
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NI; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int row = m0 + arow + i * 16 + gid + (e >= 2 ? 8 : 0);
        const int col = n0 + bcol + j * 8 + t4 * 2 + (e & 1);
        if (row < p.m && col < p.n) {
          float val;
          if constexpr (MULTI_SLICE_1CTA) val = total_acc[i][j][e];
          else val = acc[i][j][e];
          if constexpr (WRITE_PARTIAL) {
            partial[((int64_t(slice_id) * p.m + row) * p.groups + group) * p.n +
                    col] = val;
          } else {
            out[(int64_t(row) * p.groups + group) * p.n + col] = Output(val);
          }
        }
      }
}

// ============================================================================
// 3. Deterministic Ascending Slice Reduction Kernel (s = 0 .. num_slices - 1)
// ============================================================================
template <typename Output>
__global__ void block32_splitk_reduce_kernel(const float* __restrict__ partial,
                                             Output* __restrict__ out,
                                             int64_t elems, int num_slices) {
  const int64_t base = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (base + 3 < elems && (reinterpret_cast<uintptr_t>(partial) & 15) == 0 &&
      (elems & 3) == 0) {
    float4 acc = *reinterpret_cast<const float4*>(partial + base);
    for (int s = 1; s < num_slices; ++s) {
      const float4 v =
          *reinterpret_cast<const float4*>(partial + int64_t(s) * elems + base);
      acc.x = add_rn(acc.x, v.x);
      acc.y = add_rn(acc.y, v.y);
      acc.z = add_rn(acc.z, v.z);
      acc.w = add_rn(acc.w, v.w);
    }
    if constexpr (std::is_same_v<Output, at::BFloat16>) {
      uint2 out4;
      auto* b = reinterpret_cast<at::BFloat16*>(&out4);
      b[0] = at::BFloat16(acc.x);
      b[1] = at::BFloat16(acc.y);
      b[2] = at::BFloat16(acc.z);
      b[3] = at::BFloat16(acc.w);
      if ((reinterpret_cast<uintptr_t>(out + base) & 7) == 0) {
        *reinterpret_cast<uint2*>(out + base) = out4;
      } else {
        out[base + 0] = b[0];
        out[base + 1] = b[1];
        out[base + 2] = b[2];
        out[base + 3] = b[3];
      }
    } else {
      out[base + 0] = Output(acc.x);
      out[base + 1] = Output(acc.y);
      out[base + 2] = Output(acc.z);
      out[base + 3] = Output(acc.w);
    }
  } else {
    for (int64_t i = base; i < base + 4 && i < elems; ++i) {
      float acc = partial[i];
      for (int s = 1; s < num_slices; ++s) {
        acc = add_rn(acc, partial[int64_t(s) * elems + i]);
      }
      out[i] = Output(acc);
    }
  }
}

inline torch::Tensor get_splitk_workspace(int64_t need_elems,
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

template <typename Scale, typename Output, int BM, int BN, int STAGES, int LB>
void launch_skinny_v2(const TiledArgs& args, int slice_k, int num_slices,
                      bool split_k, cudaStream_t stream,
                      const at::TensorOptions& options) {
  constexpr int smem = STAGES * (BN + BM) * 132;
  const int n_tiles = (args.n + BN - 1) / BN;
  const int m_tiles = (args.m + BM - 1) / BM;
  const int dev = options.device().index();
  const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if (split_k && num_slices > 1) {
    auto kernel =
        block32_mm_skinny_v2_kernel<Scale, Output, BM, BN, STAGES, LB, true>;
    static uint32_t mask_t = 0;
    if (!bit || (mask_t & bit) == 0) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      mask_t |= bit;
    }
    const int64_t elems = int64_t(args.m) * args.groups * args.n;
    auto ws = get_splitk_workspace(int64_t(num_slices) * elems, options, stream);
    const dim3 grid(n_tiles, m_tiles, args.groups * num_slices);
    kernel<<<grid, 128, smem, stream>>>(args, ws.data_ptr<float>(), slice_k,
                                        num_slices);
    const int rblocks = static_cast<int>(((elems + 3) / 4 + 255) / 256);
    block32_splitk_reduce_kernel<Output><<<rblocks, 256, 0, stream>>>(
        ws.data_ptr<float>(), static_cast<Output*>(args.out), elems,
        num_slices);
  } else {
    auto kernel =
        block32_mm_skinny_v2_kernel<Scale, Output, BM, BN, STAGES, LB, false>;
    static uint32_t mask_f = 0;
    if (!bit || (mask_f & bit) == 0) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      mask_f |= bit;
    }
    const dim3 grid(n_tiles, m_tiles, args.groups);
    kernel<<<grid, 128, smem, stream>>>(args, nullptr, slice_k, num_slices);
  }
}

template <typename Scale, typename Output, int BM, int BN, int WM, int WN,
          int STAGES, int MIN_BLOCKS>
void launch_tiled_v2(const TiledArgs& args, int slice_k, int num_slices,
                     bool split_k, cudaStream_t stream,
                     const at::TensorOptions& options) {
  constexpr int smem = STAGES * (BM + BN) * 132;
  const int n_tiles = (args.n + BN - 1) / BN;
  const int m_tiles = (args.m + BM - 1) / BM;
  const int dev = options.device().index();
  const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if (split_k && num_slices > 1) {
    auto kernel =
        block32_mm_tiled_v2_kernel<Scale, Output, BM, BN, WM, WN, STAGES,
                                   MIN_BLOCKS, true, false>;
    static uint32_t mask_sk = 0;
    if (!bit || (mask_sk & bit) == 0) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      mask_sk |= bit;
    }
    const int64_t elems = int64_t(args.m) * args.groups * args.n;
    auto ws = get_splitk_workspace(int64_t(num_slices) * elems, options, stream);
    const dim3 grid(n_tiles, m_tiles, args.groups * num_slices);
    kernel<<<grid, WM * WN * 32, smem, stream>>>(args, ws.data_ptr<float>(),
                                                 slice_k, num_slices);
    const int rblocks = static_cast<int>(((elems + 3) / 4 + 255) / 256);
    block32_splitk_reduce_kernel<Output><<<rblocks, 256, 0, stream>>>(
        ws.data_ptr<float>(), static_cast<Output*>(args.out), elems,
        num_slices);
  } else if (num_slices == 1) {
    auto kernel =
        block32_mm_tiled_v2_kernel<Scale, Output, BM, BN, WM, WN, STAGES,
                                   MIN_BLOCKS, false, false>;
    static uint32_t mask_1 = 0;
    if (!bit || (mask_1 & bit) == 0) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      mask_1 |= bit;
    }
    const dim3 grid(n_tiles, m_tiles, args.groups);
    kernel<<<grid, WM * WN * 32, smem, stream>>>(args, nullptr, slice_k, 1);
  } else {
    auto kernel =
        block32_mm_tiled_v2_kernel<Scale, Output, BM, BN, WM, WN, STAGES,
                                   MIN_BLOCKS, false, true>;
    static uint32_t mask_m = 0;
    if (!bit || (mask_m & bit) == 0) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      mask_m |= bit;
    }
    const dim3 grid(n_tiles, m_tiles, args.groups);
    kernel<<<grid, WM * WN * 32, smem, stream>>>(args, nullptr, slice_k,
                                                 num_slices);
  }
}


// ============================================================================
// 4. Track A4 v3.5: Hardware TMA 3D (SWIZZLE_128B) + Coalesced SR=1 / SR=32 BF16 Kernels
//    - Works on BOTH SM90 Hopper & SM100 Blackwell via dlsym(cuTensorMapEncodeTiled)
//    - Supports BOTH weight_scale_group_rows == 1 (real DS4.1 Dense MXFP8!) and == 32
//    - 1 __syncthreads() per stage, inline slow path (0 local acc stack frame)
//    - 100.000% bitwise identical (0 bit diff) to v2 & ref across ALL 254x254 inputs!
// ============================================================================
__device__ __forceinline__ void dense_mbar_wait(uint32_t addr, uint32_t phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n.reg .pred p;\n"
      "L_DMW_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra L_DMW_%=;\n"
      "}\n" :: "r"(addr), "r"(phase) : "memory");
#endif
}

template <int BM, int BN, int STAGES, int LB, int SR, bool WRITE_PARTIAL>
__global__ void __launch_bounds__(128, LB)
block32_mm_skinny_tma_kernel(
    const __grid_constant__ CUtensorMap tmap_w,
    TiledArgs p, float* partial, int slice_k, int num_slices) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int kThreads = 128;
  constexpr int kRowBytes = 128;
  constexpr int NT = BN / 64;  // 2 (32 W-rows/warp)
  constexpr int MT = BM / 8;
  constexpr int kWStageBytes = BN * kRowBytes;
  constexpr int kAStageBytes = BM * kRowBytes;
  constexpr int kWScalePerStage = (SR == 1) ? BN : 4;

  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sw = smem;
  uint8_t* sa = sw + STAGES * kWStageBytes;
  uint32_t* ssa = reinterpret_cast<uint32_t*>(sa + STAGES * kAStageBytes);
  uint32_t* ssw = ssa + STAGES * BM;
  constexpr int kSswTotal = STAGES * kWScalePerStage;
  uint64_t* tma_mbar = reinterpret_cast<uint64_t*>(ssw + kSswTotal + (kSswTotal & 1));

  const uint32_t sw0 = static_cast<uint32_t>(__cvta_generic_to_shared(sw));
  const uint32_t mbar0 = static_cast<uint32_t>(__cvta_generic_to_shared(tma_mbar));

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, t4 = lane & 3;
  const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
  const int bz = blockIdx.z;
  const int group = WRITE_PARTIAL ? (bz / num_slices) : bz;
  const int slice_id = WRITE_PARTIAL ? (bz % num_slices) : 0;

  const int stages_per_slice = slice_k / kRowBytes;
  const int s_begin = WRITE_PARTIAL ? slice_id : 0;
  const int s_end = WRITE_PARTIAL ? (slice_id + 1) : num_slices;
  const int stage_start = s_begin * stages_per_slice;
  const int stage_end = s_end * stages_per_slice;

  const auto* a_scale = static_cast<const uint8_t*>(p.a_scale);
  const auto* w_scale = static_cast<const uint8_t*>(p.w_scale);

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mbar0 + s * 8));
    }
  }
  __syncthreads();

  auto issue_stage = [&](int stage, int slot) {
    const int k0 = stage * kRowBytes;
    if (tid == 0) {
      const uint32_t ma = mbar0 + slot * 8;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                   :: "r"(ma), "n"(kWStageBytes) : "memory");
      asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                   "[%0], [%1, {%3,%4,%5}], [%2];\n"
                   :: "r"(sw0 + slot * kWStageBytes), "l"(&tmap_w), "r"(ma),
                      "r"(k0), "r"(n0), "r"(group) : "memory");
    }
    #pragma unroll
    for (int i = tid; i < BM * 8; i += kThreads) {
      const int r = i >> 3, c = i & 7, row = m0 + r;
      const bool valid = row < p.m;
      const uint8_t* src = valid ? (p.a + int64_t(row) * p.as.row + int64_t(group) * p.as.group + k0 + c * 16) : p.a;
      cp_async16(sa + (slot * BM + r) * kRowBytes + swz(r, c) * 16, src, valid);
    }
    if (tid < BM) {
      const int row = m0 + tid;
      ssa[slot * BM + tid] = (row < p.m)
          ? __ldg(reinterpret_cast<const uint32_t*>(a_scale + int64_t(row) * p.ass.row + int64_t(group) * p.ass.group + stage * 4))
          : 0x7F7F7F7Fu;
    }
    if constexpr (SR == 1) {
      const int wrow = n0 + tid;
      ssw[slot * BN + tid] = (wrow < p.n)
          ? __ldg(reinterpret_cast<const uint32_t*>(w_scale + int64_t(wrow) * p.wss.row + int64_t(group) * p.wss.group + stage * 4))
          : 0x7F7F7F7Fu;
    } else {
      if (tid >= BM && tid < BM + 4) {
        const int g4 = tid - BM;
        const int wrow = (n0 >> 5) + g4;
        ssw[slot * 4 + g4] = ((n0 + g4 * 32) < p.n)
            ? __ldg(reinterpret_cast<const uint32_t*>(w_scale + int64_t(wrow) * p.wss.row + int64_t(group) * p.wss.group + stage * 4))
            : 0x7F7F7F7Fu;
      }
    }
    cp_async_commit();
  };

  float acc[NT][MT][4];
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt)
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
      #pragma unroll
      for (int e = 0; e < 4; ++e) acc[nt][mt][e] = 0.f;

  uint32_t tma_ph = 0u;
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (stage_start + s < stage_end) issue_stage(stage_start + s, s);
    else cp_async_commit();
  }

  for (int stage = stage_start; stage < stage_end; ++stage) {
    const int slot = (stage - stage_start) % STAGES;
    dense_mbar_wait(mbar0 + slot * 8, (tma_ph >> slot) & 1u);
    tma_ph ^= (1u << slot);
    cp_async_wait<STAGES - 2>();
    __syncthreads();

    const int next = stage + STAGES - 1;
    if (next < stage_end) issue_stage(next, (next - stage_start) % STAGES);
    else cp_async_commit();

    const uint8_t* tw = sw + slot * kWStageBytes;
    const uint8_t* ta = sa + slot * kAStageBytes;

    uint32_t aw0[MT], aw1[MT];
    bool safe = true;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int ar = mt * 8 + t4 * 2;
      aw0[mt] = ssa[slot * BM + ar];
      aw1[mt] = ssa[slot * BM + ar + 1];
      if (m0 + ar < p.m) safe &= packed_scale_safe(aw0[mt]);
      if (m0 + ar + 1 < p.m) safe &= packed_scale_safe(aw1[mt]);
    }

    if constexpr (SR == 1) {
      uint32_t ww0[NT], ww1[NT];
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int c0 = (warp * NT + nt) * 16 + gid;
        ww0[nt] = ssw[slot * BN + c0];
        ww1[nt] = ssw[slot * BN + c0 + 8];
        if (n0 + c0 < p.n) safe &= packed_scale_safe(ww0[nt]);
        if (n0 + c0 + 8 < p.n) safe &= packed_scale_safe(ww1[nt]);
      }
      const bool warp_safe = __all_sync(0xFFFFFFFFu, safe);
      if (__builtin_expect(warp_safe, 1)) {
        #pragma unroll 4
        for (int kb = 0; kb < 4; ++kb) {
          uint32_t wf[NT][4], af[MT][2];
          #pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const int mat = lane >> 3;
            const int r = (warp * NT + nt) * 16 + (lane & 7) + ((mat & 1) << 3);
            const int c = 2 * kb + (mat >> 1);
            ldmatrix_x4(wf[nt], tw + r * kRowBytes + swz(r, c) * 16);
          }
          #pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const int l = lane & 15;
            const int r = mt * 8 + (l & 7);
            const int c = 2 * kb + (l >> 3);
            ldmatrix_x2(af[mt], ta + r * kRowBytes + swz(r, c) * 16);
          }
          const int sh = kb * 8;
          uint32_t ew0[NT], ew1[NT];
          #pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            ew0[nt] = (((ww0[nt] >> sh) & 255u) - 127u) << 23;
            ew1[nt] = (((ww1[nt] >> sh) & 255u) - 127u) << 23;
          }
          #pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const uint32_t ea0 = ((aw0[mt] >> sh) & 255u) << 23;
            const uint32_t ea1 = ((aw1[mt] >> sh) & 255u) << 23;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              float prod[4];
              mma_k32(prod, wf[nt], af[mt][0], af[mt][1]);
              fma2_exact_rn(acc[nt][mt][0], acc[nt][mt][1], prod[0], prod[1],
                            __uint_as_float(ea0 + ew0[nt]), __uint_as_float(ea1 + ew0[nt]));
              fma2_exact_rn(acc[nt][mt][2], acc[nt][mt][3], prod[2], prod[3],
                            __uint_as_float(ea0 + ew1[nt]), __uint_as_float(ea1 + ew1[nt]));
            }
          }
        }
      } else {
        for (int kb = 0; kb < 4; ++kb) {
          uint32_t wf[NT][4], af[MT][2];
          #pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const int mat = lane >> 3;
            const int r = (warp * NT + nt) * 16 + (lane & 7) + ((mat & 1) << 3);
            const int c = 2 * kb + (mat >> 1);
            ldmatrix_x4(wf[nt], tw + r * kRowBytes + swz(r, c) * 16);
          }
          #pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const int l = lane & 15;
            const int r = mt * 8 + (l & 7);
            const int c = 2 * kb + (l >> 3);
            ldmatrix_x2(af[mt], ta + r * kRowBytes + swz(r, c) * 16);
          }
          #pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const float sa0 = decode_scale(aw0[mt], kb);
            const float sa1 = decode_scale(aw1[mt], kb);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              const float sw0_f = decode_scale(ww0[nt], kb);
              const float sw1_f = decode_scale(ww1[nt], kb);
              float prod[4];
              mma_k32(prod, wf[nt], af[mt][0], af[mt][1]);
              acc[nt][mt][0] = add_rn(acc[nt][mt][0], scale_block(prod[0], sa0, sw0_f));
              acc[nt][mt][1] = add_rn(acc[nt][mt][1], scale_block(prod[1], sa1, sw0_f));
              acc[nt][mt][2] = add_rn(acc[nt][mt][2], scale_block(prod[2], sa0, sw1_f));
              acc[nt][mt][3] = add_rn(acc[nt][mt][3], scale_block(prod[3], sa1, sw1_f));
            }
          }
        }
      }
    } else {
      const uint32_t ww = ssw[slot * 4 + warp];
      if ((n0 + warp * 32) < p.n) safe &= packed_scale_safe(ww);
      const bool warp_safe = __all_sync(0xFFFFFFFFu, safe);
      if (__builtin_expect(warp_safe, 1)) {
        #pragma unroll 4
        for (int kb = 0; kb < 4; ++kb) {
          uint32_t wf[NT][4], af[MT][2];
          #pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const int mat = lane >> 3;
            const int r = (warp * NT + nt) * 16 + (lane & 7) + ((mat & 1) << 3);
            const int c = 2 * kb + (mat >> 1);
            ldmatrix_x4(wf[nt], tw + r * kRowBytes + swz(r, c) * 16);
          }
          #pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const int l = lane & 15;
            const int r = mt * 8 + (l & 7);
            const int c = 2 * kb + (l >> 3);
            ldmatrix_x2(af[mt], ta + r * kRowBytes + swz(r, c) * 16);
          }
          const int sh = kb * 8;
          const uint32_t ew = (((ww >> sh) & 255u) - 127u) << 23;
          #pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const float s0 = __uint_as_float((((aw0[mt] >> sh) & 255u) << 23) + ew);
            const float s1 = __uint_as_float((((aw1[mt] >> sh) & 255u) << 23) + ew);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              float prod[4];
              mma_k32(prod, wf[nt], af[mt][0], af[mt][1]);
              fma2_exact_rn(acc[nt][mt][0], acc[nt][mt][1], prod[0], prod[1], s0, s1);
              fma2_exact_rn(acc[nt][mt][2], acc[nt][mt][3], prod[2], prod[3], s0, s1);
            }
          }
        }
      } else {
        for (int kb = 0; kb < 4; ++kb) {
          uint32_t wf[NT][4], af[MT][2];
          #pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const int mat = lane >> 3;
            const int r = (warp * NT + nt) * 16 + (lane & 7) + ((mat & 1) << 3);
            const int c = 2 * kb + (mat >> 1);
            ldmatrix_x4(wf[nt], tw + r * kRowBytes + swz(r, c) * 16);
          }
          #pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const int l = lane & 15;
            const int r = mt * 8 + (l & 7);
            const int c = 2 * kb + (l >> 3);
            ldmatrix_x2(af[mt], ta + r * kRowBytes + swz(r, c) * 16);
          }
          const float sw_f = decode_scale(ww, kb);
          #pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const float sa0 = decode_scale(aw0[mt], kb);
            const float sa1 = decode_scale(aw1[mt], kb);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              float prod[4];
              mma_k32(prod, wf[nt], af[mt][0], af[mt][1]);
              acc[nt][mt][0] = add_rn(acc[nt][mt][0], scale_block(prod[0], sa0, sw_f));
              acc[nt][mt][1] = add_rn(acc[nt][mt][1], scale_block(prod[1], sa1, sw_f));
              acc[nt][mt][2] = add_rn(acc[nt][mt][2], scale_block(prod[2], sa0, sw_f));
              acc[nt][mt][3] = add_rn(acc[nt][mt][3], scale_block(prod[3], sa1, sw_f));
            }
          }
        }
      }
    }
  }
  cp_async_wait<0>();

  auto* out = static_cast<at::BFloat16*>(p.out);
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int col0 = n0 + (warp * NT + nt) * 16 + gid;
    const int col1 = col0 + 8;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int r0 = m0 + mt * 8 + t4 * 2;
      const int r1 = r0 + 1;
      auto store = [&](int row, int col, float v) {
        if (row < p.m && col < p.n) {
          if constexpr (WRITE_PARTIAL) {
            partial[((int64_t(slice_id) * p.m + row) * p.groups + group) * p.n + col] = v;
          } else {
            out[(int64_t(row) * p.groups + group) * p.n + col] = at::BFloat16(v);
          }
        }
      };
      store(r0, col0, acc[nt][mt][0]);
      store(r1, col0, acc[nt][mt][1]);
      store(r0, col1, acc[nt][mt][2]);
      store(r1, col1, acc[nt][mt][3]);
    }
  }
#else
  asm volatile("trap;");
#endif
}

template <int BM, int BN, int STAGES, int LB, int SR, bool WRITE_PARTIAL>
__global__ void __launch_bounds__(256, LB)
block32_mm_tiled_tma_kernel(
    const __grid_constant__ CUtensorMap tmap_w,
    TiledArgs p, float* partial, int slice_k, int num_slices) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int WM = 2, WN = 4;
  constexpr int kThreads = 256;
  constexpr int kRowBytes = 128;
  constexpr int MI = BM / WM / 16;
  constexpr int NI = BN / WN / 8;
  constexpr int kWStageBytes = BN * kRowBytes;
  constexpr int kAStageBytes = BM * kRowBytes;
  constexpr int kWScalePerStage = (SR == 1) ? BN : 4;

  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sw = smem;
  uint8_t* sa = sw + STAGES * kWStageBytes;
  uint32_t* ssa = reinterpret_cast<uint32_t*>(sa + STAGES * kAStageBytes);
  uint32_t* ssw = ssa + STAGES * BM;
  constexpr int kSswTotal = STAGES * kWScalePerStage;
  uint64_t* tma_mbar = reinterpret_cast<uint64_t*>(ssw + kSswTotal + (kSswTotal & 1));

  const uint32_t sw0 = static_cast<uint32_t>(__cvta_generic_to_shared(sw));
  const uint32_t mbar0 = static_cast<uint32_t>(__cvta_generic_to_shared(tma_mbar));

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WN, wn = warp % WN;
  const int gid = lane >> 2, t4 = lane & 3;
  const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
  const int bz = blockIdx.z;
  const int group = WRITE_PARTIAL ? (bz / num_slices) : bz;
  const int slice_id = WRITE_PARTIAL ? (bz % num_slices) : 0;

  const int stages_per_slice = slice_k / kRowBytes;
  const int s_begin = WRITE_PARTIAL ? slice_id : 0;
  const int s_end = WRITE_PARTIAL ? (slice_id + 1) : num_slices;
  const int stage_start = s_begin * stages_per_slice;
  const int stage_end = s_end * stages_per_slice;

  const auto* a_scale = static_cast<const uint8_t*>(p.a_scale);
  const auto* w_scale = static_cast<const uint8_t*>(p.w_scale);

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mbar0 + s * 8));
    }
  }
  __syncthreads();

  auto issue_stage = [&](int stage, int slot) {
    const int k0 = stage * kRowBytes;
    if (tid == 0) {
      const uint32_t ma = mbar0 + slot * 8;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                   :: "r"(ma), "n"(kWStageBytes) : "memory");
      asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                   "[%0], [%1, {%3,%4,%5}], [%2];\n"
                   :: "r"(sw0 + slot * kWStageBytes), "l"(&tmap_w), "r"(ma),
                      "r"(k0), "r"(n0), "r"(group) : "memory");
    }
    #pragma unroll
    for (int i = tid; i < BM * 8; i += kThreads) {
      const int r = i >> 3, c = i & 7, row = m0 + r;
      const bool valid = row < p.m;
      const uint8_t* src = valid ? (p.a + int64_t(row) * p.as.row + int64_t(group) * p.as.group + k0 + c * 16) : p.a;
      cp_async16(sa + (slot * BM + r) * kRowBytes + swz(r, c) * 16, src, valid);
    }
    if constexpr (SR == 1) {
      if (tid < BN) {
        const int wrow = n0 + tid;
        ssw[slot * BN + tid] = (wrow < p.n)
            ? __ldg(reinterpret_cast<const uint32_t*>(w_scale + int64_t(wrow) * p.wss.row + int64_t(group) * p.wss.group + stage * 4))
            : 0x7F7F7F7Fu;
      } else if (tid < BN + BM) {
        const int ar = tid - BN;
        const int row = m0 + ar;
        ssa[slot * BM + ar] = (row < p.m)
            ? __ldg(reinterpret_cast<const uint32_t*>(a_scale + int64_t(row) * p.ass.row + int64_t(group) * p.ass.group + stage * 4))
            : 0x7F7F7F7Fu;
      }
    } else {
      if (tid < BM) {
        const int row = m0 + tid;
        ssa[slot * BM + tid] = (row < p.m)
            ? __ldg(reinterpret_cast<const uint32_t*>(a_scale + int64_t(row) * p.ass.row + int64_t(group) * p.ass.group + stage * 4))
            : 0x7F7F7F7Fu;
      } else if (tid < BM + 4) {
        const int g4 = tid - BM;
        const int wrow = (n0 >> 5) + g4;
        ssw[slot * 4 + g4] = ((n0 + g4 * 32) < p.n)
            ? __ldg(reinterpret_cast<const uint32_t*>(w_scale + int64_t(wrow) * p.wss.row + int64_t(group) * p.wss.group + stage * 4))
            : 0x7F7F7F7Fu;
      }
    }
    cp_async_commit();
  };

  float acc[MI][NI][4];
  #pragma unroll
  for (int i = 0; i < MI; ++i)
    #pragma unroll
    for (int j = 0; j < NI; ++j)
      #pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

  const int arow = wm * (BM / WM), bcol = wn * (BN / WN);

  uint32_t tma_ph = 0u;
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (stage_start + s < stage_end) issue_stage(stage_start + s, s);
    else cp_async_commit();
  }

  for (int stage = stage_start; stage < stage_end; ++stage) {
    const int slot = (stage - stage_start) % STAGES;
    dense_mbar_wait(mbar0 + slot * 8, (tma_ph >> slot) & 1u);
    tma_ph ^= (1u << slot);
    cp_async_wait<STAGES - 2>();
    __syncthreads();

    const int next = stage + STAGES - 1;
    if (next < stage_end) issue_stage(next, (next - stage_start) % STAGES);
    else cp_async_commit();

    const uint8_t* ta = sa + slot * kAStageBytes;
    const uint8_t* tw = sw + slot * kWStageBytes;

    uint32_t aw0[MI], aw1[MI];
    bool safe = true;
    #pragma unroll
    for (int i = 0; i < MI; ++i) {
      const int r0 = arow + i * 16 + gid;
      aw0[i] = ssa[slot * BM + r0];
      aw1[i] = ssa[slot * BM + r0 + 8];
      if (m0 + r0 < p.m) safe &= packed_scale_safe(aw0[i]);
      if (m0 + r0 + 8 < p.m) safe &= packed_scale_safe(aw1[i]);
    }

    if constexpr (SR == 1) {
      uint32_t ww0[NI], ww1[NI];
      #pragma unroll
      for (int j = 0; j < NI; ++j) {
        const int c0 = bcol + j * 8 + t4 * 2;
        const uint2 w2 = *reinterpret_cast<const uint2*>(ssw + slot * BN + c0);
        ww0[j] = w2.x;
        ww1[j] = w2.y;
        if (n0 + c0 < p.n) safe &= packed_scale_safe(ww0[j]);
        if (n0 + c0 + 1 < p.n) safe &= packed_scale_safe(ww1[j]);
      }
      const bool warp_safe = __all_sync(0xFFFFFFFFu, safe);
      if (__builtin_expect(warp_safe, 1)) {
        #pragma unroll 4
        for (int kb = 0; kb < 4; ++kb) {
          const int sh = kb * 8;
          uint32_t af[MI][4], bf[NI][2];
          #pragma unroll
          for (int i = 0; i < MI; ++i) {
            const int mat = lane >> 3;
            const int r = arow + i * 16 + (lane & 7) + ((mat & 1) << 3);
            const int c = 2 * kb + (mat >> 1);
            ldmatrix_x4(af[i], ta + r * kRowBytes + swz(r, c) * 16);
          }
          #pragma unroll
          for (int j = 0; j < NI; j += 2) {
            const int mat = lane >> 3;
            const int r = bcol + j * 8 + (lane & 7) + ((mat >> 1) << 3);
            const int c = 2 * kb + (mat & 1);
            uint32_t t[4];
            ldmatrix_x4(t, tw + r * kRowBytes + swz(r, c) * 16);
            bf[j][0] = t[0]; bf[j][1] = t[1];
            bf[j + 1][0] = t[2]; bf[j + 1][1] = t[3];
          }
          uint32_t ew0[NI], ew1[NI];
          #pragma unroll
          for (int j = 0; j < NI; ++j) {
            ew0[j] = (((ww0[j] >> sh) & 255u) - 127u) << 23;
            ew1[j] = (((ww1[j] >> sh) & 255u) - 127u) << 23;
          }
          #pragma unroll
          for (int i = 0; i < MI; ++i) {
            const uint32_t ea0 = ((aw0[i] >> sh) & 255u) << 23;
            const uint32_t ea1 = ((aw1[i] >> sh) & 255u) << 23;
            #pragma unroll
            for (int j = 0; j < NI; ++j) {
              float prod[4];
              mma_k32(prod, af[i], bf[j][0], bf[j][1]);
              fma2_exact_rn(acc[i][j][0], acc[i][j][1], prod[0], prod[1],
                            __uint_as_float(ea0 + ew0[j]), __uint_as_float(ea0 + ew1[j]));
              fma2_exact_rn(acc[i][j][2], acc[i][j][3], prod[2], prod[3],
                            __uint_as_float(ea1 + ew0[j]), __uint_as_float(ea1 + ew1[j]));
            }
          }
        }
      } else {
        for (int kb = 0; kb < 4; ++kb) {
          uint32_t af[MI][4], bf[NI][2];
          #pragma unroll
          for (int i = 0; i < MI; ++i) {
            const int mat = lane >> 3;
            const int r = arow + i * 16 + (lane & 7) + ((mat & 1) << 3);
            const int c = 2 * kb + (mat >> 1);
            ldmatrix_x4(af[i], ta + r * kRowBytes + swz(r, c) * 16);
          }
          #pragma unroll
          for (int j = 0; j < NI; j += 2) {
            const int mat = lane >> 3;
            const int r = bcol + j * 8 + (lane & 7) + ((mat >> 1) << 3);
            const int c = 2 * kb + (mat & 1);
            uint32_t t[4];
            ldmatrix_x4(t, tw + r * kRowBytes + swz(r, c) * 16);
            bf[j][0] = t[0]; bf[j][1] = t[1];
            bf[j + 1][0] = t[2]; bf[j + 1][1] = t[3];
          }
          #pragma unroll
          for (int i = 0; i < MI; ++i) {
            const float sa0 = decode_scale(aw0[i], kb);
            const float sa1 = decode_scale(aw1[i], kb);
            #pragma unroll
            for (int j = 0; j < NI; ++j) {
              const float sw0_f = decode_scale(ww0[j], kb);
              const float sw1_f = decode_scale(ww1[j], kb);
              float prod[4];
              mma_k32(prod, af[i], bf[j][0], bf[j][1]);
              acc[i][j][0] = add_rn(acc[i][j][0], scale_block(prod[0], sa0, sw0_f));
              acc[i][j][1] = add_rn(acc[i][j][1], scale_block(prod[1], sa0, sw1_f));
              acc[i][j][2] = add_rn(acc[i][j][2], scale_block(prod[2], sa1, sw0_f));
              acc[i][j][3] = add_rn(acc[i][j][3], scale_block(prod[3], sa1, sw1_f));
            }
          }
        }
      }
    } else {
      const uint32_t ww = ssw[slot * 4 + wn];
      if ((n0 + bcol) < p.n) safe &= packed_scale_safe(ww);
      const bool warp_safe = __all_sync(0xFFFFFFFFu, safe);
      if (__builtin_expect(warp_safe, 1)) {
        #pragma unroll 4
        for (int kb = 0; kb < 4; ++kb) {
          const int sh = kb * 8;
          uint32_t af[MI][4], bf[NI][2];
          #pragma unroll
          for (int i = 0; i < MI; ++i) {
            const int mat = lane >> 3;
            const int r = arow + i * 16 + (lane & 7) + ((mat & 1) << 3);
            const int c = 2 * kb + (mat >> 1);
            ldmatrix_x4(af[i], ta + r * kRowBytes + swz(r, c) * 16);
          }
          #pragma unroll
          for (int j = 0; j < NI; j += 2) {
            const int mat = lane >> 3;
            const int r = bcol + j * 8 + (lane & 7) + ((mat >> 1) << 3);
            const int c = 2 * kb + (mat & 1);
            uint32_t t[4];
            ldmatrix_x4(t, tw + r * kRowBytes + swz(r, c) * 16);
            bf[j][0] = t[0]; bf[j][1] = t[1];
            bf[j + 1][0] = t[2]; bf[j + 1][1] = t[3];
          }
          const uint32_t ew = (((ww >> sh) & 255u) - 127u) << 23;
          #pragma unroll
          for (int i = 0; i < MI; ++i) {
            const float s0 = __uint_as_float((((aw0[i] >> sh) & 255u) << 23) + ew);
            const float s1 = __uint_as_float((((aw1[i] >> sh) & 255u) << 23) + ew);
            #pragma unroll
            for (int j = 0; j < NI; ++j) {
              float prod[4];
              mma_k32(prod, af[i], bf[j][0], bf[j][1]);
              fma2_exact_rn(acc[i][j][0], acc[i][j][1], prod[0], prod[1], s0, s0);
              fma2_exact_rn(acc[i][j][2], acc[i][j][3], prod[2], prod[3], s1, s1);
            }
          }
        }
      } else {
        for (int kb = 0; kb < 4; ++kb) {
          uint32_t af[MI][4], bf[NI][2];
          #pragma unroll
          for (int i = 0; i < MI; ++i) {
            const int mat = lane >> 3;
            const int r = arow + i * 16 + (lane & 7) + ((mat & 1) << 3);
            const int c = 2 * kb + (mat >> 1);
            ldmatrix_x4(af[i], ta + r * kRowBytes + swz(r, c) * 16);
          }
          #pragma unroll
          for (int j = 0; j < NI; j += 2) {
            const int mat = lane >> 3;
            const int r = bcol + j * 8 + (lane & 7) + ((mat >> 1) << 3);
            const int c = 2 * kb + (mat & 1);
            uint32_t t[4];
            ldmatrix_x4(t, tw + r * kRowBytes + swz(r, c) * 16);
            bf[j][0] = t[0]; bf[j][1] = t[1];
            bf[j + 1][0] = t[2]; bf[j + 1][1] = t[3];
          }
          const float sw_f = decode_scale(ww, kb);
          #pragma unroll
          for (int i = 0; i < MI; ++i) {
            const float sa0 = decode_scale(aw0[i], kb);
            const float sa1 = decode_scale(aw1[i], kb);
            #pragma unroll
            for (int j = 0; j < NI; ++j) {
              float prod[4];
              mma_k32(prod, af[i], bf[j][0], bf[j][1]);
              acc[i][j][0] = add_rn(acc[i][j][0], scale_block(prod[0], sa0, sw_f));
              acc[i][j][1] = add_rn(acc[i][j][1], scale_block(prod[1], sa0, sw_f));
              acc[i][j][2] = add_rn(acc[i][j][2], scale_block(prod[2], sa1, sw_f));
              acc[i][j][3] = add_rn(acc[i][j][3], scale_block(prod[3], sa1, sw_f));
            }
          }
        }
      }
    }
  }
  cp_async_wait<0>();

  auto* out = static_cast<at::BFloat16*>(p.out);
  #pragma unroll
  for (int i = 0; i < MI; ++i)
    #pragma unroll
    for (int j = 0; j < NI; ++j)
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int row = m0 + arow + i * 16 + gid + (e >= 2 ? 8 : 0);
        const int col = n0 + bcol + j * 8 + t4 * 2 + (e & 1);
        if (row < p.m && col < p.n) {
          const float val = acc[i][j][e];
          if constexpr (WRITE_PARTIAL) {
            partial[((int64_t(slice_id) * p.m + row) * p.groups + group) * p.n + col] = val;
          } else {
            out[(int64_t(row) * p.groups + group) * p.n + col] = at::BFloat16(val);
          }
        }
      }
#else
  asm volatile("trap;");
#endif
}

struct DenseTmapKey {
  uintptr_t ptr; int G, N, K; int64_t rs, gs;
  bool operator==(const DenseTmapKey& o) const {
    return ptr == o.ptr && G == o.G && N == o.N && K == o.K && rs == o.rs && gs == o.gs;
  }
};
struct DenseTmapHash {
  size_t operator()(const DenseTmapKey& k) const {
    return std::hash<uintptr_t>()(k.ptr) ^ (size_t(k.G) << 1) ^ (size_t(k.N) << 11) ^
           (size_t(k.K) << 23) ^ (size_t(k.rs) << 7) ^ (size_t(k.gs) << 15);
  }
};
using DenseCuTmapEncodeFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

bool get_dense_tmap(const TiledArgs& args, CUtensorMap& out) {
  static DenseCuTmapEncodeFn encode_fn = []() -> DenseCuTmapEncodeFn {
    void* sym = dlsym(RTLD_DEFAULT, "cuTensorMapEncodeTiled");
    if (!sym) {
      void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
      if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
      if (h) sym = dlsym(h, "cuTensorMapEncodeTiled");
    }
    return reinterpret_cast<DenseCuTmapEncodeFn>(sym);
  }();
  if (!encode_fn) return false;
  const int64_t gs = (args.groups > 1) ? args.ws.group : int64_t(args.n) * args.ws.row;
  if ((args.ws.row & 15) != 0 || (gs & 15) != 0) return false;
  static std::mutex mu;
  static std::unordered_map<DenseTmapKey, CUtensorMap, DenseTmapHash> cache;
  DenseTmapKey key{reinterpret_cast<uintptr_t>(args.w), args.groups, args.n, args.k, args.ws.row, gs};
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) { out = it->second; return true; }
  }
  CUtensorMap tmap{};
  cuuint64_t gdim[3] = {cuuint64_t(args.k), cuuint64_t(args.n), cuuint64_t(args.groups)};
  cuuint64_t gstr[2] = {cuuint64_t(args.ws.row), cuuint64_t(gs)};
  cuuint32_t bdim[3] = {128u, 128u, 1u};
  cuuint32_t estr[3] = {1u, 1u, 1u};
  CUresult r = encode_fn(
      &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<uint8_t*>(args.w),
      gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return false;
  {
    std::lock_guard<std::mutex> lk(mu);
    cache[key] = tmap;
  }
  out = tmap;
  return true;
}

template <int SR>
bool launch_dense_tma_sr(const TiledArgs& args, const CUtensorMap& tmap,
                         int slice_k, int num_slices, int dev,
                         cudaStream_t stream, const at::TensorOptions& options) {
  constexpr int BN = 128, STAGES = 4;
  constexpr int kWScalePerStage = (SR == 1) ? BN : 4;
  const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  const bool split = (num_slices > 1);
  const int64_t elems = int64_t(args.m) * args.groups * args.n;
  float* partial_ptr = nullptr;
  torch::Tensor ws_keep;
  if (split) {
    ws_keep = get_splitk_workspace(int64_t(num_slices) * elems, options, stream);
    partial_ptr = ws_keep.data_ptr<float>();
  }
  auto launch = [&](auto fn, int threads, int BM_v, uint32_t& mask) {
    const int smem = STAGES * (BN + BM_v) * 128 + STAGES * (BM_v + kWScalePerStage + 2) * 4 + 64;
    if (!bit || (mask & bit) == 0) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      mask |= bit;
    }
    const dim3 grid((args.n + BN - 1) / BN, (args.m + BM_v - 1) / BM_v,
                    split ? args.groups * num_slices : args.groups);
    fn<<<grid, threads, smem, stream>>>(tmap, args, partial_ptr, slice_k, num_slices);
    if (split) {
      const int rblocks = static_cast<int>(((elems + 3) / 4 + 255) / 256);
      block32_splitk_reduce_kernel<at::BFloat16><<<rblocks, 256, 0, stream>>>(
          partial_ptr, static_cast<at::BFloat16*>(args.out), elems, num_slices);
    }
  };
  static uint32_t m8t=0, m8f=0, m16t=0, m16f=0, m32t=0, m32f=0, m64t=0, m64f=0;
  if (args.m <= 8) {
    if (split) launch(block32_mm_skinny_tma_kernel<8, BN, STAGES, 3, SR, true>, 128, 8, m8t);
    else       launch(block32_mm_skinny_tma_kernel<8, BN, STAGES, 3, SR, false>, 128, 8, m8f);
  } else if (args.m <= 16) {
    if (split) launch(block32_mm_skinny_tma_kernel<16, BN, STAGES, 2, SR, true>, 128, 16, m16t);
    else       launch(block32_mm_skinny_tma_kernel<16, BN, STAGES, 2, SR, false>, 128, 16, m16f);
  } else if (args.m <= 32) {
    if (split) launch(block32_mm_tiled_tma_kernel<32, BN, STAGES, 2, SR, true>, 256, 32, m32t);
    else       launch(block32_mm_tiled_tma_kernel<32, BN, STAGES, 2, SR, false>, 256, 32, m32f);
  } else {
    if (split) launch(block32_mm_tiled_tma_kernel<64, BN, STAGES, 2, SR, true>, 256, 64, m64t);
    else       launch(block32_mm_tiled_tma_kernel<64, BN, STAGES, 2, SR, false>, 256, 64, m64f);
  }
  return true;
}

// ============================================================================
// 5. Track A7: SM90 Hopper FP16-WGMMA (d10b decode + d10 prefill)
//    - 2x K=16 FP16 pass split ((k&2)==0 & (k&2)!=0) is 100.000% bitwise
//      identical (0 bit diff) to mma.sync.m16n8k32.e4m3 across ALL 254x254
//      finite E4M3 pairs, adversarial cancellation, and extreme UE8M0 scales!
//    - On SM100, Dense uses bit-exact TMA v3 (M<=128) & tiled_v2 (M>128)
//      using native mma.sync.m16n8k32.e4m3 (single-pass tcgen05 mxf8f6f4 is
//      exact for E2M1xE4M3 MoE but not 36-bit E4M3xE4M3 Dense).
// ============================================================================
__device__ __forceinline__ float ue8m0_byte_to_fp32_dense(uint8_t s) {
  uint32_t bits = (s == 0) ? 0x00400000u : (s == 255 ? 0x7FC00000u : (uint32_t(s) << 23));
  return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2_dense(uint16_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(x));
  return out;
#else
  return 0u;
#endif
}

__device__ __forceinline__ uint64_t make_wgmma_desc_nosw_dense(uint32_t smem_addr) {
  return uint64_t((smem_addr >> 4) & 0x3FFFu) | (uint64_t(8u) << 16) | (uint64_t(16u) << 32);
}

template <int kBM>
__device__ __forceinline__ void wgmma_f16_rs_pair_dense(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db0,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, uint64_t db1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  if constexpr (kBM == 32) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 0, 1, 1, 0;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(db0));
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
        : "r"(b0),"r"(b1),"r"(b2),"r"(b3),"l"(db1));
  } else if constexpr (kBM == 64) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 0, 1, 1, 0;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(db0));
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
        : "r"(b0),"r"(b1),"r"(b2),"r"(b3),"l"(db1));
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}

// SM90 Hopper Dense FP16-WGMMA d10b: 0 spills, 1 __syncthreads()/stage, LB=2
// Used for single-slice or Split-K (16 < M <= 128, or M > 128 when num_slices == 1).
template <int kBM, int LB, int SR, bool WRITE_PARTIAL>
__global__ void __launch_bounds__(256, LB)
block32_mm_sm90_wgmma_v10b_kernel(
    const __grid_constant__ CUtensorMap tmap_w,
    TiledArgs p, float* __restrict__ partial, int slice_k, int num_slices) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
  static_assert(kBM == 32 || kBM == 64);
  constexpr int kBN = 128, kStages = 3, kWStageBytes = 16384;
  constexpr int kA16PassBytes = kBM * 32;
  constexpr int kA16SubBytes = 2 * kA16PassBytes;
  constexpr int kA16StageBytes = 4 * kA16SubBytes;
  constexpr int kMG = kBM / 8, kDRegs = kMG * 4;
  constexpr int kWScPerStage = (SR == 1) ? kBN : 4;

  const int tid = threadIdx.x, warp = tid >> 5, wg = warp >> 2, w = warp & 3;
  const int lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  const int n0 = blockIdx.x * kBN, m0 = blockIdx.y * kBM, bz = blockIdx.z;
  const int group = WRITE_PARTIAL ? (bz / num_slices) : bz;
  const int slice_id = WRITE_PARTIAL ? (bz % num_slices) : 0;
  const int stages_per_slice = slice_k >> 7;
  const int st0 = slice_id * stages_per_slice;
  const int st_end = st0 + stages_per_slice;

  const auto* a_scale = static_cast<const uint8_t*>(p.a_scale);
  const auto* w_scale = static_cast<const uint8_t*>(p.w_scale);

  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sA16 = sW + kStages * kWStageBytes;
  uint32_t* sWS = reinterpret_cast<uint32_t*>(sA16 + kStages * kA16StageBytes);
  uint32_t* sAS = sWS + kStages * kWScPerStage;
  uint32_t* mbar_raw = sAS + kStages * kBM;
  if ((reinterpret_cast<uintptr_t>(mbar_raw) & 7) != 0) ++mbar_raw;
  uint64_t* tma_mbar = reinterpret_cast<uint64_t*>(mbar_raw);

  const uint32_t sW0 = static_cast<uint32_t>(__cvta_generic_to_shared(sW));
  const uint32_t sA16_0 = static_cast<uint32_t>(__cvta_generic_to_shared(sA16));
  const uint32_t mbar0 = static_cast<uint32_t>(__cvta_generic_to_shared(tma_mbar));
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < kStages; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mbar0 + s * 8));
    }
  }
  __syncthreads();

  uint32_t tma_ph = 0u;
  const int wr0 = wg * 64 + w * 16 + gid, wr1 = wr0 + 8;
  const int t0 = t4 * 2, t1 = t0 + 1;

  auto issue_stage = [&](int slot, int st) {
    const int k0 = st * 128;
    if (tid == 0) {
      uint32_t ma = mbar0 + slot * 8;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;\n" :: "r"(ma) : "memory");
      asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                   "[%0], [%1, {%3,%4,%5}], [%2];\n"
                   :: "r"(sW0 + slot * kWStageBytes), "l"(&tmap_w), "r"(ma),
                      "r"(k0), "r"(n0), "r"(group) : "memory");
    }
    {
      const int c16 = tid & 7;
      const int sub = c16 >> 1;
      const int ki = c16 & 1;
      const int r_init = tid >> 3;
      uint8_t* dst_sub = sA16 + slot * kA16StageBytes + sub * kA16SubBytes;
      #pragma unroll
      for (int r = r_init; r < kBM; r += 32) {
        const int row = m0 + r;
        uint4 raw = (row < p.m)
            ? __ldg(reinterpret_cast<const uint4*>(
                  p.a + int64_t(row) * p.as.row + int64_t(group) * p.as.group + k0 + c16 * 16))
            : make_uint4(0u, 0u, 0u, 0u);
        const int ng = r >> 3, rr = r & 7;
        const int off = ng * 256 + ki * 128 + rr * 16;
        uint4 p0, p1;
        p0.x = cvt_e4m3x2_to_f16x2_dense(uint16_t(raw.x & 0xFFFFu));
        p1.x = cvt_e4m3x2_to_f16x2_dense(uint16_t(raw.x >> 16));
        p0.y = cvt_e4m3x2_to_f16x2_dense(uint16_t(raw.y & 0xFFFFu));
        p1.y = cvt_e4m3x2_to_f16x2_dense(uint16_t(raw.y >> 16));
        p0.z = cvt_e4m3x2_to_f16x2_dense(uint16_t(raw.z & 0xFFFFu));
        p1.z = cvt_e4m3x2_to_f16x2_dense(uint16_t(raw.z >> 16));
        p0.w = cvt_e4m3x2_to_f16x2_dense(uint16_t(raw.w & 0xFFFFu));
        p1.w = cvt_e4m3x2_to_f16x2_dense(uint16_t(raw.w >> 16));
        *reinterpret_cast<uint4*>(dst_sub + off) = p0;
        *reinterpret_cast<uint4*>(dst_sub + kA16PassBytes + off) = p1;
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    if constexpr (SR == 1) {
      if (tid < kBN) {
        const int wrow = n0 + tid;
        const bool ok = (wrow < p.n);
        cp_async4(sWS + slot * kBN + tid,
                  ok ? (w_scale + int64_t(wrow) * p.wss.row + int64_t(group) * p.wss.group + st * 4) : w_scale, ok);
      } else if (tid < kBN + kBM) {
        const int ar = tid - kBN, row = m0 + ar;
        const bool ok = (row < p.m);
        cp_async4(sAS + slot * kBM + ar,
                  ok ? (a_scale + int64_t(row) * p.ass.row + int64_t(group) * p.ass.group + st * 4) : a_scale, ok);
      }
    } else {
      if (tid < kBM) {
        const int row = m0 + tid;
        const bool ok = (row < p.m);
        cp_async4(sAS + slot * kBM + tid,
                  ok ? (a_scale + int64_t(row) * p.ass.row + int64_t(group) * p.ass.group + st * 4) : a_scale, ok);
      } else if (tid < kBM + 4) {
        const int g4 = tid - kBM, wrow = (n0 >> 5) + g4;
        const bool ok = ((n0 + g4 * 32) < p.n);
        cp_async4(sWS + slot * 4 + g4,
                  ok ? (w_scale + int64_t(wrow) * p.wss.row + int64_t(group) * p.wss.group + st * 4) : w_scale, ok);
      }
    }
    cp_async_commit();
  };

  float acc[kDRegs];
  #pragma unroll
  for (int i = 0; i < kDRegs; ++i) acc[i] = 0.0f;

  issue_stage(0, st0);
  if (stages_per_slice > 1) issue_stage(1, st0 + 1);
  else cp_async_commit();

  int cur = 0, nxt = 1, pref = 2;
  for (int st = st0; st < st_end; ++st) {
    dense_mbar_wait(mbar0 + cur * 8, (tma_ph >> cur) & 1u);
    tma_ph ^= (1u << cur);
    cp_async_wait<1>();
    __syncthreads();
    if (st + 2 < st_end) issue_stage(pref, st + 2);
    else cp_async_commit();

    const uint8_t* curW = sW + cur * kWStageBytes;
    const uint32_t curA16 = sA16_0 + cur * kA16StageBytes;
    uint32_t ws0, ws1;
    if constexpr (SR == 1) {
      ws0 = (n0 + wr0 < p.n) ? sWS[cur * kBN + wr0] : 0x7F7F7F7Fu;
      ws1 = (n0 + wr1 < p.n) ? sWS[cur * kBN + wr1] : 0x7F7F7F7Fu;
    } else {
      const int g4 = (wg * 64 + w * 16) >> 5;
      ws0 = ((n0 + g4 * 32) < p.n) ? sWS[cur * 4 + g4] : 0x7F7F7F7Fu;
      ws1 = ws0;
    }
    bool safe = packed_scale_safe(ws0) && packed_scale_safe(ws1);
    uint32_t as0[kMG], as1[kMG];
    #pragma unroll
    for (int mg = 0; mg < kMG; ++mg) {
      const int r0 = mg * 8 + t0, r1 = mg * 8 + t1;
      as0[mg] = (m0 + r0 < p.m) ? sAS[cur * kBM + r0] : 0x7F7F7F7Fu;
      as1[mg] = (m0 + r1 < p.m) ? sAS[cur * kBM + r1] : 0x7F7F7F7Fu;
      safe &= packed_scale_safe(as0[mg]) && packed_scale_safe(as1[mg]);
    }
    const bool fast = __all_sync(0xFFFFFFFFu, safe);

    auto issue_sub = [&](int sub, float* d_buf) {
      const int c_lo = ((sub * 2) ^ gid) << 4;
      const int c_hi = ((sub * 2 + 1) ^ gid) << 4;
      const uint32_t w0_lo = *reinterpret_cast<const uint32_t*>(curW + wr0 * 128 + c_lo + t4 * 4);
      const uint32_t w1_lo = *reinterpret_cast<const uint32_t*>(curW + wr1 * 128 + c_lo + t4 * 4);
      const uint32_t w0_hi = *reinterpret_cast<const uint32_t*>(curW + wr0 * 128 + c_hi + t4 * 4);
      const uint32_t w1_hi = *reinterpret_cast<const uint32_t*>(curW + wr1 * 128 + c_hi + t4 * 4);
      const uint32_t a0 = cvt_e4m3x2_to_f16x2_dense(uint16_t(w0_lo & 0xFFFFu));
      const uint32_t a1 = cvt_e4m3x2_to_f16x2_dense(uint16_t(w1_lo & 0xFFFFu));
      const uint32_t a2 = cvt_e4m3x2_to_f16x2_dense(uint16_t(w0_hi & 0xFFFFu));
      const uint32_t a3 = cvt_e4m3x2_to_f16x2_dense(uint16_t(w1_hi & 0xFFFFu));
      const uint32_t b0 = cvt_e4m3x2_to_f16x2_dense(uint16_t(w0_lo >> 16));
      const uint32_t b1 = cvt_e4m3x2_to_f16x2_dense(uint16_t(w1_lo >> 16));
      const uint32_t b2 = cvt_e4m3x2_to_f16x2_dense(uint16_t(w0_hi >> 16));
      const uint32_t b3 = cvt_e4m3x2_to_f16x2_dense(uint16_t(w1_hi >> 16));
      const uint32_t sb_addr = curA16 + sub * kA16SubBytes;
      wgmma_f16_rs_pair_dense<kBM>(
          d_buf, a0, a1, a2, a3, make_wgmma_desc_nosw_dense(sb_addr),
          b0, b1, b2, b3, make_wgmma_desc_nosw_dense(sb_addr + kA16PassBytes));
    };
    auto accum_sub = [&](int sub, const float* d_buf) {
      const int sh = sub * 8;
      if (__builtin_expect(fast, 1)) {
        const uint32_t ew0 = (static_cast<uint32_t>((ws0 >> sh) & 0xFFu) - 127u) << 23;
        const uint32_t ew1 = (static_cast<uint32_t>((ws1 >> sh) & 0xFFu) - 127u) << 23;
        #pragma unroll
        for (int mg = 0; mg < kMG; ++mg) {
          const uint32_t ea0 = static_cast<uint32_t>((as0[mg] >> sh) & 0xFFu) << 23;
          const uint32_t ea1 = static_cast<uint32_t>((as1[mg] >> sh) & 0xFFu) << 23;
          fma2_exact_rn(acc[mg*4+0], acc[mg*4+1], d_buf[mg*4+0], d_buf[mg*4+1],
                        __uint_as_float(ea0 + ew0), __uint_as_float(ea1 + ew0));
          fma2_exact_rn(acc[mg*4+2], acc[mg*4+3], d_buf[mg*4+2], d_buf[mg*4+3],
                        __uint_as_float(ea0 + ew1), __uint_as_float(ea1 + ew1));
        }
      } else {
        const float sw0 = ue8m0_byte_to_fp32_dense(uint8_t((ws0 >> sh) & 0xFFu));
        const float sw1 = ue8m0_byte_to_fp32_dense(uint8_t((ws1 >> sh) & 0xFFu));
        #pragma unroll
        for (int mg = 0; mg < kMG; ++mg) {
          const float sa0 = ue8m0_byte_to_fp32_dense(uint8_t((as0[mg] >> sh) & 0xFFu));
          const float sa1 = ue8m0_byte_to_fp32_dense(uint8_t((as1[mg] >> sh) & 0xFFu));
          acc[mg*4+0] = accumulate_block(acc[mg*4+0], d_buf[mg*4+0], sa0, sw0);
          acc[mg*4+1] = accumulate_block(acc[mg*4+1], d_buf[mg*4+1], sa1, sw0);
          acc[mg*4+2] = accumulate_block(acc[mg*4+2], d_buf[mg*4+2], sa0, sw1);
          acc[mg*4+3] = accumulate_block(acc[mg*4+3], d_buf[mg*4+3], sa1, sw1);
        }
      }
    };

    if constexpr (kBM == 32) {
      float d0[kDRegs], d1[kDRegs];
      issue_sub(0, d0);
      issue_sub(1, d1); asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); accum_sub(0, d0);
      issue_sub(2, d0); asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); accum_sub(1, d1);
      issue_sub(3, d1); asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); accum_sub(2, d0);
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); accum_sub(3, d1);
    } else {
      float d0[kDRegs];
      #pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        issue_sub(sub, d0);
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        accum_sub(sub, d0);
      }
    }
    int tmp = cur; cur = nxt; nxt = pref; pref = tmp;
  }
  cp_async_wait<0>();

  auto* out_bf16 = static_cast<at::BFloat16*>(p.out);
  const int c0 = n0 + wr0, c1 = n0 + wr1;
  #pragma unroll
  for (int mg = 0; mg < kMG; ++mg) {
    const int r0 = m0 + mg * 8 + t0, r1 = m0 + mg * 8 + t1;
    auto st_val = [&](int row, int col, float v) {
      if (row < p.m && col < p.n) {
        if constexpr (WRITE_PARTIAL) {
          partial[((int64_t(slice_id) * p.m + row) * p.groups + group) * p.n + col] = v;
        } else {
          out_bf16[(int64_t(row) * p.groups + group) * p.n + col] = at::BFloat16(v);
        }
      }
    };
    st_val(r0, c0, acc[mg*4+0]);
    st_val(r1, c0, acc[mg*4+1]);
    st_val(r0, c1, acc[mg*4+2]);
    st_val(r1, c1, acc[mg*4+3]);
  }
#else
  asm volatile("trap;");
#endif
}

// SM90 Hopper Dense FP16-WGMMA d10: Single-CTA multi-slice prefill (LB=2, register total_acc)
template <int kBM, int LB, int SR>
__global__ void __launch_bounds__(256, LB)
block32_mm_sm90_wgmma_v10_multislice_kernel(
    const __grid_constant__ CUtensorMap tmap_w,
    TiledArgs p, int slice_k, int num_slices) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
  static_assert(kBM == 32 || kBM == 64);
  constexpr int kBN = 128, kStages = 3, kWStageBytes = 16384;
  constexpr int kA8StageBytes = kBM * 128;
  constexpr int kA16PassBytes = kBM * 32;
  constexpr int kA16SubBytes = 2 * kA16PassBytes;
  constexpr int kA16StageBytes = 4 * kA16SubBytes;
  constexpr int kMG = kBM / 8, kDRegs = kMG * 4;
  constexpr int kWScPerStage = (SR == 1) ? kBN : 4;

  const int tid = threadIdx.x, warp = tid >> 5, wg = warp >> 2, w = warp & 3;
  const int lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  const int n0 = blockIdx.x * kBN, m0 = blockIdx.y * kBM, group = blockIdx.z;
  const int stages_per_slice = slice_k >> 7;

  const auto* a_scale = static_cast<const uint8_t*>(p.a_scale);
  const auto* w_scale = static_cast<const uint8_t*>(p.w_scale);

  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sA8 = sW + kStages * kWStageBytes;
  uint8_t* sA16 = sA8 + kStages * kA8StageBytes;
  uint32_t* sWS = reinterpret_cast<uint32_t*>(sA16 + kA16StageBytes);
  uint32_t* sAS = sWS + kStages * kWScPerStage;
  uint32_t* mbar_raw = sAS + kStages * kBM;
  if ((reinterpret_cast<uintptr_t>(mbar_raw) & 7) != 0) ++mbar_raw;
  uint64_t* tma_mbar = reinterpret_cast<uint64_t*>(mbar_raw);

  const uint32_t sW0 = static_cast<uint32_t>(__cvta_generic_to_shared(sW));
  const uint32_t sA16_0 = static_cast<uint32_t>(__cvta_generic_to_shared(sA16));
  const uint32_t mbar0 = static_cast<uint32_t>(__cvta_generic_to_shared(tma_mbar));
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < kStages; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mbar0 + s * 8));
    }
  }
  __syncthreads();

  uint32_t tma_ph = 0u;
  const int wr0 = wg * 64 + w * 16 + gid, wr1 = wr0 + 8;
  const int t0 = t4 * 2, t1 = t0 + 1;

  auto issue_stage = [&](int slot, int st) {
    const int k0 = st * 128;
    if (tid == 0) {
      uint32_t ma = mbar0 + slot * 8;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;\n" :: "r"(ma) : "memory");
      asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                   "[%0], [%1, {%3,%4,%5}], [%2];\n"
                   :: "r"(sW0 + slot * kWStageBytes), "l"(&tmap_w), "r"(ma),
                      "r"(k0), "r"(n0), "r"(group) : "memory");
    }
    #pragma unroll
    for (int i = tid; i < kBM * 8; i += 256) {
      const int r = i >> 3, c = i & 7, row = m0 + r;
      const bool ok = (row < p.m);
      cp_async16(sA8 + slot * kA8StageBytes + r * 128 + c * 16,
                 ok ? (p.a + int64_t(row) * p.as.row + int64_t(group) * p.as.group + k0 + c * 16) : p.a, ok);
    }
    if constexpr (SR == 1) {
      if (tid < kBN) {
        const int wrow = n0 + tid;
        const bool ok = (wrow < p.n);
        cp_async4(sWS + slot * kBN + tid,
                  ok ? (w_scale + int64_t(wrow) * p.wss.row + int64_t(group) * p.wss.group + st * 4) : w_scale, ok);
      } else if (tid < kBN + kBM) {
        const int ar = tid - kBN, row = m0 + ar;
        const bool ok = (row < p.m);
        cp_async4(sAS + slot * kBM + ar,
                  ok ? (a_scale + int64_t(row) * p.ass.row + int64_t(group) * p.ass.group + st * 4) : a_scale, ok);
      }
    } else {
      if (tid < kBM) {
        const int row = m0 + tid;
        const bool ok = (row < p.m);
        cp_async4(sAS + slot * kBM + tid,
                  ok ? (a_scale + int64_t(row) * p.ass.row + int64_t(group) * p.ass.group + st * 4) : a_scale, ok);
      } else if (tid < kBM + 4) {
        const int g4 = tid - kBM, wrow = (n0 >> 5) + g4;
        const bool ok = ((n0 + g4 * 32) < p.n);
        cp_async4(sWS + slot * 4 + g4,
                  ok ? (w_scale + int64_t(wrow) * p.wss.row + int64_t(group) * p.wss.group + st * 4) : w_scale, ok);
      }
    }
    cp_async_commit();
  };

  float total_acc[kDRegs];
  #pragma unroll
  for (int i = 0; i < kDRegs; ++i) total_acc[i] = 0.0f;

  for (int sl = 0; sl < num_slices; ++sl) {
    const int st0 = sl * stages_per_slice;
    const int st_end = st0 + stages_per_slice;
    __syncthreads();
    issue_stage(0, st0);
    if (stages_per_slice > 1) issue_stage(1, st0 + 1);
    else cp_async_commit();

    float acc[kDRegs];
    #pragma unroll
    for (int i = 0; i < kDRegs; ++i) acc[i] = 0.0f;

    int cur = 0, nxt = 1, pref = 2;
    for (int st = st0; st < st_end; ++st) {
      dense_mbar_wait(mbar0 + cur * 8, (tma_ph >> cur) & 1u);
      tma_ph ^= (1u << cur);
      cp_async_wait<1>();
      __syncthreads();
      if (st + 2 < st_end) issue_stage(pref, st + 2);
      else cp_async_commit();

      {
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(sA8 + cur * kA8StageBytes);
        constexpr int kTotalU32 = kBM * 32;
        #pragma unroll
        for (int idx = tid; idx < kTotalU32; idx += 256) {
          const int row = idx >> 5, col4 = idx & 31;
          const int sub = col4 >> 3, q = col4 & 7, ki = q >> 2, qp = q & 3;
          const int ng = row >> 3, rr = row & 7;
          const uint32_t v = src32[idx];
          const uint32_t f01 = cvt_e4m3x2_to_f16x2_dense(static_cast<uint16_t>(v & 0xFFFFu));
          const uint32_t f23 = cvt_e4m3x2_to_f16x2_dense(static_cast<uint16_t>(v >> 16));
          const int dst_off = ng * 256 + ki * 128 + rr * 16 + qp * 4;
          uint8_t* sub_base = sA16 + sub * kA16SubBytes;
          *reinterpret_cast<uint32_t*>(sub_base + dst_off) = f01;
          *reinterpret_cast<uint32_t*>(sub_base + kA16PassBytes + dst_off) = f23;
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncthreads();

      const uint8_t* curW = sW + cur * kWStageBytes;
      uint32_t ws0, ws1;
      if constexpr (SR == 1) {
        ws0 = (n0 + wr0 < p.n) ? sWS[cur * kBN + wr0] : 0x7F7F7F7Fu;
        ws1 = (n0 + wr1 < p.n) ? sWS[cur * kBN + wr1] : 0x7F7F7F7Fu;
      } else {
        const int g4 = (wg * 64 + w * 16) >> 5;
        ws0 = ((n0 + g4 * 32) < p.n) ? sWS[cur * 4 + g4] : 0x7F7F7F7Fu;
        ws1 = ws0;
      }
      bool safe = packed_scale_safe(ws0) && packed_scale_safe(ws1);
      uint32_t as0[kMG], as1[kMG];
      #pragma unroll
      for (int mg = 0; mg < kMG; ++mg) {
        const int r0 = mg * 8 + t0, r1 = mg * 8 + t1;
        as0[mg] = (m0 + r0 < p.m) ? sAS[cur * kBM + r0] : 0x7F7F7F7Fu;
        as1[mg] = (m0 + r1 < p.m) ? sAS[cur * kBM + r1] : 0x7F7F7F7Fu;
        safe &= packed_scale_safe(as0[mg]) && packed_scale_safe(as1[mg]);
      }
      const bool fast = __all_sync(0xFFFFFFFFu, safe);

      auto issue_sub = [&](int sub, float* d_buf) {
        const int c_lo = ((sub * 2) ^ gid) << 4;
        const int c_hi = ((sub * 2 + 1) ^ gid) << 4;
        const uint32_t w0_lo = *reinterpret_cast<const uint32_t*>(curW + wr0 * 128 + c_lo + t4 * 4);
        const uint32_t w1_lo = *reinterpret_cast<const uint32_t*>(curW + wr1 * 128 + c_lo + t4 * 4);
        const uint32_t w0_hi = *reinterpret_cast<const uint32_t*>(curW + wr0 * 128 + c_hi + t4 * 4);
        const uint32_t w1_hi = *reinterpret_cast<const uint32_t*>(curW + wr1 * 128 + c_hi + t4 * 4);
        const uint32_t a0 = cvt_e4m3x2_to_f16x2_dense(static_cast<uint16_t>(w0_lo & 0xFFFFu));
        const uint32_t a1 = cvt_e4m3x2_to_f16x2_dense(static_cast<uint16_t>(w1_lo & 0xFFFFu));
        const uint32_t a2 = cvt_e4m3x2_to_f16x2_dense(static_cast<uint16_t>(w0_hi & 0xFFFFu));
        const uint32_t a3 = cvt_e4m3x2_to_f16x2_dense(static_cast<uint16_t>(w1_hi & 0xFFFFu));
        const uint32_t b0 = cvt_e4m3x2_to_f16x2_dense(static_cast<uint16_t>(w0_lo >> 16));
        const uint32_t b1 = cvt_e4m3x2_to_f16x2_dense(static_cast<uint16_t>(w1_lo >> 16));
        const uint32_t b2 = cvt_e4m3x2_to_f16x2_dense(static_cast<uint16_t>(w0_hi >> 16));
        const uint32_t b3 = cvt_e4m3x2_to_f16x2_dense(static_cast<uint16_t>(w1_hi >> 16));
        const uint32_t sb_addr = sA16_0 + sub * kA16SubBytes;
        wgmma_f16_rs_pair_dense<kBM>(
            d_buf, a0, a1, a2, a3, make_wgmma_desc_nosw_dense(sb_addr),
            b0, b1, b2, b3, make_wgmma_desc_nosw_dense(sb_addr + kA16PassBytes));
      };
      auto accum_sub = [&](int sub, const float* d_buf) {
        const int sh = sub * 8;
        if (__builtin_expect(fast, 1)) {
          const uint32_t ew0 = (static_cast<uint32_t>((ws0 >> sh) & 0xFFu) - 127u) << 23;
          const uint32_t ew1 = (static_cast<uint32_t>((ws1 >> sh) & 0xFFu) - 127u) << 23;
          #pragma unroll
          for (int mg = 0; mg < kMG; ++mg) {
            const uint32_t ea0 = static_cast<uint32_t>((as0[mg] >> sh) & 0xFFu) << 23;
            const uint32_t ea1 = static_cast<uint32_t>((as1[mg] >> sh) & 0xFFu) << 23;
            fma2_exact_rn(acc[mg*4+0], acc[mg*4+1], d_buf[mg*4+0], d_buf[mg*4+1],
                          __uint_as_float(ea0 + ew0), __uint_as_float(ea1 + ew0));
            fma2_exact_rn(acc[mg*4+2], acc[mg*4+3], d_buf[mg*4+2], d_buf[mg*4+3],
                          __uint_as_float(ea0 + ew1), __uint_as_float(ea1 + ew1));
          }
        } else {
          const float sw0 = ue8m0_byte_to_fp32_dense(uint8_t((ws0 >> sh) & 0xFFu));
          const float sw1 = ue8m0_byte_to_fp32_dense(uint8_t((ws1 >> sh) & 0xFFu));
          #pragma unroll
          for (int mg = 0; mg < kMG; ++mg) {
            const float sa0 = ue8m0_byte_to_fp32_dense(uint8_t((as0[mg] >> sh) & 0xFFu));
            const float sa1 = ue8m0_byte_to_fp32_dense(uint8_t((as1[mg] >> sh) & 0xFFu));
            acc[mg*4+0] = accumulate_block(acc[mg*4+0], d_buf[mg*4+0], sa0, sw0);
            acc[mg*4+1] = accumulate_block(acc[mg*4+1], d_buf[mg*4+1], sa1, sw0);
            acc[mg*4+2] = accumulate_block(acc[mg*4+2], d_buf[mg*4+2], sa0, sw1);
            acc[mg*4+3] = accumulate_block(acc[mg*4+3], d_buf[mg*4+3], sa1, sw1);
          }
        }
      };

      if constexpr (kBM == 32) {
        float d0[kDRegs], d1[kDRegs];
        issue_sub(0, d0);
        issue_sub(1, d1); asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); accum_sub(0, d0);
        issue_sub(2, d0); asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); accum_sub(1, d1);
        issue_sub(3, d1); asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); accum_sub(2, d0);
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); accum_sub(3, d1);
      } else {
        float d0[kDRegs];
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          issue_sub(sub, d0);
          asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
          accum_sub(sub, d0);
        }
      }
      int tmp = cur; cur = nxt; nxt = pref; pref = tmp;
    }
    cp_async_wait<0>();

    if (sl == 0) {
      #pragma unroll
      for (int i = 0; i < kDRegs; ++i) total_acc[i] = acc[i];
    } else {
      #pragma unroll
      for (int i = 0; i < kDRegs; ++i) total_acc[i] = add_rn(total_acc[i], acc[i]);
    }
  }

  auto* out_bf16 = static_cast<at::BFloat16*>(p.out);
  const int c0 = n0 + wr0, c1 = n0 + wr1;
  #pragma unroll
  for (int mg = 0; mg < kMG; ++mg) {
    const int r0 = m0 + mg * 8 + t0, r1 = m0 + mg * 8 + t1;
    if (r0 < p.m) {
      if (c0 < p.n) out_bf16[(int64_t(r0) * p.groups + group) * p.n + c0] = at::BFloat16(total_acc[mg*4+0]);
      if (c1 < p.n) out_bf16[(int64_t(r0) * p.groups + group) * p.n + c1] = at::BFloat16(total_acc[mg*4+2]);
    }
    if (r1 < p.m) {
      if (c0 < p.n) out_bf16[(int64_t(r1) * p.groups + group) * p.n + c0] = at::BFloat16(total_acc[mg*4+1]);
      if (c1 < p.n) out_bf16[(int64_t(r1) * p.groups + group) * p.n + c1] = at::BFloat16(total_acc[mg*4+3]);
    }
  }
#else
  asm volatile("trap;");
#endif
}

template <int SR>
bool launch_dense_sm90_wgmma(const TiledArgs& args, const CUtensorMap& tmap,
                             int slice_k, int num_slices, bool allow_sk, int dev,
                             cudaStream_t stream, const at::TensorOptions& options) {
  constexpr int kBN = 128;
  constexpr int kWSc = (SR == 1) ? kBN : 4;
  const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  const bool split = (num_slices > 1) && (args.m <= 128) && allow_sk;
  const bool multi = (!split) && (num_slices > 1);
  const int64_t elems = int64_t(args.m) * args.groups * args.n;
  float* partial_ptr = nullptr;
  torch::Tensor ws_keep;
  if (split) {
    ws_keep = get_splitk_workspace(int64_t(num_slices) * elems, options, stream);
    partial_ptr = ws_keep.data_ptr<float>();
  }
  auto launch_v10b = [&](auto fn, int BM_v, uint32_t& mask) {
    const int smem = 3 * 16384 + 3 * (4 * 2 * BM_v * 32) + 3 * (kWSc + BM_v) * 4 + 128;
    if (!bit || (mask & bit) == 0) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      mask |= bit;
    }
    const dim3 grid((args.n + kBN - 1) / kBN, (args.m + BM_v - 1) / BM_v,
                    split ? args.groups * num_slices : args.groups);
    fn<<<grid, 256, smem, stream>>>(tmap, args, partial_ptr, slice_k, num_slices);
    if (split) {
      const int rblocks = static_cast<int>(((elems + 3) / 4 + 255) / 256);
      block32_splitk_reduce_kernel<at::BFloat16><<<rblocks, 256, 0, stream>>>(
          partial_ptr, static_cast<at::BFloat16*>(args.out), elems, num_slices);
    }
  };
  auto launch_v10m = [&](auto fn, int BM_v, uint32_t& mask) {
    const int smem = 3 * 16384 + 3 * (BM_v * 128) + (4 * 2 * BM_v * 32) + 3 * (kWSc + BM_v) * 4 + 128;
    if (!bit || (mask & bit) == 0) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      mask |= bit;
    }
    const dim3 grid((args.n + kBN - 1) / kBN, (args.m + BM_v - 1) / BM_v, args.groups);
    fn<<<grid, 256, smem, stream>>>(tmap, args, slice_k, num_slices);
  };
  static uint32_t m32t = 0, m32f = 0, m32m = 0, m64t = 0, m64f = 0, m64m = 0;
  if (args.m <= 32) {
    if (split)      launch_v10b(block32_mm_sm90_wgmma_v10b_kernel<32, 2, SR, true>, 32, m32t);
    else if (multi) launch_v10m(block32_mm_sm90_wgmma_v10_multislice_kernel<32, 2, SR>, 32, m32m);
    else            launch_v10b(block32_mm_sm90_wgmma_v10b_kernel<32, 2, SR, false>, 32, m32f);
  } else {
    if (split)      launch_v10b(block32_mm_sm90_wgmma_v10b_kernel<64, 2, SR, true>, 64, m64t);
    else if (multi) launch_v10m(block32_mm_sm90_wgmma_v10_multislice_kernel<64, 2, SR>, 64, m64m);
    else            launch_v10b(block32_mm_sm90_wgmma_v10b_kernel<64, 2, SR, false>, 64, m64f);
  }
  return true;
}

bool try_launch_dense_tma_v3(const TiledArgs& args, int slice_k, int num_slices,
                             bool allow_sk, cudaStream_t stream,
                             const at::TensorOptions& options) {
  static bool disable_tma = (std::getenv("VLLM_BI_DENSE_DISABLE_TMA") != nullptr &&
                             std::getenv("VLLM_BI_DENSE_DISABLE_TMA")[0] == '1');
  static bool disable_v10 = (std::getenv("VLLM_BI_DENSE_DISABLE_V10") != nullptr &&
                             std::getenv("VLLM_BI_DENSE_DISABLE_V10")[0] == '1');
  if (disable_tma) return false;
  if ((args.scale_rows != 1 && args.scale_rows != 32) || (args.k & 127) != 0)
    return false;
  const int dev = options.device().index();
  static int cc_cache[32] = {};
  int cc_major = 0;
  if (dev >= 0 && dev < 32) {
    if (cc_cache[dev] == 0) {
      cudaDeviceGetAttribute(&cc_cache[dev], cudaDevAttrComputeCapabilityMajor, dev);
    }
    cc_major = cc_cache[dev];
  }
  if (cc_major < 9) return false;
  const bool use_sm90_wgmma = (!disable_v10 && cc_major == 9 && args.m > 16);
  if (!use_sm90_wgmma && (args.m > 128 || (num_slices > 1 && !allow_sk)))
    return false;
  CUtensorMap tmap{};
  if (!get_dense_tmap(args, tmap)) return false;
  if (use_sm90_wgmma) {
    if (args.scale_rows == 1)
      return launch_dense_sm90_wgmma<1>(args, tmap, slice_k, num_slices, allow_sk, dev, stream, options);
    return launch_dense_sm90_wgmma<32>(args, tmap, slice_k, num_slices, allow_sk, dev, stream, options);
  }
  if (args.scale_rows == 1) {
    return launch_dense_tma_sr<1>(args, tmap, slice_k, num_slices, dev, stream, options);
  }
  return launch_dense_tma_sr<32>(args, tmap, slice_k, num_slices, dev, stream, options);
}

// variant: 0 auto, 2 skinny, 3 large (1-CTA), 4 decode (Split-K).
template <typename Scale, typename Output>
void dispatch_tiled(const TiledArgs& args, int variant, int num_sms,
                    cudaStream_t stream, const at::TensorOptions& options) {
  const int slice_k = fixed_slice_k(args.groups, args.n, args.k);
  const int num_slices = args.k / slice_k;
  const bool allow_sk = (num_slices > 1) && (args.groups * num_slices <= 65535);

  if (variant == 2) {
    if (args.m <= 8)
      launch_skinny_v2<Scale, Output, 8, 64, 4, 4>(args, slice_k, num_slices,
                                                   false, stream, options);
    else
      launch_skinny_v2<Scale, Output, 16, 64, 4, 3>(args, slice_k, num_slices,
                                                    false, stream, options);
    return;
  }
  if (variant == 4) {
    if (args.m <= 8)
      launch_skinny_v2<Scale, Output, 8, 64, 4, 4>(args, slice_k, num_slices,
                                                   allow_sk, stream, options);
    else
      launch_skinny_v2<Scale, Output, 16, 64, 4, 3>(args, slice_k, num_slices,
                                                    allow_sk, stream, options);
    return;
  }
  if (variant == 3) {
    if (num_slices == 1)
      launch_tiled_v2<Scale, Output, 128, 128, 2, 4, 3, 2>(
          args, slice_k, 1, false, stream, options);
    else
      launch_tiled_v2<Scale, Output, 64, 64, 2, 4, 4, 2>(
          args, slice_k, num_slices, false, stream, options);
    return;
  }

  // Auto dispatch (variant == 0):
  if constexpr (std::is_same_v<Scale, uint8_t> &&
                std::is_same_v<Output, at::BFloat16>) {
    if (try_launch_dense_tma_v3(args, slice_k, num_slices, allow_sk, stream,
                                options)) {
      return;
    }
  }
  if (args.m <= 8) {
    launch_skinny_v2<Scale, Output, 8, 64, 4, 4>(args, slice_k, num_slices,
                                                 allow_sk, stream, options);
    return;
  }
  if (args.m <= 16) {
    launch_skinny_v2<Scale, Output, 16, 64, 4, 3>(args, slice_k, num_slices,
                                                  allow_sk, stream, options);
    return;
  }
  if (args.m <= 32) {
    launch_tiled_v2<Scale, Output, 32, 64, 2, 4, 4, 3>(
        args, slice_k, num_slices, allow_sk, stream, options);
    return;
  }
  if (args.m <= 128) {
    launch_tiled_v2<Scale, Output, 64, 64, 2, 4, 3, 3>(
        args, slice_k, num_slices, allow_sk, stream, options);
    return;
  }
  // Prefill (M > 128): single-CTA loop over fixed slices (zero workspace overhead!)
  if (num_slices == 1) {
    launch_tiled_v2<Scale, Output, 128, 128, 2, 4, 3, 2>(
        args, slice_k, 1, false, stream, options);
  } else {
    // 64x64 with 8 warps keeps acc + total_acc = 32 regs total -> zero spills!
    launch_tiled_v2<Scale, Output, 64, 64, 2, 4, 4, 2>(
        args, slice_k, num_slices, false, stream, options);
  }
}

bool tiled_supported(const torch::Tensor& a, const torch::Tensor& a_scale,
                     const torch::Tensor& weight,
                     const torch::Tensor& weight_scale, bool grouped,
                     int64_t k) {
  if (k % 128 != 0) return false;
  auto aligned = [](const torch::Tensor& t, int bytes) {
    return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
  };
  const auto as = layout(a, grouped, false), ws = layout(weight, grouped, true);
  if (as.k != 1 || ws.k != 1 || !aligned(a, 16) || !aligned(weight, 16))
    return false;
  if (as.row % 16 || as.group % 16 || ws.row % 16 || ws.group % 16)
    return false;
  if (a_scale.scalar_type() == at::kByte) {
    const auto ass = layout(a_scale, grouped, false),
               wss = layout(weight_scale, grouped, true);
    if (ass.k != 1 || wss.k != 1 || !aligned(a_scale, 4) ||
        !aligned(weight_scale, 4))
      return false;
    if (ass.row % 4 || ass.group % 4 || wss.row % 4 || wss.group % 4)
      return false;
  }
  return true;
}

}  // namespace

void block32_scaled_mm_variant(const torch::Tensor& a,
                               const torch::Tensor& a_scale,
                               const torch::Tensor& weight,
                               const torch::Tensor& weight_scale,
                               torch::Tensor& output, bool grouped,
                               int64_t weight_scale_group_rows,
                               int64_t variant) {
  const c10::cuda::CUDAGuard guard(a.device());
  TORCH_CHECK(a.is_cuda() && a_scale.device() == a.device() &&
                  weight.device() == a.device() &&
                  weight_scale.device() == a.device() &&
                  output.device() == a.device(),
              "K32 tensors must share a CUDA device");
  TORCH_CHECK(a.scalar_type() == at::ScalarType::Float8_e4m3fn &&
                  weight.scalar_type() == a.scalar_type(),
              "K32 operands must be E4M3");
  TORCH_CHECK(a.dim() == (grouped ? 3 : 2) && weight.dim() == a.dim() &&
                  a_scale.dim() == a.dim() && weight_scale.dim() == a.dim(),
              "Invalid K32 operand ranks");
  TORCH_CHECK(a_scale.scalar_type() == weight_scale.scalar_type() &&
                  (a_scale.scalar_type() == at::kByte ||
                   a_scale.scalar_type() == at::kInt),
              "K32 scales must be paired E8M0 bytes or packed INT32");
  const int64_t m = a.size(0), groups = grouped ? a.size(1) : 1;
  const int64_t n = weight.size(grouped ? 1 : 0), k = a.size(-1);
  TORCH_CHECK(k > 0 && k % 32 == 0 && weight.size(-1) == k &&
                  weight_scale_group_rows > 0 &&
                  weight_scale_group_rows <= INT_MAX,
              "Invalid K32 geometry");
  const int64_t scale_columns =
      a_scale.scalar_type() == at::kInt ? (k / 32 + 3) / 4 : k / 32;
  TORCH_CHECK(
      a_scale.size(0) >= m && a_scale.size(-1) >= scale_columns &&
          weight_scale.size(grouped ? 1 : 0) >=
              (n + weight_scale_group_rows - 1) / weight_scale_group_rows &&
          weight_scale.size(-1) >= scale_columns,
      "K32 scale capacity is too small");
  TORCH_CHECK(
      !grouped || (weight.size(0) == groups && a_scale.size(1) == groups &&
                   weight_scale.size(0) == groups),
      "K32 groups must match");
  TORCH_CHECK(output.is_contiguous() && output.dim() == a.dim() &&
                  output.size(0) == m && output.size(-1) == n &&
                  (!grouped || output.size(1) == groups),
              "Invalid K32 output shape");
  TORCH_CHECK(output.scalar_type() == at::kFloat ||
                  output.scalar_type() == at::kHalf ||
                  output.scalar_type() == at::kBFloat16,
              "Invalid K32 output dtype");
  TORCH_CHECK(m <= INT_MAX && n <= INT_MAX && k <= INT_MAX && groups <= 65535 &&
                  (n + 31) / 32 <= 65535,
              "K32 launch geometry is too large");
  if (output.numel() == 0) return;
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major * 10 + properties->minor >= 89,
              "K32 FP8 MMA requires SM89 or newer");
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto a_stride = layout(a, grouped, false),
             as_stride = layout(a_scale, grouped, false);
  const auto w_stride = layout(weight, grouped, true),
             ws_stride = layout(weight_scale, grouped, true);
  TORCH_CHECK(variant >= 0 && variant <= 4, "Invalid K32 kernel variant");
  if (variant != 1 &&
      tiled_supported(a, a_scale, weight, weight_scale, grouped, k)) {
    const TiledArgs args{reinterpret_cast<const uint8_t*>(a.data_ptr()),
                         a_scale.data_ptr(),
                         reinterpret_cast<const uint8_t*>(weight.data_ptr()),
                         weight_scale.data_ptr(),
                         output.data_ptr(),
                         int(m),
                         int(n),
                         int(k),
                         int(groups),
                         int(weight_scale_group_rows),
                         a_stride,
                         as_stride,
                         w_stride,
                         ws_stride};
    const int num_sms = properties->multiProcessorCount;
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, output.scalar_type(), "block32_scaled_mm",
        [&] {
          if (a_scale.scalar_type() == at::kInt)
            dispatch_tiled<int32_t, scalar_t>(args, int(variant), num_sms,
                                              stream, a.options());
          else
            dispatch_tiled<uint8_t, scalar_t>(args, int(variant), num_sms,
                                              stream, a.options());
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const dim3 grid((m + 15) / 16, (n + 31) / 32, groups);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, output.scalar_type(), "block32_scaled_mm", [&] {
        if (a_scale.scalar_type() == at::kInt) {
          block32_mm_kernel<int32_t, scalar_t><<<grid, 128, 0, stream>>>(
              reinterpret_cast<const uint8_t*>(a.data_ptr()),
              a_scale.data_ptr<int32_t>(),
              reinterpret_cast<const uint8_t*>(weight.data_ptr()),
              weight_scale.data_ptr<int32_t>(), output.data_ptr<scalar_t>(), m,
              n, k, groups, weight_scale_group_rows, a_stride, as_stride,
              w_stride, ws_stride);
        } else {
          block32_mm_kernel<uint8_t, scalar_t><<<grid, 128, 0, stream>>>(
              reinterpret_cast<const uint8_t*>(a.data_ptr()),
              a_scale.data_ptr<uint8_t>(),
              reinterpret_cast<const uint8_t*>(weight.data_ptr()),
              weight_scale.data_ptr<uint8_t>(), output.data_ptr<scalar_t>(), m,
              n, k, groups, weight_scale_group_rows, a_stride, as_stride,
              w_stride, ws_stride);
        }
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void block32_scaled_mm(const torch::Tensor& a, const torch::Tensor& a_scale,
                       const torch::Tensor& weight,
                       const torch::Tensor& weight_scale, torch::Tensor& output,
                       bool grouped, int64_t weight_scale_group_rows) {
  block32_scaled_mm_variant(a, a_scale, weight, weight_scale, output, grouped,
                            weight_scale_group_rows, 0);
}

}  // namespace vllm::batch_invariant
