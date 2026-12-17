// SPDX-License-Identifier: Apache-2.0
// Track A4: Cross-Arch (SM90 <-> SM100) Strict 0-Bit-Diff Fixed-Chunk Split-K BF16 GEMM.
// Replaces Triton's 3-CTA non-split-K matmul_kernel_persistent (50.9 us x 53 = 2.70 ms)
// for DS4.1 BF16 router & indexer projections under VLLM_BI_CROSS_ARCH=1.
//
// Invariants:
//   - fixed_bf16_slice_k(N, K) depends ONLY on (N, K), NEVER on M or SM count.
//   - Strict ascending mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 within each
//     K-slice, followed by strict ascending add.rn.f32 slice reduction + optional bias.
//   - Must be compiled with --fmad=false.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <algorithm>
#include <cstdint>
#include <optional>

namespace vllm::batch_invariant {
namespace {

__host__ __device__ __forceinline__ int fixed_bf16_slice_k(int n, int k) {
  if (k % 64 != 0 || k <= 512) return k;
  const int n_tiles = (n + 63) / 64;
  if (n_tiles >= 64) return k;
  int target_sk = (128 + n_tiles - 1) / n_tiles;
  if (target_sk < 2) target_sk = 2;
  if (target_sk > 16) target_sk = 16;
  const int k64 = k / 64;
  for (int sk = target_sk; sk <= 20; ++sk) {
    if (k64 % sk == 0) return (k64 / sk) * 64;
  }
  for (int sk = target_sk - 1; sk >= 2; --sk) {
    if (k64 % sk == 0) return (k64 / sk) * 64;
  }
  return k;
}

__device__ __forceinline__ void cp_async16_bf16(void* smem_ptr, const void* gmem_ptr, bool pred) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(pred ? 16 : 0));
}

template <bool WRITE_PARTIAL>
__global__ void __launch_bounds__(128, 6) bf16_splitk_mm_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    float* __restrict__ partial,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K, int slice_k) {
  constexpr int kStages = 3;
  constexpr int kBM = 16;
  constexpr int kBN = 64;
  constexpr int kBK = 64;
  constexpr int kAStride = kBK + 8;
  constexpr int kBStride = kBK + 8;

  const int n_tile = blockIdx.x * kBN;
  const int m_tile = blockIdx.y * kBM;
  const int sl = blockIdx.z;
  if (n_tile >= N || m_tile >= M) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_group = lane & 3;

  const int k_start = sl * slice_k;
  const int k_chunks = slice_k / kBK;

  __shared__ alignas(128) __nv_bfloat16 sA[kStages][kBM][kAStride];
  __shared__ alignas(128) __nv_bfloat16 sB[kStages][kBN][kBStride];

  float acc[2][4] = {};

  auto issue_stage = [&](int stage, int chunk) {
    const int k_off = k_start + chunk * kBK;
    {
      int r = tid >> 3;
      int c8 = (tid & 7) << 3;
      bool ok = (m_tile + r < M);
      const __nv_bfloat16* src = ok ? (a + int64_t(m_tile + r) * K + k_off + c8) : a;
      cp_async16_bf16(&sA[stage][r][c8], src, ok);
    }
    {
      int c8 = (tid & 7) << 3;
      int r_base = tid >> 3;
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        int r = r_base + it * 16;
        bool ok = (n_tile + r < N);
        const __nv_bfloat16* src = ok ? (w + int64_t(n_tile + r) * K + k_off + c8) : w;
        cp_async16_bf16(&sB[stage][r][c8], src, ok);
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  #pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < k_chunks) issue_stage(s, s);
    else asm volatile("cp.async.commit_group;\n");
  }

  for (int chunk = 0; chunk < k_chunks; ++chunk) {
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();
    const int next_chunk = chunk + (kStages - 1);
    if (next_chunk < k_chunks) issue_stage(next_chunk % kStages, next_chunk);
    else asm volatile("cp.async.commit_group;\n");

    const int cur = chunk % kStages;
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int k_sub = sub * 16 + tid_in_group * 2;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[cur][group_id][k_sub]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[cur][group_id + 8][k_sub]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[cur][group_id][k_sub + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[cur][group_id + 8][k_sub + 8]);
      #pragma unroll
      for (int wn = 0; wn < 2; ++wn) {
        const int b_row = warp * 16 + wn * 8 + group_id;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[cur][b_row][k_sub]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[cur][b_row][k_sub + 8]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(acc[wn][0]), "+f"(acc[wn][1]), "+f"(acc[wn][2]), "+f"(acc[wn][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
        asm volatile("trap;");
#endif
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n");

  #pragma unroll
  for (int wn = 0; wn < 2; ++wn) {
    const int c0 = n_tile + warp * 16 + wn * 8 + tid_in_group * 2;
    const int r0 = m_tile + group_id;
    const int r1 = m_tile + group_id + 8;
    if constexpr (WRITE_PARTIAL) {
      float* dst = partial + int64_t(sl) * M * N;
      if (r0 < M) {
        if (c0 < N) dst[int64_t(r0) * N + c0] = acc[wn][0];
        if (c0 + 1 < N) dst[int64_t(r0) * N + c0 + 1] = acc[wn][1];
      }
      if (r1 < M) {
        if (c0 < N) dst[int64_t(r1) * N + c0] = acc[wn][2];
        if (c0 + 1 < N) dst[int64_t(r1) * N + c0 + 1] = acc[wn][3];
      }
    } else {
      float b0_f = (bias && c0 < N) ? __bfloat162float(bias[c0]) : 0.0f;
      float b1_f = (bias && c0 + 1 < N) ? __bfloat162float(bias[c0 + 1]) : 0.0f;
      if (r0 < M) {
        if (c0 < N) {
          float v = acc[wn][0];
          if (bias) asm("add.rn.f32 %0, %1, %2;" : "=f"(v) : "f"(v), "f"(b0_f));
          out[int64_t(r0) * N + c0] = __float2bfloat16(v);
        }
        if (c0 + 1 < N) {
          float v = acc[wn][1];
          if (bias) asm("add.rn.f32 %0, %1, %2;" : "=f"(v) : "f"(v), "f"(b1_f));
          out[int64_t(r0) * N + c0 + 1] = __float2bfloat16(v);
        }
      }
      if (r1 < M) {
        if (c0 < N) {
          float v = acc[wn][2];
          if (bias) asm("add.rn.f32 %0, %1, %2;" : "=f"(v) : "f"(v), "f"(b0_f));
          out[int64_t(r1) * N + c0] = __float2bfloat16(v);
        }
        if (c0 + 1 < N) {
          float v = acc[wn][3];
          if (bias) asm("add.rn.f32 %0, %1, %2;" : "=f"(v) : "f"(v), "f"(b1_f));
          out[int64_t(r1) * N + c0 + 1] = __float2bfloat16(v);
        }
      }
    }
  }
}

__global__ void bf16_splitk_reduce_kernel(
    const float* __restrict__ partial,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int64_t total, int N, int num_slices) {
  int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  float sum = partial[idx];
  for (int sl = 1; sl < num_slices; ++sl) {
    float v = partial[int64_t(sl) * total + idx];
    asm("add.rn.f32 %0, %1, %2;" : "=f"(sum) : "f"(sum), "f"(v));
  }
  if (bias) {
    float bv = __bfloat162float(bias[idx % N]);
    asm("add.rn.f32 %0, %1, %2;" : "=f"(sum) : "f"(sum), "f"(bv));
  }
  out[idx] = __float2bfloat16(sum);
}

} // namespace

void bf16_splitk_mm_xarch(
    const torch::Tensor& a,
    const torch::Tensor& w,
    const std::optional<torch::Tensor>& bias_opt,
    torch::Tensor& out) {
  TORCH_CHECK(a.is_cuda() && w.is_cuda() && out.is_cuda(), "bf16_splitk_mm_xarch requires CUDA");
  TORCH_CHECK(a.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16 && out.dtype() == torch::kBFloat16);
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2 && a.is_contiguous() && w.is_contiguous() && out.is_contiguous());
  const int M = a.size(0);
  const int K = a.size(1);
  const int N = w.size(0);
  TORCH_CHECK(w.size(1) == K && out.size(0) == M && out.size(1) == N);
  TORCH_CHECK(K % 64 == 0, "K must be multiple of 64");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(a.data_ptr()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0,
              "a and w must be 16B aligned");
  if (M == 0 || N == 0) return;

  c10::cuda::CUDAGuard guard(a.device());
  const __nv_bfloat16* bias_ptr = nullptr;
  if (bias_opt.has_value() && bias_opt->defined()) {
    TORCH_CHECK(bias_opt->dtype() == torch::kBFloat16 && bias_opt->is_contiguous());
    bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias_opt->data_ptr());
  }

  const int slice_k = fixed_bf16_slice_k(N, K);
  const int num_slices = K / slice_k;
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid((N + 63) / 64, (M + 15) / 16, num_slices);
  dim3 block(128);

  if (num_slices == 1) {
    bf16_splitk_mm_kernel<false><<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
        bias_ptr, nullptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        M, N, K, slice_k);
  } else {
    static torch::Tensor ws_buf[16];
    const int dev = a.device().index();
    const int64_t need = int64_t(num_slices) * M * N;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream.stream(), &cap_status);
    torch::Tensor ws;
    if (dev >= 0 && dev < 16 &&
        ws_buf[dev].defined() && ws_buf[dev].numel() >= need) {
      ws = ws_buf[dev];
    } else if (cap_status == cudaStreamCaptureStatusNone && dev >= 0 && dev < 16) {
      int64_t cap = std::max<int64_t>(need, 32LL * 1024 * 1024);
      ws_buf[dev] = torch::empty({cap}, a.options().dtype(torch::kFloat32));
      ws = ws_buf[dev];
    } else {
      ws = torch::empty({need}, a.options().dtype(torch::kFloat32));
    }
    bf16_splitk_mm_kernel<true><<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
        nullptr, ws.data_ptr<float>(), nullptr,
        M, N, K, slice_k);
    const int64_t total = int64_t(M) * N;
    const int rblocks = int((total + 255) / 256);
    bf16_splitk_reduce_kernel<<<rblocks, 256, 0, stream>>>(
        ws.data_ptr<float>(), bias_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        total, N, num_slices);
  }
}

} // namespace vllm::batch_invariant
