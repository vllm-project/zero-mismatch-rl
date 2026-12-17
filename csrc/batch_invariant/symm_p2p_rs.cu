// SPDX-License-Identifier: Apache-2.0
// Track A4: Double-Buffered NVLink P2P Strict Fixed-Rank-Order Reduce-Scatter (0-bit-diff).
//
// Replaces NCCL all_to_all_single (ncclDevKernel_SendRecv) + Triton sum with:
//   1. Vectorized 128-bit copy into double-buffered symmetric slot (step & 1)
//   2. 1-warp system-scope release/acquire NVLink signal-pad barrier (no exit barrier needed!)
//   3. Vectorized 128-bit NVLink P2P direct load in STRICT ascending rank order r = 0..W-1
//      with IEEE-754 FP32 __fadd_rn accumulation -> __float2bfloat16_rn.
//
// 100% CUDA-Graph capturable (GPU-resident step_ctr increments automatically per replay),
// 100% race-free with double-buffering (only 1 barrier per collective!),
// 100% bitwise identical to all_to_all_single + fixed_rank_sum across SM90 & SM100.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace vllm::batch_invariant {
namespace {

__global__ void symm_p2p_stage_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ input,
    __nv_bfloat16* __restrict__ local_symm_buf,
    const uint32_t* __restrict__ step_ctr,
    int64_t total_elems,
    int64_t slot_stride_elems) {
  const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t num_vecs = total_elems >> 3;
  if (vec_idx >= num_vecs) return;
  const uint32_t slot = step_ctr[0] & 1u;
  const int64_t base = vec_idx << 3;
  *reinterpret_cast<uint4*>(local_symm_buf + int64_t(slot) * slot_stride_elems + base) =
      *reinterpret_cast<const uint4*>(input + base);
}

__global__ void symm_p2p_barrier_kernel(
    const uint64_t* __restrict__ peer_sig_ptrs,
    uint32_t* __restrict__ step_ctr,
    int rank,
    int world_size) {
  const int lane = threadIdx.x;
  const uint32_t step = step_ctr[0] + 1u;
  if (lane == 0) {
    __threadfence_system();
  }
  __syncwarp();
  if (lane < world_size) {
    uint32_t* dst_sig = reinterpret_cast<uint32_t*>(peer_sig_ptrs[lane]) + rank;
    asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(dst_sig), "r"(step));
    uint32_t* my_sig = reinterpret_cast<uint32_t*>(peer_sig_ptrs[rank]) + lane;
    uint32_t seen = 0;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(seen) : "l"(my_sig));
    } while (static_cast<int32_t>(seen - step) < 0);
  }
  __syncwarp();
  if (lane == 0) {
    step_ctr[0] = step;
  }
}

template <int W>
__global__ void symm_p2p_fixed_rank_sum_bf16_vec8_kernel(
    const uint64_t* __restrict__ peer_buf_ptrs,
    __nv_bfloat16* __restrict__ output,
    const uint32_t* __restrict__ step_ctr,
    int64_t row_start_elems,
    int64_t my_elems,
    int64_t slot_stride_elems,
    int world_size) {
  const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t num_vecs = my_elems >> 3;
  if (vec_idx >= num_vecs) return;

  // Barrier kernel already incremented step_ctr from k -> k+1; staged data lives in slot (k & 1).
  const uint32_t slot = (step_ctr[0] - 1u) & 1u;
  const int64_t elem_off = int64_t(slot) * slot_stride_elems + row_start_elems + (vec_idx << 3);

  const auto* p0 = reinterpret_cast<const __nv_bfloat16*>(peer_buf_ptrs[0]);
  uint4 v0 = __ldcg(reinterpret_cast<const uint4*>(p0 + elem_off));
  const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] = __bfloat162float(b0[i]);
  }

  const int ws = (W > 0) ? W : world_size;
#pragma unroll
  for (int r = 1; r < ws; ++r) {
    const auto* pr = reinterpret_cast<const __nv_bfloat16*>(peer_buf_ptrs[r]);
    uint4 vr = __ldcg(reinterpret_cast<const uint4*>(pr + elem_off));
    const __nv_bfloat16* br = reinterpret_cast<const __nv_bfloat16*>(&vr);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] = __fadd_rn(acc[i], __bfloat162float(br[i]));
    }
  }

  uint4 vout;
  __nv_bfloat16* bout = reinterpret_cast<__nv_bfloat16*>(&vout);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    bout[i] = __float2bfloat16_rn(acc[i]);
  }
  *reinterpret_cast<uint4*>(output + (vec_idx << 3)) = vout;
}

}  // namespace

void symm_p2p_fixed_rank_rs_bf16(
    const torch::Tensor& input,
    torch::Tensor& output,
    const torch::Tensor& local_symm_buf,
    const torch::Tensor& peer_buf_ptrs,
    const torch::Tensor& peer_sig_ptrs,
    torch::Tensor& step_ctr,
    int64_t rank,
    int64_t world_size,
    int64_t row_start_elems,
    int64_t slot_stride_elems) {
  c10::cuda::CUDAGuard guard(input.device());
  TORCH_CHECK(input.scalar_type() == at::kBFloat16 && output.scalar_type() == at::kBFloat16,
              "symm_p2p_fixed_rank_rs_bf16 requires bfloat16");
  TORCH_CHECK(input.is_contiguous() && output.is_contiguous(),
              "symm_p2p_fixed_rank_rs_bf16 requires contiguous tensors");
  const int64_t total_elems = input.numel();
  const int64_t my_elems = output.numel();
  TORCH_CHECK((total_elems & 7) == 0 && (my_elems & 7) == 0 && (row_start_elems & 7) == 0,
              "symm_p2p_fixed_rank_rs_bf16 requires 8-element alignment");
  TORCH_CHECK(total_elems <= slot_stride_elems, "input exceeds symmetric slot capacity");
  TORCH_CHECK(world_size >= 1 && world_size <= 32, "world_size must be in [1, 32]");

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int kThreads = 256;

  // 1. Stage input into double-buffered symmetric slot (step & 1)
  if (total_elems > 0) {
    const int64_t num_vecs = total_elems >> 3;
    const int blocks = static_cast<int>((num_vecs + kThreads - 1) / kThreads);
    symm_p2p_stage_bf16_vec8_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(local_symm_buf.data_ptr()),
        reinterpret_cast<const uint32_t*>(step_ctr.data_ptr()),
        total_elems, slot_stride_elems);
  }

  // 2. Single system-scope NVLink barrier (all ranks MUST participate even if my_elems == 0)
  symm_p2p_barrier_kernel<<<1, 32, 0, stream>>>(
      reinterpret_cast<const uint64_t*>(peer_sig_ptrs.data_ptr()),
      reinterpret_cast<uint32_t*>(step_ctr.data_ptr()),
      static_cast<int>(rank), static_cast<int>(world_size));

  // 3. NVLink P2P direct load + strict ascending rank r=0..W-1 FP32 sum
  if (my_elems > 0) {
    const int64_t num_vecs = my_elems >> 3;
    const int blocks = static_cast<int>((num_vecs + kThreads - 1) / kThreads);
    const auto* pbuf = reinterpret_cast<const uint64_t*>(peer_buf_ptrs.data_ptr());
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
    const auto* ctr = reinterpret_cast<const uint32_t*>(step_ctr.data_ptr());
    if (world_size == 8) {
      symm_p2p_fixed_rank_sum_bf16_vec8_kernel<8><<<blocks, kThreads, 0, stream>>>(
          pbuf, out_ptr, ctr, row_start_elems, my_elems, slot_stride_elems, 8);
    } else if (world_size == 4) {
      symm_p2p_fixed_rank_sum_bf16_vec8_kernel<4><<<blocks, kThreads, 0, stream>>>(
          pbuf, out_ptr, ctr, row_start_elems, my_elems, slot_stride_elems, 4);
    } else {
      symm_p2p_fixed_rank_sum_bf16_vec8_kernel<0><<<blocks, kThreads, 0, stream>>>(
          pbuf, out_ptr, ctr, row_start_elems, my_elems, slot_stride_elems,
          static_cast<int>(world_size));
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void symm_p2p_ag_stage_u4_kernel(
    const uint4* __restrict__ input,
    uint4* __restrict__ local_symm_buf,
    const uint32_t* __restrict__ step_ctr,
    int64_t my_u4,
    int64_t slot_stride_u4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= my_u4) return;
  const uint32_t slot = step_ctr[0] & 1u;
  local_symm_buf[int64_t(slot) * slot_stride_u4 + idx] = input[idx];
}

__global__ void symm_p2p_ag_pull_u4_kernel(
    const uint64_t* __restrict__ peer_buf_ptrs,
    uint4* __restrict__ output,
    const uint32_t* __restrict__ step_ctr,
    int64_t my_u4,
    int64_t slot_stride_u4,
    int world_size) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total_u4 = int64_t(world_size) * my_u4;
  if (idx >= total_u4) return;
  const int r = static_cast<int>(idx / my_u4);
  const int64_t off = idx - int64_t(r) * my_u4;
  const uint32_t slot = (step_ctr[0] - 1u) & 1u;
  const uint4* peer = reinterpret_cast<const uint4*>(peer_buf_ptrs[r]);
  output[idx] = __ldcg(peer + int64_t(slot) * slot_stride_u4 + off);
}

void symm_p2p_all_gather_u8(
    const torch::Tensor& input,
    torch::Tensor& output,
    const torch::Tensor& local_symm_buf,
    const torch::Tensor& peer_buf_ptrs,
    const torch::Tensor& peer_sig_ptrs,
    torch::Tensor& step_ctr,
    int64_t rank,
    int64_t world_size,
    int64_t slot_stride_bytes) {
  c10::cuda::CUDAGuard guard(input.device());
  TORCH_CHECK(input.is_contiguous() && output.is_contiguous(),
              "symm_p2p_all_gather_u8 requires contiguous tensors");
  const int64_t my_bytes = input.numel() * input.element_size();
  const int64_t out_bytes = output.numel() * output.element_size();
  TORCH_CHECK((my_bytes & 15) == 0 && (slot_stride_bytes & 15) == 0,
              "symm_p2p_all_gather_u8 requires 16-byte alignment");
  TORCH_CHECK(out_bytes == my_bytes * world_size && my_bytes <= slot_stride_bytes,
              "symm_p2p_all_gather_u8 size mismatch");
  TORCH_CHECK(world_size >= 1 && world_size <= 32, "world_size must be in [1, 32]");

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int kThreads = 256;
  const int64_t my_u4 = my_bytes >> 4;
  const int64_t slot_stride_u4 = slot_stride_bytes >> 4;

  if (my_u4 > 0) {
    const int blocks = static_cast<int>((my_u4 + kThreads - 1) / kThreads);
    symm_p2p_ag_stage_u4_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const uint4*>(input.data_ptr()),
        reinterpret_cast<uint4*>(local_symm_buf.data_ptr()),
        reinterpret_cast<const uint32_t*>(step_ctr.data_ptr()),
        my_u4, slot_stride_u4);
  }
  symm_p2p_barrier_kernel<<<1, 32, 0, stream>>>(
      reinterpret_cast<const uint64_t*>(peer_sig_ptrs.data_ptr()),
      reinterpret_cast<uint32_t*>(step_ctr.data_ptr()),
      static_cast<int>(rank), static_cast<int>(world_size));
  if (my_u4 > 0) {
    const int64_t total_u4 = int64_t(world_size) * my_u4;
    const int blocks = static_cast<int>((total_u4 + kThreads - 1) / kThreads);
    symm_p2p_ag_pull_u4_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const uint64_t*>(peer_buf_ptrs.data_ptr()),
        reinterpret_cast<uint4*>(output.data_ptr()),
        reinterpret_cast<const uint32_t*>(step_ctr.data_ptr()),
        my_u4, slot_stride_u4, static_cast<int>(world_size));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace vllm::batch_invariant
