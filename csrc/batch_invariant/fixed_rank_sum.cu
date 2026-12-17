#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

// Strict rank-order (0 -> 1 -> ... -> W-1) FP32 reduction across `world_size` slices
// of `num_elems` elements each. Vectorized 128-bit (8 x bf16/fp16) loads/stores.
// 100% deterministic, zero scratch allocation, CUDA-graph safe.
template <int W>
__global__ void fixed_rank_sum_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int64_t num_elems,
    int world_size) {
    const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t num_vecs = num_elems >> 3;
    if (vec_idx >= num_vecs) return;

    const int64_t base = vec_idx << 3;
    float acc[8];

    uint4 v0 = *reinterpret_cast<const uint4*>(in + base);
    const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = __bfloat162float(b0[i]);
    }

    const int ws = (W > 0) ? W : world_size;
    #pragma unroll
    for (int r = 1; r < ws; ++r) {
        uint4 vr = *reinterpret_cast<const uint4*>(in + static_cast<int64_t>(r) * num_elems + base);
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
    *reinterpret_cast<uint4*>(out + base) = vout;
}

__global__ void fixed_rank_sum_bf16_scalar_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int64_t num_elems,
    int world_size) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_elems) return;
    float acc = __bfloat162float(in[idx]);
    for (int r = 1; r < world_size; ++r) {
        acc = __fadd_rn(acc, __bfloat162float(in[static_cast<int64_t>(r) * num_elems + idx]));
    }
    out[idx] = __float2bfloat16_rn(acc);
}

__global__ void fixed_rank_sum_fp16_scalar_kernel(
    const __half* __restrict__ in,
    __half* __restrict__ out,
    int64_t num_elems,
    int world_size) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_elems) return;
    float acc = __half2float(in[idx]);
    for (int r = 1; r < world_size; ++r) {
        acc = __fadd_rn(acc, __half2float(in[static_cast<int64_t>(r) * num_elems + idx]));
    }
    out[idx] = __float2half_rn(acc);
}

__global__ void fixed_rank_sum_fp32_scalar_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int64_t num_elems,
    int world_size) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_elems) return;
    float acc = in[idx];
    for (int r = 1; r < world_size; ++r) {
        acc = __fadd_rn(acc, in[static_cast<int64_t>(r) * num_elems + idx]);
    }
    out[idx] = acc;
}

// Strict fixed-slot (k = 0 .. top_k - 1) FP32 top-k weighted finalize for TRTLLM-Gen MoE
// (do_finalize=False). Vectorized 128-bit (8 x bf16) loads/stores, zero scratch, CUDA-graph safe.
template <typename WeightT, int TOPK>
__global__ void bi_trtllm_finalize_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ gemm2_permuted,
    const WeightT* __restrict__ expert_weights,
    const int32_t* __restrict__ expanded_idx_to_permuted_idx,
    __nv_bfloat16* __restrict__ output,
    int64_t num_tokens,
    int64_t g_stride,
    int64_t h_out,
    int top_k) {
    const int64_t num_vecs = h_out >> 3;
    const int64_t global_vec = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total_vecs = num_tokens * num_vecs;
    if (global_vec >= total_vecs) return;

    const int64_t t = global_vec / num_vecs;
    const int64_t col = (global_vec - t * num_vecs) << 3;
    const int tk = (TOPK > 0) ? TOPK : top_k;
    const int64_t route_base = t * tk;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k = 0; k < tk; ++k) {
        const int32_t perm_idx = expanded_idx_to_permuted_idx[route_base + k];
        if (perm_idx >= 0) {
            float w;
            if constexpr (std::is_same_v<WeightT, float>) {
                w = expert_weights[route_base + k];
            } else {
                w = __bfloat162float(expert_weights[route_base + k]);
            }
            uint4 vg = *reinterpret_cast<const uint4*>(
                gemm2_permuted + static_cast<int64_t>(perm_idx) * g_stride + col);
            const __nv_bfloat16* bg = reinterpret_cast<const __nv_bfloat16*>(&vg);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = __fmaf_rn(w, __bfloat162float(bg[i]), acc[i]);
            }
        }
    }

    uint4 vout;
    __nv_bfloat16* bout = reinterpret_cast<__nv_bfloat16*>(&vout);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        bout[i] = __float2bfloat16_rn(acc[i]);
    }
    *reinterpret_cast<uint4*>(output + t * h_out + col) = vout;
}

template <typename WeightT>
__global__ void bi_trtllm_finalize_bf16_scalar_kernel(
    const __nv_bfloat16* __restrict__ gemm2_permuted,
    const WeightT* __restrict__ expert_weights,
    const int32_t* __restrict__ expanded_idx_to_permuted_idx,
    __nv_bfloat16* __restrict__ output,
    int64_t num_tokens,
    int64_t g_stride,
    int64_t h_out,
    int top_k) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = num_tokens * h_out;
    if (idx >= total) return;
    const int64_t t = idx / h_out;
    const int64_t col = idx - t * h_out;
    const int64_t route_base = t * top_k;

    float acc = 0.f;
    for (int k = 0; k < top_k; ++k) {
        const int32_t perm_idx = expanded_idx_to_permuted_idx[route_base + k];
        if (perm_idx >= 0) {
            float w;
            if constexpr (std::is_same_v<WeightT, float>) {
                w = expert_weights[route_base + k];
            } else {
                w = __bfloat162float(expert_weights[route_base + k]);
            }
            acc = __fmaf_rn(w, __bfloat162float(gemm2_permuted[static_cast<int64_t>(perm_idx) * g_stride + col]), acc);
        }
    }
    output[idx] = __float2bfloat16_rn(acc);
}

}  // namespace

void fixed_rank_sum_into(torch::Tensor recv_buf, torch::Tensor output, int64_t world_size) {
    TORCH_CHECK(recv_buf.is_cuda() && output.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(recv_buf.is_contiguous() && output.is_contiguous(), "tensors must be contiguous");
    const int64_t num_elems = output.numel();
    if (num_elems == 0) return;
    TORCH_CHECK(recv_buf.numel() >= world_size * num_elems, "recv_buf too small");

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    constexpr int threads = 256;

    if (output.scalar_type() == at::kBFloat16) {
        const auto* in_ptr = reinterpret_cast<const __nv_bfloat16*>(recv_buf.data_ptr<at::BFloat16>());
        auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>());
        const bool aligned16 =
            ((reinterpret_cast<uintptr_t>(in_ptr) & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0) &&
            ((num_elems & 7) == 0);
        if (aligned16) {
            const int64_t num_vecs = num_elems >> 3;
            const int blocks = static_cast<int>((num_vecs + threads - 1) / threads);
            if (world_size == 4) {
                fixed_rank_sum_bf16_vec8_kernel<4><<<blocks, threads, 0, stream>>>(in_ptr, out_ptr, num_elems, 4);
            } else if (world_size == 8) {
                fixed_rank_sum_bf16_vec8_kernel<8><<<blocks, threads, 0, stream>>>(in_ptr, out_ptr, num_elems, 8);
            } else {
                fixed_rank_sum_bf16_vec8_kernel<0><<<blocks, threads, 0, stream>>>(in_ptr, out_ptr, num_elems, static_cast<int>(world_size));
            }
        } else {
            const int blocks = static_cast<int>((num_elems + threads - 1) / threads);
            fixed_rank_sum_bf16_scalar_kernel<<<blocks, threads, 0, stream>>>(in_ptr, out_ptr, num_elems, static_cast<int>(world_size));
        }
    } else if (output.scalar_type() == at::kHalf) {
        const auto* in_ptr = reinterpret_cast<const __half*>(recv_buf.data_ptr<at::Half>());
        auto* out_ptr = reinterpret_cast<__half*>(output.data_ptr<at::Half>());
        const int blocks = static_cast<int>((num_elems + threads - 1) / threads);
        fixed_rank_sum_fp16_scalar_kernel<<<blocks, threads, 0, stream>>>(in_ptr, out_ptr, num_elems, static_cast<int>(world_size));
    } else if (output.scalar_type() == at::kFloat) {
        const float* in_ptr = recv_buf.data_ptr<float>();
        float* out_ptr = output.data_ptr<float>();
        const int blocks = static_cast<int>((num_elems + threads - 1) / threads);
        fixed_rank_sum_fp32_scalar_kernel<<<blocks, threads, 0, stream>>>(in_ptr, out_ptr, num_elems, static_cast<int>(world_size));
    } else {
        TORCH_CHECK(false, "unsupported dtype for fixed_rank_sum_into");
    }
}

void bi_trtllm_finalize_into(
    torch::Tensor gemm2_permuted,
    torch::Tensor expert_weights,
    torch::Tensor expanded_idx_to_permuted_idx,
    torch::Tensor output,
    int64_t top_k) {
    TORCH_CHECK(gemm2_permuted.is_cuda() && expert_weights.is_cuda() &&
                expanded_idx_to_permuted_idx.is_cuda() && output.is_cuda(),
                "tensors must be CUDA");
    TORCH_CHECK(gemm2_permuted.is_contiguous() && expert_weights.is_contiguous() &&
                expanded_idx_to_permuted_idx.is_contiguous() && output.is_contiguous(),
                "tensors must be contiguous");
    TORCH_CHECK(gemm2_permuted.scalar_type() == at::kBFloat16 &&
                output.scalar_type() == at::kBFloat16,
                "gemm2_permuted and output must be bfloat16");
    TORCH_CHECK(expanded_idx_to_permuted_idx.scalar_type() == at::kInt,
                "expanded_idx_to_permuted_idx must be int32");

    const int64_t num_tokens = output.size(0);
    const int64_t h_out = output.size(1);
    const int64_t g_stride = gemm2_permuted.size(1);
    if (num_tokens == 0 || h_out == 0) return;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    constexpr int threads = 256;

    const auto* g_ptr = reinterpret_cast<const __nv_bfloat16*>(gemm2_permuted.data_ptr<at::BFloat16>());
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>());
    const int32_t* idx_ptr = expanded_idx_to_permuted_idx.data_ptr<int32_t>();

    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(g_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0) &&
        ((h_out & 7) == 0) &&
        ((g_stride & 7) == 0);

    auto launch = [&](auto* w_ptr) {
        using WT = std::remove_const_t<std::remove_pointer_t<decltype(w_ptr)>>;
        if (aligned16) {
            const int64_t total_vecs = num_tokens * (h_out >> 3);
            const int blocks = static_cast<int>((total_vecs + threads - 1) / threads);
            if (top_k == 6) {
                bi_trtllm_finalize_bf16_vec8_kernel<WT, 6><<<blocks, threads, 0, stream>>>(
                    g_ptr, w_ptr, idx_ptr, out_ptr, num_tokens, g_stride, h_out, 6);
            } else if (top_k == 8) {
                bi_trtllm_finalize_bf16_vec8_kernel<WT, 8><<<blocks, threads, 0, stream>>>(
                    g_ptr, w_ptr, idx_ptr, out_ptr, num_tokens, g_stride, h_out, 8);
            } else {
                bi_trtllm_finalize_bf16_vec8_kernel<WT, 0><<<blocks, threads, 0, stream>>>(
                    g_ptr, w_ptr, idx_ptr, out_ptr, num_tokens, g_stride, h_out, static_cast<int>(top_k));
            }
        } else {
            const int64_t total = num_tokens * h_out;
            const int blocks = static_cast<int>((total + threads - 1) / threads);
            bi_trtllm_finalize_bf16_scalar_kernel<WT><<<blocks, threads, 0, stream>>>(
                g_ptr, w_ptr, idx_ptr, out_ptr, num_tokens, g_stride, h_out, static_cast<int>(top_k));
        }
    };

    if (expert_weights.scalar_type() == at::kFloat) {
        launch(expert_weights.data_ptr<float>());
    } else if (expert_weights.scalar_type() == at::kBFloat16) {
        launch(reinterpret_cast<const __nv_bfloat16*>(expert_weights.data_ptr<at::BFloat16>()));
    } else {
        TORCH_CHECK(false, "expert_weights must be float32 or bfloat16");
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fixed_rank_sum_into", &fixed_rank_sum_into, "Strict rank-order FP32 reduction");
    m.def("bi_trtllm_finalize_into", &bi_trtllm_finalize_into, "Strict fixed-slot FP32 TRTLLM MoE top-k finalize");
}
