// SPDX-License-Identifier: Apache-2.0
// Unified PyTorch C++ / pybind11 Extension Bindings for dsv41_xvendor_C.
// Included identically by BOTH dsv41_xvendor_nv.cu (sm_90a) and dsv41_xvendor_amd.hip (gfx950).

#pragma once

#include <torch/extension.h>
#if XV_IS_AMD
#include <c10/hip/HIPStream.h>
#define XV_CURRENT_STREAM() c10::cuda::getCurrentCUDAStream().stream()
#define XV_SYNC_CHECK() do { \
    hipError_t _e = hipGetLastError(); \
    TORCH_CHECK(_e == hipSuccess, "HIP kernel launch error: ", hipGetErrorString(_e)); \
} while (0)
#else
#include <c10/cuda/CUDAStream.h>
#define XV_CURRENT_STREAM() c10::cuda::getCurrentCUDAStream().stream()
#define XV_SYNC_CHECK() do { \
    cudaError_t _e = cudaGetLastError(); \
    TORCH_CHECK(_e == cudaSuccess, "CUDA kernel launch error: ", cudaGetErrorString(_e)); \
} while (0)
#endif

namespace xvendor {

// Implemented per-architecture in dsv41_xvendor_nv.cu / dsv41_xvendor_amd.hip:
void launch_dense_774_csr(
    const int8_t* A2, const int8_t* A1, const int8_t* A0,
    const uint8_t* As, const uint32_t* A_nan,
    const int8_t* W2, const int8_t* W1,
    const uint32_t* B0_blk_mask, const int32_t* B0_chunk_ptr, const uint16_t* B0_entries,
    const uint8_t* Ws, const uint32_t* W_nan,
    uint16_t* D_out, float* ws_buf,
    int M, int N, int K, int w_scale_rows, XV_STREAM stream);

void launch_moe_mxfp4_774(
    const int8_t* A2, const int8_t* A1, const int8_t* A0,
    const uint8_t* As, const uint32_t* A_nan,
    const uint8_t* W_mxfp4, const uint8_t* Ws,
    const int32_t* offsets, uint16_t* D_out,
    int E, int T_max, int N, int K, XV_STREAM stream);

void launch_dense_raw_e4m3_v4(
    const uint8_t* A_raw, const uint8_t* As,
    const uint8_t* B_raw, const uint8_t* Bs,
    uint16_t* D_out, float* ws_buf,
    int G, int M, int N, int K, int w_scale_rows, XV_STREAM stream);

void launch_indexer_score_mma(
    const uint8_t* q_fp8, const float* w_f32, const uint8_t* k_cache,
    const int32_t* block_table, const int32_t* token_to_req, const int64_t* positions,
    uint32_t* sortable_scores, int M, int max_keys, int topk, int compress_ratio,
    int max_blocks, int64_t cache_stride, int cache_block_size, bool use_fp4, XV_STREAM stream);

void launch_moe_mxfp4_raw_v4(
    const uint8_t* A_raw, const uint8_t* As,
    const uint8_t* W, const uint8_t* Ws,
    const int32_t* offsets, int32_t* worklist, int32_t* tile_cnt,
    uint8_t* dec_ws, uint16_t* D_out, int E, int T_max, int T_est, int N, int K, XV_STREAM stream);

// ----------------------------------------------------------------------------
// 1. Encode E4M3 Weight -> (W2, W1, B0_blk_mask, B0_chunk_ptr, B0_entries, W_nan_mask)
// ----------------------------------------------------------------------------
std::vector<torch::Tensor> encode_e4m3_774_csr(
    torch::Tensor W,
    c10::optional<torch::Tensor> Ws_opt,
    int64_t w_scale_rows)
{
    TORCH_CHECK(W.is_cuda() && W.dim() == 2, "W must be 2D CUDA/HIP tensor");
    auto W_u8 = W.contiguous().view(torch::kUInt8);
    int N = (int)W_u8.size(0);
    int K = (int)W_u8.size(1);
    TORCH_CHECK(K % 32 == 0, "K must be multiple of 32");
    int nb = K >> 5;
    int n_chunks = (nb + 31) >> 5;

    auto opts_i8 = W.options().dtype(torch::kInt8);
    auto opts_i32 = W.options().dtype(torch::kInt32);
    auto opts_u16 = W.options().dtype(torch::kUInt16);

    auto W2 = torch::empty({N, K}, opts_i8);
    auto W1 = torch::empty({N, K}, opts_i8);
    auto B0_blk_mask = torch::zeros({N, n_chunks}, opts_i32); // bitcast uint32
    auto B0_chunk_cnt = torch::zeros({(int64_t)N * n_chunks}, opts_i32);
    auto W_nan_mask = torch::zeros({N, n_chunks}, opts_i32);  // bitcast uint32

    const uint8_t* ws_ptr = nullptr;
    torch::Tensor Ws_u8;
    if (Ws_opt.has_value() && Ws_opt.value().defined()) {
        Ws_u8 = Ws_opt.value().contiguous().view(torch::kUInt8);
        ws_ptr = Ws_u8.data_ptr<uint8_t>();
    }

    auto stream = XV_CURRENT_STREAM();
    if (N > 0 && K > 0) {
        k_encode_e4m3_774_pass1<<<dim3(N, n_chunks), 256, 0, stream>>>(
            W_u8.data_ptr<uint8_t>(), ws_ptr,
            W2.data_ptr<int8_t>(), W1.data_ptr<int8_t>(),
            (uint32_t*)B0_blk_mask.data_ptr<int32_t>(),
            B0_chunk_cnt.data_ptr<int32_t>(),
            (uint32_t*)W_nan_mask.data_ptr<int32_t>(),
            N, K, (int)w_scale_rows);
        XV_SYNC_CHECK();
    }

    auto B0_chunk_ptr = torch::zeros({(int64_t)N * n_chunks + 1}, opts_i32);
    if (N > 0 && n_chunks > 0) {
        auto ptr_tail = B0_chunk_ptr.slice(0, 1);
        torch::cumsum_out(ptr_tail, B0_chunk_cnt, 0);
    }
    int64_t nnz = (N > 0 && n_chunks > 0) ? B0_chunk_ptr[-1].item<int64_t>() : 0;
    auto B0_entries = torch::empty({std::max<int64_t>(nnz, 1)}, opts_u16);
    if (nnz > 0) {
        int64_t total_ch = (int64_t)N * n_chunks;
        int64_t grid = (total_ch + 127) / 128;
        k_encode_e4m3_774_pass2_fill<<<(unsigned int)grid, 128, 0, stream>>>(
            W_u8.data_ptr<uint8_t>(),
            B0_chunk_ptr.data_ptr<int32_t>(),
            B0_entries.data_ptr<uint16_t>(),
            N, K);
        XV_SYNC_CHECK();
    }
    return {W2, W1, B0_blk_mask, B0_chunk_ptr, B0_entries, W_nan_mask};
}

// ----------------------------------------------------------------------------
// 2. Dense MXFP8 Lossless Linear (7+7+4 Core + Exact CSR B0 + Exact s64/FP64 Recon)
// ----------------------------------------------------------------------------
torch::Tensor mxfp8_linear_774(
    torch::Tensor A_u8, torch::Tensor As_u8,
    torch::Tensor W2, torch::Tensor W1,
    torch::Tensor B0_blk_mask, torch::Tensor B0_chunk_ptr, torch::Tensor B0_entries,
    torch::Tensor Ws_u8, torch::Tensor W_nan_mask,
    int64_t w_scale_rows)
{
    TORCH_CHECK(A_u8.is_cuda() && A_u8.dim() == 2, "A must be 2D");
    int M = (int)A_u8.size(0);
    int K = (int)A_u8.size(1);
    int N = (int)W2.size(0);
    TORCH_CHECK(K == (int)W2.size(1) && K % 32 == 0, "Shape mismatch");

    auto out = torch::empty({M, N}, A_u8.options().dtype(torch::kBFloat16));
    if (M == 0 || N == 0 || K == 0) return out;

    auto A_c = A_u8.is_contiguous() ? A_u8.view(torch::kUInt8) : A_u8.contiguous().view(torch::kUInt8);
    auto As_c = As_u8.is_contiguous() ? As_u8.view(torch::kUInt8) : As_u8.contiguous().view(torch::kUInt8);
    auto Ws_c = Ws_u8.is_contiguous() ? Ws_u8.view(torch::kUInt8) : Ws_u8.contiguous().view(torch::kUInt8);

    int nb = K >> 5;
    int n_chunks = (nb + 31) >> 5;
    auto A2 = torch::empty({M, K}, A_u8.options().dtype(torch::kInt8));
    auto A1 = torch::empty({M, K}, A_u8.options().dtype(torch::kInt8));
    auto A0 = torch::empty({M, K}, A_u8.options().dtype(torch::kInt8));
    auto A_nan = torch::zeros({M, n_chunks}, A_u8.options().dtype(torch::kInt32));

    auto stream = XV_CURRENT_STREAM();
    k_split_e4m3_774_act<<<dim3(M, n_chunks), 256, 0, stream>>>(
        A_c.data_ptr<uint8_t>(), As_c.data_ptr<uint8_t>(),
        A2.data_ptr<int8_t>(), A1.data_ptr<int8_t>(), A0.data_ptr<int8_t>(),
        (uint32_t*)A_nan.data_ptr<int32_t>(), M, K);
    XV_SYNC_CHECK();

    int S = canonical_split_k(N, K);
    torch::Tensor ws;
    float* ws_ptr = nullptr;
    if (M <= 64 && S > 1) {
        ws = torch::empty({(int64_t)S * M * N}, A_u8.options().dtype(torch::kFloat32));
        ws_ptr = ws.data_ptr<float>();
    }

    launch_dense_774_csr(
        A2.data_ptr<int8_t>(), A1.data_ptr<int8_t>(), A0.data_ptr<int8_t>(),
        As_c.data_ptr<uint8_t>(), (const uint32_t*)A_nan.data_ptr<int32_t>(),
        W2.data_ptr<int8_t>(), W1.data_ptr<int8_t>(),
        (const uint32_t*)B0_blk_mask.data_ptr<int32_t>(),
        B0_chunk_ptr.data_ptr<int32_t>(),
        B0_entries.data_ptr<uint16_t>(),
        Ws_c.data_ptr<uint8_t>(),
        (const uint32_t*)W_nan_mask.data_ptr<int32_t>(),
        (uint16_t*)out.data_ptr<at::BFloat16>(), ws_ptr,
        M, N, K, (int)w_scale_rows, stream);
    XV_SYNC_CHECK();
    return out;
}

// Fused BF16 activation -> Exact MXFP8 Quant+774 Split -> Dense 774 CSR Linear (saves 1 pass!)
torch::Tensor mxfp8_linear_bf16_774(
    torch::Tensor X_bf16,
    torch::Tensor W2, torch::Tensor W1,
    torch::Tensor B0_blk_mask, torch::Tensor B0_chunk_ptr, torch::Tensor B0_entries,
    torch::Tensor Ws_u8, torch::Tensor W_nan_mask,
    int64_t w_scale_rows)
{
    TORCH_CHECK(X_bf16.is_cuda() && X_bf16.dim() == 2 && X_bf16.scalar_type() == torch::kBFloat16);
    int M = (int)X_bf16.size(0);
    int K = (int)X_bf16.size(1);
    int N = (int)W2.size(0);
    TORCH_CHECK(K == (int)W2.size(1) && K % 32 == 0, "Shape mismatch");

    auto out = torch::empty({M, N}, X_bf16.options());
    if (M == 0 || N == 0 || K == 0) return out;

    auto X_c = X_bf16.is_contiguous() ? X_bf16 : X_bf16.contiguous();
    auto Ws_c = Ws_u8.is_contiguous() ? Ws_u8.view(torch::kUInt8) : Ws_u8.contiguous().view(torch::kUInt8);
    int nb = K >> 5;
    int n_chunks = (nb + 31) >> 5;

    auto A2 = torch::empty({M, K}, X_bf16.options().dtype(torch::kInt8));
    auto A1 = torch::empty({M, K}, X_bf16.options().dtype(torch::kInt8));
    auto A0 = torch::empty({M, K}, X_bf16.options().dtype(torch::kInt8));
    auto As = torch::empty({M, nb}, X_bf16.options().dtype(torch::kUInt8));
    auto A_nan = torch::zeros({M, n_chunks}, X_bf16.options().dtype(torch::kInt32));

    auto stream = XV_CURRENT_STREAM();
    int64_t total_blks = (int64_t)M * nb;
    k_mxfp8_quantize_exact<true><<<(unsigned int)((total_blks + 7) / 8), 256, 0, stream>>>(
        (const uint16_t*)X_c.data_ptr<at::BFloat16>(), nullptr,
        A2.data_ptr<int8_t>(), A1.data_ptr<int8_t>(), A0.data_ptr<int8_t>(),
        As.data_ptr<uint8_t>(), (uint32_t*)A_nan.data_ptr<int32_t>(), M, K);
    XV_SYNC_CHECK();

    int S = canonical_split_k(N, K);
    torch::Tensor ws;
    float* ws_ptr = nullptr;
    if (M <= 64 && S > 1) {
        ws = torch::empty({(int64_t)S * M * N}, X_bf16.options().dtype(torch::kFloat32));
        ws_ptr = ws.data_ptr<float>();
    }

    launch_dense_774_csr(
        A2.data_ptr<int8_t>(), A1.data_ptr<int8_t>(), A0.data_ptr<int8_t>(),
        As.data_ptr<uint8_t>(), (const uint32_t*)A_nan.data_ptr<int32_t>(),
        W2.data_ptr<int8_t>(), W1.data_ptr<int8_t>(),
        (const uint32_t*)B0_blk_mask.data_ptr<int32_t>(),
        B0_chunk_ptr.data_ptr<int32_t>(),
        B0_entries.data_ptr<uint16_t>(),
        Ws_c.data_ptr<uint8_t>(),
        (const uint32_t*)W_nan_mask.data_ptr<int32_t>(),
        (uint16_t*)out.data_ptr<at::BFloat16>(), ws_ptr,
        M, N, K, (int)w_scale_rows, stream);
    XV_SYNC_CHECK();
    return out;
}

// ----------------------------------------------------------------------------
// 3. Exact MXFP8 Quantize (BF16 -> E4M3 uint8 + UE8M0 uint8)
// ----------------------------------------------------------------------------
std::vector<torch::Tensor> mxfp8_quantize_exact(torch::Tensor X_bf16) {
    TORCH_CHECK(X_bf16.is_cuda() && X_bf16.dim() == 2 && X_bf16.scalar_type() == torch::kBFloat16);
    auto X_c = X_bf16.is_contiguous() ? X_bf16 : X_bf16.contiguous();
    int M = (int)X_c.size(0), K = (int)X_c.size(1);
    TORCH_CHECK(K % 32 == 0);
    int nb = K >> 5;
    auto Q = torch::empty({M, K}, X_c.options().dtype(torch::kUInt8));
    auto S = torch::empty({M, nb}, X_c.options().dtype(torch::kUInt8));
    if (M > 0 && K > 0) {
        auto stream = XV_CURRENT_STREAM();
        int64_t total_blks = (int64_t)M * nb;
        k_mxfp8_quantize_exact<false><<<(unsigned int)((total_blks + 7) / 8), 256, 0, stream>>>(
            (const uint16_t*)X_c.data_ptr<at::BFloat16>(), Q.data_ptr<uint8_t>(),
            nullptr, nullptr, nullptr, S.data_ptr<uint8_t>(), nullptr, M, K);
        XV_SYNC_CHECK();
    }
    return {Q, S};
}

// ----------------------------------------------------------------------------
// 4. Exact RMSNorm
// ----------------------------------------------------------------------------
torch::Tensor rmsnorm_exact(torch::Tensor X, torch::Tensor W, double eps) {
    TORCH_CHECK(X.is_cuda() && X.scalar_type() == torch::kBFloat16);
    auto orig_sizes = X.sizes().vec();
    int D = (int)X.size(-1);
    auto X_2d = X.reshape({-1, D}).contiguous();
    auto W_c = W.contiguous();
    int M = (int)X_2d.size(0);
    auto Y = torch::empty_like(X_2d);
    if (M > 0 && D > 0) {
        auto stream = XV_CURRENT_STREAM();
        k_rmsnorm_exact<<<M, 256, 0, stream>>>(
            (const uint16_t*)X_2d.data_ptr<at::BFloat16>(),
            (const uint16_t*)W_c.data_ptr<at::BFloat16>(),
            (uint16_t*)Y.data_ptr<at::BFloat16>(), M, D, (float)eps);
        XV_SYNC_CHECK();
    }
    return Y.reshape(orig_sizes);
}

// ----------------------------------------------------------------------------
// 5. Exact mHC Pre-Delayed, Post, Collapse
// ----------------------------------------------------------------------------
std::vector<torch::Tensor> mhc_pre_delayed_exact(
    torch::Tensor residual,
    torch::Tensor fn,
    torch::Tensor hc_scale,
    torch::Tensor hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult,
    int64_t sinkhorn_repeat,
    c10::optional<torch::Tensor> pre_mix_opt,
    c10::optional<torch::Tensor> x_bcast_opt,
    c10::optional<torch::Tensor> norm_w_opt,
    double norm_eps)
{
    auto res_c = residual.contiguous();
    int M = (int)res_c.size(0);
    int H = (int)res_c.size(2);
    auto fn_c = fn.contiguous();
    int K_fn = (int)fn_c.size(1);
    auto sc_c = hc_scale.contiguous();
    auto bs_c = hc_base.contiguous();

    auto post_mix = torch::empty({M, 4, 1}, res_c.options().dtype(torch::kFloat32));
    auto comb_mix = torch::empty({M, 4, 4}, res_c.options().dtype(torch::kFloat32));
    auto layer_in = torch::empty({M, H}, res_c.options().dtype(torch::kBFloat16));
    auto next_pre = torch::empty({M, 4}, res_c.options().dtype(torch::kFloat32));

    if (M > 0) {
        torch::Tensor pm_c, xb_c, nw_c;
        const float* pm_ptr = nullptr;
        const uint16_t* xb_ptr = nullptr;
        const uint16_t* nw_ptr = nullptr;
        if (pre_mix_opt.has_value() && pre_mix_opt.value().defined()) {
            pm_c = pre_mix_opt.value().contiguous();
            pm_ptr = pm_c.data_ptr<float>();
        }
        if (x_bcast_opt.has_value() && x_bcast_opt.value().defined()) {
            xb_c = x_bcast_opt.value().contiguous();
            xb_ptr = (const uint16_t*)xb_c.data_ptr<at::BFloat16>();
        }
        if (norm_w_opt.has_value() && norm_w_opt.value().defined()) {
            nw_c = norm_w_opt.value().contiguous();
            nw_ptr = (const uint16_t*)nw_c.data_ptr<at::BFloat16>();
        }
        auto stream = XV_CURRENT_STREAM();
        auto partials = torch::empty({M, 8, 25}, res_c.options().dtype(torch::kFloat32));
        k_mhc_pre_stage1_v3<<<dim3(M, 8), 256, 0, stream>>>(
            (const uint16_t*)res_c.data_ptr<at::BFloat16>(),
            fn_c.data_ptr<float>(), xb_ptr, partials.data_ptr<float>(),
            M, H, K_fn);
        k_mhc_pre_stage2_v3<<<M, 256, 0, stream>>>(
            (const uint16_t*)res_c.data_ptr<at::BFloat16>(),
            partials.data_ptr<float>(),
            sc_c.data_ptr<float>(), bs_c.data_ptr<float>(),
            pm_ptr, nw_ptr,
            post_mix.data_ptr<float>(), comb_mix.data_ptr<float>(),
            (uint16_t*)layer_in.data_ptr<at::BFloat16>(), next_pre.data_ptr<float>(),
            M, H, K_fn, (float)rms_eps, (float)hc_pre_eps, (float)hc_sinkhorn_eps,
            (float)hc_post_mult, (int)sinkhorn_repeat, (float)norm_eps);
        XV_SYNC_CHECK();
    }
    return {post_mix, comb_mix, layer_in, next_pre};
}

torch::Tensor mhc_post_exact(
    torch::Tensor x, torch::Tensor residual,
    torch::Tensor post_mix, torch::Tensor comb_mix)
{
    auto x_c = x.contiguous();
    auto r_c = residual.contiguous();
    auto p_c = post_mix.contiguous();
    auto c_c = comb_mix.contiguous();
    int M = (int)r_c.size(0), H = (int)r_c.size(2);
    auto out = torch::empty_like(r_c);
    if (M > 0 && H > 0) {
        auto stream = XV_CURRENT_STREAM();
        int64_t total = (int64_t)M * H;
        k_mhc_post_exact<<<(unsigned int)((total + 255) / 256), 256, 0, stream>>>(
            (const uint16_t*)x_c.data_ptr<at::BFloat16>(),
            (const uint16_t*)r_c.data_ptr<at::BFloat16>(),
            p_c.data_ptr<float>(), c_c.data_ptr<float>(),
            (uint16_t*)out.data_ptr<at::BFloat16>(), M, H);
        XV_SYNC_CHECK();
    }
    return out;
}

torch::Tensor hc_collapse_exact(torch::Tensor residual, torch::Tensor pre_mix) {
    auto r_c = residual.contiguous();
    auto p_c = pre_mix.contiguous();
    int M = (int)r_c.size(0), H = (int)r_c.size(2);
    auto out = torch::empty({M, H}, r_c.options());
    if (M > 0 && H > 0) {
        auto stream = XV_CURRENT_STREAM();
        int64_t total = (int64_t)M * H;
        k_hc_collapse_exact<<<(unsigned int)((total + 255) / 256), 256, 0, stream>>>(
            (const uint16_t*)r_c.data_ptr<at::BFloat16>(),
            p_c.data_ptr<float>(),
            (uint16_t*)out.data_ptr<at::BFloat16>(), M, H);
        XV_SYNC_CHECK();
    }
    return out;
}

// ----------------------------------------------------------------------------
// 6. Exact Engram Post-WKV
// ----------------------------------------------------------------------------
torch::Tensor engram_post_wkv_exact(
    torch::Tensor hidden, torch::Tensor kv,
    torch::Tensor q_w, torch::Tensor k_w,
    c10::optional<torch::Tensor> mask_opt,
    int64_t num_kv_tokens, double eps, double clamp_val)
{
    auto h_c = hidden.contiguous();
    auto kv_c = kv.contiguous();
    auto qw_c = q_w.contiguous();
    auto kw_c = k_w.contiguous();
    int M = (int)h_c.size(0), hc = (int)h_c.size(1), D = (int)h_c.size(2);
    auto out = torch::empty_like(h_c);
    if (M > 0) {
        torch::Tensor m_c;
        const uint8_t* m_ptr = nullptr;
        if (mask_opt.has_value() && mask_opt.value().defined()) {
            m_c = mask_opt.value().to(torch::kUInt8).contiguous();
            m_ptr = m_c.data_ptr<uint8_t>();
        }
        auto stream = XV_CURRENT_STREAM();
        k_engram_post_wkv_exact<<<M * hc, 256, 0, stream>>>(
            (const uint16_t*)h_c.data_ptr<at::BFloat16>(),
            (const uint16_t*)kv_c.data_ptr<at::BFloat16>(),
            (const uint16_t*)qw_c.data_ptr<at::BFloat16>(),
            (const uint16_t*)kw_c.data_ptr<at::BFloat16>(),
            m_ptr, (uint16_t*)out.data_ptr<at::BFloat16>(),
            M, (int)num_kv_tokens, hc, D, (float)eps, (float)clamp_val);
        XV_SYNC_CHECK();
    }
    return out;
}

// ----------------------------------------------------------------------------
// 7. Exact Clamped SwiGLU & BF16 Linear
// ----------------------------------------------------------------------------
torch::Tensor silu_mul_clamped_exact(torch::Tensor X, double limit) {
    auto X_c = X.contiguous();
    int D = (int)X_c.size(-1) / 2;
    auto orig = X_c.sizes().vec();
    orig.back() = D;
    auto X_2d = X_c.view({-1, 2 * D});
    int M = (int)X_2d.size(0);
    auto Y = torch::empty({M, D}, X_c.options());
    if (M > 0 && D > 0) {
        auto stream = XV_CURRENT_STREAM();
        int64_t total = (int64_t)M * D;
        k_silu_mul_clamped_exact<<<(unsigned int)((total + 255) / 256), 256, 0, stream>>>(
            (const uint16_t*)X_2d.data_ptr<at::BFloat16>(),
            (uint16_t*)Y.data_ptr<at::BFloat16>(), M, D, (float)limit);
        XV_SYNC_CHECK();
    }
    return Y.view(orig);
}

torch::Tensor bf16_linear_exact(torch::Tensor A, torch::Tensor B, bool out_fp32) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda() && A.dim() == 2 && B.dim() == 2);
    auto A_c = A.is_contiguous() ? A : A.contiguous();
    auto B_c = B.is_contiguous() ? B : B.contiguous();
    int M = (int)A_c.size(0), K = (int)A_c.size(1), N = (int)B_c.size(0);
    TORCH_CHECK(K == (int)B_c.size(1));
    auto out = torch::empty({M, N}, A_c.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16));
    if (M == 0 || N == 0 || K == 0) { out.zero_(); return out; }

    auto stream = XV_CURRENT_STREAM();
    const uint16_t* Ap = (const uint16_t*)A_c.data_ptr<at::BFloat16>();
    const uint16_t* Bp = (const uint16_t*)B_c.data_ptr<at::BFloat16>();
    void* Dp = out_fp32 ? (void*)out.data_ptr<float>() : (void*)out.data_ptr<at::BFloat16>();
    int S = canonical_split_k(N, K);
    bool use_split_ws = (M <= 64 && S > 1);
    torch::Tensor ws;
    void* tgt = Dp;
    if (use_split_ws) {
        ws = torch::empty({(int64_t)S * M * N}, A_c.options().dtype(torch::kFloat32));
        tgt = (void*)ws.data_ptr<float>();
    }
    if (M <= 8) {
        constexpr int BM = 8, BN = 64;
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, use_split_ws ? S : 1);
        if (use_split_ws) {
            if (out_fp32) k_bf16_linear_tiled_exact<BM, BN, true, true><<<grid, 256, 0, stream>>>(Ap, Bp, tgt, M, N, K, S);
            else          k_bf16_linear_tiled_exact<BM, BN, false, true><<<grid, 256, 0, stream>>>(Ap, Bp, tgt, M, N, K, S);
        } else {
            if (out_fp32) k_bf16_linear_tiled_exact<BM, BN, true, false><<<grid, 256, 0, stream>>>(Ap, Bp, tgt, M, N, K, S);
            else          k_bf16_linear_tiled_exact<BM, BN, false, false><<<grid, 256, 0, stream>>>(Ap, Bp, tgt, M, N, K, S);
        }
    } else {
        constexpr int BM = 64, BN = 64;
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, use_split_ws ? S : 1);
        if (use_split_ws) {
            if (out_fp32) k_bf16_linear_tiled_exact<BM, BN, true, true><<<grid, 256, 0, stream>>>(Ap, Bp, tgt, M, N, K, S);
            else          k_bf16_linear_tiled_exact<BM, BN, false, true><<<grid, 256, 0, stream>>>(Ap, Bp, tgt, M, N, K, S);
        } else {
            if (out_fp32) k_bf16_linear_tiled_exact<BM, BN, true, false><<<grid, 256, 0, stream>>>(Ap, Bp, tgt, M, N, K, S);
            else          k_bf16_linear_tiled_exact<BM, BN, false, false><<<grid, 256, 0, stream>>>(Ap, Bp, tgt, M, N, K, S);
        }
    }
    if (use_split_ws) {
        size_t mn = (size_t)M * N;
        if (out_fp32) k_reduce_split_k_bf16_linear<true><<<(unsigned)((mn + 255) / 256), 256, 0, stream>>>(ws.data_ptr<float>(), Dp, mn, S);
        else          k_reduce_split_k_bf16_linear<false><<<(unsigned)((mn + 255) / 256), 256, 0, stream>>>(ws.data_ptr<float>(), Dp, mn, S);
    }
    XV_SYNC_CHECK();
    return out;
}

// ----------------------------------------------------------------------------
// 8. Exact MoE Pipeline: Route, Schedule, Gather+774, Grouped MXFP4 MM, SiLU+774, Finalize
// ----------------------------------------------------------------------------
std::vector<torch::Tensor> moe_route_sqrtsoftplus_topk(
    torch::Tensor logits,
    c10::optional<torch::Tensor> bias_opt,
    c10::optional<torch::Tensor> bias_vl_opt,
    c10::optional<torch::Tensor> input_ids_opt,
    c10::optional<torch::Tensor> is_padding_opt,
    int64_t topk, double scaling, int64_t image_sentinel_lo)
{
    auto lg_c = logits.to(torch::kFloat32).contiguous();
    int M = (int)lg_c.size(0), E = (int)lg_c.size(1);
    auto tw = torch::empty({M, topk}, lg_c.options().dtype(torch::kFloat32));
    auto ti = torch::empty({M, topk}, lg_c.options().dtype(torch::kInt32));
    if (M > 0) {
        torch::Tensor b_c, bvl_c, iid_c, pad_c;
        const float* b_ptr = nullptr;
        const float* bvl_ptr = nullptr;
        const int64_t* iid_ptr = nullptr;
        const uint8_t* pad_ptr = nullptr;
        if (bias_opt.has_value() && bias_opt.value().defined()) {
            b_c = bias_opt.value().to(torch::kFloat32).contiguous();
            b_ptr = b_c.data_ptr<float>();
        }
        if (bias_vl_opt.has_value() && bias_vl_opt.value().defined()) {
            bvl_c = bias_vl_opt.value().to(torch::kFloat32).contiguous();
            bvl_ptr = bvl_c.data_ptr<float>();
        }
        if (input_ids_opt.has_value() && input_ids_opt.value().defined()) {
            iid_c = input_ids_opt.value().to(torch::kInt64).contiguous();
            iid_ptr = iid_c.data_ptr<int64_t>();
        }
        if (is_padding_opt.has_value() && is_padding_opt.value().defined()) {
            pad_c = is_padding_opt.value().to(torch::kUInt8).contiguous();
            pad_ptr = pad_c.data_ptr<uint8_t>();
        }
        auto stream = XV_CURRENT_STREAM();
        k_moe_route_sqrtsoftplus_topk<<<M, 256, 0, stream>>>(
            lg_c.data_ptr<float>(), b_ptr, bvl_ptr, iid_ptr, pad_ptr,
            tw.data_ptr<float>(), ti.data_ptr<int32_t>(),
            M, E, (int)topk, (float)scaling, image_sentinel_lo);
        XV_SYNC_CHECK();
    }
    return {tw, ti};
}

std::vector<torch::Tensor> moe_build_schedule(
    torch::Tensor topk_ids, int64_t e_start, int64_t num_local_experts)
{
    auto ti_c = topk_ids.to(torch::kInt32).contiguous();
    int total_slots = (int)ti_c.numel();
    auto opts = ti_c.options().dtype(torch::kInt32);
    auto offsets = torch::zeros({num_local_experts + 1}, opts);
    auto cursors = torch::zeros({num_local_experts}, opts);
    auto sorted_slots = torch::full({total_slots}, -1, opts);
    auto slot_to_sorted = torch::full({total_slots}, -1, opts);
    if (total_slots > 0 && num_local_experts > 0) {
        auto stream = XV_CURRENT_STREAM();
        k_moe_count_and_offsets<<<1, 256, 0, stream>>>(
            ti_c.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(),
            cursors.data_ptr<int32_t>(), total_slots, (int)e_start, (int)num_local_experts);
        k_moe_scatter_slots_det<<<(unsigned int)num_local_experts, 256, 0, stream>>>(
            ti_c.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(),
            sorted_slots.data_ptr<int32_t>(), slot_to_sorted.data_ptr<int32_t>(),
            total_slots, (int)e_start, (int)num_local_experts);
        XV_SYNC_CHECK();
    }
    return {offsets, sorted_slots, slot_to_sorted};
}

std::vector<torch::Tensor> moe_gather_mxfp8_774(
    torch::Tensor X_bf16, torch::Tensor sorted_slots, torch::Tensor offsets, int64_t topk)
{
    auto X_c = X_bf16.is_contiguous() ? X_bf16 : X_bf16.contiguous();
    int K = (int)X_c.size(1);
    int T_max = (int)sorted_slots.numel();
    int E_loc = (int)offsets.numel() - 1;
    int nb = K >> 5;
    int n_chunks = (nb + 31) >> 5;
    auto A2 = torch::empty({T_max, K}, X_c.options().dtype(torch::kInt8));
    auto A1 = torch::empty({T_max, K}, X_c.options().dtype(torch::kInt8));
    auto A0 = torch::empty({T_max, K}, X_c.options().dtype(torch::kInt8));
    auto As = torch::empty({T_max, nb}, X_c.options().dtype(torch::kUInt8));
    auto A_nan = torch::zeros({T_max, n_chunks}, X_c.options().dtype(torch::kInt32));
    if (T_max > 0 && K > 0) {
        auto stream = XV_CURRENT_STREAM();
        int64_t total_blks = (int64_t)T_max * nb;
        k_moe_gather_mxfp8_774<<<(unsigned int)((total_blks + 7) / 8), 256, 0, stream>>>(
            (const uint16_t*)X_c.data_ptr<at::BFloat16>(),
            sorted_slots.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(),
            A2.data_ptr<int8_t>(), A1.data_ptr<int8_t>(), A0.data_ptr<int8_t>(),
            As.data_ptr<uint8_t>(), (uint32_t*)A_nan.data_ptr<int32_t>(),
            T_max, K, (int)topk, E_loc);
        XV_SYNC_CHECK();
    }
    return {A2, A1, A0, As, A_nan};
}

torch::Tensor moe_mxfp4_grouped_mm_774(
    torch::Tensor A2, torch::Tensor A1, torch::Tensor A0,
    torch::Tensor As, torch::Tensor A_nan,
    torch::Tensor W_mxfp4, torch::Tensor Ws, torch::Tensor offsets)
{
    int T_max = (int)A2.size(0);
    int K = (int)A2.size(1);
    int E = (int)W_mxfp4.size(0);
    int N = (int)W_mxfp4.size(1);
    auto out = torch::zeros({T_max, N}, A2.options().dtype(torch::kBFloat16));
    if (T_max == 0 || E == 0 || N == 0 || K == 0) return out;

    auto W_u8 = W_mxfp4.is_contiguous() ? W_mxfp4.view(torch::kUInt8) : W_mxfp4.contiguous().view(torch::kUInt8);
    if ((((uintptr_t)W_u8.data_ptr<uint8_t>()) & 15u) != 0u) {
        W_u8 = W_u8.clone();
    }
    auto Ws_u8 = Ws.is_contiguous() ? Ws.view(torch::kUInt8) : Ws.contiguous().view(torch::kUInt8);
    auto As_u8 = As.is_contiguous() ? As.view(torch::kUInt8) : As.contiguous().view(torch::kUInt8);
    auto stream = XV_CURRENT_STREAM();
    launch_moe_mxfp4_774(
        A2.data_ptr<int8_t>(), A1.data_ptr<int8_t>(), A0.data_ptr<int8_t>(),
        As_u8.data_ptr<uint8_t>(), (const uint32_t*)A_nan.data_ptr<int32_t>(),
        W_u8.data_ptr<uint8_t>(), Ws_u8.data_ptr<uint8_t>(),
        offsets.data_ptr<int32_t>(), (uint16_t*)out.data_ptr<at::BFloat16>(),
        E, T_max, N, K, stream);
    XV_SYNC_CHECK();
    return out;
}

std::vector<torch::Tensor> moe_silu_mul_clamped_mxfp8_774(torch::Tensor X_bf16, double limit) {
    auto X_c = X_bf16.is_contiguous() ? X_bf16 : X_bf16.contiguous();
    int T = (int)X_c.size(0), D = (int)X_c.size(1) / 2;
    int nb = D >> 5;
    int n_chunks = (nb + 31) >> 5;
    auto A2 = torch::empty({T, D}, X_c.options().dtype(torch::kInt8));
    auto A1 = torch::empty({T, D}, X_c.options().dtype(torch::kInt8));
    auto A0 = torch::empty({T, D}, X_c.options().dtype(torch::kInt8));
    auto As = torch::empty({T, nb}, X_c.options().dtype(torch::kUInt8));
    auto A_nan = torch::zeros({T, n_chunks}, X_c.options().dtype(torch::kInt32));
    if (T > 0 && D > 0) {
        auto stream = XV_CURRENT_STREAM();
        int64_t total_blks = (int64_t)T * nb;
        k_moe_silu_mul_clamped_mxfp8_774<<<(unsigned int)((total_blks + 7) / 8), 256, 0, stream>>>(
            (const uint16_t*)X_c.data_ptr<at::BFloat16>(),
            A2.data_ptr<int8_t>(), A1.data_ptr<int8_t>(), A0.data_ptr<int8_t>(),
            As.data_ptr<uint8_t>(), (uint32_t*)A_nan.data_ptr<int32_t>(), T, D, (float)limit);
        XV_SYNC_CHECK();
    }
    return {A2, A1, A0, As, A_nan};
}

torch::Tensor moe_finalize_bf16(
    torch::Tensor expert_out, torch::Tensor topk_weights,
    torch::Tensor slot_to_sorted, int64_t num_tokens, int64_t topk)
{
    auto eo_c = expert_out.contiguous();
    auto tw_c = topk_weights.to(torch::kFloat32).contiguous();
    auto s2s_c = slot_to_sorted.to(torch::kInt32).contiguous();
    int H = (int)eo_c.size(1);
    auto out = torch::empty({num_tokens, H}, eo_c.options());
    if (num_tokens > 0 && H > 0) {
        auto stream = XV_CURRENT_STREAM();
        int64_t total = num_tokens * H;
        k_moe_finalize_bf16<<<(unsigned int)((total + 255) / 256), 256, 0, stream>>>(
            (const uint16_t*)eo_c.data_ptr<at::BFloat16>(),
            tw_c.data_ptr<float>(), s2s_c.data_ptr<int32_t>(),
            (uint16_t*)out.data_ptr<at::BFloat16>(), (int)num_tokens, H, (int)topk);
        XV_SYNC_CHECK();
    }
    return out;
}

// ----------------------------------------------------------------------------
// 9. Exact Q RoPE, KV V4 584B Insert, Inverse RoPE Grouped, Compressor, Indexer, Sparse MLA+SWA
// ----------------------------------------------------------------------------
torch::Tensor q_rope_pad_exact(
    torch::Tensor Q, torch::Tensor positions, torch::Tensor cos_sin, int64_t padded_heads)
{
    auto Q_c = Q.contiguous();
    auto pos_c = positions.to(torch::kInt64).contiguous();
    auto cs_c = cos_sin.to(torch::kFloat32).contiguous();
    int M = (int)Q_c.size(0), H_live = (int)Q_c.size(1);
    int H_pad = (int)std::max<int64_t>(padded_heads, H_live);
    auto out = torch::empty({M, H_pad, 512}, Q_c.options());
    if (M > 0) {
        auto stream = XV_CURRENT_STREAM();
        k_q_rope_exact<<<dim3(M, H_pad), 256, 0, stream>>>(
            (const uint16_t*)Q_c.data_ptr<at::BFloat16>(),
            pos_c.data_ptr<int64_t>(), cs_c.data_ptr<float>(),
            (uint16_t*)out.data_ptr<at::BFloat16>(),
            M, H_live, H_pad, cs_c.stride(0));
        XV_SYNC_CHECK();
    }
    return out;
}

void kv_rope_insert_v4_exact(
    torch::Tensor KV, torch::Tensor positions, torch::Tensor slots,
    torch::Tensor cos_sin, torch::Tensor cache, int64_t compress_ratio, int64_t block_size)
{
    int num_slots = (int)slots.numel();
    if (num_slots == 0) return;
    auto KV_c = KV.contiguous();
    auto pos_c = positions.to(torch::kInt64).contiguous();
    auto sl_c = slots.to(torch::kInt64).contiguous();
    auto cs_c = cos_sin.to(torch::kFloat32).contiguous();
    auto cache_u8 = cache.view(torch::kUInt8);
    int64_t cache_stride = cache_u8.stride(0);
    auto stream = XV_CURRENT_STREAM();
    k_kv_rope_insert_v4_exact<<<num_slots, 256, 0, stream>>>(
        (const uint16_t*)KV_c.data_ptr<at::BFloat16>(),
        pos_c.data_ptr<int64_t>(), sl_c.data_ptr<int64_t>(), cs_c.data_ptr<float>(),
        cache_u8.data_ptr<uint8_t>(), num_slots, (int)compress_ratio,
        cs_c.stride(0), cache_stride, (int)block_size);
    XV_SYNC_CHECK();
}

torch::Tensor inv_rope_grouped_bf16_exact(
    torch::Tensor O, torch::Tensor positions, torch::Tensor cos_sin,
    int64_t live_heads, int64_t n_groups)
{
    auto O_c = O.contiguous();
    auto pos_c = positions.to(torch::kInt64).contiguous();
    auto cs_c = cos_sin.to(torch::kFloat32).contiguous();
    int M = (int)O_c.size(0), H_pad = (int)O_c.size(1);
    int H_live = (int)live_heads, G = (int)n_groups;
    auto out = torch::empty({G, M, (H_live / G) * 512}, O_c.options());
    if (M > 0) {
        auto stream = XV_CURRENT_STREAM();
        k_inv_rope_grouped_bf16_exact<<<dim3(M, H_live), 256, 0, stream>>>(
            (const uint16_t*)O_c.data_ptr<at::BFloat16>(),
            pos_c.data_ptr<int64_t>(), cs_c.data_ptr<float>(),
            (uint16_t*)out.data_ptr<at::BFloat16>(),
            M, H_live, H_pad, G, cs_c.stride(0));
        XV_SYNC_CHECK();
    }
    return out;
}

void compressor_pool_norm_exact(
    torch::Tensor kv_score, torch::Tensor positions,
    c10::optional<torch::Tensor> state_cache_opt,
    torch::Tensor slot_mapping,
    c10::optional<torch::Tensor> query_start_loc_opt,
    c10::optional<torch::Tensor> token_to_req_opt,
    torch::Tensor norm_w, double eps, int64_t compress_ratio,
    torch::Tensor latent_out)
{
    int num_tokens = (int)slot_mapping.numel();
    if (num_tokens == 0) return;
    auto raw_c = kv_score.to(torch::kFloat32);
    auto pos_c = positions.to(torch::kInt64).contiguous();
    auto sl_c = slot_mapping.to(torch::kInt64).contiguous();
    auto nw_c = norm_w.contiguous();
    float* st_ptr = nullptr;
    int64_t st_stride = 1, st_row_stride = 1;
    int st_cap = 1, num_reqs = 0;
    torch::Tensor qsl_c, t2r_c;
    const int32_t* qsl_ptr = nullptr;
    const int32_t* t2r_ptr = nullptr;
    if (compress_ratio == 2) {
        auto sc = state_cache_opt.value();
        st_ptr = sc.data_ptr<float>();
        st_stride = sc.stride(0);
        st_row_stride = sc.stride(1);
        st_cap = (int)sc.size(1);
        qsl_c = query_start_loc_opt.value().to(torch::kInt32).contiguous();
        t2r_c = token_to_req_opt.value().to(torch::kInt32).contiguous();
        qsl_ptr = qsl_c.data_ptr<int32_t>();
        t2r_ptr = t2r_c.data_ptr<int32_t>();
        num_reqs = (int)qsl_c.numel() - 1;
    }
    int grid = num_reqs + (num_tokens + (int)compress_ratio - 1) / (int)compress_ratio;
    auto stream = XV_CURRENT_STREAM();
    k_compressor_pool_norm_exact<<<grid, 256, 0, stream>>>(
        raw_c.data_ptr<float>(), pos_c.data_ptr<int64_t>(),
        st_ptr, sl_c.data_ptr<int64_t>(), qsl_ptr, t2r_ptr,
        (const uint16_t*)nw_c.data_ptr<at::BFloat16>(),
        (uint16_t*)latent_out.data_ptr<at::BFloat16>(),
        num_tokens, num_reqs, (int)compress_ratio,
        raw_c.stride(0), st_stride, st_row_stride, st_cap, (float)eps);
    XV_SYNC_CHECK();
}

void indexer_k_norm_rope_store_exact(
    torch::Tensor k_pre, torch::Tensor positions, torch::Tensor cos_sin,
    torch::Tensor norm_w, double eps, torch::Tensor k_cache,
    torch::Tensor slots, int64_t compress_ratio, bool use_fp4)
{
    int num_slots = (int)slots.numel();
    if (num_slots == 0) return;
    auto kp_c = k_pre.contiguous();
    auto pos_c = positions.to(torch::kInt64).contiguous();
    auto cs_c = cos_sin.to(torch::kFloat32).contiguous();
    auto nw_c = norm_w.contiguous();
    auto sl_c = slots.to(torch::kInt64).contiguous();
    auto kc_u8 = k_cache.view(torch::kUInt8);
    int bs = (int)kc_u8.size(1);
    int64_t stride = kc_u8.stride(0);
    auto stream = XV_CURRENT_STREAM();
    k_indexer_k_norm_rope_store_exact<<<num_slots, 128, 0, stream>>>(
        (const uint16_t*)kp_c.data_ptr<at::BFloat16>(),
        pos_c.data_ptr<int64_t>(), cs_c.data_ptr<float>(),
        (const uint16_t*)nw_c.data_ptr<at::BFloat16>(),
        kc_u8.data_ptr<uint8_t>(), sl_c.data_ptr<int64_t>(),
        num_slots, (int)compress_ratio, cs_c.stride(0), stride, bs, (float)eps, use_fp4);
    XV_SYNC_CHECK();
}

std::vector<torch::Tensor> indexer_q_rope_quant_exact(
    torch::Tensor q_bf16, torch::Tensor positions, torch::Tensor cos_sin,
    torch::Tensor w_in, double sm_scale, double head_scale)
{
    auto q_c = q_bf16.contiguous();
    auto pos_c = positions.to(torch::kInt64).contiguous();
    auto cs_c = cos_sin.to(torch::kFloat32).contiguous();
    auto w_c = w_in.contiguous();
    int M = (int)q_c.size(0);
    auto q_out = torch::empty({M, 32, 128}, q_c.options().dtype(torch::kUInt8));
    auto w_out = torch::empty({M, 32}, q_c.options().dtype(torch::kFloat32));
    if (M > 0) {
        const uint16_t* w_bf16 = (w_c.scalar_type() == torch::kBFloat16) ? (const uint16_t*)w_c.data_ptr<at::BFloat16>() : nullptr;
        const float* w_f32 = (w_c.scalar_type() == torch::kFloat32) ? w_c.data_ptr<float>() : nullptr;
        TORCH_CHECK(w_bf16 != nullptr || w_f32 != nullptr, "w_in must be bf16 or fp32");
        auto stream = XV_CURRENT_STREAM();
        k_indexer_q_rope_quant_exact<<<dim3(M, 32), 128, 0, stream>>>(
            (const uint16_t*)q_c.data_ptr<at::BFloat16>(),
            pos_c.data_ptr<int64_t>(), cs_c.data_ptr<float>(),
            w_bf16, w_f32, q_out.data_ptr<uint8_t>(), w_out.data_ptr<float>(),
            M, cs_c.stride(0), (float)sm_scale, (float)head_scale);
        XV_SYNC_CHECK();
    }
    return {q_out, w_out};
}

void indexer_score_topk_exact(
    torch::Tensor q_fp8, torch::Tensor w_f32,
    torch::Tensor k_cache, torch::Tensor block_table,
    torch::Tensor token_to_req, torch::Tensor positions,
    torch::Tensor topk_out, int64_t max_keys, int64_t topk,
    int64_t compress_ratio, bool use_fp4)
{
    int M = (int)q_fp8.size(0);
    if (M == 0) return;
    auto q_c = q_fp8.contiguous().view(torch::kUInt8);
    auto w_c = w_f32.to(torch::kFloat32).contiguous();
    auto bt_c = block_table.to(torch::kInt32).contiguous();
    auto t2r_c = token_to_req.to(torch::kInt32).contiguous();
    auto pos_c = positions.to(torch::kInt64).contiguous();
    auto kc_u8 = k_cache.view(torch::kUInt8);
    int max_blks = (int)bt_c.size(1);
    int bs = (int)kc_u8.size(1);
    int64_t stride = kc_u8.stride(0);
    int topk_stride = (int)topk_out.stride(0);

    auto stream = XV_CURRENT_STREAM();
    if (max_keys > topk) {
        auto scores = torch::empty({M, max_keys}, q_c.options().dtype(torch::kInt32)); // bitcast uint32
        launch_indexer_score_mma(
            q_c.data_ptr<uint8_t>(), w_c.data_ptr<float>(),
            kc_u8.data_ptr<uint8_t>(), bt_c.data_ptr<int32_t>(),
            t2r_c.data_ptr<int32_t>(), pos_c.data_ptr<int64_t>(),
            (uint32_t*)scores.data_ptr<int32_t>(),
            M, (int)max_keys, (int)topk, (int)compress_ratio,
            max_blks, stride, bs, use_fp4, stream);
        k_indexer_radix_topk_exact<<<M, 256, 0, stream>>>(
            (const uint32_t*)scores.data_ptr<int32_t>(),
            pos_c.data_ptr<int64_t>(), topk_out.data_ptr<int32_t>(),
            M, (int)max_keys, (int)topk, topk_stride, (int)compress_ratio);
    } else {
        // Every token has num_keys <= topk: still run radix kernel's fast path (0 score buffer!)
        k_indexer_radix_topk_exact<<<M, 256, 0, stream>>>(
            nullptr, pos_c.data_ptr<int64_t>(), topk_out.data_ptr<int32_t>(),
            M, (int)max_keys, (int)topk, topk_stride, (int)compress_ratio);
    }
    XV_SYNC_CHECK();
}

void sparse_mla_swa_v4_exact(
    torch::Tensor Q,
    c10::optional<torch::Tensor> comp_cache_opt,
    c10::optional<torch::Tensor> comp_bt_opt,
    c10::optional<torch::Tensor> topk_idx_opt,
    torch::Tensor swa_cache, torch::Tensor swa_bt,
    torch::Tensor token_to_req, torch::Tensor positions,
    c10::optional<torch::Tensor> replay_start_opt,
    c10::optional<torch::Tensor> is_valid_opt,
    c10::optional<torch::Tensor> attn_sink_opt,
    torch::Tensor out_bf16,
    int64_t live_heads, int64_t topk, int64_t compress_ratio, int64_t window_size,
    double sm_scale)
{
    int M = (int)Q.size(0);
    if (M == 0) return;
    int H_pad = (int)Q.size(1);
    int H_live = (int)live_heads;
    TORCH_CHECK(H_live % 8 == 0, "live_heads must be multiple of 8");

    auto Q_c = Q.contiguous();
    auto swa_u8 = swa_cache.view(torch::kUInt8);
    auto swa_bt_c = swa_bt.to(torch::kInt32).contiguous();
    auto t2r_c = token_to_req.to(torch::kInt32).contiguous();
    auto pos_c = positions.to(torch::kInt64).contiguous();

    torch::Tensor cc_u8, cbt_c, ti_c, rs_c, iv_c, snk_c;
    const uint8_t* cc_ptr = nullptr;
    const int32_t* cbt_ptr = nullptr;
    const int32_t* ti_ptr = nullptr;
    int comp_max_blks = 0, comp_bs = 1, ti_stride = 0;
    int64_t comp_stride = 0;
    if (compress_ratio > 0 && comp_cache_opt.has_value() && comp_cache_opt.value().defined()) {
        cc_u8 = comp_cache_opt.value().view(torch::kUInt8);
        cbt_c = comp_bt_opt.value().to(torch::kInt32).contiguous();
        ti_c = topk_idx_opt.value().to(torch::kInt32).contiguous();
        cc_ptr = cc_u8.data_ptr<uint8_t>();
        cbt_ptr = cbt_c.data_ptr<int32_t>();
        ti_ptr = ti_c.data_ptr<int32_t>();
        comp_max_blks = (int)cbt_c.size(1);
        comp_bs = (int)cc_u8.size(1);
        comp_stride = cc_u8.stride(0);
        ti_stride = (int)ti_c.stride(0);
    }
    const int32_t* rs_ptr = nullptr;
    if (replay_start_opt.has_value() && replay_start_opt.value().defined()) {
        rs_c = replay_start_opt.value().to(torch::kInt32).contiguous();
        rs_ptr = rs_c.data_ptr<int32_t>();
    }
    const uint8_t* iv_ptr = nullptr;
    if (is_valid_opt.has_value() && is_valid_opt.value().defined()) {
        iv_c = is_valid_opt.value().to(torch::kUInt8).contiguous();
        iv_ptr = iv_c.data_ptr<uint8_t>();
    }
    const float* snk_ptr = nullptr;
    if (attn_sink_opt.has_value() && attn_sink_opt.value().defined()) {
        snk_c = attn_sink_opt.value().to(torch::kFloat32).contiguous();
        snk_ptr = snk_c.data_ptr<float>();
    }

    float scale_log2e = (float)((double)sm_scale * 1.4426950408889634074);
    int swa_max_blks = (int)swa_bt_c.size(1);
    int swa_bs = (int)swa_u8.size(1);
    int64_t swa_stride = swa_u8.stride(0);
    auto stream = XV_CURRENT_STREAM();

    if (compress_ratio == 0) {
        launch_sparse_mla_swa_v4_mma(
            (const uint16_t*)Q_c.data_ptr<at::BFloat16>(),
            nullptr, nullptr, nullptr,
            swa_u8.data_ptr<uint8_t>(), swa_bt_c.data_ptr<int32_t>(),
            t2r_c.data_ptr<int32_t>(), pos_c.data_ptr<int64_t>(),
            rs_ptr, iv_ptr, snk_ptr,
            nullptr, nullptr, nullptr,
            (uint16_t*)out_bf16.data_ptr<at::BFloat16>(),
            M, H_live, H_pad, 0, 0, 0, (int)window_size,
            0, 0, 1, swa_max_blks, swa_stride, swa_bs, scale_log2e, false, stream);
    } else {
        constexpr int SP = 8;
        const int M_chunk = (M <= 256) ? M : 256;
        auto po = torch::empty({M_chunk, SP, H_live, 512}, Q_c.options().dtype(torch::kFloat32));
        auto pm = torch::empty({M_chunk, SP, H_live}, Q_c.options().dtype(torch::kFloat32));
        auto pl = torch::empty({M_chunk, SP, H_live}, Q_c.options().dtype(torch::kFloat32));
        const uint16_t* Q_base = (const uint16_t*)Q_c.data_ptr<at::BFloat16>();
        uint16_t* O_base = (uint16_t*)out_bf16.data_ptr<at::BFloat16>();
        for (int m0 = 0; m0 < M; m0 += M_chunk) {
            int mc = ((M - m0) < M_chunk) ? (M - m0) : M_chunk;
            launch_sparse_mla_swa_v4_mma(
                Q_base + (size_t)m0 * H_pad * 512,
                cc_ptr, cbt_ptr, ti_ptr ? (ti_ptr + (size_t)m0 * ti_stride) : nullptr,
                swa_u8.data_ptr<uint8_t>(), swa_bt_c.data_ptr<int32_t>(),
                t2r_c.data_ptr<int32_t>() + m0, pos_c.data_ptr<int64_t>() + m0,
                rs_ptr, iv_ptr ? (iv_ptr + m0) : nullptr, snk_ptr,
                po.data_ptr<float>(), pm.data_ptr<float>(), pl.data_ptr<float>(),
                nullptr,
                mc, H_live, H_pad, (int)topk, ti_stride, (int)compress_ratio, (int)window_size,
                comp_max_blks, comp_stride, comp_bs, swa_max_blks, swa_stride, swa_bs, scale_log2e, true, stream);
            k_sparse_mla_combine_exact_v2<SP><<<dim3(mc, (H_live + 7) / 8, 1), 256, 0, stream>>>(
                po.data_ptr<float>(), pm.data_ptr<float>(), pl.data_ptr<float>(),
                iv_ptr ? (iv_ptr + m0) : nullptr, snk_ptr,
                O_base + (size_t)m0 * H_pad * 512,
                mc, H_live, H_pad);
        }
    }
    XV_SYNC_CHECK();
}

// ----------------------------------------------------------------------------
// 10. Exact Log-Softmax + Top-K & Exact RL STE Weight Requantizers
// ----------------------------------------------------------------------------
std::vector<torch::Tensor> log_softmax_topk_exact(
    torch::Tensor logits, int64_t topk, bool return_full_logprobs)
{
    auto lg_c = logits.to(torch::kFloat32).contiguous();
    int M = (int)lg_c.size(0), V = (int)lg_c.size(1);
    TORCH_CHECK(topk >= 0 && topk <= 32, "topk must be in [0, 32]");
    auto vals = torch::empty({M, topk}, lg_c.options().dtype(torch::kFloat32));
    auto ids = torch::empty({M, topk}, lg_c.options().dtype(torch::kInt32));
    auto full_lp = return_full_logprobs
        ? torch::empty({M, V}, lg_c.options().dtype(torch::kFloat32))
        : torch::empty({0}, lg_c.options().dtype(torch::kFloat32));
    if (M > 0 && V > 0) {
        auto stream = XV_CURRENT_STREAM();
        k_log_softmax_topk_exact<<<M, 256, 0, stream>>>(
            lg_c.data_ptr<float>(),
            return_full_logprobs ? full_lp.data_ptr<float>() : nullptr,
            (topk > 0) ? vals.data_ptr<float>() : nullptr,
            (topk > 0) ? ids.data_ptr<int32_t>() : nullptr,
            M, V, (int)topk);
        XV_SYNC_CHECK();
    }
    return {vals, ids, full_lp};
}

std::vector<torch::Tensor> mxfp4_requantize_exact(torch::Tensor W_f32) {
    auto W_c = W_f32.to(torch::kFloat32).contiguous();
    int K = (int)W_c.size(-1);
    TORCH_CHECK(K % 32 == 0);
    auto shape_w = W_c.sizes().vec();
    auto shape_s = shape_w;
    shape_w.back() = K / 2;
    shape_s.back() = K / 32;
    int rows = (int)(W_c.numel() / K);
    auto W_p = torch::empty(shape_w, W_c.options().dtype(torch::kUInt8));
    auto S = torch::empty(shape_s, W_c.options().dtype(torch::kUInt8));
    if (rows > 0 && K > 0) {
        auto stream = XV_CURRENT_STREAM();
        int64_t total_blks = (int64_t)rows * (K >> 5);
        k_mxfp4_requantize_exact<<<(unsigned int)((total_blks + 7) / 8), 256, 0, stream>>>(
            W_c.data_ptr<float>(), W_p.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(), rows, K);
        XV_SYNC_CHECK();
    }
    return {W_p, S};
}

std::vector<torch::Tensor> mxfp8_weight_requantize_32x32_exact(torch::Tensor W_f32) {
    auto W_c = W_f32.to(torch::kFloat32).contiguous();
    TORCH_CHECK(W_c.dim() == 2);
    int N = (int)W_c.size(0), K = (int)W_c.size(1);
    TORCH_CHECK(N % 32 == 0 && K % 32 == 0);
    auto W_q = torch::empty({N, K}, W_c.options().dtype(torch::kUInt8));
    auto S = torch::empty({N / 32, K / 32}, W_c.options().dtype(torch::kUInt8));
    if (N > 0 && K > 0) {
        auto stream = XV_CURRENT_STREAM();
        k_mxfp8_weight_requantize_32x32_exact<<<dim3(N / 32, K / 32), 256, 0, stream>>>(
            W_c.data_ptr<float>(), W_q.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(), N, K);
        XV_SYNC_CHECK();
    }
    return {W_q, S};
}

torch::Tensor bf16_add_exact(torch::Tensor A, torch::Tensor B) {
    auto Ac = A.contiguous(), Bc = B.contiguous();
    auto out = torch::empty_like(Ac);
    size_t N = (size_t)Ac.numel();
    if (N > 0) {
        auto stream = XV_CURRENT_STREAM();
        k_bf16_add_exact<<<(unsigned int)((N + 255) / 256), 256, 0, stream>>>(
            (const uint16_t*)Ac.data_ptr<at::BFloat16>(),
            (const uint16_t*)Bc.data_ptr<at::BFloat16>(),
            (uint16_t*)out.data_ptr<at::BFloat16>(), N);
        XV_SYNC_CHECK();
    }
    return out;
}

torch::Tensor dequant_mxfp8_bf16_exact(torch::Tensor Q, torch::Tensor S) {
    auto Qc = Q.contiguous().view(torch::kUInt8);
    auto Sc = S.contiguous().view(torch::kUInt8);
    auto out = torch::empty(Qc.sizes(), Qc.options().dtype(torch::kBFloat16));
    size_t N = (size_t)Qc.numel();
    if (N > 0) {
        auto stream = XV_CURRENT_STREAM();
        k_dequant_mxfp8_bf16_exact<<<(unsigned int)((N + 255) / 256), 256, 0, stream>>>(
            Qc.data_ptr<uint8_t>(), Sc.data_ptr<uint8_t>(),
            (uint16_t*)out.data_ptr<at::BFloat16>(), N);
        XV_SYNC_CHECK();
    }
    return out;
}

// ----------------------------------------------------------------------------
// 11. V2.5 Raw-E4M3 Dense, Batched G=8 wo_a, Worklist MoE & Fused EP Pack/Finalize
// ----------------------------------------------------------------------------
std::vector<torch::Tensor> mxfp8_quantize_raw_v2(torch::Tensor X_bf16) {
    auto X_c = X_bf16.is_contiguous() ? X_bf16 : X_bf16.contiguous();
    int K = (int)X_c.size(-1);
    TORCH_CHECK(K % 32 == 0, "K must be mult of 32");
    auto q_sizes = X_c.sizes().vec();
    auto s_sizes = q_sizes;
    s_sizes.back() = K / 32;
    auto Q = torch::empty(q_sizes, X_c.options().dtype(torch::kUInt8));
    auto S = torch::empty(s_sizes, X_c.options().dtype(torch::kUInt8));
    size_t total_blks = (size_t)X_c.numel() >> 5;
    if (total_blks > 0) {
        auto stream = XV_CURRENT_STREAM();
        k_mxfp8_quantize_raw_v2<<<(unsigned int)((total_blks + 7) / 8), 256, 0, stream>>>(
            (const uint16_t*)X_c.data_ptr<at::BFloat16>(),
            Q.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(), total_blks);
        XV_SYNC_CHECK();
    }
    return {Q, S};
}

torch::Tensor mxfp8_linear_raw_v2(
    torch::Tensor A_u8, torch::Tensor As_u8,
    torch::Tensor W_u8, torch::Tensor Ws_u8,
    int64_t w_scale_rows)
{
    TORCH_CHECK(A_u8.is_cuda() && W_u8.is_cuda() && A_u8.dim() == 2 && W_u8.dim() == 2);
    int M = (int)A_u8.size(0), K = (int)A_u8.size(1), N = (int)W_u8.size(0);
    TORCH_CHECK(K == (int)W_u8.size(1) && K % 32 == 0);
    auto out = torch::empty({M, N}, A_u8.options().dtype(torch::kBFloat16));
    if (M == 0 || N == 0 || K == 0) return out;

    auto A_c  = A_u8.is_contiguous()  ? A_u8.view(torch::kUInt8)  : A_u8.contiguous().view(torch::kUInt8);
    auto As_c = As_u8.is_contiguous() ? As_u8.view(torch::kUInt8) : As_u8.contiguous().view(torch::kUInt8);
    auto W_c  = W_u8.is_contiguous()  ? W_u8.view(torch::kUInt8)  : W_u8.contiguous().view(torch::kUInt8);
    auto Ws_c = Ws_u8.is_contiguous() ? Ws_u8.view(torch::kUInt8) : Ws_u8.contiguous().view(torch::kUInt8);
    if ((((uintptr_t)A_c.data_ptr<uint8_t>()) & 15u) != 0u) A_c = A_c.clone();
    if ((((uintptr_t)W_c.data_ptr<uint8_t>()) & 15u) != 0u) W_c = W_c.clone();

    int S = canonical_split_k(N, K);
    torch::Tensor ws;
    float* ws_ptr = nullptr;
    if (M <= 64 && S > 1) {
        ws = torch::empty({(int64_t)S * M * N}, A_u8.options().dtype(torch::kFloat32));
        ws_ptr = ws.data_ptr<float>();
    }
    auto stream = XV_CURRENT_STREAM();
    launch_dense_raw_e4m3_v4(
        A_c.data_ptr<uint8_t>(), As_c.data_ptr<uint8_t>(),
        W_c.data_ptr<uint8_t>(), Ws_c.data_ptr<uint8_t>(),
        (uint16_t*)out.data_ptr<at::BFloat16>(), ws_ptr,
        1, M, N, K, (int)w_scale_rows, stream);
    XV_SYNC_CHECK();
    return out;
}

torch::Tensor mxfp8_linear_bf16_raw_v2(
    torch::Tensor X_bf16,
    torch::Tensor W_u8, torch::Tensor Ws_u8,
    int64_t w_scale_rows)
{
    TORCH_CHECK(X_bf16.is_cuda() && X_bf16.dim() == 2 && X_bf16.scalar_type() == torch::kBFloat16);
    int M = (int)X_bf16.size(0), K = (int)X_bf16.size(1), N = (int)W_u8.size(0);
    TORCH_CHECK(K == (int)W_u8.size(1) && K % 32 == 0);
    auto out = torch::empty({M, N}, X_bf16.options());
    if (M == 0 || N == 0 || K == 0) return out;

    auto X_c  = X_bf16.is_contiguous() ? X_bf16 : X_bf16.contiguous();
    auto W_c  = W_u8.is_contiguous()   ? W_u8.view(torch::kUInt8)  : W_u8.contiguous().view(torch::kUInt8);
    auto Ws_c = Ws_u8.is_contiguous()  ? Ws_u8.view(torch::kUInt8) : Ws_u8.contiguous().view(torch::kUInt8);
    if ((((uintptr_t)W_c.data_ptr<uint8_t>()) & 15u) != 0u) W_c = W_c.clone();

    int nb = K >> 5;
    auto A_u8 = torch::empty({M, K}, X_c.options().dtype(torch::kUInt8));
    auto As   = torch::empty({M, nb}, X_c.options().dtype(torch::kUInt8));
    auto stream = XV_CURRENT_STREAM();
    size_t total_blks = (size_t)M * nb;
    k_mxfp8_quantize_raw_v2<<<(unsigned int)((total_blks + 7) / 8), 256, 0, stream>>>(
        (const uint16_t*)X_c.data_ptr<at::BFloat16>(),
        A_u8.data_ptr<uint8_t>(), As.data_ptr<uint8_t>(), total_blks);

    int S = canonical_split_k(N, K);
    torch::Tensor ws;
    float* ws_ptr = nullptr;
    if (M <= 64 && S > 1) {
        ws = torch::empty({(int64_t)S * M * N}, X_c.options().dtype(torch::kFloat32));
        ws_ptr = ws.data_ptr<float>();
    }
    launch_dense_raw_e4m3_v4(
        A_u8.data_ptr<uint8_t>(), As.data_ptr<uint8_t>(),
        W_c.data_ptr<uint8_t>(), Ws_c.data_ptr<uint8_t>(),
        (uint16_t*)out.data_ptr<at::BFloat16>(), ws_ptr,
        1, M, N, K, (int)w_scale_rows, stream);
    XV_SYNC_CHECK();
    return out;
}

torch::Tensor mxfp8_linear_bf16_grouped_raw_v2(
    torch::Tensor X_g_bf16,
    torch::Tensor W_g_u8, torch::Tensor Ws_g_u8,
    int64_t w_scale_rows)
{
    TORCH_CHECK(X_g_bf16.is_cuda() && X_g_bf16.dim() == 3 && W_g_u8.dim() == 3);
    int G = (int)X_g_bf16.size(0), M = (int)X_g_bf16.size(1), K = (int)X_g_bf16.size(2);
    int gN = (int)W_g_u8.size(1);
    TORCH_CHECK((int)W_g_u8.size(0) == G && (int)W_g_u8.size(2) == K && K % 32 == 0);
    auto out = torch::empty({M, G * gN}, X_g_bf16.options());
    if (G == 0 || M == 0 || gN == 0 || K == 0) return out;

    auto X_c  = X_g_bf16.is_contiguous() ? X_g_bf16 : X_g_bf16.contiguous();
    auto W_c  = W_g_u8.is_contiguous()   ? W_g_u8.view(torch::kUInt8)  : W_g_u8.contiguous().view(torch::kUInt8);
    auto Ws_c = Ws_g_u8.is_contiguous()  ? Ws_g_u8.view(torch::kUInt8) : Ws_g_u8.contiguous().view(torch::kUInt8);
    if ((((uintptr_t)W_c.data_ptr<uint8_t>()) & 15u) != 0u) W_c = W_c.clone();

    int nb = K >> 5;
    auto A_u8 = torch::empty({G, M, K}, X_c.options().dtype(torch::kUInt8));
    auto As   = torch::empty({G, M, nb}, X_c.options().dtype(torch::kUInt8));
    auto stream = XV_CURRENT_STREAM();
    size_t total_blks = (size_t)G * M * nb;
    k_mxfp8_quantize_raw_v2<<<(unsigned int)((total_blks + 7) / 8), 256, 0, stream>>>(
        (const uint16_t*)X_c.data_ptr<at::BFloat16>(),
        A_u8.data_ptr<uint8_t>(), As.data_ptr<uint8_t>(), total_blks);

    int S = canonical_split_k(gN, K);
    torch::Tensor ws;
    float* ws_ptr = nullptr;
    if (M <= 64 && S > 1) {
        ws = torch::empty({(int64_t)G * S * M * gN}, X_c.options().dtype(torch::kFloat32));
        ws_ptr = ws.data_ptr<float>();
    }
    launch_dense_raw_e4m3_v4(
        A_u8.data_ptr<uint8_t>(), As.data_ptr<uint8_t>(),
        W_c.data_ptr<uint8_t>(), Ws_c.data_ptr<uint8_t>(),
        (uint16_t*)out.data_ptr<at::BFloat16>(), ws_ptr,
        G, M, gN, K, (int)w_scale_rows, stream);
    XV_SYNC_CHECK();
    return out;
}

std::vector<torch::Tensor> moe_gather_mxfp8_raw_v2(
    torch::Tensor X_bf16, torch::Tensor sorted_slots, torch::Tensor offsets, int64_t topk)
{
    auto X_c = X_bf16.is_contiguous() ? X_bf16 : X_bf16.contiguous();
    auto ss_c = sorted_slots.to(torch::kInt32).contiguous();
    auto off_c = offsets.to(torch::kInt32).contiguous();
    int T_max = (int)ss_c.numel();
    int K = (int)X_c.size(1);
    int E_loc = (int)off_c.numel() - 1;
    int nb = K >> 5;
    auto A_u8 = torch::empty({T_max, K}, X_c.options().dtype(torch::kUInt8));
    auto As   = torch::empty({T_max, nb}, X_c.options().dtype(torch::kUInt8));
    if (T_max > 0 && K > 0) {
        auto stream = XV_CURRENT_STREAM();
        size_t total_blks = (size_t)T_max * nb;
        k_moe_gather_mxfp8_raw<<<(unsigned int)((total_blks + 7) / 8), 256, 0, stream>>>(
            (const uint16_t*)X_c.data_ptr<at::BFloat16>(),
            ss_c.data_ptr<int32_t>(), off_c.data_ptr<int32_t>(),
            A_u8.data_ptr<uint8_t>(), As.data_ptr<uint8_t>(),
            T_max, K, (int)topk, E_loc);
        XV_SYNC_CHECK();
    }
    return {A_u8, As};
}

std::vector<torch::Tensor> moe_silu_mul_clamped_mxfp8_raw_v2(
    torch::Tensor h13_bf16, c10::optional<torch::Tensor> offsets_opt, double limit)
{
    auto h_c = h13_bf16.is_contiguous() ? h13_bf16 : h13_bf16.contiguous();
    int T_max = (int)h_c.size(0);
    int D = (int)h_c.size(1) / 2;
    int nb = D >> 5;
    auto M_u8 = torch::empty({T_max, D}, h_c.options().dtype(torch::kUInt8));
    auto Ms   = torch::empty({T_max, nb}, h_c.options().dtype(torch::kUInt8));
    if (T_max > 0 && D > 0) {
        torch::Tensor off_c;
        const int32_t* off_ptr = nullptr;
        int E_loc = 0;
        if (offsets_opt.has_value() && offsets_opt.value().defined()) {
            off_c = offsets_opt.value().to(torch::kInt32).contiguous();
            off_ptr = off_c.data_ptr<int32_t>();
            E_loc = (int)off_c.numel() - 1;
        }
        auto stream = XV_CURRENT_STREAM();
        size_t total_blks = (size_t)T_max * nb;
        k_moe_silu_mul_clamped_mxfp8_raw<<<(unsigned int)((total_blks + 7) / 8), 256, 0, stream>>>(
            (const uint16_t*)h_c.data_ptr<at::BFloat16>(), off_ptr,
            M_u8.data_ptr<uint8_t>(), Ms.data_ptr<uint8_t>(),
            T_max, D, E_loc, (float)limit);
        XV_SYNC_CHECK();
    }
    return {M_u8, Ms};
}

torch::Tensor moe_mxfp4_grouped_mm_raw_v2(
    torch::Tensor A_u8, torch::Tensor As_u8,
    torch::Tensor W_mxfp4, torch::Tensor Ws_u8,
    torch::Tensor offsets,
    int64_t ep_size = 1, bool zero_unused = true)
{
    auto A_c = A_u8.is_contiguous() ? A_u8.view(torch::kUInt8) : A_u8.contiguous().view(torch::kUInt8);
    auto As_c = As_u8.is_contiguous() ? As_u8.view(torch::kUInt8) : As_u8.contiguous().view(torch::kUInt8);
    auto W_c = W_mxfp4.is_contiguous() ? W_mxfp4.view(torch::kUInt8) : W_mxfp4.contiguous().view(torch::kUInt8);
    auto Ws_c = Ws_u8.is_contiguous() ? Ws_u8.view(torch::kUInt8) : Ws_u8.contiguous().view(torch::kUInt8);
    if ((((uintptr_t)A_c.data_ptr<uint8_t>()) & 15u) != 0u) A_c = A_c.clone();
    if ((((uintptr_t)W_c.data_ptr<uint8_t>()) & 15u) != 0u) W_c = W_c.clone();
    auto off_c = offsets.to(torch::kInt32).contiguous();

    int T_max = (int)A_c.size(0);
    int K = (int)A_c.size(1);
    int E = (int)W_c.size(0);
    int N = (int)W_c.size(1);
    TORCH_CHECK(K % 32 == 0 && (int)W_c.size(2) == K / 2, "MoE shape mismatch");
    auto out = zero_unused
        ? torch::zeros({T_max, N}, A_c.options().dtype(torch::kBFloat16))
        : torch::empty({T_max, N}, A_c.options().dtype(torch::kBFloat16));
    if (T_max == 0 || N == 0 || K == 0 || E == 0) return out;

    int ep = (ep_size > 1) ? (int)ep_size : 1;
    int T_est = (T_max + ep - 1) / ep;
    int max_tiles = T_max / 8 + E;
    auto wl = torch::empty({max_tiles}, A_c.options().dtype(torch::kInt32));
    auto tc = torch::empty({1}, A_c.options().dtype(torch::kInt32));
    torch::Tensor dec_ws;
    uint8_t* dec_ws_ptr = nullptr;
#if !XV_IS_NV
    if (T_est <= 768) {
        int nb = K >> 5;
        size_t szA  = ((size_t)T_max * K + 255) & ~(size_t)255;
        size_t szSf = ((size_t)T_max * nb * sizeof(float) + 255) & ~(size_t)255;
        size_t szFl = ((size_t)T_max * nb + 255) & ~(size_t)255;
        dec_ws = torch::empty({(int64_t)(3 * szA + szSf + 2 * szFl)}, A_c.options().dtype(torch::kUInt8));
        dec_ws_ptr = dec_ws.data_ptr<uint8_t>();
    }
#endif
    auto stream = XV_CURRENT_STREAM();
    launch_moe_mxfp4_raw_v4(
        A_c.data_ptr<uint8_t>(), As_c.data_ptr<uint8_t>(),
        W_c.data_ptr<uint8_t>(), Ws_c.data_ptr<uint8_t>(),
        off_c.data_ptr<int32_t>(), wl.data_ptr<int32_t>(), tc.data_ptr<int32_t>(),
        dec_ws_ptr, (uint16_t*)out.data_ptr<at::BFloat16>(), E, T_max, T_est, N, K, stream);
    XV_SYNC_CHECK();
    return out;
}

torch::Tensor moe_ep_pack_send_bf16(
    torch::Tensor h2, torch::Tensor slot_to_sorted, int64_t ep_size, int64_t c_m, int64_t topk)
{
    auto h2_c = h2.is_contiguous() ? h2 : h2.contiguous();
    auto s2s_c = slot_to_sorted.to(torch::kInt32).contiguous();
    int H = (int)h2_c.size(1);
    int total_slots = (int)(ep_size * c_m * topk);
    TORCH_CHECK(H % 8 == 0 && (int)s2s_c.numel() == total_slots, "EP pack shape mismatch");
    auto send_buf = torch::empty({ep_size, c_m, topk, H}, h2_c.options());
    if (total_slots > 0 && H > 0) {
        size_t total = (size_t)total_slots * (H >> 3);
        auto stream = XV_CURRENT_STREAM();
        k_moe_ep_pack_send_bf16<<<(unsigned int)((total + 255) / 256), 256, 0, stream>>>(
            (const uint16_t*)h2_c.data_ptr<at::BFloat16>(),
            s2s_c.data_ptr<int32_t>(),
            (uint16_t*)send_buf.data_ptr<at::BFloat16>(),
            total_slots, H);
        XV_SYNC_CHECK();
    }
    return send_buf;
}

torch::Tensor moe_ep_finalize_bf16(
    torch::Tensor recv_buf, torch::Tensor topk_weights, torch::Tensor topk_ids, int64_t E_loc)
{
    auto rb_c = recv_buf.is_contiguous() ? recv_buf : recv_buf.contiguous();
    auto tw_c = topk_weights.to(torch::kFloat32).contiguous();
    auto ti_c = topk_ids.to(torch::kInt32).contiguous();
    int c_m = (int)ti_c.size(0);
    int topk = (int)ti_c.size(1);
    int H = (int)rb_c.size(-1);
    auto out = torch::empty({c_m, H}, rb_c.options().dtype(torch::kBFloat16));
    if (c_m > 0 && H > 0) {
        TORCH_CHECK(H % 8 == 0, "H must be multiple of 8");
        size_t total = (size_t)c_m * (H >> 3);
        auto stream = XV_CURRENT_STREAM();
        k_moe_ep_finalize_bf16<<<(unsigned int)((total + 255) / 256), 256, 0, stream>>>(
            (const uint16_t*)rb_c.data_ptr<at::BFloat16>(),
            tw_c.data_ptr<float>(), ti_c.data_ptr<int32_t>(),
            (uint16_t*)out.data_ptr<at::BFloat16>(),
            c_m, topk, (int)E_loc, H);
        XV_SYNC_CHECK();
    }
    return out;
}

} // namespace xvendor

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bf16_add_exact", &xvendor::bf16_add_exact);
    m.def("dequant_mxfp8_bf16_exact", &xvendor::dequant_mxfp8_bf16_exact);
    m.def("encode_e4m3_774_csr", &xvendor::encode_e4m3_774_csr);
    m.def("mxfp8_linear_774", &xvendor::mxfp8_linear_774);
    m.def("mxfp8_linear_bf16_774", &xvendor::mxfp8_linear_bf16_774);
    m.def("mxfp8_quantize_exact", &xvendor::mxfp8_quantize_exact);
    m.def("mxfp8_quantize_raw_v2", &xvendor::mxfp8_quantize_raw_v2);
    m.def("mxfp8_linear_raw_v2", &xvendor::mxfp8_linear_raw_v2);
    m.def("mxfp8_linear_bf16_raw_v2", &xvendor::mxfp8_linear_bf16_raw_v2);
    m.def("mxfp8_linear_bf16_grouped_raw_v2", &xvendor::mxfp8_linear_bf16_grouped_raw_v2);
    m.def("rmsnorm_exact", &xvendor::rmsnorm_exact);
    m.def("mhc_pre_delayed_exact", &xvendor::mhc_pre_delayed_exact);
    m.def("mhc_post_exact", &xvendor::mhc_post_exact);
    m.def("hc_collapse_exact", &xvendor::hc_collapse_exact);
    m.def("engram_post_wkv_exact", &xvendor::engram_post_wkv_exact);
    m.def("silu_mul_clamped_exact", &xvendor::silu_mul_clamped_exact);
    m.def("bf16_linear_exact", &xvendor::bf16_linear_exact);
    m.def("moe_route_sqrtsoftplus_topk", &xvendor::moe_route_sqrtsoftplus_topk);
    m.def("moe_build_schedule", &xvendor::moe_build_schedule);
    m.def("moe_gather_mxfp8_774", &xvendor::moe_gather_mxfp8_774);
    m.def("moe_mxfp4_grouped_mm_774", &xvendor::moe_mxfp4_grouped_mm_774);
    m.def("moe_silu_mul_clamped_mxfp8_774", &xvendor::moe_silu_mul_clamped_mxfp8_774);
    m.def("moe_gather_mxfp8_raw_v2", &xvendor::moe_gather_mxfp8_raw_v2);
    m.def("moe_silu_mul_clamped_mxfp8_raw_v2", &xvendor::moe_silu_mul_clamped_mxfp8_raw_v2);
    m.def("moe_mxfp4_grouped_mm_raw_v2", &xvendor::moe_mxfp4_grouped_mm_raw_v2, py::arg("A_u8"), py::arg("As_u8"), py::arg("W_mxfp4"), py::arg("Ws_u8"), py::arg("offsets"), py::arg("ep_size") = 1, py::arg("zero_unused") = true);
    m.def("moe_ep_pack_send_bf16", &xvendor::moe_ep_pack_send_bf16);
    m.def("moe_ep_finalize_bf16", &xvendor::moe_ep_finalize_bf16);
    m.def("moe_finalize_bf16", &xvendor::moe_finalize_bf16);
    m.def("q_rope_pad_exact", &xvendor::q_rope_pad_exact);
    m.def("kv_rope_insert_v4_exact", &xvendor::kv_rope_insert_v4_exact);
    m.def("inv_rope_grouped_bf16_exact", &xvendor::inv_rope_grouped_bf16_exact);
    m.def("compressor_pool_norm_exact", &xvendor::compressor_pool_norm_exact);
    m.def("indexer_k_norm_rope_store_exact", &xvendor::indexer_k_norm_rope_store_exact);
    m.def("indexer_q_rope_quant_exact", &xvendor::indexer_q_rope_quant_exact);
    m.def("indexer_score_topk_exact", &xvendor::indexer_score_topk_exact);
    m.def("sparse_mla_swa_v4_exact", &xvendor::sparse_mla_swa_v4_exact);
    m.def("log_softmax_topk_exact", &xvendor::log_softmax_topk_exact);
    m.def("mxfp4_requantize_exact", &xvendor::mxfp4_requantize_exact);
    m.def("mxfp8_weight_requantize_32x32_exact", &xvendor::mxfp8_weight_requantize_32x32_exact);
}
