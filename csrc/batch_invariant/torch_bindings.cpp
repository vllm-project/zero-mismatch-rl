// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <torch/extension.h>

#include <optional>

namespace vllm::batch_invariant {
void top_k_per_row_prefill(const torch::Tensor& logits,
                           const torch::Tensor& row_starts,
                           const torch::Tensor& row_ends,
                           torch::Tensor& indices, int64_t num_rows,
                           int64_t stride0, int64_t stride1, int64_t top_k);
void top_k_per_row_prefill_index_order(const torch::Tensor& logits,
                                       const torch::Tensor& row_starts,
                                       const torch::Tensor& row_ends,
                                       torch::Tensor& indices, int64_t num_rows,
                                       int64_t stride0, int64_t stride1,
                                       int64_t top_k);
void top_k_per_row_prefill_reference(const torch::Tensor& logits,
                                     const torch::Tensor& row_starts,
                                     const torch::Tensor& row_ends,
                                     torch::Tensor& indices, int64_t num_rows,
                                     int64_t stride0, int64_t stride1,
                                     int64_t top_k);
void silu_mul_bf16(const torch::Tensor& input, torch::Tensor& output,
                   std::optional<double> clamp_limit);
void hc_collapse(const torch::Tensor& hidden, const torch::Tensor& pre,
                 torch::Tensor& output);
void sparse_metadata(const torch::Tensor& mask,
                     const std::optional<torch::Tensor>& main,
                     int64_t main_size, int64_t window, torch::Tensor& output,
                     torch::Tensor& lengths);
void combine_swa_first_indices(const torch::Tensor& topk,
                               const torch::Tensor& query_start_loc,
                               const torch::Tensor& seq_lens,
                               const torch::Tensor& gather_lens, int64_t window,
                               int64_t compress_ratio, int64_t top_k, int64_t m,
                               int64_t n, torch::Tensor& output,
                               torch::Tensor& lengths);
void topk_lens_by_position(const torch::Tensor& token_to_req,
                           const torch::Tensor& is_valid,
                           const torch::Tensor& query_start_loc,
                           const torch::Tensor& seq_lens,
                           int64_t compress_ratio, int64_t top_k,
                           torch::Tensor& lengths);
void gather_replay_batch(
    const torch::Tensor& query_start_loc, const torch::Tensor& dropped_before,
    const torch::Tensor& seq_lens, const torch::Tensor& replay_start,
    const torch::Tensor& positions, const torch::Tensor& slot_mappings,
    int64_t num_reqs, int64_t kept_rows,
    const std::optional<torch::Tensor>& prev_dropped_before,
    torch::Tensor& rows, torch::Tensor& kept_query_start_loc,
    torch::Tensor& kept_positions, torch::Tensor& kept_slot_mappings,
    torch::Tensor& kept_kv_start, const std::optional<torch::Tensor>& select);

void cast_indexer_logits(const torch::Tensor& input,
                         const torch::Tensor& row_ends, torch::Tensor& output);
void dequant_gather_nvfp4(const torch::Tensor& cache,
                          const torch::Tensor& seq_lens,
                          const std::optional<torch::Tensor>& gather_lens,
                          const torch::Tensor& block_table, int64_t block_size,
                          int64_t offset, torch::Tensor& output);
void sparse_decode_gather(
    const torch::Tensor& topk, const torch::Tensor& token_to_req,
    const torch::Tensor& is_valid, const torch::Tensor& query_start_loc,
    const torch::Tensor& seq_lens, const torch::Tensor& replay_start,
    const std::optional<torch::Tensor>& compressed_cache,
    const std::optional<torch::Tensor>& compressed_table,
    int64_t compressed_block_size, const torch::Tensor& swa_cache,
    const torch::Tensor& swa_table, int64_t swa_block_size,
    int64_t token_offset, int64_t num_tokens, int64_t window,
    int64_t compress_ratio, int64_t top_k, torch::Tensor& kv,
    torch::Tensor& indices, torch::Tensor& lens);

void expert_permute(const torch::Tensor& a, const torch::Tensor& scale,
                    const torch::Tensor& routes,
                    const std::optional<torch::Tensor>& expert_map,
                    torch::Tensor& output, torch::Tensor& output_scale,
                    torch::Tensor& layout, torch::Tensor& inverse,
                    torch::Tensor& counts, torch::Tensor& starts,
                    int64_t alignment);
void gather_expert_slots(const torch::Tensor& values,
                         const torch::Tensor& routes,
                         const torch::Tensor& inverse,
                         const torch::Tensor& expert_map, torch::Tensor& slots);
void ordered_topk_combine(const torch::Tensor& slots,
                          const torch::Tensor& weights,
                          const std::optional<torch::Tensor>& routes,
                          int64_t experts, torch::Tensor& output);

void block32_scaled_mm(const torch::Tensor& a, const torch::Tensor& a_scale,
                       const torch::Tensor& weight,
                       const torch::Tensor& weight_scale, torch::Tensor& output,
                       bool grouped, int64_t weight_scale_group_rows);
void block32_scaled_mm_variant(const torch::Tensor& a,
                               const torch::Tensor& a_scale,
                               const torch::Tensor& weight,
                               const torch::Tensor& weight_scale,
                               torch::Tensor& output, bool grouped,
                               int64_t weight_scale_group_rows,
                               int64_t variant);

void fused_silu_mul_per_token_group_quant(
    torch::Tensor input, torch::Tensor output_q, torch::Tensor output_s,
    int64_t group_size, double eps, double min_8bit, double max_8bit,
    double clamp_limit, bool round_scale, bool scale_ue8m0,
    bool fuse_silu_and_mul, const std::optional<torch::Tensor>& masked_m);

void sparse_mla_fwd_xarch(const torch::Tensor& q, const torch::Tensor& kv,
                          const torch::Tensor& indices,
                          const std::optional<torch::Tensor>& topk_length,
                          const std::optional<torch::Tensor>& attn_sink,
                          double sm_scale, torch::Tensor& out);
void fp8_mqa_logits_xarch(const torch::Tensor& q, const torch::Tensor& k,
                          const torch::Tensor& k_scale,
                          const torch::Tensor& weights,
                          const torch::Tensor& cu_seqlen_ks,
                          const torch::Tensor& cu_seqlen_ke,
                          torch::Tensor& out);
void fp8_paged_mqa_logits_xarch(const torch::Tensor& q,
                                const torch::Tensor& kv_cache,
                                const torch::Tensor& weights,
                                const torch::Tensor& context_lens,
                                const torch::Tensor& block_tables,
                                const std::optional<torch::Tensor>& indices,
                                int64_t next_n, torch::Tensor& out);
void engram_post_wkv_xarch(const torch::Tensor& hidden_states,
                           const torch::Tensor& kv,
                           const torch::Tensor& q_weight,
                           const torch::Tensor& k_weight,
                           const std::optional<torch::Tensor>& token_mask,
                           int64_t num_kv_tokens, double eps,
                           double clamp_value, torch::Tensor& output);
void softmax_xarch(const torch::Tensor& input, bool log_mode,
                   torch::Tensor& output);
void topk_log_softmax_xarch(const torch::Tensor& logits,
                            const torch::Tensor& token_ids,
                            torch::Tensor& output);
void rms_norm_xarch(const torch::Tensor& input,
                    const std::optional<torch::Tensor>& weight,
                    const std::optional<torch::Tensor>& residual,
                    double eps,
                    torch::Tensor& output);
void exp2_poly_rn_xarch(const torch::Tensor& input, torch::Tensor& output);
void bf16_splitk_mm_xarch(const torch::Tensor& a,
                          const torch::Tensor& w,
                          const std::optional<torch::Tensor>& bias,
                          torch::Tensor& out);
void symm_p2p_all_gather_u8(const torch::Tensor& input,
                            torch::Tensor& output,
                            const torch::Tensor& local_symm_buf,
                            const torch::Tensor& peer_buf_ptrs,
                            const torch::Tensor& peer_sig_ptrs,
                            torch::Tensor& step_ctr,
                            int64_t rank,
                            int64_t world_size,
                            int64_t slot_stride_bytes);
void symm_p2p_fixed_rank_rs_bf16(const torch::Tensor& input,
                                 torch::Tensor& output,
                                 const torch::Tensor& local_symm_buf,
                                 const torch::Tensor& peer_buf_ptrs,
                                 const torch::Tensor& peer_sig_ptrs,
                                 torch::Tensor& step_ctr,
                                 int64_t rank,
                                 int64_t world_size,
                                 int64_t row_start_elems,
                                 int64_t slot_stride_elems);

}  // namespace vllm::batch_invariant

TORCH_LIBRARY(vllm_batch_invariant, ops) {
  ops.def(
      "top_k_per_row_prefill(Tensor logits, Tensor row_starts, Tensor "
      "row_ends, "
      "Tensor(a!) indices, int num_rows, int stride0, int stride1, int top_k) "
      "-> ()");
  ops.def(
      "top_k_per_row_prefill_index_order(Tensor logits, Tensor row_starts, "
      "Tensor row_ends, Tensor(a!) indices, int num_rows, int stride0, "
      "int stride1, int top_k) -> ()");
  ops.def(
      "top_k_per_row_prefill_reference(Tensor logits, Tensor row_starts, "
      "Tensor row_ends, Tensor(a!) indices, int num_rows, int stride0, "
      "int stride1, int top_k) -> ()");
  ops.def(
      "silu_mul_bf16(Tensor input, Tensor(a!) output, float? clamp_limit) -> "
      "()");
  ops.def("hc_collapse(Tensor hidden, Tensor pre, Tensor(a!) output) -> ()");
  ops.def(
      "sparse_metadata(Tensor mask, Tensor? main, int main_size, int window, "
      "Tensor(a!) output, Tensor(b!) lengths) -> ()");
  ops.def(
      "combine_swa_first_indices(Tensor topk, Tensor query_start_loc, "
      "Tensor seq_lens, Tensor gather_lens, int window, int compress_ratio, "
      "int top_k, int m, int n, Tensor(a!) output, Tensor(b!) lengths) -> ()");
  ops.def(
      "topk_lens_by_position(Tensor token_to_req, Tensor is_valid, "
      "Tensor query_start_loc, Tensor seq_lens, int compress_ratio, "
      "int top_k, Tensor(a!) lengths) -> ()");
  ops.def(
      "gather_replay_batch(Tensor query_start_loc, Tensor dropped_before, "
      "Tensor seq_lens, Tensor replay_start, Tensor positions, "
      "Tensor slot_mappings, int num_reqs, int kept_rows, "
      "Tensor? prev_dropped_before, Tensor(a!) rows, "
      "Tensor(b!) kept_query_start_loc, Tensor(c!) kept_positions, "
      "Tensor(d!) kept_slot_mappings, Tensor(e!) kept_kv_start, "
      "Tensor(f!)? select) -> ()");
  ops.def(
      "cast_indexer_logits(Tensor input, Tensor row_ends, Tensor(a!) output) "
      "-> ()");
  ops.def(
      "dequant_gather_nvfp4(Tensor cache, Tensor seq_lens, Tensor? "
      "gather_lens, "
      "Tensor block_table, int block_size, int offset, Tensor(a!) output) -> "
      "()");
  ops.def(
      "sparse_decode_gather(Tensor topk, Tensor token_to_req, Tensor "
      "is_valid, Tensor query_start_loc, Tensor seq_lens, Tensor "
      "replay_start, Tensor? compressed_cache, Tensor? compressed_table, "
      "int compressed_block_size, Tensor swa_cache, Tensor swa_table, "
      "int swa_block_size, int token_offset, int num_tokens, int window, "
      "int compress_ratio, int top_k, Tensor(a!) kv, Tensor(b!) indices, "
      "Tensor(c!) lens) -> ()");
  ops.def(
      "expert_permute(Tensor a, Tensor scale, Tensor routes, Tensor? "
      "expert_map, "
      "Tensor(a!) output, Tensor(b!) output_scale, Tensor(c!) layout, "
      "Tensor(d!) inverse, Tensor(e!) counts, Tensor(f!) starts, int "
      "alignment) -> ()");
  ops.def(
      "gather_expert_slots(Tensor values, Tensor routes, Tensor inverse, "
      "Tensor expert_map, Tensor(a!) slots) -> ()");
  ops.def(
      "ordered_topk_combine(Tensor slots, Tensor weights, Tensor? routes, "
      "int experts, Tensor(a!) output) -> ()");
  ops.def(
      "block32_scaled_mm(Tensor a, Tensor a_scale, Tensor weight, "
      "Tensor weight_scale, Tensor(a!) output, bool grouped, "
      "int weight_scale_group_rows) -> ()");
  ops.def(
      "block32_scaled_mm_variant(Tensor a, Tensor a_scale, Tensor weight, "
      "Tensor weight_scale, Tensor(a!) output, bool grouped, "
      "int weight_scale_group_rows, int variant) -> ()");
  ops.def(
      "fused_silu_mul_per_token_group_quant(Tensor input, Tensor! output_q, "
      "Tensor! output_s, int group_size, float eps, float min_8bit, "
      "float max_8bit, float clamp_limit, bool round_scale, bool scale_ue8m0, "
      "bool fuse_silu_and_mul, Tensor? masked_m) -> ()");
  ops.def(
      "sparse_mla_fwd_xarch(Tensor q, Tensor kv, Tensor indices, "
      "Tensor? topk_length, Tensor? attn_sink, float sm_scale, "
      "Tensor(a!) out) -> ()");
  ops.def(
      "fp8_mqa_logits_xarch(Tensor q, Tensor k, Tensor k_scale, "
      "Tensor weights, Tensor cu_seqlen_ks, Tensor cu_seqlen_ke, "
      "Tensor(a!) out) -> ()");
  ops.def(
      "fp8_paged_mqa_logits_xarch(Tensor q, Tensor kv_cache, Tensor weights, "
      "Tensor context_lens, Tensor block_tables, Tensor? indices, "
      "int next_n, Tensor(a!) out) -> ()");
  ops.def(
      "engram_post_wkv_xarch(Tensor hidden_states, Tensor kv, "
      "Tensor q_weight, Tensor k_weight, Tensor? token_mask, "
      "int num_kv_tokens, float eps, float clamp_value, "
      "Tensor(a!) output) -> ()");
  ops.def(
      "softmax_xarch(Tensor input, bool log_mode, Tensor(a!) output) -> ()");
  ops.def(
      "topk_log_softmax_xarch(Tensor logits, Tensor token_ids, "
      "Tensor(a!) output) -> ()");
  ops.def(
      "rms_norm_xarch(Tensor input, Tensor? weight, Tensor(b!)? residual, "
      "float eps, Tensor(a!) output) -> ()");
  ops.def("exp2_poly_rn_xarch(Tensor input, Tensor(a!) output) -> ()");
  ops.def(
      "bf16_splitk_mm_xarch(Tensor a, Tensor w, Tensor? bias, Tensor(a!) out) -> ()");
  ops.def(
      "symm_p2p_all_gather_u8(Tensor input, Tensor(a!) output, Tensor local_symm_buf, Tensor peer_buf_ptrs, Tensor peer_sig_ptrs, Tensor(b!) step_ctr, int rank, int world_size, int slot_stride_bytes) -> ()");
  ops.def(
      "symm_p2p_fixed_rank_rs_bf16(Tensor input, Tensor(a!) output, "
      "Tensor local_symm_buf, Tensor peer_buf_ptrs, Tensor peer_sig_ptrs, "
      "Tensor(b!) step_ctr, int rank, int world_size, int row_start_elems, "
      "int slot_stride_elems) -> ()");
}

TORCH_LIBRARY_IMPL(vllm_batch_invariant, CUDA, ops) {
  ops.impl("top_k_per_row_prefill",
           &vllm::batch_invariant::top_k_per_row_prefill);
  ops.impl("top_k_per_row_prefill_index_order",
           &vllm::batch_invariant::top_k_per_row_prefill_index_order);
  ops.impl("top_k_per_row_prefill_reference",
           &vllm::batch_invariant::top_k_per_row_prefill_reference);
  ops.impl("silu_mul_bf16", &vllm::batch_invariant::silu_mul_bf16);
  ops.impl("hc_collapse", &vllm::batch_invariant::hc_collapse);
  ops.impl("sparse_metadata", &vllm::batch_invariant::sparse_metadata);
  ops.impl("combine_swa_first_indices",
           &vllm::batch_invariant::combine_swa_first_indices);
  ops.impl("topk_lens_by_position",
           &vllm::batch_invariant::topk_lens_by_position);
  ops.impl("gather_replay_batch", &vllm::batch_invariant::gather_replay_batch);
  ops.impl("cast_indexer_logits", &vllm::batch_invariant::cast_indexer_logits);
  ops.impl("dequant_gather_nvfp4",
           &vllm::batch_invariant::dequant_gather_nvfp4);
  ops.impl("sparse_decode_gather",
           &vllm::batch_invariant::sparse_decode_gather);
  ops.impl("expert_permute", &vllm::batch_invariant::expert_permute);
  ops.impl("gather_expert_slots", &vllm::batch_invariant::gather_expert_slots);
  ops.impl("ordered_topk_combine",
           &vllm::batch_invariant::ordered_topk_combine);
  ops.impl("block32_scaled_mm", &vllm::batch_invariant::block32_scaled_mm);
  ops.impl("block32_scaled_mm_variant",
           &vllm::batch_invariant::block32_scaled_mm_variant);
  ops.impl("fused_silu_mul_per_token_group_quant",
           &vllm::batch_invariant::fused_silu_mul_per_token_group_quant);
  ops.impl("sparse_mla_fwd_xarch",
           &vllm::batch_invariant::sparse_mla_fwd_xarch);
  ops.impl("fp8_mqa_logits_xarch",
           &vllm::batch_invariant::fp8_mqa_logits_xarch);
  ops.impl("fp8_paged_mqa_logits_xarch",
           &vllm::batch_invariant::fp8_paged_mqa_logits_xarch);
  ops.impl("engram_post_wkv_xarch",
           &vllm::batch_invariant::engram_post_wkv_xarch);
  ops.impl("softmax_xarch",
           &vllm::batch_invariant::softmax_xarch);
  ops.impl("topk_log_softmax_xarch",
           &vllm::batch_invariant::topk_log_softmax_xarch);
  ops.impl("rms_norm_xarch",
           &vllm::batch_invariant::rms_norm_xarch);
  ops.impl("exp2_poly_rn_xarch",
           &vllm::batch_invariant::exp2_poly_rn_xarch);
  ops.impl("bf16_splitk_mm_xarch",
           &vllm::batch_invariant::bf16_splitk_mm_xarch);
  ops.impl("symm_p2p_all_gather_u8",
           &vllm::batch_invariant::symm_p2p_all_gather_u8);
  ops.impl("symm_p2p_fixed_rank_rs_bf16",
           &vllm::batch_invariant::symm_p2p_fixed_rank_rs_bf16);
}
