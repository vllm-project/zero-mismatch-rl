# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM Loop MLA + DSA attention over packed sequences, on vLLM's kernels.

This is the arithmetic the batch-invariant rollout runs for prefill rows
(``DeepseekV32Attention.forward`` with the GLM Loop overrides under
``VLLM_BATCH_INVARIANT=1``, ``sparse_mla_force_mqa`` and ``fp8_ds_mla``):

* ``norm_rope_quant`` writes the slot's fp8_ds_mla KV records (continuous scales) and the
  indexer K cache, both into trainer-owned paged buffers (one row per token);
* ``q_b_proj`` -> BI ``bmm(q_nope, W_UK_T)`` -> ``fused_q`` (q_pe RoPE, indexer
  q quant + head weights);
* F slots: indexer K gathered back with ``cp_gather_indexer_k_quant_cache``,
  FP32 ``fp8_fp4_mqa_logits`` + per-row top-k (ascending) into the group's top-k;
* ``sparse_decode`` with the fixed batch-invariant split over all rows;
* later-cycle slots: one softmax over the prefix bank (the paired cycle-0 slot's
  records at the group top-k) and the window bank (own records);
* BI ``bmm(., W_UV)`` -> ``o_proj``.

Logical top-k / window indices are mapped to cache rows with vLLM's
``triton_convert_req_index_to_global_index`` on a trainer block table.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

BLOCK = 64  # fp8_ds_mla and indexer cache block size on CUDA
MLA_RECORD_BYTES = 656  # 512 fp8 + 4 fp32 scales + 64 bf16 rope
# Query rows per attention call: [T, 64, 576] stays below 2^31 elements at any row length (rows are independent)
ATTEND_ROWS = 32768


@dataclass
class Packed:
    """Packed (THD) sequences; every sequence starts at a cache block boundary."""

    lens: list[int]
    device: torch.device
    positions: torch.Tensor = field(init=False)  # int64 [T], per-sequence index
    req_id: torch.Tensor = field(init=False)  # int32 [T]
    slot_mapping: torch.Tensor = field(init=False)  # int64 [T]
    block_table: torch.Tensor = field(init=False)  # int32 [S, max_blocks]
    cu_seq_lens: torch.Tensor = field(init=False)  # int32 [S+1]
    ks: torch.Tensor = field(init=False)  # int32 [T] indexer K row start
    ke: torch.Tensor = field(init=False)  # int32 [T] indexer K row end (exclusive)
    num_blocks: int = field(init=False)

    def __post_init__(self):
        dev = self.device
        blocks = [(n + BLOCK - 1) // BLOCK for n in self.lens]
        starts = [0]
        for b in blocks:
            starts.append(starts[-1] + b)
        self.num_blocks = max(starts[-1], 1)
        width = max(blocks)
        table = torch.zeros(len(self.lens), width, dtype=torch.int32)
        for s, b in enumerate(blocks):
            table[s, :b] = torch.arange(starts[s], starts[s] + b, dtype=torch.int32)
        self.block_table = table.to(dev)
        pos = torch.cat([torch.arange(n) for n in self.lens])
        req = torch.cat([torch.full((n,), s, dtype=torch.int32) for s, n in enumerate(self.lens)])
        self.positions = pos.to(dev)
        self.req_id = req.to(dev)
        self.slot_mapping = (torch.tensor(starts[:-1])[req.long()] * BLOCK + pos).to(dev)
        cu = torch.zeros(len(self.lens) + 1, dtype=torch.int32)
        cu[1:] = torch.tensor(self.lens).cumsum(0)
        self.cu_seq_lens = cu.to(dev)
        ks = cu[:-1][req.long()]
        self.ks = ks.to(torch.int32).to(dev)
        self.ke = (ks + pos + 1).to(torch.int32).to(dev)

    @property
    def num_tokens(self) -> int:
        return int(sum(self.lens))


class ForwardState:
    """Per-forward attention state: KV records per slot, top-k per index group."""

    def __init__(self, packed: Packed, rope_cache: torch.Tensor):
        self.packed = packed
        self.rope_cache = rope_cache  # [T, rope_dim] gathered cos/sin rows
        self.rope_rows = torch.arange(packed.num_tokens, device=packed.device)
        self.mla_cache: dict[int, torch.Tensor] = {}
        self.group_topk: dict[int, torch.Tensor] = {}
        self.k_scale = torch.ones(1, dtype=torch.float32, device=packed.device)
        self.window_offsets: torch.Tensor | None = None
        # Autograd handles (normed kv_c, roped k_pe) of each slot's KV records.
        self.kv_handles: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # Optional per-slot capture for bisecting against vLLM hooks.
        self.capture: dict | None = None

    def new_mla_cache(self, slot: int) -> torch.Tensor:
        cache = torch.zeros(
            (self.packed.num_blocks, BLOCK, MLA_RECORD_BYTES), dtype=torch.uint8,
            device=self.packed.device,
        )
        self.mla_cache[slot] = cache
        return cache

    def save(self, key: str, value: torch.Tensor) -> None:
        if self.capture is not None:
            self.capture[key] = value.detach().clone()


def uk_proj(q_nope: torch.Tensor, w_uk_t: torch.Tensor) -> torch.Tensor:
    """``ql_nope = bmm(q_nope^T, W_UK_T)^T`` [T, H, c] from the strided ``q_b_proj`` view; autograd's bmm backward."""
    return torch.bmm(q_nope.transpose(0, 1), w_uk_t).transpose(0, 1)


def _physical(state: ForwardState, logical: torch.Tensor) -> torch.Tensor:
    from vllm.v1.attention.backends.mla.sparse_utils import (
        triton_convert_req_index_to_global_index,
    )

    pk = state.packed
    return triton_convert_req_index_to_global_index(
        pk.req_id, pk.block_table, logical, BLOCK_SIZE=BLOCK, BLOCK_STRIDE_ROWS=None,
        NUM_TOPK_TOKENS=logical.shape[-1],
    )


def _sparse_attend(impl_scale: float, q: torch.Tensor,
                   banks: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    """The rollout's ``_attend_invariant_rows`` kernel: one softmax per query row over the concatenated keys of
    ``banks`` (``(records, cache-row indices)``), with its fixed split count, ``ATTEND_ROWS`` query rows per call.
    Returns latent ``[T, H, 512]`` BF16 and natural-log LSE ``[T, H]``."""
    from vllm.models.glm_loop.nvidia.attention import _BATCH_INVARIANT_DECODE_SPLITS
    from vllm.models.glm_loop.nvidia.ops.sparse_decode import flat_rows, sparse_decode

    total, heads = q.shape[:2]
    out = torch.empty((total, heads, 512), dtype=q.dtype, device=q.device)
    lse = torch.empty((total, heads), dtype=torch.float32, device=q.device)
    for start in range(0, total, ATTEND_ROWS):
        rows = slice(start, start + ATTEND_ROWS)
        sparse_decode(q[rows], [(flat_rows(cache), phys[rows]) for cache, phys in banks], impl_scale, out[rows],
                      lse[rows], splits=_BATCH_INVARIANT_DECODE_SPLITS, parts=1, kv_scale_is_pow2=False)
    return out, lse


def run_indexer(state: ForwardState, indexer, idx_cache, index_q_fp8, index_weights,
                topk: torch.Tensor) -> None:
    """vLLM ``sparse_attn_indexer`` prefill branch (FP32 logits, per-row top-k)."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk
    from vllm.model_executor.layers.sparse_attn_indexer import as_fp32_logits
    from vllm.utils.deep_gemm import fp8_fp4_mqa_logits, mqa_logits_mx_inputs, mqa_logits_use_mx_scales
    from vllm.v1.attention.backends.mla.indexer import dense_logits_rows

    pk = state.packed
    total = pk.num_tokens
    width = topk.shape[-1]
    k_quant = torch.empty((total, indexer.head_dim), dtype=torch.float8_e4m3fn, device=pk.device)
    k_scale = torch.empty((total, 4), dtype=torch.uint8, device=pk.device)
    ops.cp_gather_indexer_k_quant_cache(idx_cache, k_quant, k_scale, pk.block_table, pk.cu_seq_lens)
    k_scale = k_scale.view(torch.int32 if mqa_logits_use_mx_scales() else torch.float32).squeeze(-1)
    max_seqlen_k = max(pk.lens)
    rows_per_call = dense_logits_rows(max_seqlen_k)
    for start in range(0, total, rows_per_call):
        rows = slice(start, min(start + rows_per_call, total))
        q_scale, weights = mqa_logits_mx_inputs(index_q_fp8[rows], None, index_weights[rows], torch.float32)
        logits = fp8_fp4_mqa_logits(
            (index_q_fp8[rows], q_scale), (k_quant, k_scale), weights,
            pk.ks[rows], pk.ke[rows], max_seqlen_k, logits_dtype=torch.float32,
        )
        row_ends = pk.ke[rows] - pk.ks[rows]
        get_indexer_topk("auto").forward_prefill(as_fp32_logits(logits, row_ends), None, row_ends, topk[rows], width)


def attention(block, slot, state: ForwardState, x: torch.Tensor, *, index_rope_interleave: bool,
              window: int, topk_width: int) -> torch.Tensor:
    """One slot's attention sublayer on its normalized input ``x`` [T, hidden].

    Every kernel call is the C5 forward's; the differentiable path is
    ``x -> fused_qkv_a -> (q_c, kv_c, k_pe) -> norm/rope -> q_b (+LoRA) -> W_UK ->
    q RoPE -> sparse MLA over the records -> W_UV -> o_proj (+LoRA)``; the indexer
    runs on detached inputs."""
    from ..lora import kv_b_weights
    from . import backward

    attn = block.self_attn
    pk = state.packed
    T = pk.num_tokens
    tag = f"slot{slot.index:03d}"
    qkv = attn.fused_qkv_a_proj(x)[0]
    q_c, kv_c, k_pe = qkv.split([attn.q_lora_rank, attn.kv_lora_rank, attn.qk_rope_head_dim], dim=-1)
    indexer = attn.indexer if slot.indexer else None
    if slot.indexer and indexer is None:
        raise RuntimeError(f"slot {slot.index} is F but physical {slot.physical} has no indexer")

    if slot.indexer:
        with torch.no_grad():
            kw = indexer.wk_weights_proj(x.detach())[0]
        index_k, index_weights = kw[:, : indexer.head_dim], kw[:, indexer.head_dim :]
        topk = torch.empty((T, topk_width), dtype=torch.int32, device=x.device)
        state.group_topk[slot.group] = topk
        idx_cache = torch.zeros(
            (pk.num_blocks, BLOCK, indexer.head_dim + indexer.head_dim // 128 * 4),
            dtype=torch.uint8, device=x.device,
        )
    else:
        index_k = index_weights = None
        topk = state.group_topk[slot.group]
        idx_cache = None

    mla_cache = state.new_mla_cache(slot.index)
    norm_rope_kwargs = dict(
        positions=state.rope_rows,
        rope=state.rope_cache,
        topk=topk,
        kw=dict(
            mla_kv_cache=mla_cache,
            slot_mapping=pk.slot_mapping,
            index_k=index_k,
            index_k_layer_norm_w=indexer.k_norm.weight if indexer else None,
            index_k_layer_norm_bias=indexer.k_norm.bias if indexer else None,
            index_k_layer_norm_eps=indexer.k_norm.eps if indexer else 1e-6,
            index_k_rope_cos_sin_cache=state.rope_cache if indexer else None,
            indexer_slot_mapping=pk.slot_mapping if indexer else None,
            indexer_k_cache=idx_cache,
            indexer_cache_shuffled=False,
            mla_kv_cache_dtype="fp8_ds_mla",
            mla_k_scale=state.k_scale,
            index_rope_interleave=index_rope_interleave,
            kv_scale_is_pow2=False,
            q_bf16=True,
        ),
    )
    q_c, kv_c_out, k_pe_out = backward._NormRope.apply(q_c, kv_c, k_pe, attn, norm_rope_kwargs)
    state.kv_handles[slot.index] = (kv_c_out, k_pe_out)

    q = attn.q_b_proj(q_c)[0].view(-1, attn.num_heads, attn.qk_head_dim)
    q_nope, q_pe = q.split([attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)
    w_uk_t, w_uv = kv_b_weights(attn)
    ql_nope = uk_proj(q_nope, w_uk_t)
    if indexer is not None:
        with torch.no_grad():
            index_q = indexer.wq_b(q_c.detach())[0].view(-1, indexer.n_head, indexer.head_dim)
    else:
        index_q = None
    index_q_fp8, index_weights_out, q_pe_roped = backward._QRope.apply(
        q_pe,
        (state.rope_rows, state.rope_cache, index_q, state.rope_cache if indexer else None,
         ql_nope.detach(), state.k_scale, index_weights,
         indexer.softmax_scale if indexer else 0.0, indexer.n_head**-0.5 if indexer else 0.0),
        dict(has_indexer=indexer is not None, index_rope_interleave=index_rope_interleave,
             quantize_mqa=False),
    )
    if indexer is not None:
        run_indexer(state, indexer, idx_cache, index_q_fp8, index_weights_out, topk)
        state.save(f"{tag}.topk", topk)

    query = backward._ConcatQ.apply(ql_nope, q_pe_roped)
    heads = attn.num_heads

    def run(*banks):
        return _sparse_attend(attn.scaling, query.detach(), banks)

    if not slot.later:
        latent = backward._SparseMLA.apply(query, kv_c_out, k_pe_out, run, mla_cache,
                                      _physical(state, topk), attn.scaling, pk.slot_mapping)
    else:
        if state.window_offsets is None:
            # vLLM's key order: newest first, masked keys last (the FP32 sums follow it)
            state.window_offsets = torch.arange(0, -window, -1, dtype=torch.int32, device=x.device)
        win = pk.positions.to(torch.int32).unsqueeze(1) + state.window_offsets
        win = torch.where(win >= 0, win, -1)
        src_c, src_pe = state.kv_handles[slot.prefix_source]
        latent = backward._DualBankMLA.apply(
            query, kv_c_out, k_pe_out, src_c, src_pe, run, mla_cache,
            state.mla_cache[slot.prefix_source], _physical(state, topk), _physical(state, win),
            attn.scaling, pk.slot_mapping,
        )
    state.save(f"{tag}.latent", latent)
    output = backward._UVProj.apply(latent, w_uv, heads, attn.v_head_dim)
    return attn.o_proj(output)[0]
