# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM LoopLM trainer forward/backward on vLLM primitives (phase 1: LoRA on a frozen MXFP8 base).

Owns the P + L + C physical layers once (``weights.Weights``) and runs the
P + K*L + C slots of ``config.slots`` over them, mirroring vLLM
``GlmLoopModel.forward`` for full-sequence prefill of packed sequences:

* embedding gather, first-slot ``input_layernorm`` with ``fused_embed_norm``'s kernel: the rollout must run with
  ``language_model_only=True`` (a multimodal runner feeds ``inputs_embeds`` and takes the plain BI RMSNorm);
* per slot: BI RMSNorm (fused residual add), attention (``primitive/attention``), BI
  RMSNorm, dense MLP or MoE (vLLM module forward: router GEMM, grouped top-k,
  DeepGEMM MegaMoE with the shared expert in the same launch where supported);
* region boundaries: residual materialized, damp gate ``beta = sigmoid(
  mm_batch_invariant(rms_norm(x), w) + b)``, commit ``x + beta * (z - x)``;
* final BI RMSNorm, BI lm_head GEMM (BF16 logits), the rollout's fused token-logprob
  kernel (model runner V2 ``compute_token_logprobs``).

Every op is the rollout's (same function, same arguments); per-token results
are batch invariant on both sides, so packing order does not matter.

Training: the frozen linears are wrapped (``primitive/lora.LinearWithLoRA``) and every
other vLLM call goes through an autograd wrapper (``primitive/{dense,attention,moe,logprob}``)
whose forward is the same kernel, so the forward bytes do not depend on grad mode. LoRA
(full-weight mode) adapts q_a, kv_a, q_b, kv_b, o_proj, the dense / shared-expert MLPs and the
routed experts; it has no forward path (the base holds the merged payload), only the STE
backward. Loop weight sharing: later-cycle slots call the same modules and the same LoRA
Parameters, so their gradients accumulate in one autograd graph (activation recompute must be
non-reentrant).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..config import GlmLoopConfig
from .primitive import dense, logprob
from .primitive.attention.module import ForwardState, Packed, attention
from .primitive.lora import LinearWithLoRA, LoraAdapter
from .primitive.moe import communication
from .primitive.moe import module as moe_ops
from .primitive.runtime import forward_context, init_runtime, module_build_context, tokens_across_dp
from .primitive.weights import load_weights

# Tokens of this rank per routed-MoE call (forward and backward). Under EP every rank's tokens of a call are gathered
# onto every rank, so a call sees at most EP * MOE_CHUNK_TOKENS tokens (32768 at EP = 16), whatever the row length:
# the fused-MoE intermediates stay far below 2^31 elements and their HBM is bounded. A fixed constant (not derived
# from the row length or the rank); as mLite's DeepSeek-V4 MegaMoE, every rank runs the same number of calls (the
# largest rank's), a rank out of tokens running a one-row zero input whose output is dropped.
MOE_CHUNK_TOKENS = 2048


def _attention_recompute() -> bool:
    """``MLITE_GLM_ATTN_RECOMPUTE=1``: each slot's attention under a nested checkpoint in its block (default off)."""
    import os

    return os.environ.get("MLITE_GLM_ATTN_RECOMPUTE", "0") == "1"


def _ckpt_offload_context():
    """Where the tensors saved outside the checkpointed blocks go: exact-size page-locked pool blocks (default), or
    with ``MLITE_GLM_OFFLOAD_EXACT=0`` torch's ``save_on_cpu(pin_memory=True)`` (its pinned allocator rounds every
    block to a power of two: 2 GiB for a 1.594 GiB block input)."""
    import os

    if os.environ.get("MLITE_GLM_OFFLOAD_EXACT", "1") == "0":
        return torch.autograd.graph.save_on_cpu(pin_memory=True)
    from .primitive.offload import save_on_cpu_exact

    return save_on_cpu_exact()


def slot_blocks(slots, region_boundaries, n_blk: int) -> list[list]:
    """Consecutive slots grouped for recompute: at most ``n_blk`` per block, and a region boundary
    slot always opens a block (its ``_enter_region`` runs outside the checkpoint)."""
    blocks: list[list] = []
    for slot in slots:
        if not blocks or len(blocks[-1]) >= n_blk or slot.index in region_boundaries:
            blocks.append([])
        blocks[-1].append(slot)
    return blocks


_DIGEST_CHUNK = 1 << 22  # 16-bit words per step: ~32 MiB per int64 temporary


def _u64(c: int) -> int:
    return c - (1 << 64) if c >= 1 << 63 else c


_MIX = (_u64(0x9E3779B97F4A7C15), _u64(0xBF58476D1CE4E5B9), _u64(0x94D049BB133111EB))


def _shr(z: torch.Tensor, n: int) -> torch.Tensor:
    return (z >> n) & ((1 << (64 - n)) - 1)  # logical shift on int64


def _splitmix64(x: torch.Tensor) -> torch.Tensor:
    z = x + _MIX[0]
    z = (z ^ _shr(z, 30)) * _MIX[1]
    z = (z ^ _shr(z, 27)) * _MIX[2]
    return z ^ _shr(z, 31)


def _word_runs(t: torch.Tensor):
    """Contiguous 1-D int16 views of ``t``'s bytes in order, at most ``_DIGEST_CHUNK`` words each. A
    non-contiguous ``t`` is copied piecewise: dim-0 slice ranges, or single rows split further when one row
    alone exceeds the chunk; a 1-D strided tensor in chunk-sized slices."""
    if t.element_size() % 2:
        raise TypeError("tensor_digest needs an even element size")
    words = t.numel() * t.element_size() // 2
    if t.is_contiguous():
        w = t.reshape(-1)
        if w.numel() and w.stride(0) != 1:  # torch calls a one-element tensor contiguous whatever its stride
            w = w.clone(memory_format=torch.contiguous_format)
        w = w.view(torch.int16)
        for start in range(0, w.numel(), _DIGEST_CHUNK):
            yield w[start:start + _DIGEST_CHUNK]
        return
    if t.dim() == 1:
        step = max(1, _DIGEST_CHUNK * 2 // t.element_size())
        for i in range(0, t.shape[0], step):
            yield from _word_runs(t[i:i + step].contiguous())
        return
    per_row = words // t.shape[0] if t.shape[0] else 0
    if per_row > _DIGEST_CHUNK:
        for i in range(t.shape[0]):
            yield from _word_runs(t[i])
        return
    step = max(1, _DIGEST_CHUNK // max(per_row, 1))
    for i in range(0, t.shape[0], step):
        yield from _word_runs(t[i:i + step].contiguous())


def tensor_digest(*tensors) -> torch.Tensor:
    """Digest of ``tensors`` (argument position, presence, dtype, shape and bytes), on their device, for
    bitwise equality checks.

    Per argument: [position, crc32 of dtype (-1 for None), ndim, *shape, word count, lane0, lane1], the
    lanes being wrapping int64 sums over its 16-bit words w_p of w_p * splitmix64(position-derived key).
    Equal inputs give equal digests; a byte difference is missed only if it cancels against pseudo-random
    64-bit weights in both lanes."""
    import zlib

    out = []
    for arg, t in enumerate(tensors):
        if t is None:
            out.append(torch.tensor([arg, -1], dtype=torch.int64))
            continue
        t = t.detach()
        lanes = torch.zeros(2, dtype=torch.int64, device=t.device)
        pos = 0
        for w in _word_runs(t):
            p = torch.arange(pos, pos + w.numel(), device=t.device, dtype=torch.int64)
            v = w.to(torch.int64) & 0xFFFF
            lanes[0] += (v * _splitmix64(p)).sum()
            lanes[1] += (v * _splitmix64(p ^ 0x5DEECE66D)).sum()
            pos += w.numel()
        head = [arg, zlib.crc32(str(t.dtype).encode()), t.dim(), *t.shape, pos]
        out.append(torch.cat([torch.tensor(head, dtype=torch.int64), lanes.cpu()]))
    return torch.cat(out) if out else torch.zeros(0, dtype=torch.int64)


def check_recompute_args(recompute: bool, recompute_block, block_assert: bool) -> None:
    if isinstance(recompute_block, bool) or not isinstance(recompute_block, int) or recompute_block < 1:
        raise ValueError(f"recompute_block must be an int >= 1; got {recompute_block!r}")
    if not recompute and (recompute_block > 1 or block_assert):
        raise ValueError("recompute_block > 1 and block_assert need recompute")


_MISSING = object()


class MoeIdsCapture(dict):
    """A capture of the routed expert ids only (``slot{i:03d}.moe_ids``). Unlike a plain dict capture it does
    not keep the per-slot activations (``ForwardState.save``) and leaves the backward recompute's routed-expert
    skip on (unless the arm is checked: a checked rerun never skips). A checked arm measures the
    checked path (no skip: an upper bound of the production memory) without the activation copies."""


def _full_capture(capture) -> bool:
    return capture is not None and not isinstance(capture, MoeIdsCapture)


class RouterReplaySlot(nn.Module):
    """R3 router replay holder of one layer visit (slot): ``attach_router_replay`` gives it a ``RouterReplay``.
    One per slot, dense slots included, in slot order: the rollout's ``routed_experts`` holds one row per
    layer visit (vLLM ``GlmLoopModel.routed_experts_num_slots``), so visit ``v`` replays at slot ``v``; a dense
    slot's holder is never consulted."""

    def __init__(self) -> None:
        super().__init__()
        self.router_replay = None


class GlmLoopModel(nn.Module):
    def __init__(self, cfg: GlmLoopConfig, *, max_model_len: int = 8192, lora_rank: int = 0,
                 ep_size: int = 1, recompute: bool = False, lora_alpha: int | None = None,
                 full_weight: bool = False, recompute_block: int = 1, block_assert: bool = False):
        if lora_rank and not full_weight:
            raise NotImplementedError("glm_loop LoRA trains in full-weight mode only (full_weight=True)")
        super().__init__()
        self.cfg = cfg
        # Activation recompute (non-reentrant checkpoint) in grad mode over blocks of up to
        # ``recompute_block`` consecutive slots of one region (``slot_blocks``). ``block_assert``: the
        # backward recompute reruns every op of the block and checks its output against the forward's.
        check_recompute_args(recompute, recompute_block, block_assert)
        self.recompute = recompute
        self.recompute_block = recompute_block
        self.block_assert = block_assert
        self.block_checks = 0
        self.max_model_len = max_model_len
        self.ep_size = ep_size
        self.vllm_config = init_runtime(cfg.hf_path, max_model_len=max_model_len, ep_size=ep_size)
        self._dp_tokens: tuple = (None, None)
        self.weights = load_weights(cfg, self.vllm_config)
        self._rope = self._build_rope()
        hf = self.vllm_config.model_config.hf_text_config
        ep_rank = communication._ep_rank() if ep_size > 1 else 0
        self.lora = (LoraAdapter(hf, cfg.layout, lora_rank, lora_alpha, merged=full_weight, ep_rank=ep_rank,
                                 ep_size=ep_size) if lora_rank else None)
        self._wrap_linears()
        self.r3_routers = nn.ModuleList(RouterReplaySlot() for _ in range(cfg.layout.effective_layers))

    def _wrap_linears(self) -> None:
        """Frozen FP8 linears -> differentiable wrappers (LoRA where targeted), as
        vLLM's LoRA manager replaces modules; the MoE runner keeps its reference to the
        shared-expert MLP object, so its internal call reaches the wrappers too."""
        lora = self.lora
        full = lora is not None and lora.merged
        for block in self.weights.layers:
            p = block.physical
            attn = block.self_attn

            def names(path, p=p):
                return [f"{p}.{path}"] if lora is not None else None

            qkv_a = [f"{p}.self_attn.q_a_proj", f"{p}.self_attn.kv_a_proj_with_mqa"] if full else None
            attn.fused_qkv_a_proj = LinearWithLoRA(attn.fused_qkv_a_proj, lora if full else None, qkv_a)
            if full:
                attn.kv_b_lora = (lora, f"{p}.self_attn.kv_b_proj")
            attn.q_b_proj = LinearWithLoRA(attn.q_b_proj, lora, names("self_attn.q_b_proj"))
            attn.o_proj = LinearWithLoRA(attn.o_proj, lora, names("self_attn.o_proj"))
            mlp, path = (block.mlp.shared_experts, "mlp.shared_experts") if block.is_moe else (block.mlp, "mlp")
            gate_up = None if lora is None else [f"{p}.{path}.gate_proj", f"{p}.{path}.up_proj"]
            mlp.gate_up_proj = LinearWithLoRA(mlp.gate_up_proj, lora, gate_up)
            mlp.down_proj = LinearWithLoRA(mlp.down_proj, lora, names(f"{path}.down_proj"))
            mlp.act_fn = dense.SiluAndMul(mlp.act_fn)

    def load_lora_adapter(self, path: str) -> None:
        if self.lora is None:
            raise RuntimeError("model built without LoRA")
        self.lora.load_peft(path)

    def lora_parameters(self):
        return [] if self.lora is None else list(self.lora.parameters())

    def _build_rope(self):
        """vLLM's MLA rotary cache (built as vLLM builds it: BF16 default dtype, on GPU)."""
        from vllm.model_executor.layers.rotary_embedding import get_rope
        from vllm.model_executor.layers.rotary_embedding.mrope import build_glm_mrope_axis_map

        hf = self.vllm_config.model_config.hf_text_config
        with module_build_context(self.vllm_config):
            rope = get_rope(
                hf.qk_rope_head_dim,
                max_position=getattr(hf, "max_position_embeddings", 8192),
                rope_parameters=hf.rope_parameters,
                is_neox_style=False,
            )
        sections = hf.rope_parameters.get("mrope_section")
        axes = None
        if sections is not None:
            if hf.position_embedding_type != "mrope-interleave":
                raise NotImplementedError("only GLM interleaved MRoPE is wired")
            axes = torch.tensor(build_glm_mrope_axis_map(sections) * 2, device="cuda")
        return rope.cos_sin_cache, axes

    def rope_rows(self, positions: torch.Tensor) -> torch.Tensor:
        """``GlmLoopAttention._mrope_inputs`` for text: all three axes = position."""
        cache, axes = self._rope
        if axes is None:
            return cache[positions]
        positions = positions.unsqueeze(0).expand(3, -1)
        rows = cache[positions]
        index = axes[None, None, :].expand(1, positions.shape[-1], -1)
        return rows.gather(0, index).squeeze(0)

    # -- region boundaries (vLLM GlmLoopModel._enter_region) -------------------------
    def _damp_beta(self, cycle: int, x: torch.Tensor) -> torch.Tensor:
        gate = self.weights.loop_damp_gates[cycle]
        gate_input = torch.nn.functional.rms_norm(x, (x.size(-1),))
        return torch.sigmoid(dense.bi_mm(gate_input, gate.weight.t(), gate.bias))

    def _enter_region(self, slot: int, hidden, residual, region, tap):
        layout = self.cfg.layout
        if residual is not None:
            hidden = hidden + residual
        if slot >= layout.first_coda_slot:
            out = region["input"] + region["beta"] * (hidden - region["input"])
            tap(slot, out)
            return out, None
        cycle = layout.cycle(slot)
        if cycle > 0:
            hidden = region["input"] + region["beta"] * (hidden - region["input"])
        region["beta"] = self._damp_beta(cycle, hidden)
        region["input"] = hidden
        tap(slot, hidden)
        return hidden.clone(), None

    # -- forward ---------------------------------------------------------------------
    def hidden_states(self, input_ids: torch.Tensor, lens: list[int], capture: dict | None = None,
                      taps: dict | None = None):
        """Final-normed hidden states ``[T, hidden]`` of packed ``input_ids``.

        Differentiable when grad mode is on. ``taps``: filled in backward with the
        gradient of the residual stream entering each slot (key = slot index) and
        of the final norm input (key ``"final"``)."""
        cfg = self.cfg
        hf = self.vllm_config.model_config.hf_text_config
        w = self.weights
        packed = Packed(list(lens), input_ids.device)
        if packed.num_tokens != input_ids.numel():
            raise ValueError("lens must sum to the number of tokens")
        if max(lens) > self.max_model_len:
            raise ValueError("sequence longer than max_model_len")
        state = ForwardState(packed, self.rope_rows(packed.positions))
        state.capture = capture if _full_capture(capture) else None  # ids only: no per-slot activations
        # EP (DP = EP ranks): every rank runs every slot in lockstep; the MoE all-gather
        # needs each rank's token count, fixed for the whole forward.
        n_tok = packed.num_tokens
        self._dp_tokens = (n_tok, tokens_across_dp(self.vllm_config, n_tok))

        def tap(key, t):
            if taps is not None and t.requires_grad:
                t.register_hook(lambda g, k=key: taps.__setitem__(k, g.detach().float()))

        hidden = torch.nn.functional.embedding(input_ids, w.embed_tokens)
        if taps is not None and torch.is_grad_enabled():
            hidden.requires_grad_(True)
        residual = None
        region: dict = {}
        import contextlib
        import os

        checkpointed = self.recompute and torch.is_grad_enabled()
        offload = checkpointed and os.environ.get("MLITE_GLM_OFFLOAD_CKPT", "1") == "1"
        if checkpointed and taps is not None and self.recompute_block > 1:
            raise ValueError("taps need recompute_block == 1 (inner slots of a block have no outside tap)")
        bounds = cfg.layout.region_boundaries
        # Saved tensors created outside the checkpointed blocks (block inputs, region state) -> pinned host.
        with _ckpt_offload_context() if offload else contextlib.nullcontext():
            for blk in slot_blocks(cfg.slots, bounds, self.recompute_block if checkpointed else 1):
                first = blk[0]
                if first.index in bounds:
                    hidden, residual = self._enter_region(first.index, hidden, residual, region, tap)
                else:
                    tap(first.index, hidden)
                if checkpointed:
                    hidden, residual = self._checkpointed_block(blk, state, hidden, residual, capture)
                else:
                    hidden, residual = self._slot(first, state, hidden, residual, capture)
        tap("final", hidden)
        if residual is None:
            out = dense.rms_norm(w.norm, hidden)
        else:
            out, _ = dense.rms_norm(w.norm, hidden, residual)
        state.save("final", out)
        return out

    def _slot(self, slot, state, hidden, residual, capture):
        """One slot: input norm (fused residual add), attention, post norm, dense MLP or MoE."""
        hf = self.vllm_config.model_config.hf_text_config
        block = self.weights.layers[slot.physical]
        if residual is None:
            residual = hidden
            norm = dense.embed_rms_norm if slot.index == 0 else dense.rms_norm
            x = norm(block.input_layernorm, hidden)
        else:
            x, residual = dense.rms_norm(block.input_layernorm, hidden, residual)
        def attn(x_):
            return attention(
                block, slot, state, x_,
                index_rope_interleave=getattr(hf, "indexer_rope_interleave", False),
                window=self.cfg.window, topk_width=self.cfg.index_topk,
            )

        a = self._attention_checkpoint(slot, state, attn, x) if getattr(self, "_attn_nested", False) else attn(x)
        state.save(f"slot{slot.index:03d}.self_attn", a)
        x, residual = dense.rms_norm(block.post_attention_layernorm, a, residual)
        if block.is_moe:
            hidden = self._moe(block, x, slot.index, capture)
        else:
            with forward_context(self.vllm_config, *self._dp_tokens):
                hidden = block.mlp(x)
        state.save(f"slot{slot.index:03d}.mlp", hidden)
        state.save(f"slot{slot.index:03d}.residual", residual)
        return hidden, residual

    def _checkpointed_block(self, blk, state, hidden, residual, capture):
        """The slots of ``blk`` under one non-reentrant checkpoint (the loop shares Parameters).

        The recompute in backward runs after later slots have overwritten shared forward state (the
        group top-k, the prefix-bank source records, the DP token counts), so the entries the block reads
        from outside itself are restored, as they were at block entry, before every run; entries its own
        slots write are rewritten by the rerun. Recompute reruns the same batch-invariant kernels on the
        same inputs: same bytes. After a rerun (also one that raised) every dict entry it touched is put
        back as backward found it, so no rerun record outlives it; the DP token counts stay as the rerun set
        them (the forward's), as with per-slot checkpoints. With ``block_assert`` the rerun computes
        the block output too and checks its digest against the one taken in the forward run, bitwise."""
        from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

        # Groups read from outside: an indexer slot opens a group id never used before, so a group made
        # inside the block is not in ``group_topk`` at block entry and the rerun rewrites it.
        topk = {g: state.group_topk[g] for g in {s.group for s in blk if not s.indexer} if g in state.group_topk}
        src_state = {s.prefix_source: (state.mla_cache.get(s.prefix_source), state.kv_handles.get(s.prefix_source))
                     for s in blk if s.later}
        made = {s.group for s in blk if s.indexer}
        touched_groups = {s.group for s in blk}
        touched_slots = {s.index for s in blk} | set(src_state)
        dp_tokens = self._dp_tokens
        check = self.block_assert
        forward_digest = []
        calls = [0]

        def body(h, r):
            dense.pin_vllm_stream()  # the recompute runs on the autograd thread
            recompute = calls[0] > 0
            calls[0] += 1
            saved = None
            if recompute:
                saved = ([(state.group_topk, g, state.group_topk.get(g, _MISSING)) for g in touched_groups]
                         + [(d_, k, d_.get(k, _MISSING)) for k in touched_slots
                            for d_ in (state.kv_handles, state.mla_cache)])
            try:
                if recompute:  # start from block-entry state: drop what the block itself writes
                    for g in made:
                        state.group_topk.pop(g, None)
                    for s_ in blk:
                        state.kv_handles.pop(s_.index, None)
                        state.mla_cache.pop(s_.index, None)
                state.group_topk.update(topk)
                for src, (mla, kv) in src_state.items():
                    state.mla_cache[src], state.kv_handles[src] = mla, kv
                self._dp_tokens = dp_tokens
                self._attn_nested = _attention_recompute()
                for i, slot in enumerate(blk):
                    # Backward recompute: the block output is discarded, so the routed experts of its last
                    # slot (not needed by the MoE backward) are skipped, alike on every rank, unless checked
                    # or fully captured (an ids-only capture keeps the skip).
                    self._recomputing = recompute and i == len(blk) - 1 and not _full_capture(capture) and not check
                    h, r = self._slot(slot, state, h, r, capture)
                if check:
                    d = tensor_digest(h, r)
                    if not recompute:
                        forward_digest.append(d)
                    else:
                        if not torch.equal(d, forward_digest[0]):
                            raise RuntimeError(f"block-boundary mismatch: recompute of slots "
                                               f"{blk[0].index}..{blk[-1].index} differs from the forward")
                        self.block_checks += 1
                return h, r
            finally:
                self._recomputing = False
                self._attn_nested = False
                if saved is not None:
                    for d_, k, v in saved:
                        if v is _MISSING:
                            d_.pop(k, None)
                        else:
                            d_[k] = v

        with set_checkpoint_early_stop(False):
            out = checkpoint(body, hidden, residual, use_reentrant=False, preserve_rng_state=False)
        return out

    def _attention_checkpoint(self, slot, state, fn, x):
        """``fn(x)``, one slot's attention sublayer, under a nested non-reentrant checkpoint inside its block
        (``MLITE_GLM_ATTN_RECOMPUTE=1``): the block's backward recompute keeps only ``x`` for it, and the
        attention's saved activations are rebuilt when its backward is reached, after the slot's MLP backward
        freed its own (lower peak, one more attention forward per slot). The rerun runs after the block's own
        rerun has put the shared state back, so, as the block body does, it starts from the state the first
        call saw: the group top-k it reads, its prefix source's records; the entries it writes are dropped
        first and every touched entry is put back as backward found it. Same kernels on the same inputs: same
        bytes; with ``block_assert`` the rerun's output is checked against the first call's, bitwise."""
        from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

        reads = {}
        if not slot.indexer and slot.group in state.group_topk:
            reads[(id(state.group_topk), slot.group)] = (state.group_topk, slot.group, state.group_topk[slot.group])
        if slot.later:
            for d_ in (state.mla_cache, state.kv_handles):
                if slot.prefix_source in d_:
                    reads[(id(d_), slot.prefix_source)] = (d_, slot.prefix_source, d_[slot.prefix_source])
        writes = [(state.kv_handles, slot.index), (state.mla_cache, slot.index)]
        if slot.indexer:
            writes.append((state.group_topk, slot.group))
        touched = writes + [(d_, k) for d_, k, _ in reads.values()]
        check = self.block_assert
        first = []
        calls = [0]

        def inner(x_):
            dense.pin_vllm_stream()
            rerun = calls[0] > 0
            calls[0] += 1
            saved = [(d_, k, d_.get(k, _MISSING)) for d_, k in touched] if rerun else None
            try:
                if rerun:
                    for d_, k in writes:
                        d_.pop(k, None)
                    for d_, k, v in reads.values():
                        d_[k] = v
                a = fn(x_)
                if check:
                    d = tensor_digest(a)
                    if not rerun:
                        first.append(d)
                    elif not torch.equal(d, first[0]):
                        raise RuntimeError(f"attention rerun of slot {slot.index} differs from its first call")
                    else:
                        self.attn_checks = getattr(self, "attn_checks", 0) + 1
                return a
            finally:
                if saved is not None:
                    for d_, k, v in saved:
                        if v is _MISSING:
                            d_.pop(k, None)
                        else:
                            d_[k] = v

        with set_checkpoint_early_stop(False):
            return checkpoint(inner, x, use_reentrant=False, preserve_rng_state=False)

    def _moe_chunks(self, n_own: int):
        """Per call: (start row, own rows, every rank's rows of the call) over ``MOE_CHUNK_TOKENS``-row chunks; the
        same number of calls on every rank (the largest rank's). Own rows 0: the call runs on a one-row zero input
        (counted as one row everywhere)."""
        across = self._dp_tokens[1]
        counts = [n_own] if across is None else [int(v) for v in across]
        calls = max(1, max((n + MOE_CHUNK_TOKENS - 1) // MOE_CHUNK_TOKENS for n in counts))
        out = []
        for i in range(calls):
            start = i * MOE_CHUNK_TOKENS
            sizes = [min(max(n - start, 0), MOE_CHUNK_TOKENS) for n in counts]
            own = min(max(n_own - start, 0), MOE_CHUNK_TOKENS)
            ctx = None if across is None else across.new_tensor([max(k, 1) for k in sizes])
            out.append((start, own, ctx))
        return out

    def _replayed_ids(self, mlp, x, slot: int, chunks):
        """R3 router replay: slot ``slot``'s expert ids ``[rows, top_k]`` from its ``RouterReplay``, or None
        (no replay attached, or record). One ``select_indices`` per slot visit on the live ids of all rows, so a
        checkpoint recompute consumes the replay's backward queue once per slot. The decision depends only on the
        replay action (the same on every EP rank), never on this rank's rows."""
        from megatron.lite.primitive.modules.router_replay import RouterReplayAction

        holders = getattr(self, "r3_routers", None)
        rr = None if holders is None else holders[slot].router_replay
        if rr is None or rr.router_replay_action is None:
            return None
        live = []
        with torch.no_grad():
            for start, own, across in chunks:
                if own:
                    with forward_context(self.vllm_config, own, across):
                        live.append(moe_ops.routing(mlp, x[start : start + own])[2])
        if live:
            live = torch.cat(live)
        else:  # no rows on this rank: an empty live table of the replay's width
            backward = rr.router_replay_action == RouterReplayAction.REPLAY_BACKWARD
            pending = rr.replay_backward_list[0] if backward else rr.target_topk_idx
            width = pending.shape[-1] if pending is not None else 1
            live = torch.zeros((0, width), dtype=torch.long, device=x.device)
        ids = rr.select_indices(live)
        return None if rr.router_replay_action == RouterReplayAction.RECORD else ids

    def _moe(self, block, x, slot: int, capture):
        import contextlib

        mlp = block.mlp
        chunks = self._moe_chunks(x.shape[0])
        grad = torch.is_grad_enabled()
        skip_routed = grad and getattr(self, "_recomputing", False)
        masters = () if (self.lora is None or not grad) else self.lora.expert_masters(block.physical)
        replay = self._replayed_ids(mlp, x, slot, chunks)
        outs, ids, dropped = [], [], []
        for start, own, across in chunks:
            # a dropped call's zero row requires grad, so its backward (an EP collective) runs even when nothing
            # trainable feeds the call (no LoRA masters)
            xin = x[start : start + own] if own else x.new_zeros((1, x.shape[1])).requires_grad_(grad)
            dp = (max(own, 1), across)
            forced = replay is not None
            force = contextlib.nullcontext([0])
            if forced:
                # a dropped call's zero row keeps the live routing (-1 ids)
                table = replay[start : start + own] if own else replay.new_full((1, replay.shape[-1]), -1)
                force = moe_ops.forced_routing(mlp, table)
            with force as calls:
                if not grad:
                    with forward_context(self.vllm_config, *dp):
                        y = mlp(xin)
                else:

                    def run(xc, dp=dp):
                        with forward_context(self.vllm_config, *dp):
                            yc = torch.empty_like(xc) if skip_routed else mlp(xc)
                            logits, weights, ids_ = moe_ops.routing(mlp, xc)
                        return yc, weights, ids_, logits

                    cap = {} if capture is not None else None
                    y = moe_ops.moe(mlp, xin, run, cap, self.lora, masters)
                    if not own and not y.requires_grad:  # loud: a missing backward collective would hang the ranks
                        raise RuntimeError("a dropped MoE call's output does not require grad")
                    if cap is not None and own:
                        ids.append(cap["ids"])
            if forced and calls[0] < (1 if not grad or skip_routed else 2):
                raise RuntimeError(f"R3 replay: slot {slot}'s MoE did not route through vLLM's router "
                                   f"({calls[0]} router calls); replay did not happen")
            (outs if own else dropped).append(y)
        # a dropped call's output still enters the graph (as zero rows), so its backward (an EP collective) runs
        # on this rank in step with the other ranks' calls
        parts = outs + [y_[:0] for y_ in dropped]
        out = parts[0] if len(parts) == 1 else torch.cat(parts)
        if capture is not None and grad and ids:
            capture[f"slot{slot:03d}.moe_ids"] = torch.cat(ids)
        return out

    def token_logprobs(self, hidden: torch.Tensor, targets: torch.Tensor, chunk: int = 2048):
        """fp32 log p(targets[i] | hidden[i]), as the rollout reports raw logprobs.

        The rollout (model runner V2) never materializes log_softmax: its fused
        ``compute_token_logprobs`` kernel takes the row max on the BF16 logits,
        sums ``exp`` in fp32 and emits ``logit - max - lse`` at the target id. The
        aten ``log_softmax`` differs from it by an ulp on a few percent of tokens.
        """
        return logprob.token_logprobs(hidden, self.weights.lm_head, targets, chunk,
                                  getattr(self, "rollout_vocab_size", None))

    def forward(self, input_ids: torch.Tensor, seq_lens, labels: torch.Tensor | None = None,
                loss_mask: torch.Tensor | None = None, temperature: float = 1.0,
                calculate_entropy: bool = False) -> dict[str, torch.Tensor]:
        """Packed-sequence trainer forward: ``{"log_probs", "loss"[, "entropy"]}`` per packed position.

        ``log_probs[i]`` = log p(token i+1 | tokens <= i) of its own sequence (0 at each sequence's last
        position), the rollout's raw fp32 logprob. Targets come from ``input_ids`` and ``seq_lens``; ``labels``,
        if given, must equal ``input_ids`` (the caller's unshifted copy). ``loss`` is ``0 * sum``: the policy
        loss is the caller's; ``loss_mask`` is not used. Entropy (metrics only) carries no gradient."""
        if temperature != 1.0:
            raise NotImplementedError("the rollout reports raw logprobs; temperature must be 1.0")
        lens = [int(n) for n in (seq_lens.tolist() if torch.is_tensor(seq_lens) else seq_lens)]
        ids = input_ids.reshape(-1).to(device="cuda", dtype=torch.long)
        if labels is not None and not torch.equal(labels.reshape(-1).to(device=ids.device, dtype=torch.long), ids):
            raise ValueError("glm_loop shifts targets itself: labels must be the unshifted input_ids")
        hidden = self.hidden_states(ids, lens)
        rows, targets, offset = [], [], 0
        for n in lens:
            rows.append(torch.arange(offset, offset + n - 1, device="cuda"))
            targets.append(ids[offset + 1 : offset + n])
            offset += n
        rows = torch.cat(rows)
        lp = self.token_logprobs(hidden[rows], torch.cat(targets))
        out = torch.zeros(ids.numel(), dtype=lp.dtype, device=lp.device).index_put((rows,), lp)
        result = {"log_probs": out, "loss": out.sum() * 0}
        if calculate_entropy:
            with torch.no_grad():
                ent = logprob.entropy(hidden[rows].detach(), self.weights.lm_head,
                                      getattr(self, "rollout_vocab_size", None))
            result["entropy"] = torch.zeros(ids.numel(), dtype=torch.float32, device=lp.device).index_put((rows,), ent)
        return result

    def sequence_logprobs(self, sequences: list[list[int]], capture: dict | None = None,
                          taps: dict | None = None):
        """Per sequence, fp32 logprobs of tokens 1..n-1 (prompt_logprobs layout)."""
        lens = [len(s) for s in sequences]
        ids = torch.tensor([t for s in sequences for t in s], dtype=torch.long, device="cuda")
        hidden = self.hidden_states(ids, lens, capture, taps)
        rows, targets, offset = [], [], 0
        for n in lens:
            rows.append(torch.arange(offset, offset + n - 1, device="cuda"))
            targets.append(ids[offset + 1 : offset + n])
            offset += n
        lp = self.token_logprobs(hidden[torch.cat(rows)], torch.cat(targets))
        return list(lp.split([n - 1 for n in lens]))
