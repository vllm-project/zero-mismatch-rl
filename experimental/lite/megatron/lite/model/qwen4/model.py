"""Ultra-slim single-pass 0-ULP SM100 Qwen4-35B-A3B model for Megatron-Lite / SkyRL."""
from __future__ import annotations

from functools import partial
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

import torch.distributed as dist

from .config import Qwen4Config
from .cp_ops import cp_build_meta, cp_exchange_ngram_context, cp_halo_prepend
from .lora import DEFAULT_QWEN4_LORA_TARGETS, LinearLoRA, apply_qwen4_lora, export_qwen4_lora_state_dict, merge_qwen4_lora, unmerge_qwen4_lora
from .invariant_ops import (
    ik_chunked_logprobs,
    ik_gdn_op,
    ik_hc_block,
    ik_hc_combine,
    ik_moe_op,
    ik_linear,
    ik_qsa_op,
    is_single_pass_bi_available,
)
from .triton_ple import triton_ple_core

_BI_INITIALIZED = False


def ensure_vllm_batch_invariance() -> None:
    global _BI_INITIALIZED
    if _BI_INITIALIZED or os.environ.get("VLLM_BATCH_INVARIANT", "1") != "1":
        return
    try:
        from vllm.model_executor.layers.batch_invariant import init_batch_invariance
        init_batch_invariance()
    except Exception:
        pass
    _BI_INITIALIZED = True


class _WeightHolder(nn.Module):
    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(shape, dtype=dtype))
        self.lora: LinearLoRA | None = None


class Qwen4HyperConnection(nn.Module):
    def __init__(self, cfg: Qwen4Config, use_combine: bool = True) -> None:
        super().__init__()
        h_hc = cfg.hyper_hidden_size
        self.hc_norm = _WeightHolder((h_hc,))
        self.input_mix_weight_down = _WeightHolder((cfg.hc_lowrank, h_hc))
        self.input_mix_weight_up = _WeightHolder((h_hc, cfg.hc_lowrank))
        self.block_inject_weight = _WeightHolder((cfg.hc_count, h_hc)) if use_combine else None


class Qwen4PLEEmbedding(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.cfg = cfg
        num_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
        self.register_buffer("layer_multipliers", torch.zeros(cfg.ngram_size, dtype=torch.int64), persistent=False)
        self.register_buffer("ngram_heads_vocab_sizes", torch.zeros(num_heads, dtype=torch.int64), persistent=False)
        self.register_buffer("ngram_heads_offsets", torch.zeros(num_heads, dtype=torch.int64), persistent=False)
        self._cpu_ngram_table: torch.Tensor | None = None
        self._uva_ngram_table: torch.Tensor | None = None

    def set_cpu_table(self, table: torch.Tensor) -> None:
        self._cpu_ngram_table, self._uva_ngram_table = table, None
        if table.is_pinned():
            try:
                from vllm.platforms import current_platform
                if hasattr(current_platform, "get_accelerator_view_from_cpu_tensor"):
                    self._uva_ngram_table = current_platform.get_accelerator_view_from_cpu_tensor(table)
            except Exception:
                pass

    @torch.no_grad()
    def lookup(
        self, input_ids: torch.Tensor, cu_seqlens: torch.Tensor,
        *, positions: torch.Tensor | None = None, cp_group: dist.ProcessGroup | None = None,
    ) -> torch.Tensor:
        from vllm.models.qwen4_exp.common.ops.ple import ple_ngram_ids
        assert self._cpu_ngram_table is not None, "PLE N-gram CPU table was not loaded"
        dev, num_reqs = input_ids.device, cu_seqlens.numel() - 1
        ctx = torch.full((num_reqs, self.cfg.ngram_size - 1), self.cfg.eos_token_id, dtype=torch.int64, device=dev)
        if cp_group is not None and dist.get_world_size(cp_group) > 1 and positions is not None:
            ctx[0] = cp_exchange_ngram_context(input_ids, positions, cp_group, self.cfg.ngram_size - 1, self.cfg.eos_token_id)
        ids = ple_ngram_ids(
            input_ids=input_ids.to(torch.int64), query_start_loc=cu_seqlens.to(torch.int32), ngram_context=ctx,
            layer_multipliers=self.layer_multipliers.to(dev), ngram_heads_vocab_sizes=self.ngram_heads_vocab_sizes.to(dev),
            ngram_heads_offsets=self.ngram_heads_offsets.to(dev), eos_token_id=self.cfg.eos_token_id,
            heads_per_ngram=self.cfg.heads_per_ngram,
        )
        t = input_ids.numel()
        if self._uva_ngram_table is not None:
            return self._uva_ngram_table.index_select(0, ids.reshape(-1)).view(t, self.cfg.ple_embed_dim).contiguous()
        return self._cpu_ngram_table.index_select(0, ids.cpu().reshape(-1)).view(t, self.cfg.ple_embed_dim).to(dev, non_blocking=True)


class Qwen4PLELayer(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        h_hc = cfg.hyper_hidden_size
        self.key_proj = _WeightHolder((h_hc, cfg.ple_embed_dim))
        self.value_proj = _WeightHolder((cfg.hidden_size, cfg.ple_embed_dim))
        self.norm_key = _WeightHolder((h_hc,))
        self.norm_query = _WeightHolder((h_hc,))
        self.norm_conv = _WeightHolder((h_hc,))
        self.conv1d = _WeightHolder((h_hc, 1, cfg.ple_conv_kernel_size))
        self.ple_embedding = Qwen4PLEEmbedding(cfg)


class Qwen4LinearAttention(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        qkv_dim = 2 * k_dim + v_dim
        self.in_proj_qkv = _WeightHolder((qkv_dim, cfg.hidden_size))
        self.in_proj_z = _WeightHolder((v_dim, cfg.hidden_size))
        self.in_proj_b = _WeightHolder((cfg.linear_num_value_heads, cfg.hidden_size))
        self.in_proj_a = _WeightHolder((cfg.linear_num_value_heads, cfg.hidden_size))
        self.conv1d = _WeightHolder((qkv_dim, 1, cfg.linear_conv_kernel_dim))
        self.A_log = nn.Parameter(torch.empty((cfg.linear_num_value_heads,), dtype=torch.bfloat16))
        self.dt_bias = nn.Parameter(torch.empty((cfg.linear_num_value_heads,), dtype=torch.bfloat16))
        self.norm = _WeightHolder((cfg.linear_value_head_dim,))
        self.out_proj = _WeightHolder((cfg.hidden_size, v_dim))


class Qwen4QSAIndexerWeights(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.index_qk_proj = _WeightHolder(((cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim, cfg.hidden_size))
        self.q_layernorm = _WeightHolder((cfg.indexer_head_dim,))
        self.k_layernorm = _WeightHolder((cfg.indexer_head_dim,))
        if cfg.freeze_dsa_indexer:
            for p in self.parameters():
                p.requires_grad_(False)


class Qwen4QSAAttention(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        self.q_proj = _WeightHolder((2 * cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size))
        self.k_proj = _WeightHolder((kv_dim, cfg.hidden_size))
        self.v_proj = _WeightHolder((kv_dim, cfg.hidden_size))
        self.o_proj = _WeightHolder((cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim))
        self.q_norm = _WeightHolder((cfg.head_dim,))
        self.k_norm = _WeightHolder((cfg.head_dim,))
        self.indexer = Qwen4QSAIndexerWeights(cfg)


class Qwen4ExpertsWeights(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.empty((cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size), dtype=torch.bfloat16))
        self.down_proj = nn.Parameter(torch.empty((cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size), dtype=torch.bfloat16))

    def forward(self, x, w_gate, wsg, wsu, wsd, wseg, ep_group=None, l_sg=None, l_su=None, l_sd=None, l_seg=None) -> torch.Tensor:
        return ik_moe_op(x, w_gate, self.gate_up_proj, self.down_proj, wsg, wsu, wsd, wseg, ep_group=ep_group, lora_sg=l_sg, lora_su=l_su, lora_sd=l_sd, lora_seg=l_seg)


class Qwen4SharedExpertWeights(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.gate_proj = _WeightHolder((cfg.shared_expert_intermediate_size, cfg.hidden_size))
        self.up_proj = _WeightHolder((cfg.shared_expert_intermediate_size, cfg.hidden_size))
        self.down_proj = _WeightHolder((cfg.hidden_size, cfg.shared_expert_intermediate_size))


class Qwen4SparseMoeBlock(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.gate = _WeightHolder((cfg.num_experts, cfg.hidden_size))
        self.experts = Qwen4ExpertsWeights(cfg)
        self.shared_expert = Qwen4SharedExpertWeights(cfg)
        self.shared_expert_gate = _WeightHolder((1, cfg.hidden_size))
        self.ep_group: dist.ProcessGroup | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        se = self.shared_expert
        return self.experts(
            x, self.gate.weight,
            se.gate_proj.weight, se.up_proj.weight, se.down_proj.weight, self.shared_expert_gate.weight,
            self.ep_group, se.gate_proj.lora, se.up_proj.lora, se.down_proj.lora, self.shared_expert_gate.lora,
        )


class Qwen4DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen4Config, layer_idx: int) -> None:
        super().__init__()
        self.cfg, self.layer_idx = cfg, layer_idx
        self.ple = Qwen4PLELayer(cfg) if (layer_idx + 1) in cfg.ple_layer_ids else None
        self.attn_hyper_connection = Qwen4HyperConnection(cfg, use_combine=True)
        self.mlp_hyper_connection = Qwen4HyperConnection(cfg, use_combine=True)
        is_lin = cfg.layer_types[layer_idx] == "linear_attention"
        self.linear_attn = Qwen4LinearAttention(cfg) if is_lin else None
        self.self_attn = None if is_lin else Qwen4QSAAttention(cfg)
        self.mlp = Qwen4SparseMoeBlock(cfg)

    def forward(
        self, hs: torch.Tensor, prev_moe: torch.Tensor | None, prev_inj: torch.Tensor | None,
        input_ids: torch.Tensor, positions: torch.Tensor, cu_seqlens: torch.Tensor, cos_sin_cache: torch.Tensor,
        *, sublayer_gc: bool = False, cp_group: dist.ProcessGroup | None = None, cp_meta: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eps = self.cfg.rms_norm_eps
        gc_sub = sublayer_gc and torch.is_grad_enabled()
        gc_hc = gc_sub and os.environ.get('QWEN4_GC_MOE_ONLY', '0') != '1'

        if self.ple is not None:
            if prev_moe is not None:
                assert prev_inj is not None
                hs = ik_hc_combine(hs, prev_moe, prev_inj)
                prev_moe = prev_inj = None
            use_cp = cp_group is not None and dist.get_world_size(cp_group) > 1
            loc_cu = cp_meta["local_cu"] if (use_cp and cp_meta is not None) else cu_seqlens.to(torch.int32)
            ple_emb = self.ple.ple_embedding.lookup(input_ids, loc_cu, positions=positions, cp_group=cp_group if use_cp else None)
            k_ple = ik_linear(ple_emb, self.ple.key_proj.weight, self.ple.key_proj.lora)
            v_ple = ik_linear(ple_emb, self.ple.value_proj.weight, self.ple.value_proj.lora)
            if use_cp:
                assert cp_meta is not None
                halo = (self.cfg.ple_conv_kernel_size - 1) * self.cfg.ple_conv_dilation
                hs_h = cp_halo_prepend(hs, cp_group, halo)
                kp_h = cp_halo_prepend(k_ple, cp_group, halo)
                vp_h = cp_halo_prepend(v_ple, cp_group, halo)
                hs = triton_ple_core(
                    hs_h, kp_h, vp_h,
                    self.ple.norm_key.weight, self.ple.norm_query.weight, self.ple.norm_conv.weight, self.ple.conv1d.weight,
                    cp_meta["halo_fn"](halo), hc_count=self.cfg.hc_count, dilation=self.cfg.ple_conv_dilation, rms_norm_eps=eps,
                )[halo:].contiguous()
            else:
                hs = triton_ple_core(
                    hs, k_ple, v_ple,
                    self.ple.norm_key.weight, self.ple.norm_query.weight, self.ple.norm_conv.weight, self.ple.conv1d.weight,
                    loc_cu, hc_count=self.cfg.hc_count, dilation=self.cfg.ple_conv_dilation, rms_norm_eps=eps,
                )

        ahc = self.attn_hyper_connection
        ahc_fn = lambda _hs, _pm, _pi: ik_hc_block(
            _hs, ahc.hc_norm.weight, ahc.input_mix_weight_down.weight,
            ahc.block_inject_weight.weight, ahc.input_mix_weight_up.weight, eps, blk=_pm, pinj=_pi,
        )
        hs, block_in, inj = grad_checkpoint(ahc_fn, hs, prev_moe, prev_inj, use_reentrant=False) if gc_hc else ahc_fn(hs, prev_moe, prev_inj)

        if self.linear_attn is not None:
            la = self.linear_attn
            attn_out = ik_gdn_op(
                block_in, la.in_proj_qkv.weight, la.in_proj_z.weight, la.in_proj_b.weight, la.in_proj_a.weight,
                la.conv1d.weight, la.A_log, la.dt_bias, la.norm.weight, la.out_proj.weight, cu_seqlens,
                num_k_heads=self.cfg.linear_num_key_heads, num_v_heads=self.cfg.linear_num_value_heads,
                head_v_dim=self.cfg.linear_value_head_dim, rms_norm_eps=eps,
                cp_group=cp_group, cp_meta=cp_meta,
                l_qkv=la.in_proj_qkv.lora, l_z=la.in_proj_z.lora, l_b=la.in_proj_b.lora, l_a=la.in_proj_a.lora, l_out=la.out_proj.lora,
            )
        else:
            sa = self.self_attn
            assert sa is not None
            attn_out = ik_qsa_op(
                block_in, sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight, sa.indexer.index_qk_proj.weight,
                sa.q_norm.weight, sa.k_norm.weight, sa.indexer.q_layernorm.weight, sa.indexer.k_layernorm.weight, sa.o_proj.weight,
                positions=positions, cu_seqlens=cu_seqlens, cos_sin_cache=cos_sin_cache, rms_norm_eps=eps,
                cp_group=cp_group, cp_meta=cp_meta,
                l_q=sa.q_proj.lora, l_k=sa.k_proj.lora, l_v=sa.v_proj.lora, l_o=sa.o_proj.lora,
            )

        mhc = self.mlp_hyper_connection
        mhc_fn = lambda _hs, _ao, _ij: ik_hc_block(
            _hs, mhc.hc_norm.weight, mhc.input_mix_weight_down.weight,
            mhc.block_inject_weight.weight, mhc.input_mix_weight_up.weight, eps, blk=_ao, pinj=_ij,
        )
        hs, mlp_in, mlp_inj = grad_checkpoint(mhc_fn, hs, attn_out, inj, use_reentrant=False) if gc_hc else mhc_fn(hs, attn_out, inj)
        moe_out = grad_checkpoint(self.mlp, mlp_in, use_reentrant=False) if gc_sub else self.mlp(mlp_in)
        return hs, moe_out, mlp_inj


class _PinnedOffloadPool:
    """Reusable pinned host byte-slab pool + dedicated async C2C copy stream.

    Eliminates per-step malloc/page-fault overhead on Grace-Blackwell NVLink-C2C
    (300+ GB/s pinned async DMA vs ~3 GB/s pageable synchronous copy).
    """

    def __init__(self) -> None:
        self._free: dict[int, list[tuple[torch.Tensor, torch.cuda.Event | None]]] = {}
        self._streams: dict[int, torch.cuda.Stream] = {}

    def get_stream(self, device: torch.device) -> torch.cuda.Stream:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        s = self._streams.get(idx)
        if s is None:
            s = torch.cuda.Stream(device=device)
            self._streams[idx] = s
        return s

    @staticmethod
    def _bucket(nbytes: int) -> int:
        # Round up to 16 MiB granularity so variable RL sequence lengths reuse slabs.
        align = 16 * 1024 * 1024
        return ((nbytes + align - 1) // align) * align

    def acquire(
        self, nbytes: int, copy_stream: torch.cuda.Stream
    ) -> tuple[int, torch.Tensor]:
        b = self._bucket(nbytes)
        # Best-fit reuse: reuse any free slab with ob >= b (up to 2x b) to prevent
        # CachingHostAllocator fragmentation across varlen RL sequence lengths!
        best_ob = None
        for ob, lst in self._free.items():
            if lst and b <= ob <= b * 2:
                if best_ob is None or ob < best_ob:
                    best_ob = ob
        if best_ob is not None:
            buf, done_ev = self._free[best_ob].pop()
            if done_ev is not None:
                copy_stream.wait_event(done_ev)
            return best_ob, buf
        # Evict idle slabs from smaller/unused buckets before pinning new host RAM.
        evicted = False
        for ob in list(self._free.keys()):
            if self._free[ob]:
                for _, ev in self._free.pop(ob):
                    if ev is not None:
                        ev.synchronize()
                evicted = True
        if evicted and hasattr(torch._C, "_host_emptyCache"):
            torch._C._host_emptyCache()
        buf = torch.empty((b,), dtype=torch.uint8, pin_memory=True)
        return b, buf

    def release(
        self, bucket: int, buf: torch.Tensor, done_ev: torch.cuda.Event | None
    ) -> None:
        self._free.setdefault(bucket, []).append((buf, done_ev))

    def clear(self) -> None:
        for ob in list(self._free.keys()):
            for _, ev in self._free.pop(ob):
                if ev is not None:
                    ev.synchronize()
        if hasattr(torch._C, "_host_emptyCache"):
            torch._C._host_emptyCache()


_PINNED_OFFLOAD_POOL = _PinnedOffloadPool()


class _OffloadBlockCheckpoint(torch.autograd.Function):
    """Explicit async pinned-CPU-offloading block checkpoint that preserves
    bi1_visible forward (no_grad) and fast_diff recompute (enable_grad) while
    overlapping NVLink-C2C D2H DMA with GPU compute."""

    @staticmethod
    def forward(ctx, block_fn, offload_min_bytes, *args):
        ctx.block_fn = block_fn
        ctx.offload_info = []
        ctx.d2h_event = None
        copy_stream = None
        ready_ev = None

        for a in args:
            if isinstance(a, torch.Tensor):
                nbytes = a.numel() * a.element_size()
                if a.is_cuda and nbytes >= offload_min_bytes:
                    a_contig = a.detach().contiguous()
                    if copy_stream is None:
                        copy_stream = _PINNED_OFFLOAD_POOL.get_stream(a_contig.device)
                        ready_ev = torch.cuda.Event()
                        ready_ev.record(torch.cuda.current_stream(a_contig.device))
                        copy_stream.wait_event(ready_ev)
                    bucket, slab = _PINNED_OFFLOAD_POOL.acquire(nbytes, copy_stream)
                    cpu_view = slab[:nbytes].view(a_contig.dtype).view(a_contig.shape)
                    with torch.cuda.stream(copy_stream):
                        cpu_view.copy_(a_contig, non_blocking=True)
                    a_contig.record_stream(copy_stream)
                    ctx.offload_info.append(
                        ("cpu", (bucket, slab, cpu_view), a.device, a.requires_grad)
                    )
                else:
                    # Clone tiny views that alias a much larger parent storage so we don't pin VRAM.
                    val = (
                        a.detach().clone()
                        if (a.is_cuda and a.untyped_storage().nbytes() > max(nbytes * 2, 1024 * 1024))
                        else a.detach()
                    )
                    ctx.offload_info.append(("gpu", val, a.device, a.requires_grad))
            else:
                ctx.offload_info.append(("other", a, None, False))

        if copy_stream is not None:
            d2h_ev = torch.cuda.Event()
            d2h_ev.record(copy_stream)
            ctx.d2h_event = d2h_ev

        with torch.no_grad():
            outputs = block_fn(*args)
        return outputs

    @staticmethod
    def backward(ctx, *grad_outputs):
        if ctx.offload_info is None or ctx.block_fn is None:
            raise RuntimeError("_OffloadBlockCheckpoint does not support retain_graph=True (backward already ran)")
        offload_info = ctx.offload_info
        block_fn = ctx.block_fn
        d2h_ev = ctx.d2h_event
        ctx.offload_info = None
        ctx.block_fn = None
        ctx.d2h_event = None
        to_release: list[tuple[int, torch.Tensor]] = []
        dev_used: torch.device | None = None
        try:
            reconstructed = []
            for kind, val, dev, req_grad in offload_info:
                if kind == "cpu":
                    bucket, slab, cpu_view = val
                    cur_stream = torch.cuda.current_stream(dev)
                    if d2h_ev is not None:
                        cur_stream.wait_event(d2h_ev)
                        d2h_ev = None
                    t = torch.empty(cpu_view.shape, dtype=cpu_view.dtype, device=dev)
                    t.copy_(cpu_view, non_blocking=True)
                    to_release.append((bucket, slab))
                    dev_used = dev
                    if req_grad:
                        t.requires_grad_(True)
                    reconstructed.append(t)
                elif kind == "gpu":
                    t = val.detach()
                    if req_grad:
                        t.requires_grad_(True)
                    reconstructed.append(t)
                else:
                    reconstructed.append(val)
            del offload_info
            if to_release and dev_used is not None:
                h2d_ev = torch.cuda.Event()
                h2d_ev.record(torch.cuda.current_stream(dev_used))
                for bucket, slab in to_release:
                    _PINNED_OFFLOAD_POOL.release(bucket, slab, h2d_ev)
                to_release.clear()
            with torch.enable_grad():
                outputs = block_fn(*reconstructed)
            out_req = []
            go_req = []
            for o, g in zip(outputs, grad_outputs):
                if isinstance(o, torch.Tensor) and o.requires_grad and g is not None:
                    out_req.append(o)
                    go_req.append(g)
            if out_req:
                torch.autograd.backward(out_req, go_req)
            grads = [
                t.grad if (isinstance(t, torch.Tensor) and t.requires_grad) else None
                for t in reconstructed
            ]
            return (None, None, *grads)
        finally:
            if to_release:
                ev = torch.cuda.Event()
                if dev_used is not None:
                    ev.record(torch.cuda.current_stream(dev_used))
                for bucket, slab in to_release:
                    _PINNED_OFFLOAD_POOL.release(bucket, slab, ev if dev_used is not None else None)
            ctx.offload_info = None
            ctx.block_fn = None
            ctx.d2h_event = None




class Qwen4LanguageModel(nn.Module):
    def __init__(self, cfg: Qwen4Config, *, bi_mode: bool = True) -> None:
        super().__init__()
        self.cfg, self.bi_mode, self.gradient_checkpointing = cfg, bi_mode, False
        self.embed_tokens = _WeightHolder((cfg.vocab_size, cfg.hidden_size))
        self.layers = nn.ModuleList([Qwen4DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.hyper_connection_mixer = Qwen4HyperConnection(cfg, use_combine=False)
        self._cos_sin_cache: torch.Tensor | None = None
        self.cp_group: dist.ProcessGroup | None = None

    def _get_cos_sin_cache(self, max_pos: int, device: torch.device) -> torch.Tensor:
        needed = max(max_pos + 16, 4096)
        if self._cos_sin_cache is None or self._cos_sin_cache.device != device or self._cos_sin_cache.shape[0] < needed:
            max_len = max(needed, 65536)
            rdim = int(self.cfg.head_dim * self.cfg.partial_rotary_factor)
            inv = 1.0 / (float(self.cfg.rope_theta) ** (torch.arange(0, rdim, 2, dtype=torch.float32, device=device) / float(rdim)))
            freqs = torch.einsum("i,j->ij", torch.arange(max_len, dtype=torch.float32, device=device), inv)
            self._cos_sin_cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype=torch.bfloat16).contiguous()
        return self._cos_sin_cache

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        assert is_single_pass_bi_available(), "Qwen4 single-pass requires SM100 (B200/GB200) and invariant_kernel"
        from invariant_kernel.integrations.transformers.qwen3_8.qsa_checkpoint import checkpoint_context as _qsa_ckpt_ctx

        with torch.amp.autocast("cuda", enabled=False):
            emb = F.embedding(input_ids, self.embed_tokens.weight)
            cp_group = self.cp_group if (self.cp_group is not None and dist.get_world_size(self.cp_group) > 1) else None
            cp_meta = cp_build_meta(positions, cp_group) if cp_group is not None else None
            t_len = int(emb.shape[0])
            t_full = int(cp_meta["full_pos"].shape[0]) if cp_meta is not None else t_len
            max_pos = max(int(cp_meta["full_pos"].max().item()) if (cp_meta is not None and t_full > 0) else t_len, 4096)
            cos_sin = self._get_cos_sin_cache(max_pos, emb.device)
            use_gc = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            use_offload = use_gc and t_len > 131072
            hs = torch.cat([emb] * self.cfg.hc_count, dim=-1)
            prev_moe = prev_inj = None

            if use_offload:
                ob = max(1, int(os.environ.get("QWEN4_ACT_OFFLOAD_BLOCK", "2")))
                tb = int(os.environ.get("QWEN4_OFFLOAD_KEEP_TAIL_BLOCKS", "6"))
                off_min = 32 * 1024 * 1024
                for b0 in range(0, len(self.layers), ob):
                    bl = list(self.layers[b0 : min(b0 + ob, len(self.layers))])
                    def _blk_fn(_hs, _pm, _pi, _bl=bl):
                        for j, ly in enumerate(_bl):
                            if torch.is_grad_enabled() and len(_bl) > 1 and j < len(_bl) - 1:
                                fn = lambda a, b, c, _l=ly: _l(a, b, c, input_ids, positions, cu_seqlens, cos_sin, cp_group=cp_group, cp_meta=cp_meta)
                                kw = {"use_reentrant": False}
                                if ly.self_attn is not None:
                                    kw["context_fn"] = partial(_qsa_ckpt_ctx, min_sequence=2048)
                                _hs, _pm, _pi = grad_checkpoint(fn, _hs, _pm, _pi, **kw)
                            else:
                                _hs, _pm, _pi = ly(_hs, _pm, _pi, input_ids, positions, cu_seqlens, cos_sin, cp_group=cp_group, cp_meta=cp_meta)
                        return _hs, _pm, _pi
                    mb = (1 << 60) if (b0 + ob * tb >= len(self.layers)) else off_min
                    if b0 == 0:
                        hs, prev_moe, prev_inj = _OffloadBlockCheckpoint.apply(
                            lambda _e, _fn=_blk_fn: _fn(torch.cat([_e] * self.cfg.hc_count, dim=-1), None, None),
                            mb, emb,
                        )
                    else:
                        hs, prev_moe, prev_inj = _OffloadBlockCheckpoint.apply(_blk_fn, mb, hs, prev_moe, prev_inj)
            else:
                no_gc_qsa = int(os.environ.get("QWEN4_NO_GC_QSA", "10")) if (use_gc and t_len <= 131072) else 0
                no_gc_gdn = int(os.environ.get("QWEN4_NO_GC_GDN", "4")) if (use_gc and t_len <= 131072) else 0
                qsa_seen = gdn_seen = 0
                for ly in self.layers:
                    if not use_gc:
                        hs, prev_moe, prev_inj = ly(hs, prev_moe, prev_inj, input_ids, positions, cu_seqlens, cos_sin, cp_group=cp_group, cp_meta=cp_meta)
                    else:
                        if ly.self_attn is not None:
                            use_sub = qsa_seen < no_gc_qsa
                            qsa_seen += 1
                        else:
                            use_sub = gdn_seen < no_gc_gdn
                            gdn_seen += 1
                        if use_sub:
                            hs, prev_moe, prev_inj = ly(hs, prev_moe, prev_inj, input_ids, positions, cu_seqlens, cos_sin, sublayer_gc=True, cp_group=cp_group, cp_meta=cp_meta)
                        else:
                            fn = lambda a, b, c, _l=ly: _l(a, b, c, input_ids, positions, cu_seqlens, cos_sin, cp_group=cp_group, cp_meta=cp_meta)
                            kw = {"use_reentrant": False}
                            if ly.self_attn is not None and t_len >= 2048:
                                kw["context_fn"] = partial(_qsa_ckpt_ctx, min_sequence=2048)
                            hs, prev_moe, prev_inj = grad_checkpoint(fn, hs, prev_moe, prev_inj, **kw)

            assert prev_moe is not None and prev_inj is not None
            hm = self.hyper_connection_mixer
            _, final_hidden, _ = ik_hc_block(
                hs, hm.hc_norm.weight, hm.input_mix_weight_down.weight, None, hm.input_mix_weight_up.weight,
                self.cfg.rms_norm_eps, blk=prev_moe, pinj=prev_inj,
            )
            return final_hidden


class _ModelContainer(nn.Module):
    def __init__(self, cfg: Qwen4Config, *, bi_mode: bool = True) -> None:
        super().__init__()
        self.language_model = Qwen4LanguageModel(cfg, bi_mode=bi_mode)


class Qwen4ForCausalLM(nn.Module):
    _no_split_modules = ["Qwen4DecoderLayer"]

    def __init__(self, cfg: Qwen4Config, *, bi_mode: bool | None = None) -> None:
        super().__init__()
        self.bi_mode = (os.environ.get("VLLM_BATCH_INVARIANT", "1") == "1") if bi_mode is None else bool(bi_mode)
        if self.bi_mode:
            ensure_vllm_batch_invariance()
        self.config = cfg
        self.model = _ModelContainer(cfg, bi_mode=self.bi_mode)
        self.lm_head = _WeightHolder((cfg.vocab_size, cfg.hidden_size))

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
        self.model.language_model.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.model.language_model.gradient_checkpointing = False

    def apply_lora(self, *, rank: int = 16, alpha: float = 32.0, dropout: float = 0.0, target_modules=DEFAULT_QWEN4_LORA_TARGETS, freeze_base: bool = True) -> dict[str, int]:
        return apply_qwen4_lora(self, rank=rank, alpha=alpha, dropout=dropout, target_modules=target_modules, freeze_base=freeze_base)

    def merge_lora(self) -> int:
        return merge_qwen4_lora(self)

    def unmerge_lora(self) -> int:
        return unmerge_qwen4_lora(self)

    def export_lora_state_dict(self, *, peft_prefix: str = "base_model.model.") -> dict[str, torch.Tensor]:
        return export_qwen4_lora_state_dict(self, peft_prefix=peft_prefix)

    def set_cp_group(self, cp_group: dist.ProcessGroup | None) -> None:
        self.model.language_model.cp_group = cp_group

    def set_ep_group(self, ep_group: dist.ProcessGroup | None) -> None:
        ep_size = dist.get_world_size(ep_group) if ep_group is not None else 1
        ep_rank = dist.get_rank(ep_group) if ep_group is not None else 0
        e_total = self.config.num_experts
        assert e_total % ep_size == 0, f"num_experts {e_total} not div by ep_size {ep_size}"
        e_local = e_total // ep_size
        s, e = ep_rank * e_local, (ep_rank + 1) * e_local
        for ly in self.model.language_model.layers:
            ly.mlp.ep_group = ep_group if ep_size > 1 else None
            if ep_size > 1:
                ex = ly.mlp.experts
                if ex.gate_up_proj.shape[0] == e_total:
                    ex.gate_up_proj = nn.Parameter(ex.gate_up_proj.detach()[s:e].contiguous(), requires_grad=ex.gate_up_proj.requires_grad)
                    ex.down_proj = nn.Parameter(ex.down_proj.detach()[s:e].contiguous(), requires_grad=ex.down_proj.requires_grad)

    def forward_hidden(self, input_ids: torch.Tensor, positions: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        return self.model.language_model(input_ids, positions, cu_seqlens)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, cu_seqlens: torch.Tensor,
        target_ids: torch.Tensor | None = None, *, temperature: float = 1.0, chunk_size: int = 4096,
        compute_entropy: bool = False, entropy_requires_grad: bool = True,
    ):
        if target_ids is not None:
            return self.forward_logprobs(
                input_ids, positions, cu_seqlens, target_ids,
                temperature=temperature, chunk_size=chunk_size,
                compute_entropy=compute_entropy, entropy_requires_grad=entropy_requires_grad,
            )
        return self.forward_hidden(input_ids, positions, cu_seqlens)

    def forward_logprobs(
        self, input_ids: torch.Tensor, positions: torch.Tensor, cu_seqlens: torch.Tensor, target_ids: torch.Tensor,
        *, temperature: float = 1.0, chunk_size: int = 4096, compute_entropy: bool = False, entropy_requires_grad: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        with torch.amp.autocast("cuda", enabled=False):
            hidden = self.model.language_model(input_ids, positions, cu_seqlens)
            return ik_chunked_logprobs(
                hidden, self.lm_head.weight, target_ids,
                temperature=temperature, chunk_size=max(int(chunk_size or 2048), 4096),
                compute_entropy=compute_entropy, entropy_requires_grad=entropy_requires_grad,
            )
