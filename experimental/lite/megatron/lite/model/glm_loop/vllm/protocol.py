# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Entry point: build the vLLM-primitive GLM Loop trainer model from a HF checkpoint.

Parallelism: TP = ETP = CP = PP = VPP = 1 (the rollout runs TP1; row-parallel reductions change the rounding
otherwise); EP = ``parallel.ep`` mirrors a DP = EP rollout (vLLM's linear expert placement).

Two callers: the offline harnesses call ``build_model(ImplConfig)`` (one rank, EP1) and get the ``GlmLoopModel``;
``MegatronLiteRuntime`` calls ``build_model(model_cfg, impl_cfg=...)`` and gets a ``ModelBundle`` (LoRA-only
trainable, the runtime-owned FSDP2 AdamW on the FP32 masters, the rollout's ``VllmConfig`` in ``extras``).
"""
from __future__ import annotations

import json
import re

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class ImplConfig:
    hf_path: str
    max_model_len: int = 8192  # must equal the rollout's (FlashMLA cache_seqlens)
    lora_rank: int = 0  # LoRA r on the full-weight target set (primitive/lora.py); 0 = no LoRA (harness only)
    lora_init_seed: int | None = None  # PEFT default init (A kaiming-uniform, B = 0)
    lora_alpha: int | None = None  # None = rank; alpha / rank must be a power of two (exact BF16 scaling)
    rollout_vocab_size: int | None = None  # ids >= this are -inf in the rollout's logits (verl OOV mask)
    # Activation recompute (non-reentrant checkpoint per block of slots) in grad mode: True / "full" / ["full"];
    # off: False / [].
    recompute: bool | str | list[str] = False
    recompute_block: int = 1  # slots per checkpointed block (n_blk); a region boundary always opens a block
    block_assert: bool = False  # recompute reruns whole blocks and checks their outputs bitwise
    # Full-weight sync: hf_path holds the served payload (the forward reads only it), base_path the checkpoint W_base
    # the export merges from; LoRA has no forward path (STE backward only, primitive/lora.py).
    full_weight: bool = False
    base_path: str | None = None
    # W0 of the merged targets (master_source.py): "grid" = DQ(checkpoint), "jitter" = fixed in-cell jitter (seed).
    master_source: str = "grid"
    master_seed: int | None = None
    optimizer: str | None = "fsdp2"  # runtime-owned optimizer backend; None = forward only
    parallel: Any = None  # injected by MegatronLiteRuntime
    optimizer_config: Any = None  # injected by MegatronLiteRuntime


_REMOVED_IMPL_KEYS = {
    "ep_size": "use engine.runtime_config.ep (mLite ParallelConfig)",
    "share_dir": "the shared-base route was removed (full-weight sync)",
}


def validate_impl_cfg_keys(impl_cfg: Mapping) -> None:
    stale = {k: v for k, v in _REMOVED_IMPL_KEYS.items() if k in impl_cfg}
    if stale:
        raise ValueError(f"glm_loop impl_cfg keys removed: {stale}")


def _recompute_enabled(spec) -> bool:
    if isinstance(spec, bool):
        return spec
    if spec == "full":
        return True
    if isinstance(spec, (list, tuple)) and list(spec) in ([], ["full"]):
        return bool(spec)
    raise ValueError(f"glm_loop recompute is per slot: True / 'full' / ['full'] or False / []; got {spec!r}")


def _ep(impl_cfg: ImplConfig) -> int:
    return 1 if impl_cfg.parallel is None else impl_cfg.parallel.ep


def _validate_contract(model_cfg, impl_cfg: ImplConfig, world: int) -> None:
    p = impl_cfg.parallel
    sizes = (("tp", p.tp), ("etp", 1 if p.etp is None else p.etp), ("cp", p.cp), ("pp", p.pp),
             ("vpp", 1 if p.vpp is None else p.vpp))
    unsupported = {name: size for name, size in sizes if size != 1}
    if unsupported:
        raise NotImplementedError(f"glm_loop keeps TP/ETP/CP/PP/VPP at one; got {unsupported}")
    n_experts = model_cfg.text.n_routed_experts
    if p.ep <= 0 or n_experts % p.ep:
        raise ValueError(f"EP={p.ep} must divide {n_experts} routed experts")
    if impl_cfg.lora_rank <= 0:
        raise NotImplementedError("glm_loop trains LoRA only (FP8 base frozen)")
    if world != p.ep:  # per-expert factors live on one EP rank; expert data parallelism is not wired
        raise NotImplementedError(f"glm_loop full-weight runs world == ep; got world={world}, ep={p.ep}")
    _recompute_enabled(impl_cfg.recompute)


def build_model_config(hf_path: str):
    from ..config import GlmLoopConfig

    return GlmLoopConfig.from_hf(hf_path)


def _build(cfg, impl_cfg: ImplConfig):
    from .model import GlmLoopModel

    if impl_cfg.full_weight and not impl_cfg.base_path:
        raise ValueError("full_weight needs base_path (the checkpoint W_base; hf_path may hold a served payload)")
    from .master_source import make_master

    master = make_master(impl_cfg.master_source, impl_cfg.master_seed)
    if master.name != "grid" and not (impl_cfg.full_weight and impl_cfg.lora_rank > 0):
        raise ValueError(f"master_source={impl_cfg.master_source!r} needs full_weight and lora_rank > 0")

    model = GlmLoopModel(cfg, max_model_len=impl_cfg.max_model_len, lora_rank=impl_cfg.lora_rank,
                         ep_size=_ep(impl_cfg), recompute=_recompute_enabled(impl_cfg.recompute),
                         lora_alpha=impl_cfg.lora_alpha, full_weight=impl_cfg.full_weight,
                         recompute_block=impl_cfg.recompute_block, block_assert=impl_cfg.block_assert)
    model.base_path = impl_cfg.base_path
    model.master = master
    model.rollout_vocab_size = impl_cfg.rollout_vocab_size
    return model


def build_model(cfg, *, impl_cfg: ImplConfig | None = None):
    if impl_cfg is None:  # harness form: build_model(ImplConfig) -> GlmLoopModel
        return _build(build_model_config(cfg.hf_path), cfg)
    return _bundle(cfg, impl_cfg)


_INNER = re.compile(r"(?:.*\.)?\d+\|mlp\|experts\|(?:gate_proj\|B|up_proj\|B|down_proj\|A)")


def EXPERT_CLASSIFIER(name: str) -> bool:
    """Per-expert inner LoRA factors (EP-local, design 搂1.7) by their name in ``LoraAdapter.params``."""
    return _INNER.fullmatch(name) is not None


def PLACEMENT_FN(name: str) -> list:
    """Checkpoint placements on mLite's meshes: inner factors are sharded over EP (dim 0 = local experts), every
    other factor is replicated."""
    from torch.distributed.tensor import Replicate, Shard

    if EXPERT_CLASSIFIER(name):
        return [Replicate(), Replicate(), Shard(0), Replicate()]
    return [Replicate(), Replicate(), Replicate(), Replicate()]


def checkpoint_module(model):
    """The training state: the LoRA masters. The served weights are rebuilt from the checkpoint ``W_base`` and the
    masters by the export, so they are not saved."""
    return model.lora


def _build_optimizer(model, impl_cfg: ImplConfig, ps):
    """mLite's FSDP2 AdamW over the LoRA masters, without FSDP2 sharding: the frozen weights are the rollout's
    vLLM modules (reload, digests and CUDA graphs address their storage) and the masters are small. Replicated
    factors: SUM over the DP group / world; inner factors: complete on their owner, scaled by expert_dp / dp
    (= 1 / world), their squares summed over EP for the global norm (design 搂1.7)."""
    if impl_cfg.optimizer is None:
        return None
    if impl_cfg.optimizer != "fsdp2":
        raise NotImplementedError(f"glm_loop trains with the runtime-owned fsdp2 optimizer; got {impl_cfg.optimizer!r}")
    cfg = impl_cfg.optimizer_config
    if cfg is None or cfg.optimizer != "adam":
        raise NotImplementedError("glm_loop LoRA supports optimizer=adam only")
    from megatron.lite.primitive.optimizers.fsdp2 import build_fsdp2_adamw

    named = list(model.lora.named_parameters())
    inner = [q for n, q in named if EXPERT_CLASSIFIER(n)]
    replicated = [q for n, q in named if not EXPERT_CLASSIFIER(n)]
    if {id(q) for q in inner} != {id(q) for q in model.lora.inner_parameters()}:
        raise RuntimeError("inner factor classifier differs from the adapter's per-expert factors")
    world = ps.dp_size
    return build_fsdp2_adamw(
        [model.lora], cfg, ps,
        replicated_grad_params=replicated,
        replicated_grad_sync_group=ps.dp_group if world > 1 else None,
        replicated_grad_sync_divisor=float(world),
        expert_sharded_grad_params=inner,
        expert_sharded_grad_scale=float(ps.expert_dp_size) / float(ps.dp_size),
        expert_sharded_grad_norm_group=ps.ep_group if ps.ep_size > 1 else None,
        adamw_foreach=False,
    )


def _forward_step(model, batch) -> dict[str, torch.Tensor]:
    from vllm.config import set_current_vllm_config

    from megatron.lite.model.protocol_utils import add_loss_context_kwargs

    kwargs = {
        "input_ids": batch.input_ids,
        "seq_lens": batch.seq_lens,
        "labels": getattr(batch, "labels", None),
        "loss_mask": getattr(batch, "loss_mask", None),
        "temperature": getattr(batch, "temperature", 1.0),
    }
    add_loss_context_kwargs(kwargs)
    with set_current_vllm_config(model.vllm_config):
        return model(**kwargs)


def router_replay_roots(chunk) -> list:
    """R3 router replay roots: the model's per-slot holders (``GlmLoopModel.r3_routers``), one per layer visit in
    slot order, dense slots included, as the rollout's ``routed_experts`` rows. ``pack_routed_experts`` /
    ``pack_r3_replay_mask`` are the generic ones (TP = CP = 1, no padding)."""
    from megatron.lite.model.protocol_utils import _model_attribute

    holders = _model_attribute(chunk, "r3_routers")
    if holders is None:
        raise ValueError("glm_loop model has no R3 replay holders (r3_routers)")
    return list(holders)


def unpack_forward_output(model, batch, output):
    """Per-position outputs of the packed batch (no padding, no CP) as a jagged tensor, one row per sequence."""
    if output.ndim == 2 and output.shape[0] == 1:
        output = output[0]
    if output.ndim != 1 or output.numel() != batch.total_tokens:
        raise ValueError("glm_loop output does not match the packed batch")
    return torch.nested.nested_tensor_from_jagged(output, offsets=batch.cu_seqlens.to(output.device, torch.int64))


def served_digests(model, digest):
    """Per-tensor ``digest`` of the served-form weights under the rollout's names (the load proof's P(payload))."""
    from .payload import served_digests as _served

    return _served(model, digest)


def release_scratch(model) -> None:
    """Free the vLLM kernel scratch the trainer forward grew (called after each optimizer step)."""
    from .primitive.runtime import release_scratch as _release

    _release()


def base_identity(model):
    """Content identity of the checkpoint ``W_base`` the export merges from."""
    from .payload import base_identity as _identity

    return _identity(model.base_path)


def master_identity(model) -> str:
    """Identity of the master source (``W0`` of the merged targets): stored with every training checkpoint and
    compared on resume; LoRA masters trained on one ``W0`` must not be exported on another."""
    return json.dumps(model.master.provenance(), sort_keys=True)


def _check_placement(model, ps) -> None:
    """The trainer's EP decomposition (mLite ``init_parallel``) is the rollout's: vLLM DP = EP, same EP rank, and
    in every MoE layer the linear expert map (global ``e`` of this rank's range -> local ``e - first``, others -1),
    which also excludes redundant experts."""
    from .primitive.moe.communication import _ep_rank
    from .primitive.moe.module import _expert_map

    pc = model.vllm_config.parallel_config
    vllm_rank = _ep_rank() if ps.ep_size > 1 else 0
    eplb = getattr(pc, "enable_eplb", False)
    if pc.data_parallel_size != ps.ep_size or vllm_rank != ps.ep_rank or eplb:
        raise RuntimeError(f"vLLM DP={pc.data_parallel_size} EP rank={vllm_rank} eplb={eplb} "
                           f"vs parallel.ep={ps.ep_size} ep_rank={ps.ep_rank}")
    if ps.ep_size == 1:
        return
    n = model.cfg.text.n_routed_experts
    per, first = n // ps.ep_size, ps.ep_rank * (n // ps.ep_size)
    want = [e - first if first <= e < first + per else -1 for e in range(n)]
    for block in model.weights.layers:
        if not block.is_moe:
            continue
        emap = _expert_map(block.mlp)
        if emap is None or [int(v) for v in emap.tolist()] != want:
            raise RuntimeError(f"layer {block.physical}: vLLM expert map is not the linear placement of EP rank "
                               f"{ps.ep_rank}")


def _bundle(model_cfg, impl_cfg: ImplConfig):
    """One rank, or ``parallel.ep`` ranks mirroring a DP = EP rollout: every rank
    is a data-parallel rank for the replicated non-expert modules and an EP rank for the routed
    experts. LoRA factors are replicated, except the per-expert inner factors of full-weight mode, which
    live on their expert's EP rank. The optimizer (``_build_optimizer``) sums the replicated gradients over the
    DP ranks and divides by the DP size, the mean that verl's DP loss normalization (``* dp_size / global
    tokens``) expects."""
    import torch.distributed as dist

    from megatron.lite.primitive.bundle import ModelBundle
    from megatron.lite.primitive.modules.lora import freeze_non_lora_params
    from megatron.lite.primitive.parallel import init_parallel

    world = dist.get_world_size()
    _validate_contract(model_cfg, impl_cfg, world)
    model = _build(model_cfg, impl_cfg)  # brings up the vLLM runtime (process groups of the DP = EP rollout)
    ps = init_parallel(impl_cfg.parallel)
    _check_placement(model, ps)
    if impl_cfg.lora_init_seed is not None:
        model.lora.init_peft(impl_cfg.lora_init_seed)
    freeze_non_lora_params(model)
    lora_params = model.lora_parameters()
    if {id(q) for q in model.parameters() if q.requires_grad} != {id(q) for q in lora_params}:
        raise RuntimeError("trainable set differs from the LoRA masters")

    def finalize_grads():
        # Every rank runs the same per-tensor collectives in the optimizer step: a factor this rank's tokens never
        # reached gets a zero gradient, not None.
        for q in lora_params:
            if q.grad is None:
                q.grad = torch.zeros_like(q)

    return ModelBundle(
        chunks=[model],
        parallel_state=ps,
        optimizer=_build_optimizer(model, impl_cfg, ps),
        forward_step=_forward_step,
        finalize_grads=finalize_grads,
        extras={"vllm_config": model.vllm_config, "optimizer_backend": impl_cfg.optimizer},
    )


def export_hf_weights(chunks, model_cfg, ps, target: str | None = None, export_dtype=None, cpu: bool = False,
                      buffer_max_size_bytes: int | None = None, **kwargs):
    """This rank's merged payload in checkpoint format (``payload.py``, ``target="checkpoint"``): the non-expert
    tensors and the routed experts of EP rank ``ps.ep_rank``, one tensor at a time on the GPU (no bucketing here:
    the sender buckets)."""
    del buffer_max_size_bytes
    if target != "checkpoint" or export_dtype is not None or cpu or kwargs:
        raise NotImplementedError(f"glm_loop exports the full-weight payload only (target='checkpoint', on GPU, "
                                  f"checkpoint dtypes); got target={target!r} export_dtype={export_dtype!r} "
                                  f"cpu={cpu} extra={sorted(kwargs)}")
    from vllm.config import set_current_vllm_config

    from .payload import export_rank_payload

    model = chunks[0]
    with set_current_vllm_config(model.vllm_config):
        yield from export_rank_payload(model, ps.ep_rank)
