# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Physical-layer modules and HF FP8 checkpoint loading, byte-identical to vLLM.

Every projection is the vLLM module class the rollout builds (same constructor
arguments, quant config and prefix), loaded through its own ``weight_loader``
by vLLM's DSA ``load_weights`` and post-processed by vLLM's
``process_weights_after_loading``. That gives, by construction, the rollout's
post-load bytes: the checkpoint's 1x32 UE8M0 scales in the DeepGEMM layout for every MXFP8
linear, the BF16 dequant of the indexer ``wk`` and its fused ``wk_weights_proj`` copy, the MegaMoE layout of the
routed (and fused shared) experts, and ``W_UK_T`` / ``W_UV`` from vLLM's ``split_kv_b_proj``.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn

from ...config import GlmLoopConfig
from .runtime import module_build_context

_LM_PREFIX = "model.language_model."


def _slot_prefix(cfg: GlmLoopConfig, physical: int) -> str:
    """vLLM module prefix of the slot that owns ``physical``'s weights."""
    slot = physical if physical < cfg.layout.first_loop_end else physical + cfg.layout.coda_shift
    return f"language_model.model.layers.{slot}"


class Indexer(nn.Module):
    """The weight-holding part of vLLM ``DeepseekV32Indexer``."""

    def __init__(self, hf, quant_config, prefix):
        super().__init__()
        from vllm.model_executor.layers.layernorm import LayerNorm
        from vllm.model_executor.layers.linear import ReplicatedLinear
        from vllm.model_executor.layers.sparse_attn_indexer import init_indexer_wk_weights_proj

        self.n_head = hf.index_n_heads
        self.head_dim = hf.index_head_dim
        self.softmax_scale = self.head_dim**-0.5
        self.wq_b = ReplicatedLinear(
            hf.q_lora_rank, self.head_dim * self.n_head, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.wq_b",
        )
        init_indexer_wk_weights_proj(self, hf.hidden_size, quant_config, prefix)
        self.k_norm = LayerNorm(self.head_dim, eps=1e-6, dtype=torch.float32)

    def process_weights_after_loading(self) -> None:
        from vllm.model_executor.layers.sparse_attn_indexer import fuse_indexer_wk_weights_proj

        fuse_indexer_wk_weights_proj(self)


class Attention(nn.Module):
    """The weight-holding part of vLLM ``DeepseekV32Attention``."""

    def __init__(self, hf, quant_config, prefix, has_indexer):
        super().__init__()
        from vllm.model_executor.layers.layernorm import RMSNorm
        from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
        from vllm.model_executor.models.deepseek_v2 import DeepSeekV2FusedQkvAProjLinear

        self.num_heads = hf.num_attention_heads
        self.q_lora_rank = hf.q_lora_rank
        self.kv_lora_rank = hf.kv_lora_rank
        self.qk_nope_head_dim = hf.qk_nope_head_dim
        self.qk_rope_head_dim = hf.qk_rope_head_dim
        self.qk_head_dim = hf.qk_nope_head_dim + hf.qk_rope_head_dim
        self.v_head_dim = hf.v_head_dim
        self.scaling = self.qk_head_dim**-0.5
        if hf.rope_parameters.get("rope_type", "default") != "default":
            raise NotImplementedError("yarn-scaled MLA softmax scale is not wired")
        self.fused_qkv_a_proj = DeepSeekV2FusedQkvAProjLinear(
            hf.hidden_size, [hf.q_lora_rank, hf.kv_lora_rank + hf.qk_rope_head_dim],
            quant_config=quant_config, prefix=f"{prefix}.fused_qkv_a_proj",
        )
        self.q_a_layernorm = RMSNorm(hf.q_lora_rank, eps=hf.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            hf.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.q_b_proj",
        )
        self.kv_a_layernorm = RMSNorm(hf.kv_lora_rank, eps=hf.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            hf.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False, quant_config=quant_config, prefix=f"{prefix}.kv_b_proj",
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim, hf.hidden_size, bias=False,
            reduce_results=False, quant_config=quant_config, prefix=f"{prefix}.o_proj",
        )
        self.indexer = Indexer(hf, quant_config, f"{prefix}.indexer") if has_indexer else None
        self.W_UK_T: torch.Tensor | None = None
        self.W_UV: torch.Tensor | None = None

    def derive_head_weights(self) -> None:
        """vLLM ``MLAAttention.process_weights_after_loading`` (default branch)."""
        from vllm.model_executor.layers.attention.mla_attention import split_kv_b_proj

        W_UK, W_UV = split_kv_b_proj(
            self.kv_b_proj, torch.bfloat16, self.kv_lora_rank, self.num_heads,
            self.qk_nope_head_dim, self.v_head_dim,
        )
        self.W_UV = W_UV.transpose(0, 1)
        self.W_UK_T = W_UK.permute(1, 2, 0)


class Block(nn.Module):
    """One physical decoder layer (vLLM ``GlmLoopDecoderLayer`` weights)."""

    def __init__(self, cfg: GlmLoopConfig, hf, vllm_config, physical: int):
        super().__init__()
        from vllm.model_executor.layers.layernorm import RMSNorm
        from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE, RoutedScaleMode
        from vllm.models.glm_loop.nvidia.ep_mega_moe import (
            ep_mega_moe_enabled, install_ep_mega_moe, stock_moe_backend,
        )

        from .moe.module import bind_fused_shared

        prefix = _slot_prefix(cfg, physical)
        quant_config = vllm_config.quant_config
        self.physical = physical
        self.self_attn = Attention(
            hf, quant_config, f"{prefix}.self_attn", cfg.has_indexer(physical)
        )
        self.is_moe = cfg.is_moe(physical)
        if self.is_moe:
            if not ep_mega_moe_enabled(vllm_config):
                raise RuntimeError("the trainer's MoE runs on MegaMoE only (runtime.ROLLOUT_KWARGS)")
            with stock_moe_backend(vllm_config):  # as GlmLoopDecoderLayer
                self.mlp = DeepseekV2MoE(
                    config=hf, parallel_config=vllm_config.parallel_config,
                    quant_config=quant_config, reduce_results=False,
                    prefix=f"{prefix}.mlp", routed_scale_mode=RoutedScaleMode.ROUTER,
                )
            moe_config = self.mlp.experts.moe_config
            moe_config.skip_final_all_reduce = (
                not moe_config.moe_parallel_config.use_all2all_kernels
            )
            install_ep_mega_moe(self.mlp, vllm_config, f"{prefix}.mlp")
            bind_fused_shared(self.mlp)
        else:
            self.mlp = DeepseekV2MLP(
                hidden_size=hf.hidden_size, intermediate_size=hf.intermediate_size,
                hidden_act=hf.hidden_act, quant_config=quant_config,
                prefix=f"{prefix}.mlp", reduce_results=False,
            )
        self.input_layernorm = RMSNorm(hf.hidden_size, eps=hf.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hf.hidden_size, eps=hf.rms_norm_eps)


class Weights(nn.Module):
    """All trainer-owned base weights; ``layers`` is indexed by physical layer."""

    def __init__(self, cfg: GlmLoopConfig, vllm_config):
        super().__init__()
        from vllm.model_executor.layers.layernorm import RMSNorm
        from vllm.models.glm_loop.common.mxfp8 import use_mxfp8_weights

        use_mxfp8_weights(vllm_config.quant_config)
        hf = vllm_config.model_config.hf_text_config
        self.config = hf  # read by vLLM's DSA load_weights
        self.num_redundant_experts = 0
        with module_build_context(vllm_config):
            self.layers = nn.ModuleList(
                Block(cfg, hf, vllm_config, p) for p in range(cfg.layout.physical_layers)
            )
            self.norm = RMSNorm(hf.hidden_size, eps=hf.rms_norm_eps)
            self.embed_tokens = nn.Parameter(
                torch.empty(hf.vocab_size, hf.hidden_size), requires_grad=False
            )
            self.lm_head = nn.Parameter(
                torch.empty(hf.vocab_size, hf.hidden_size), requires_grad=False
            )
            self.loop_damp_gates = nn.ModuleList(
                nn.Linear(hf.hidden_size, 1) for _ in range(cfg.layout.cycles)
            )
        for p in self.parameters():
            p.requires_grad_(False)

    def mega_experts(self) -> list:
        """The MegaMoE modules, in layer order (vLLM keeps them outside the module tree)."""
        return [block.mlp._glm_loop_ep_mega.mega for block in self.layers if block.is_moe]


def local_experts(weights: Weights) -> set[int] | None:
    """Global ids of the routed experts this EP rank owns (vLLM's expert map), or
    ``None`` without EP. Non-owned expert tensors are never read from disk; the vLLM
    weight loader would drop them anyway."""
    for block in weights.layers:
        if block.is_moe:
            emap = None
            for m in block.mlp.experts.modules():
                if hasattr(type(m), "expert_map"):
                    emap = m.expert_map
                    break
            if emap is None:
                return None
            return {int(e) for e in (emap >= 0).nonzero().flatten().tolist()}
    return None


def _wanted(name: str, owned: set[int] | None) -> bool:
    if owned is None or ".mlp.experts." not in name:
        return True
    parts = name.split(".mlp.experts.", 1)[1].split(".", 1)
    return not parts[0].isdigit() or int(parts[0]) in owned


def _checkpoint_tensors(hf_path: str, owned: set[int] | None = None):
    from safetensors import safe_open

    index = json.loads((Path(hf_path) / "model.safetensors.index.json").read_text())
    by_file = defaultdict(list)
    for name, f in index["weight_map"].items():
        if _wanted(name, owned):
            by_file[f].append(name)
    for f in sorted(by_file):
        with safe_open(str(Path(hf_path) / f), framework="pt", device="cpu") as h:
            for name in sorted(by_file[f]):
                yield name, h.get_tensor(name)


def load_weights(cfg: GlmLoopConfig, vllm_config) -> Weights:
    """Build the modules and load the HF MXFP8 checkpoint into them."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v32.nvidia.model import DeepseekV32Model
    from vllm.models.glm_loop.common.mxfp8 import remap_mxfp8_scales
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm.model_executor.model_loader.reload import record_metadata_for_reloading

    from .moe.module import refill_mega_in_place

    weights = Weights(cfg, vllm_config)
    with set_current_vllm_config(vllm_config), torch.device("cuda"):  # the reload materializes on this device
        record_metadata_for_reloading(weights)  # full-weight sync reloads the payload layer by layer (payload.py)
    n_phys = cfg.layout.physical_layers
    extra = {}
    owned = local_experts(weights)

    def layer_stream():
        for name, tensor in _checkpoint_tensors(cfg.hf_path, owned):
            if name.startswith(_LM_PREFIX + "layers."):
                local = name[len(_LM_PREFIX):]
                if int(local.split(".")[1]) >= n_phys:
                    continue  # MTP layers: dropped as vLLM does
                yield local, tensor
            elif name.startswith(_LM_PREFIX) or name.startswith("lm_head.") or name.startswith(
                "loop_region_gate_"
            ):
                extra[name] = tensor

    # vLLM's loader loads and post-processes under the model dtype: tensors created there without a dtype take it
    with set_current_vllm_config(vllm_config), set_default_torch_dtype(vllm_config.model_config.dtype):
        loaded = DeepseekV32Model.load_weights(
            weights, remap_mxfp8_scales(layer_stream(), vllm_config.quant_config)
        )
    missing = {n for n, _ in weights.named_parameters() if n.startswith("layers.")} - loaded
    if missing:
        raise RuntimeError(f"unloaded layer parameters: {sorted(missing)[:8]}")

    with torch.no_grad():
        weights.embed_tokens.copy_(extra.pop(_LM_PREFIX + "embed_tokens.weight"))
        weights.norm.weight.copy_(extra.pop(_LM_PREFIX + "norm.weight"))
        weights.lm_head.copy_(extra.pop("lm_head.weight"))
        for c, gate in enumerate(weights.loop_damp_gates):
            gate.weight.copy_(extra.pop(f"loop_region_gate_1_{c}.weight"))
            gate.bias.copy_(extra.pop(f"loop_region_gate_1_{c}.bias"))
    leftover = [n for n in extra if not n.startswith(_LM_PREFIX + "visual")]
    if leftover:
        raise RuntimeError(f"unused checkpoint tensors: {leftover[:8]}")

    with set_current_vllm_config(vllm_config), set_default_torch_dtype(vllm_config.model_config.dtype):
        process_weights_after_loading(weights, vllm_config.model_config, torch.device("cuda"))
        for block in weights.layers:
            block.self_attn.derive_head_weights()
            if block.is_moe:
                refill_mega_in_place(block.mlp)
    return weights
