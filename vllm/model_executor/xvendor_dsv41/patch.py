# SPDX-License-Identifier: Apache-2.0
# Idempotent runtime installer for Cross-Vendor Lossless 0-Bit-Diff DeepSeek-V4.1-Flash.
# Hooks vLLM before vendor quant preshufflers so BOTH H200 (v0.35) and MI350X (v0.33+)
# convert raw checkpoint weights identically into 7+7+4 CSR + raw MXFP4 experts.
from __future__ import annotations

import logging
import os
import types
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn

from .loader import (
    XVendorDenseWeight,
    XVendorGroupedDenseWeight,
    build_exact_dsv4_cos_sin_cache,
    build_exact_mhc_broadcast_weight,
    extract_mxfp8_weight_and_scale,
    load_xvendor_ext,
)
from .runtime import (
    xvendor_compute_logits,
    xvendor_compute_token_logprobs,
    xvendor_compute_topk_scores,
    xvendor_greedy_argmax,
    xvendor_model_forward,
)

logger = logging.getLogger("vllm.xvendor_dsv41")
_INSTALLED = False


def _is_dsv41_llm(mod: nn.Module) -> bool:
    cls_name = type(mod).__name__
    if "DeepseekV41" in cls_name and hasattr(mod, "model") and hasattr(mod, "lm_head"):
        return True
    inner = getattr(mod, "model", None)
    if inner is not None and type(inner).__name__ == "DeepseekV4Model":
        if hasattr(inner, "layers") and len(inner.layers) > 0:
            first = inner.layers[0]
            if hasattr(first, "hc_attn_fn") and hasattr(first, "attn"):
                return True
    return False


def _unwrap_dsv41_causal_lm(model: nn.Module) -> nn.Module | None:
    """Return the underlying DeepseekV41LLMForCausalLM (unwrapping VL wrapper if present)."""
    if _is_dsv41_llm(model):
        return model
    lm = getattr(model, "language_model", None)
    if lm is not None and _is_dsv41_llm(lm):
        return lm
    return None


def _collect_xvendor_skip_modules(causal_lm: nn.Module) -> tuple[
    list[tuple[str, nn.Module]],
    list[tuple[str, nn.Module]],
    set[int],
]:
    """Identify all Dense MXFP8 linears and Routed MXFP4 MoE containers to intercept."""
    dense_mods: list[tuple[str, nn.Module]] = []
    moe_mods: list[tuple[str, nn.Module]] = []
    skip_ids: set[int] = set()

    inner = causal_lm.model
    for idx in range(inner.start_layer, inner.end_layer):
        layer = inner.layers[idx]

        # Attention Dense MXFP8 linears: fused_wqa_wkv, wq_b, wo_a (grouped), wo_b, indexer.wq_b
        attn = layer.attn
        for sub_name, sub in (
            (f"L{idx}.attn.fused_wqa_wkv", attn.fused_wqa_wkv),
            (f"L{idx}.attn.wq_b", attn.wq_b),
            (f"L{idx}.attn.wo_a", attn.wo_a),
            (f"L{idx}.attn.wo_b", attn.wo_b),
        ):
            dense_mods.append((sub_name, sub))
            skip_ids.add(id(sub))

        if getattr(attn, "indexer", None) is not None:
            dense_mods.append((f"L{idx}.attn.indexer.wq_b", attn.indexer.wq_b))
            skip_ids.add(id(attn.indexer.wq_b))

        # Engram Dense MXFP8 linear: engram.wkv (L1, L14)
        if getattr(layer, "engram", None) is not None:
            dense_mods.append((f"L{idx}.engram.wkv", layer.engram.wkv))
            skip_ids.add(id(layer.engram.wkv))

        # Shared Experts Dense MXFP8 linears: gate_up_proj, down_proj
        ffn = layer.ffn
        shared = getattr(ffn, "shared_experts", None)
        if shared is not None:
            dense_mods.append(
                (f"L{idx}.ffn.shared.gate_up_proj", shared.gate_up_proj)
            )
            dense_mods.append((f"L{idx}.ffn.shared.down_proj", shared.down_proj))
            skip_ids.add(id(shared.gate_up_proj))
            skip_ids.add(id(shared.down_proj))

        # Routed MXFP4 Experts: keep raw checkpoint nibbles & scales (NO preshuffle!)
        experts = getattr(ffn, "experts", None)
        if experts is not None:
            routed = getattr(experts, "routed_experts", experts)
            moe_mods.append((f"L{idx}.ffn.routed_experts", routed))
            skip_ids.add(id(routed))
            skip_ids.add(id(experts))

    return dense_mods, moe_mods, skip_ids


def _encode_dsv41_xvendor_weights(
    causal_lm: nn.Module, target_device: torch.device
) -> None:
    """Convert raw DS4.1 checkpoint weights to unified cross-vendor 7+7+4 CSR + raw MXFP4."""
    load_xvendor_ext()
    dense_mods, moe_mods, _ = _collect_xvendor_skip_modules(causal_lm)

    n_dense = 0
    n_grouped = 0
    for name, mod in dense_mods:
        extracted = extract_mxfp8_weight_and_scale(mod)
        if extracted is None:
            raise RuntimeError(
                f"[xvendor_dsv41] Expected raw MXFP8 weight+scale on {name}, "
                f"got weight={getattr(mod, 'weight', None) and (mod.weight.shape, mod.weight.dtype)}"
            )
        W, Ws, wsr = extracted
        W_dev = W.detach().to(device=target_device)
        Ws_dev = Ws.detach().to(device=target_device)

        if name.endswith(".wo_a"):
            n_groups = int(getattr(mod, "n_local_groups", 8))
            mod._xv_grouped_dense = XVendorGroupedDenseWeight.from_raw(
                W_dev, Ws_dev, n_groups=n_groups, w_scale_rows=wsr
            )
            n_grouped += 1
        else:
            mod._xv_dense = XVendorDenseWeight.from_raw(W_dev, Ws_dev, wsr)
            n_dense += 1

        # Free original parameter handles (raw bytes now live directly in _xv_dense / _xv_grouped_dense -> 1.00x VRAM!)
        mod.weight = nn.Parameter(
            torch.empty(0, dtype=W.dtype, device=target_device), requires_grad=False
        )
        if hasattr(mod, "weight_scale") and mod.weight_scale is not None:
            mod.weight_scale = nn.Parameter(
                torch.empty(0, dtype=Ws.dtype, device=target_device),
                requires_grad=False,
            )
        if hasattr(mod, "weight_scale_inv") and mod.weight_scale_inv is not None:
            mod.weight_scale_inv = nn.Parameter(
                torch.empty(0, dtype=Ws.dtype, device=target_device),
                requires_grad=False,
            )

    # Ensure Routed MXFP4 weights & scales are contiguous uint8 on target_device
    n_moe = 0
    for name, routed in moe_mods:
        for attr in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            p = getattr(routed, attr, None)
            if p is None:
                raise RuntimeError(f"[xvendor_dsv41] Missing {attr} on {name}")
            t = p.detach().to(device=target_device).contiguous().view(torch.uint8)
            setattr(routed, attr, nn.Parameter(t, requires_grad=False))
        n_moe += 1

    # Rebuild exact CPU float64 -> float32 RoPE tables & Layer-0 mHC broadcast weights
    inner = causal_lm.model
    rope_digests: set[str] = set()
    for idx in range(inner.start_layer, inner.end_layer):
        layer = inner.layers[idx]
        attn = layer.attn
        cs = build_exact_dsv4_cos_sin_cache(attn.rotary_emb, target_device)
        attn.rotary_emb.cos_sin_cache = cs
        if getattr(attn, "indexer_rotary_emb", None) is not None:
            if attn.indexer_rotary_emb is attn.rotary_emb:
                attn.indexer_rotary_emb.cos_sin_cache = cs
            else:
                attn.indexer_rotary_emb.cos_sin_cache = build_exact_dsv4_cos_sin_cache(
                    attn.indexer_rotary_emb, target_device
                )
        # Disable vendor-only fast paths on layer
        if hasattr(layer, "mono"):
            layer.mono = None
        if hasattr(layer, "fuse_mhc_all_reduce"):
            layer.fuse_mhc_all_reduce = False
        if getattr(layer, "engram", None) is not None:
            layer.engram._batch = None

        if idx == inner.start_layer:
            layer.hc_attn_fn_broadcast = build_exact_mhc_broadcast_weight(
                layer.hc_attn_fn, int(layer.hc_mult), int(layer.hidden_size)
            )
        import hashlib

        if len(rope_digests) < 4:
            rope_digests.add(
                hashlib.sha256(
                    cs[:64].detach().cpu().view(torch.uint8).numpy().tobytes()
                ).hexdigest()[:16]
            )

    # Disable vendor-specific shortcuts on model
    if hasattr(inner, "engram_batch"):
        inner.engram_batch = None
    if hasattr(inner, "decoder_replay_layers"):
        inner.decoder_replay_layers = None
    if hasattr(inner, "decoder_replay_start"):
        inner.decoder_replay_start = inner.end_layer
    if hasattr(causal_lm, "specialized_decode"):
        causal_lm.specialized_decode = None
    if hasattr(causal_lm, "specialized_decode_config"):
        causal_lm.specialized_decode_config = None

    # Bind unified cross-vendor forward & compute_logits onto this model instance
    inner.forward = types.MethodType(xvendor_model_forward, inner)
    causal_lm.compute_logits = types.MethodType(xvendor_compute_logits, causal_lm)
    causal_lm._xvendor_bi_active = True

    torch.cuda.empty_cache()
    logger.warning(
        "[xvendor_dsv41] Installed lossless V2.5 0-diff runtime on %s: "
        "%d raw-E4M3 dense + %d batched_wo_a (G=8, 0 CSR!) + %d worklist MXFP4 MoE layers; "
        "RoPE64 digests=%s",
        type(causal_lm).__name__,
        n_dense,
        n_grouped,
        n_moe,
        sorted(rope_digests),
    )



def _apply_xvendor_step1_delta(
    model: nn.Module,
    causal_lm: nn.Module,
    delta_dir: str,
) -> None:
    """Apply mLite Step-1 release delta safetensors in-place via model.load_weights()
    and verify GPU post-reload tensor SHA-256s against step1_release_manifest.json."""
    import glob
    import hashlib
    import json
    from safetensors.torch import safe_open

    files = sorted(glob.glob(os.path.join(delta_dir, "delta_*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No delta_*.safetensors found in {delta_dir}")

    manifest_path = os.environ.get("VLLM_XVENDOR_STEP1_MANIFEST_JSON")
    manifest_tensors = {}
    if manifest_path and os.path.isfile(manifest_path):
        manifest_tensors = json.loads(
            open(manifest_path, encoding="utf-8").read()
        ).get("tensors", {})

    def _sha256(t: torch.Tensor) -> str:
        raw = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()

    disk_verified = 0
    disk_mismatches = 0
    sample_expected: dict[str, str] = {}
    yielded_keys: list[str] = []

    def _iter_delta():
        nonlocal disk_verified, disk_mismatches
        for fp in files:
            with safe_open(fp, framework="pt", device="cpu") as f:
                for k in f.keys():
                    t = f.get_tensor(k)
                    if k in manifest_tensors:
                        got = _sha256(t)
                        exp = manifest_tensors[k]["sha256"]
                        if got == exp:
                            disk_verified += 1
                        else:
                            disk_mismatches += 1
                        if k in (
                            "norm.weight",
                            "head.weight",
                            "embed.weight",
                            "layers.0.attn_norm.weight",
                            "layers.0.ffn_norm.weight",
                            "layers.39.attn_norm.weight",
                            "layers.39.ffn_norm.weight",
                            "layers.0.hc_attn_scale",
                            "layers.39.hc_ffn_scale",
                        ):
                            sample_expected[k] = exp
                    yielded_keys.append(k)
                    yield k, t

    # DeepseekV41ForConditionalGeneration wraps causal_lm under `language_model`;
    # causal_lm.load_weights consumes native release keys (`layers.0.*`, `embed.weight`, etc.).
    loaded = model.load_weights(_iter_delta())
    if disk_mismatches != 0:
        raise RuntimeError(
            f"[xvendor_dsv41] Step-1 delta disk SHA-256 mismatches: {disk_mismatches}"
        )

    # Verify post-reload LIVE GPU parameter bytes for sampled replicated weights!
    gpu_checks: dict[str, dict[str, Any]] = {}
    gpu_mismatches = 0
    param_map = dict(causal_lm.named_parameters())
    key_to_vllm_candidates = {
        "norm.weight": ("model.norm.weight",),
        "head.weight": ("lm_head.weight",),
        "embed.weight": ("model.embed_tokens.weight",),
        "layers.0.attn_norm.weight": ("model.layers.0.attn_norm.weight", "model.layers.0.input_layernorm.weight"),
        "layers.0.ffn_norm.weight": ("model.layers.0.ffn_norm.weight", "model.layers.0.post_attention_layernorm.weight"),
        "layers.39.attn_norm.weight": ("model.layers.39.attn_norm.weight", "model.layers.39.input_layernorm.weight"),
        "layers.39.ffn_norm.weight": ("model.layers.39.ffn_norm.weight", "model.layers.39.post_attention_layernorm.weight"),
        "layers.0.hc_attn_scale": ("model.layers.0.hc_attn_scale",),
        "layers.39.hc_ffn_scale": ("model.layers.39.hc_ffn_scale",),
    }
    for k, exp_sha in sample_expected.items():
        for cand in key_to_vllm_candidates.get(k, ()):
            if cand in param_map:
                got_sha = _sha256(param_map[cand].data)
                ok = got_sha == exp_sha
                if not ok:
                    gpu_mismatches += 1
                gpu_checks[k] = {"vllm_param": cand, "expected": exp_sha, "got": got_sha, "ok": ok}
                break

    if gpu_mismatches != 0:
        raise RuntimeError(
            f"[xvendor_dsv41] Step-1 post-reload GPU SHA-256 mismatches: {gpu_mismatches} ({gpu_checks})"
        )

    rank = 0
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
    proof_path = os.environ.get("VLLM_XVENDOR_RELOAD_PROOF_JSON")
    if proof_path and rank == 0:
        proof = {
            "delta_dir": delta_dir,
            "num_delta_files": len(files),
            "yielded_tensors": len(yielded_keys),
            "loaded_params_count": len(loaded) if loaded is not None else 0,
            "disk_sha_verified": disk_verified,
            "disk_sha_mismatches": disk_mismatches,
            "gpu_post_reload_checks": gpu_checks,
            "gpu_post_reload_mismatches": gpu_mismatches,
        }
        with open(proof_path, "w", encoding="utf-8") as wf:
            json.dump(proof, wf, indent=2)
    if rank == 0:
        logger.info(
            "[xvendor_dsv41] Step-1 delta reloaded: files=%d yielded=%d loaded=%d "
            "disk_sha_ok=%d gpu_sha_ok=%d/%d",
            len(files),
            len(yielded_keys),
            len(loaded) if loaded is not None else 0,
            disk_verified,
            len(gpu_checks) - gpu_mismatches,
            len(gpu_checks),
        )


def _verify_post_reload_gpu_shas(
    causal_lm: nn.Module,
    sample_expected: dict[str, str],
) -> tuple[dict[str, dict[str, Any]], int]:
    """Verify post-reload LIVE GPU parameter bytes for BF16/FP32 & MXFP8 weights."""
    import hashlib

    def _sha256(t: torch.Tensor) -> str:
        raw = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()

    gpu_checks: dict[str, dict[str, Any]] = {}
    gpu_mismatches = 0
    param_map = dict(causal_lm.named_parameters())
    key_to_vllm_candidates = {
        "norm.weight": ("model.norm.weight",),
        "head.weight": ("lm_head.weight",),
        "embed.weight": ("model.embed_tokens.weight",),
        "layers.0.attn_norm.weight": (
            "model.layers.0.attn_norm.weight",
            "model.layers.0.input_layernorm.weight",
        ),
        "layers.0.ffn_norm.weight": (
            "model.layers.0.ffn_norm.weight",
            "model.layers.0.post_attention_layernorm.weight",
        ),
        "layers.39.attn_norm.weight": (
            "model.layers.39.attn_norm.weight",
            "model.layers.39.input_layernorm.weight",
        ),
        "layers.39.ffn_norm.weight": (
            "model.layers.39.ffn_norm.weight",
            "model.layers.39.post_attention_layernorm.weight",
        ),
        "layers.0.hc_attn_scale": ("model.layers.0.hc_attn_scale",),
        "layers.39.hc_ffn_scale": ("model.layers.39.hc_ffn_scale",),
        "layers.0.attn.wo_b.weight": ("model.layers.0.attn.wo_b.weight",),
        "layers.39.attn.wo_b.weight": ("model.layers.39.attn.wo_b.weight",),
        "layers.1.engram.wkv.weight": ("model.layers.1.engram.wkv.weight",),
    }
    for k, exp_sha in sample_expected.items():
        for cand in key_to_vllm_candidates.get(k, ()):
            if cand in param_map:
                got_sha = _sha256(param_map[cand].data)
                ok = got_sha == exp_sha
                if not ok:
                    gpu_mismatches += 1
                gpu_checks[k] = {
                    "vllm_param": cand,
                    "expected": exp_sha,
                    "got": got_sha,
                    "ok": ok,
                }
                break
    return gpu_checks, gpu_mismatches


def _detect_local_expert_ids(causal_lm: nn.Module) -> set[int] | None:
    """Detect global expert IDs owned by this EP rank (falls back to contiguous EP slice)."""
    inner = getattr(causal_lm, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if layers:
        for layer in layers:
            ffn = getattr(layer, "ffn", None)
            experts = getattr(ffn, "experts", None) if ffn is not None else None
            routed = getattr(experts, "routed_experts", experts) if experts is not None else None
            emap = getattr(routed, "expert_map", None) if routed is not None else None
            if isinstance(emap, torch.Tensor) and emap.numel() > 0:
                vals = emap.detach().cpu().tolist()
                return {gid for gid, lid in enumerate(vals) if int(lid) >= 0}
    ep_rank, ep_size = 0, 1
    try:
        from vllm.distributed import get_ep_group

        ep_g = get_ep_group()
        ep_rank = int(ep_g.rank_in_group)
        ep_size = int(ep_g.world_size)
    except Exception:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            ep_rank = int(torch.distributed.get_rank())
            ep_size = int(torch.distributed.get_world_size())
    if ep_size <= 1:
        return None
    cfg = getattr(causal_lm, "config", None)
    num_experts = int(
        getattr(cfg, "n_routed_experts", None)
        or getattr(cfg, "num_experts", None)
        or 384
    )
    if num_experts % ep_size != 0:
        return None
    per_rank = num_experts // ep_size
    lo = ep_rank * per_rank
    return set(range(lo, lo + per_rank))


def _apply_xvendor_sparse_delta(
    model: nn.Module,
    causal_lm: nn.Module,
    model_config: Any,
    sparse_delta_dir: str,
) -> None:
    """Apply `vllm#373 sparse_disk/2` compressed XOR delta with fail-closed SHA-256 verification."""
    import json
    import time

    from .sparse_delta import extract_expert_id, iter_reconstructed_sparse_delta_dir

    t0 = time.perf_counter()
    base_model_dir = (
        os.environ.get("VLLM_XVENDOR_BASE_MODEL_DIR")
        or getattr(model_config, "model", None)
        or ""
    )
    if not base_model_dir or not os.path.isdir(base_model_dir):
        raise FileNotFoundError(
            f"[xvendor_dsv41] sparse_disk/2 reload requires valid base model dir, got {base_model_dir!r}"
        )

    local_experts = _detect_local_expert_ids(causal_lm)

    def _key_filter(name: str) -> bool:
        if local_experts is None:
            return True
        eid = extract_expert_id(name)
        return eid is None or eid in local_experts

    sample_keys = {
        "norm.weight",
        "head.weight",
        "embed.weight",
        "layers.0.attn_norm.weight",
        "layers.0.ffn_norm.weight",
        "layers.39.attn_norm.weight",
        "layers.39.ffn_norm.weight",
        "layers.0.hc_attn_scale",
        "layers.39.hc_ffn_scale",
        "layers.0.attn.wo_b.weight",
        "layers.39.attn.wo_b.weight",
        "layers.1.engram.wkv.weight",
    }
    sample_expected: dict[str, str] = {}
    recon_stats: dict[str, Any] = {}
    yielded_count = 0

    def _iter_reconstructed():
        nonlocal yielded_count
        for k, t, target_sha in iter_reconstructed_sparse_delta_dir(
            sparse_delta_dir,
            base_model_dir,
            verify_sha256=True,
            key_filter=_key_filter,
            stats_out=recon_stats,
        ):
            if k in sample_keys:
                sample_expected[k] = target_sha
            yielded_count += 1
            yield k, t

    loaded = model.load_weights(_iter_reconstructed())
    gpu_checks, gpu_mismatches = _verify_post_reload_gpu_shas(causal_lm, sample_expected)
    if gpu_mismatches != 0:
        raise RuntimeError(
            f"[xvendor_dsv41] sparse_disk/2 post-reload GPU SHA-256 mismatches: "
            f"{gpu_mismatches} ({gpu_checks})"
        )

    elapsed_s = time.perf_counter() - t0
    rank = 0
    world = 1
    gather_group = None
    try:
        from vllm.distributed import get_ep_group

        ep_g = get_ep_group()
        rank = int(ep_g.rank_in_group)
        world = int(ep_g.world_size)
        gather_group = getattr(ep_g, "cpu_group", None) or getattr(ep_g, "device_group", None)
    except Exception:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = int(torch.distributed.get_rank())
            world = int(torch.distributed.get_world_size())

    per_rank_report = {
        "rank": rank,
        "yielded_tensors": yielded_count,
        "loaded_params_count": len(loaded) if loaded is not None else 0,
        "base_sha_verified": int(recon_stats.get("base_sha_verified", 0)),
        "target_sha_verified": int(recon_stats.get("target_sha_verified", 0)),
        "dense_entries": int(recon_stats.get("dense_entries", 0)),
        "sparse_entries": int(recon_stats.get("sparse_entries", 0)),
        "entries_total_in_dir": int(recon_stats.get("entries_total", 0)),
        "entries_filtered_out": int(recon_stats.get("entries_filtered_out", 0)),
        "gpu_post_reload_checks_count": len(gpu_checks),
        "gpu_post_reload_mismatches": gpu_mismatches,
        "reload_s": round(elapsed_s, 3),
    }
    all_reports = [per_rank_report]
    if world > 1 and gather_group is not None:
        try:
            gathered: list[Any] = [None for _ in range(world)]
            torch.distributed.all_gather_object(gathered, per_rank_report, group=gather_group)
            all_reports = gathered
        except Exception as exc:
            logger.warning("[xvendor_dsv41] all_gather_object reload proof warning: %s", exc)

    proof_path = os.environ.get("VLLM_XVENDOR_RELOAD_PROOF_JSON")
    if proof_path and rank == 0:
        proof = {
            "format": "sparse_disk/2",
            "sparse_delta_dir": sparse_delta_dir,
            "base_model_dir": base_model_dir,
            "num_delta_files": int(recon_stats.get("num_files", 0)),
            "compressed_disk_bytes": int(recon_stats.get("compressed_disk_bytes", 0)),
            "entries_total_in_dir": int(recon_stats.get("entries_total", 0)),
            "rank0_yielded_tensors": yielded_count,
            "rank0_loaded_params_count": len(loaded) if loaded is not None else 0,
            "base_sha_verified_rank0": int(recon_stats.get("base_sha_verified", 0)),
            "target_sha_verified_rank0": int(recon_stats.get("target_sha_verified", 0)),
            "base_sha_mismatches": 0,
            "target_sha_mismatches": 0,
            "gpu_post_reload_checks": gpu_checks,
            "gpu_post_reload_mismatches": gpu_mismatches,
            "per_rank_summary": all_reports,
            "reload_s": round(elapsed_s, 3),
        }
        with open(proof_path, "w", encoding="utf-8") as wf:
            json.dump(proof, wf, indent=2)
    if rank == 0:
        logger.info(
            "[xvendor_dsv41] sparse_disk/2 Step-1 delta reloaded in %.2fs: files=%d "
            "compressed=%.2fMiB rank0_verified=%d/%d gpu_sha_ok=%d/%d",
            elapsed_s,
            int(recon_stats.get("num_files", 0)),
            int(recon_stats.get("compressed_disk_bytes", 0)) / (1024 * 1024),
            int(recon_stats.get("target_sha_verified", 0)),
            int(recon_stats.get("entries_total", 0)),
            len(gpu_checks) - gpu_mismatches,
            len(gpu_checks),
        )


def _patched_process_weights_after_loading(
    orig_fn: Any,
    model: nn.Module,
    model_config: Any,
    target_device: torch.device,
) -> None:
    causal_lm = _unwrap_dsv41_causal_lm(model)
    if causal_lm is None:
        return orig_fn(model, model_config, target_device)

    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.model_loader.utils import device_loading_context
    from vllm.model_executor.model_loader.weight_tying import (
        maybe_retie_word_embeddings,
    )

    maybe_retie_word_embeddings(model, model_config)

    sparse_delta_dir = os.environ.get("VLLM_XVENDOR_SPARSE_DELTA_DIR")
    delta_dir = os.environ.get("VLLM_XVENDOR_STEP1_DELTA_DIR")
    if sparse_delta_dir and os.path.isdir(sparse_delta_dir):
        _apply_xvendor_sparse_delta(model, causal_lm, model_config, sparse_delta_dir)
    elif delta_dir and os.path.isdir(delta_dir):
        _apply_xvendor_step1_delta(model, causal_lm, delta_dir)

    # 1. Intercept and encode ALL DS4.1 Dense MXFP8 & Routed MXFP4 weights BEFORE
    #    any vendor quant_method preshuffler can touch them!
    _, _, skip_ids = _collect_xvendor_skip_modules(causal_lm)
    _encode_dsv41_xvendor_weights(causal_lm, target_device)

    # 2. Run quant_method.process_weights_after_loading ONLY on non-intercepted modules
    #    (e.g., lm_head, embed_tokens, vision tower if enabled, unquantized projections)
    for _, module in model.named_modules():
        if id(module) in skip_ids:
            continue
        quant_method = getattr(module, "quant_method", None)
        if isinstance(quant_method, QuantizeMethodBase):
            ctx = (
                device_loading_context(module, target_device)
                if getattr(quant_method, "requires_device_loading", True)
                else nullcontext()
            )
            with ctx:
                quant_method.process_weights_after_loading(module)
            if hasattr(module, "update_param_tp_status"):
                module.update_param_tp_status()

    # 3. Run engram host-table hugepage / finalize hooks if present, skipping
    #    mhc boundary/mega packs and mono_decode runners!
    inner = causal_lm.model
    for idx in range(inner.start_layer, inner.end_layer):
        layer = inner.layers[idx]
        engram = getattr(layer, "engram", None)
        if engram is not None and hasattr(engram, "embed_tokens"):
            et = engram.embed_tokens
            if hasattr(et, "process_weights_after_loading"):
                et.process_weights_after_loading()
            if hasattr(et, "collapse_huge_pages"):
                cfg = getattr(inner, "vllm_config", None)
                ecfg = getattr(cfg, "engram_config", None) if cfg is not None else None
                if ecfg is not None and getattr(ecfg, "use_thp", False):
                    et.collapse_huge_pages()


def _patch_indexer_and_engram_config() -> None:
    # Force FP8 132B indexer cache & disable sparse_logits on BOTH H200 and MI350X
    try:
        import vllm.v1.attention.backends.mla.indexer as idx_backend

        idx_backend.dsa_indexer_uses_fp4 = lambda vllm_config: False
    except Exception:
        pass

    try:
        import vllm.models.deepseek_v41.attention as dsv41_attn

        dsv41_attn.dsa_indexer_uses_fp4 = lambda vllm_config: False
        dsv41_attn._indexer_uses_fp4 = lambda vllm_config: False

        orig_cache_init = dsv41_attn.DeepseekV4IndexerCache.__init__

        def _xv_cache_init(self, *args, **kwargs):
            orig_cache_init(self, *args, **kwargs)
            self.sparse_logits = False
            self.rocm_mxfp4 = False

        dsv41_attn.DeepseekV4IndexerCache.__init__ = _xv_cache_init

        orig_idx_init = dsv41_attn.DeepseekV4Indexer.__init__

        def _xv_idx_init(self, vllm_config, *args, **kwargs):
            if getattr(vllm_config, "attention_config", None) is not None:
                vllm_config.attention_config.indexer_sparse_logits = False
                if hasattr(vllm_config.attention_config, "indexer_kv_dtype"):
                    vllm_config.attention_config.indexer_kv_dtype = "fp8"
            orig_idx_init(self, vllm_config, *args, **kwargs)
            self.use_fp4_kv = False

        dsv41_attn.DeepseekV4Indexer.__init__ = _xv_idx_init
    except Exception as exc:
        logger.warning("[xvendor_dsv41] attention patch warning: %s", exc)

    # Disable EngramBatch (H200 MXFP8 shortcut) so H200 and MI350X share identical BF16 embed()
    try:
        import vllm.models.deepseek_v41.common.engram as engram_mod

        engram_mod.EngramBatch.create = classmethod(
            lambda cls, layers, max_tokens: None
        )
    except Exception as exc:
        logger.warning("[xvendor_dsv41] engram patch warning: %s", exc)

    try:
        import vllm.models.deepseek_v41.nvidia.ops.engram_pool as ep_mod

        if hasattr(ep_mod, "PoolEngramBatch"):
            ep_mod.PoolEngramBatch.create = classmethod(
                lambda cls, layers, max_tokens: None
            )
    except Exception:
        pass

    # Platform-specific model patches (avoid cross-importing ROCm on CUDA or vice versa)
    try:
        from vllm.platforms import current_platform

        is_rocm = bool(current_platform.is_rocm())
    except Exception:
        is_rocm = False

    if not is_rocm:
        # Disable NVIDIA specialized_decode, Hopper custom indexer, & decoder_replay_layers
        try:
            import vllm.models.deepseek_v41.nvidia.model as nv_model

            nv_model.specialized_decode_config = lambda vllm_config: None
            nv_model.records_decode_metadata = lambda vllm_config: False
            nv_model._select_dsv4_attn_cls = (
                lambda vllm_config: nv_model.DeepseekV4FlashMLAAttention
            )
            nv_model.DeepseekV4Model._decoder_replay_supported = (
                lambda self, vllm_config, cut: False
            )
        except Exception:
            pass
    else:
        # Disable AMD mono_decode & decoder_replay_layers
        try:
            import vllm.models.deepseek_v41.amd.model as amd_model

            amd_model.MonoDecodeLayer.create = classmethod(
                lambda cls, layer, vllm_config: None
            )
            amd_model.DeepseekV4Model._decoder_replay_supported = (
                lambda self, vllm_config, cut: False
            )
        except Exception:
            pass


def _patch_logprobs_and_sampler() -> None:
    try:
        import vllm.v1.worker.gpu.sample.logprob as lp_mod

        if not hasattr(lp_mod, "_orig_compute_topk_scores"):
            lp_mod._orig_compute_topk_scores = lp_mod.compute_topk_scores
        lp_mod.compute_token_logprobs = xvendor_compute_token_logprobs
        lp_mod.compute_topk_scores = xvendor_compute_topk_scores
    except Exception as exc:
        logger.warning("[xvendor_dsv41] logprob patch warning: %s", exc)

    try:
        import vllm.v1.worker.gpu.sample.prompt_logprob as plp_mod

        plp_mod.compute_token_logprobs = xvendor_compute_token_logprobs
        plp_mod.compute_topk_scores = xvendor_compute_topk_scores
    except Exception:
        pass

    try:
        import vllm.v1.worker.gpu.sample.sampler as samp_mod

        if hasattr(samp_mod, "compute_topk_scores"):
            samp_mod.compute_topk_scores = xvendor_compute_topk_scores
        if hasattr(samp_mod, "greedy_argmax"):
            samp_mod.greedy_argmax = xvendor_greedy_argmax
    except Exception:
        pass

    try:
        import vllm.v1.worker.gpu.sample.greedy_argmax as ga_mod

        ga_mod.greedy_argmax = xvendor_greedy_argmax
    except Exception:
        pass


def _patch_model_loader() -> None:
    import vllm.model_executor.model_loader.utils as loader_utils

    if getattr(loader_utils, "_xvendor_dsv41_patched", False):
        return
    orig_fn = loader_utils.process_weights_after_loading

    def _wrapped(model, model_config, target_device):
        return _patched_process_weights_after_loading(
            orig_fn, model, model_config, target_device
        )

    loader_utils.process_weights_after_loading = _wrapped
    loader_utils._xvendor_dsv41_patched = True

    try:
        import vllm.model_executor.model_loader.base_loader as base_loader

        base_loader.process_weights_after_loading = _wrapped
    except Exception:
        pass

    try:
        import vllm.model_executor.model_loader.reload.direct as reload_direct

        if hasattr(reload_direct, "process_weights_after_loading"):
            reload_direct.process_weights_after_loading = _wrapped
    except Exception:
        pass


def _patch_kernel_warmup() -> None:
    """Skip vendor-specific GEMM/attention autotune warmups under VLLM_XVENDOR_BI=1.

    Because DS4.1 Dense MXFP8 & Routed MXFP4 modules bypass vendor quant_method
    preshufflers (e.g., Humming/DeepGEMM/AITER/FlashInfer), vendor warmups that
    inspect `humming_configs` or autotune unused kernels must be no-oped.
    """
    _noop = lambda *args, **kwargs: None

    try:
        import vllm.model_executor.warmup.kernel_warmup as kw_mod

        for fn_name in (
            "deep_gemm_warmup",
            "flashinfer_autotune",
            "flashinfer_sparse_mla_decode_autotune_warmup",
            "deepseek_v4_sparse_mla_attention_warmup",
            "_rocm_aiter_gemm_warmup",
            "_warmup_flashinfer_attention",
            "_warmup_ll_bf16_router_gemm",
            "_warmup_bf16x3_router_gemm",
            "_warmup_skinny_gemm",
            "_warmup_gemm_rs_ar",
            "cutedsl_warmup",
            "b12x_warmup",
        ):
            if hasattr(kw_mod, fn_name):
                setattr(kw_mod, fn_name, _noop)
    except Exception as exc:
        logger.warning("[xvendor_dsv41] kernel_warmup patch warning: %s", exc)

    for mod_path, fn_name in (
        ("vllm.model_executor.warmup.deep_gemm_warmup", "deep_gemm_warmup"),
        (
            "vllm.model_executor.warmup.rocm_segmented_attn_autotune_warmup",
            "rocm_segmented_attn_autotune_warmup",
        ),
        ("vllm.models.deepseek_v41.attention", "autotune_indexer_wq_b"),
    ):
        try:
            mod = __import__(mod_path, fromlist=[fn_name])
            if hasattr(mod, fn_name):
                setattr(mod, fn_name, _noop)
        except Exception:
            pass


def _patch_worker_rl_rpcs() -> None:
    """Attach cross-vendor RL capture/train/reload/hash RPCs onto vLLM Worker."""
    try:
        import vllm.v1.worker.gpu_worker as gw_mod
        from .rl_ops import (
            worker_xvendor_rl_reload_weights,
            worker_xvendor_rl_set_capture,
            worker_xvendor_rl_train_step,
            worker_xvendor_rl_weight_hashes,
        )

        Worker = gw_mod.Worker
        Worker.xvendor_rl_set_capture = worker_xvendor_rl_set_capture
        Worker.xvendor_rl_weight_hashes = worker_xvendor_rl_weight_hashes
        Worker.xvendor_rl_train_step = worker_xvendor_rl_train_step
        Worker.xvendor_rl_reload_weights = worker_xvendor_rl_reload_weights
    except Exception as exc:
        logger.warning("[xvendor_dsv41] worker RL RPC patch warning: %s", exc)


def install_xvendor_bi(force: bool = False) -> bool:
    """Install all cross-vendor deterministic hooks (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return True
    if not force and os.environ.get("VLLM_XVENDOR_BI", "0") != "1":
        return False

    _patch_model_loader()
    _patch_indexer_and_engram_config()
    _patch_logprobs_and_sampler()
    _patch_kernel_warmup()
    _patch_worker_rl_rpcs()
    _INSTALLED = True
    return True
