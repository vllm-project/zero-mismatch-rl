# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MXFP8 (1x32, UE8M0 bytes) weights: requantization on the checkpoint's own scales, the exported payload, the
trainer's own load of it, and the MegaMoE layout the backward decodes."""

import contextlib
import json
import math
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from megatron.lite.model.glm_loop.vllm import payload as P
from megatron.lite.model.glm_loop.vllm.primitive.attention import backward as B
from megatron.lite.model.glm_loop.vllm.primitive.moe import module as M
from megatron.lite.primitive.quantization.block_fp8 import quantize_block_fp8

L = "model.language_model.layers."


def _u8(t):
    return t.contiguous().view(torch.uint8)


def _weight(rows, cols, seed, top=0x7E):
    """Finite random codes up to ``top`` with scale bytes that vary per 1x32 group."""
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, top + 1, (rows, cols), generator=g) + 128 * torch.randint(0, 2, (rows, cols), generator=g)
    return codes.to(torch.uint8).view(torch.float8_e4m3fn), torch.randint(105, 125, (rows, cols // 32), generator=g,
                                                                         dtype=torch.uint8)


class TestRequantize:
    def test_unmodified_weight_keeps_the_checkpoint_bytes(self):
        """Groups whose largest code is small: a recomputed scale would be smaller and change bytes."""
        codes, scale = _weight(96, 256, 0, top=0x60)
        _u8(codes)[3, 4] = 0x80  # -0
        a, b = torch.rand(4, 256), torch.zeros(96, 4)
        out, kept = P.merge_target(codes, scale, a, b, 2.0)
        assert kept.dtype == torch.uint8 and torch.equal(kept, scale) and torch.equal(_u8(out), _u8(codes))
        recomputed = quantize_block_fp8(codes.float() * P.expand_scale(scale), (1, 32), scale_format="e8m0")[1]
        assert not torch.equal(_u8(recomputed), scale)

    @pytest.mark.parametrize("peak,byte", [(464.0, 127), (465.0, 128)], ids=["tie-464-kept", "overflow-rescaled"])
    def test_only_the_overflowing_group_is_rescaled(self, peak, byte):
        x = torch.full((4, 96), 3.0)
        x[1, 40] = -peak
        codes, scale = P.requantize_keep(x, torch.full((4, 3), 127, dtype=torch.uint8))
        want = torch.full((4, 3), 127, dtype=torch.uint8)
        want[1, 1] = byte
        assert torch.equal(scale, want)
        back = codes.float() * P.expand_scale(scale)
        assert float(back[1, 40]) == (-448.0 if byte == 127 else -480.0)
        back[1, 40] = 3.0
        assert torch.equal(back, torch.full((4, 96), 3.0))


def _checkpoint(tmp_path):
    from safetensors.torch import save_file

    json.dump({"text_config": dict(n_routed_experts=4, num_hidden_layers=2)}, open(tmp_path / "config.json", "w"))
    t = {}
    names = [f"{L}0.self_attn.q_b_proj", f"{L}1.mlp.shared_experts.down_proj", f"{L}2.mlp.shared_experts.down_proj"]
    names += [f"{L}1.mlp.experts.{e}.down_proj" for e in range(4)]
    for i, name in enumerate(names):
        t[name + ".weight"], t[name + ".weight_scale_inv"] = _weight(64, 64, i)
    t[f"{L}0.input_layernorm.weight"] = torch.rand(64, dtype=torch.bfloat16)
    save_file(t, tmp_path / "m.safetensors")
    json.dump({"weight_map": {n: "m.safetensors" for n in t}}, open(tmp_path / "model.safetensors.index.json", "w"))
    P._RESIDENT.clear()
    return t


@pytest.fixture
def vllm_stub(monkeypatch):
    """The vLLM entry points ``export_rank_payload`` uses; returns the (name, dtype) lists of each load call."""
    loads = []

    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    def remap(weights, quant_config):  # vLLM's remap_mxfp8_scales, fp8 route
        for name, tensor in weights:
            if name.endswith("weight_scale_inv") and tensor.dtype == torch.uint8:
                tensor = tensor.view(torch.float8_e8m0fnu)
            yield name, tensor

    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.model_loader", "vllm.models",
                 "vllm.models.deepseek_v32", "vllm.models.deepseek_v32.nvidia", "vllm.models.glm_loop",
                 "vllm.models.glm_loop.common"):
        module(name)
    module("vllm.config", set_current_vllm_config=lambda vc: contextlib.nullcontext())
    module("vllm.model_executor.model_loader.reload", start_reload=lambda w: None, finish_reload=lambda *a: None)
    module("vllm.models.deepseek_v32.nvidia.model", DeepseekV32Model=SimpleNamespace(
        load_weights=lambda w, items: loads.append([(n, t.dtype) for n, t in items])))
    module("vllm.models.glm_loop.common.mxfp8", remap_mxfp8_scales=remap)
    return loads


class TestExport:
    def test_payload_is_the_checkpoint_format_and_the_trainer_loads_the_same_bytes(self, tmp_path, monkeypatch,
                                                                                  vllm_stub):
        from megatron.lite.primitive.ckpt import pinned_host

        load = pinned_host.load_pinned
        monkeypatch.setattr(pinned_host, "load_pinned", lambda files, device_index=None, pin=True: load(files, pin=False))
        stream = P.iter_rank_payload
        monkeypatch.setattr(P, "iter_rank_payload", lambda *a, **k: stream(*a, device="cpu", **k))
        t = _checkpoint(tmp_path)
        a, b = torch.rand(4, 64) * 0.1, torch.rand(64, 4) * 0.1
        lora = SimpleNamespace(scale=2.0, factors=lambda key: (a, b) if key == "0.self_attn.q_b_proj" else None)
        w = torch.nn.Module()
        w.embed_tokens, w.lm_head, w.norm, w.loop_damp_gates, w.layers = None, None, SimpleNamespace(weight=None), [], []
        model = SimpleNamespace(base_path=str(tmp_path), lora=lora, ep_size=2, weights=w, modules=lambda: [],
                                vllm_config=SimpleNamespace(model_config=None, quant_config=None))
        out = dict(P.export_rank_payload(model, 1))
        want = {n for n in t if not n.startswith(f"{L}2.") and ".experts.0." not in n and ".experts.1." not in n}
        assert set(out) == want
        assert {n: x.dtype for n, x in out.items()} == {n: t[n].dtype for n in want}  # scales leave as uint8
        merged = {f"{L}0.self_attn.q_b_proj.weight"}
        changed = {n for n in want if not torch.equal(_u8(out[n]), _u8(t[n]))}
        assert merged <= changed <= merged | {f"{L}0.self_attn.q_b_proj.weight_scale_inv"}
        moe = [n for n, _ in vllm_stub[1]]
        assert len(vllm_stub) == 2 and ["shared" in n for n in moe] == [True] * 2 + [False] * 4  # MegaMoE's load order
        assert all(d == torch.float8_e8m0fnu for call in vllm_stub for n, d in call if n.endswith("_scale_inv"))


def _kernel_layout(dst, src, shard, is_scale):
    """vLLM ``DeepGemmMegaMoEExperts._kernel_layout_shard``, verbatim, and its copy."""
    k = src.shape[-1]
    if shard == "w2":
        if is_scale:
            dst, src = dst.view(-1, 32, 4, k).transpose(1, 2), src.reshape(-1, 4, 32, k)
    else:
        half = 0 if shard == "w1" else 1
        if is_scale:
            dst = dst.view(-1, 2, 2, 8, 4, k)[:, :, half].permute(0, 3, 1, 2, 4)
            src = src.reshape(-1, 4, 2, 8, k)
        else:
            dst, src = dst.view(-1, 2, 8, k)[:, half], src.reshape(-1, 8, k)
    dst.copy_(src)


@pytest.mark.parametrize("gate_up", [True, False], ids=["gate-up", "down"])
def test_decode_mega_inverts_the_kernel_layout(gate_up):
    E, N, K = 3, 512, 256
    weight = torch.zeros(E, N, K, dtype=torch.float8_e4m3fn)
    scale = torch.zeros(E, K // 128, N, dtype=torch.int32).transpose(-1, -2)  # as registered: MN-major
    natural = [_weight(N, K, 10 + e) for e in range(E)]
    shards = (("w1", slice(0, N // 2)), ("w3", slice(N // 2, N))) if gate_up else (("w2", slice(0, N)),)
    for e, (codes, bytes_) in enumerate(natural):
        for shard, rows in shards:
            _kernel_layout(weight[e], codes[rows], shard, False)
            _kernel_layout(scale[e], bytes_[rows].contiguous().view(torch.int32), shard, True)
    got = M.decode_mega(weight, scale, gate_up)
    want = torch.stack([codes.float() * P.expand_scale(s) for codes, s in natural])
    assert got.dtype == torch.bfloat16 and torch.equal(got.float(), want)


@pytest.mark.parametrize("base", ["e", "2"])
@pytest.mark.parametrize("banks", [1, 2])
def test_lse_base_from_the_merged_lse(monkeypatch, base, banks):
    monkeypatch.setattr(B, "_LSE_BASE", {})
    natural = [torch.randn(50, 8) * 3 + 8 for _ in range(banks)]
    forward = torch.stack(natural).logsumexp(0) + torch.randn(50, 8) * 1e-3
    replay = [t / math.log(2) if base == "2" else t for t in natural]
    B._find_lse_base(forward, *replay)
    assert B._LSE_BASE == {"base": base}
    assert all(torch.allclose(B._to_natural(r), n) for r, n in zip(replay, natural))
    monkeypatch.setattr(B, "_LSE_BASE", {})
    with pytest.raises(RuntimeError, match="cannot match"):
        B._find_lse_base(forward * 3, *replay)
