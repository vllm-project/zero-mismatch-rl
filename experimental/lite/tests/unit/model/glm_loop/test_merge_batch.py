# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The merge overflow predicates of a decoder layer are read once per layer (or byte-capped group);
every output byte must equal the per-matrix ``requantize_keep`` path, including a single overflowing matrix in a
batch of clean ones."""
import json
from types import SimpleNamespace

import pytest
import torch

from megatron.lite.model.glm_loop.vllm import payload as P

L = "model.language_model.layers."
TARGETS = ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj"]
S = 121  # UE8M0 byte of 2**-6
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def _codes(x, s):
    return (x / P.expand_scale(s)).to(torch.float8_e4m3fn)


def _checkpoint(tmp_path, layers=2):
    from safetensors.torch import save_file

    torch.manual_seed(3)
    json.dump({"text_config": dict(n_routed_experts=4, num_hidden_layers=layers)}, open(tmp_path / "config.json", "w"))
    s = torch.full((256, 2), S, dtype=torch.uint8)
    t = {}
    for layer in range(layers):
        for name in TARGETS:
            t[f"{L}{layer}.self_attn.{name}.weight"] = _codes((torch.rand(256, 64) * 2 - 1) * 100 * 2.0**-6, s)
            t[f"{L}{layer}.self_attn.{name}.weight_scale_inv"] = s.clone()
        t[f"{L}{layer}.input_layernorm.weight"] = torch.rand(64, dtype=torch.bfloat16)
    save_file(t, tmp_path / "m.safetensors")
    json.dump({"weight_map": {n: "m.safetensors" for n in t}}, open(tmp_path / "model.safetensors.index.json", "w"))
    return t


def _adapter(overflow, nan=(), device="cpu"):
    """LoRA factors per target: small deltas, except targets in ``overflow`` (rows 0..127 pushed over 464) and ``nan``
    (a NaN delta in one row)."""
    g = torch.Generator().manual_seed(4)
    fac = {}
    for layer in range(2):
        for name in TARGETS:
            key = f"{layer}.self_attn.{name}"
            a = torch.rand(4, 64, generator=g) * 0.01
            b = torch.rand(256, 4, generator=g) * 0.01
            if key in overflow:
                b[:128] = 500.0  # |x/S| far above 464 in both groups of these rows
            if key in nan:
                b[200, 0] = float("nan")
            fac[key] = (a.to(device), b.to(device))
    return SimpleNamespace(device=device, scale=2.0, factors=lambda key: fac.get(key))


def _run(tmp_path, adapter, export, monkeypatch, spec=None):
    from safetensors.torch import load_file

    base = load_file(tmp_path / "m.safetensors")
    monkeypatch.setattr(P, "resident_base", lambda *a: base)  # the pinned buffer needs a GPU host
    if spec is None:
        monkeypatch.delenv(P._H3_ENV, raising=False)
    else:
        monkeypatch.setenv(P._H3_ENV, spec)
    stats = {"export": export}
    out = list(P.iter_rank_payload(str(tmp_path), adapter, rank=0, ep_size=1, device=adapter.device, stats=stats))
    return out, stats["timing"]


def want_dtype(name):
    return (torch.uint8 if name.endswith("_scale_inv") else torch.bfloat16 if "layernorm" in name
            else torch.float8_e4m3fn)


def _same(a, b):
    assert [n for n, _ in a] == [n for n, _ in b]  # stream order unchanged
    for (n, x), (_, y) in zip(a, b):
        assert x.dtype == y.dtype == want_dtype(n) and x.shape == y.shape, n
        assert torch.equal(x.view(torch.uint8) if x.dtype == torch.float8_e4m3fn else x,
                           y.view(torch.uint8) if y.dtype == torch.float8_e4m3fn else y), n


OVERFLOW_CASES = {
    "none": (),
    "single-first": ("0.self_attn.q_a_proj",),
    "single-middle": ("0.self_attn.kv_a_proj_with_mqa",),
    "single-last": ("1.self_attn.o_proj",),
    "all": tuple(f"{layer}.self_attn.{n}" for layer in range(2) for n in TARGETS),
}


class TestBatchedOverflowCheck:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("case", list(OVERFLOW_CASES), ids=list(OVERFLOW_CASES))
    def test_batched_equals_per_matrix(self, tmp_path, monkeypatch, case, device):
        """Batched (one host read per layer) and per-matrix (old path) give the same bytes, and an overflowing
        matrix -- alone among clean ones -- still takes the fallback scale."""
        _checkpoint(tmp_path)
        adapter = _adapter(OVERFLOW_CASES[case], device=device)
        old, t_old = _run(tmp_path, adapter, 1, monkeypatch, spec="0-0")  # export 1 outside 0-0: per-matrix path
        new, t_new = _run(tmp_path, adapter, 0, monkeypatch, spec="0-0")
        assert "merge_flushes" not in t_old and t_new["merge_flushes"] == 2  # one host read per layer
        _same(old, new)
        got = dict(new)
        for key in OVERFLOW_CASES[case]:
            layer, rest = key.split(".", 1)
            scale = got[f"{L}{layer}.{rest}.weight_scale_inv"]
            assert (scale[:128] != S).all() and (scale[128:] == S).all()  # only the overflowing rows are rescaled
        clean = [f"{L}{k.split('.', 1)[0]}.{k.split('.', 1)[1]}.weight_scale_inv"
                 for k in OVERFLOW_CASES["all"] if k not in OVERFLOW_CASES[case]]
        assert all((got[n] == S).all() for n in clean)

    def test_nan_and_overflow_in_one_batch(self, tmp_path, monkeypatch):
        """NaN peaks compare false (no fallback from NaN alone), as on the per-matrix path; an overflow in the same
        batch is still caught."""
        _checkpoint(tmp_path)
        adapter = _adapter(("0.self_attn.q_b_proj",), nan=("0.self_attn.q_a_proj", "0.self_attn.q_b_proj"))
        old, _ = _run(tmp_path, adapter, 1, monkeypatch, spec="0-0")
        new, _ = _run(tmp_path, adapter, 0, monkeypatch, spec="0-0")
        _same(old, new)

    def test_byte_cap_closes_groups(self, tmp_path, monkeypatch):
        """A tiny MLITE_MERGE_BATCH_BYTES closes a group after every merge; bytes unchanged."""
        _checkpoint(tmp_path)
        adapter = _adapter(("0.self_attn.o_proj",))
        old, _ = _run(tmp_path, adapter, 1, monkeypatch, spec="0-0")
        monkeypatch.setenv("MLITE_MERGE_BATCH_BYTES", "1")
        new, t_new = _run(tmp_path, adapter, 0, monkeypatch, spec="0-0")
        assert t_new["merge_flushes"] >= 2 * len(TARGETS)
        _same(old, new)

    @pytest.mark.parametrize("spec,export,batched", [(None, 7, True), ("3-4", 2, False), ("3-4", 3, True),
                                                      ("3-4", 5, False), ("6", 6, True)])
    def test_switch_by_export(self, tmp_path, monkeypatch, spec, export, batched):
        _checkpoint(tmp_path)
        _, t = _run(tmp_path, _adapter(()), export, monkeypatch, spec=spec)
        assert ("merge_flushes" in t) is batched
