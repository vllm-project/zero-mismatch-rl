# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The attention kernel loop (``_sparse_attend``): the rollout's batch-invariant arguments, and every query row's
result independent of the rows per call (CPU: a stand-in kernel; GPU: the real one)."""

import sys
import types

import pytest
import torch

from megatron.lite.model.glm_loop.vllm.primitive.attention import module as A

HEADS, SCALE = 64, 576**-0.5


@pytest.mark.parametrize("total,rows,chunks", [(18, 4, [4, 4, 4, 4, 2]), (3, 4, [3])], ids=["tail", "one-short-call"])
def test_calls(monkeypatch, total, rows, chunks):
    calls = []

    def sparse_decode(q, banks, scale, out, lse, **kw):
        assert kw == {"splits": 8, "parts": 1, "kv_scale_is_pow2": False} and scale == SCALE
        calls.append(q.shape[0])
        out.copy_(q[..., :512] + sum(kv.float().sum() * idx.float().sum(-1) for kv, idx in banks)[:, None, None])
        lse.copy_(q[..., 0].float())

    decode = types.ModuleType("sparse_decode")
    decode.sparse_decode, decode.flat_rows = sparse_decode, lambda cache: cache.reshape(-1, cache.shape[-1])
    attention = types.ModuleType("attention")
    attention._BATCH_INVARIANT_DECODE_SPLITS = 8
    monkeypatch.setitem(sys.modules, "vllm.models.glm_loop.nvidia.ops.sparse_decode", decode)
    monkeypatch.setitem(sys.modules, "vllm.models.glm_loop.nvidia.attention", attention)
    for name in ("vllm", "vllm.models", "vllm.models.glm_loop", "vllm.models.glm_loop.nvidia",
                 "vllm.models.glm_loop.nvidia.ops"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setattr(A, "ATTEND_ROWS", rows)
    q = torch.randn(total, HEADS, 576)
    banks = [(torch.full((2, 64, 656), v, dtype=torch.uint8), torch.randint(0, 50, (total, 5), dtype=torch.int32))
             for v in (1, 2)]
    out, lse = A._sparse_attend(SCALE, q, banks)
    want = q[..., :512] + sum(kv.float().sum() * idx.float().sum(-1) for kv, idx in banks)[:, None, None]
    assert calls == chunks and torch.equal(out, want) and torch.equal(lse, q[..., 0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("two_banks", [False, True], ids=["one-bank", "two-banks"])
def test_rollout_chunks_equal_trainer_chunks(monkeypatch, two_banks):
    """The rollout attends 256 rows per call, the trainer ``ATTEND_ROWS``: bitwise the same rows."""
    from vllm.models.glm_loop.nvidia.attention import _BATCH_INVARIANT_ATTENTION_CHUNK

    tokens, g = 4096 + 77, torch.Generator(device="cuda").manual_seed(0)
    cache_rows = 4224

    def bank(width):
        codes = (torch.randn(cache_rows, 512, generator=g, device="cuda") * 100).to(torch.float8_e4m3fn)
        scales = torch.rand(cache_rows, 4, generator=g, device="cuda") * 0.02 + 1e-3  # continuous
        rope = torch.randn(cache_rows, 64, generator=g, device="cuda").to(torch.bfloat16)
        rows = torch.cat([codes.view(torch.uint8), scales.view(torch.uint8), rope.view(torch.uint8)], 1)
        idx = torch.randint(-1, cache_rows, (tokens, width), generator=g, device="cuda", dtype=torch.int32)
        return rows.view(-1, A.BLOCK, A.MLA_RECORD_BYTES), idx

    banks = [bank(2048), bank(128)][: 1 + two_banks]
    q = (torch.randn(tokens, HEADS, 576, generator=g, device="cuda") * 0.3).to(torch.bfloat16)
    out, lse = A._sparse_attend(SCALE, q, banks)
    monkeypatch.setattr(A, "ATTEND_ROWS", _BATCH_INVARIANT_ATTENTION_CHUNK)
    out_r, lse_r = A._sparse_attend(SCALE, q, banks)
    assert torch.isfinite(lse).all() and float(out.float().abs().sum()) > 0
    assert torch.equal(out.view(torch.int16), out_r.view(torch.int16)) and torch.equal(lse, lse_r)
