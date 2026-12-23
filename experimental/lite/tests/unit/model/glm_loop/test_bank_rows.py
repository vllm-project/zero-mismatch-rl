# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Later-cycle (dual-bank) sparse MLA backward in fixed row blocks: the fp32 bank merge and dq sum per row block are
bitwise the full-tensor expressions (CPU, stand-in kernels), and the backward no longer holds full-length fp32
copies (GPU, real kernels: peak memory)."""

import math
from types import SimpleNamespace

import pytest
import torch

HEADS, D_QK, D_V, KV_RANK = 4, 24, 16, 16


def _bw():
    from megatron.lite.model.glm_loop.vllm.primitive.attention import backward

    return backward


def _fake_kernels(monkeypatch, bw):
    """Stand-ins for the replay (flash_mla_sparse_fwd), the record dequant and the cuDNN bank adjoint: bf16 outputs
    that depend on every input, so a wrong row, bank or merge weight changes the result."""

    def replay(query, kv, idx, scale):
        w = kv[idx.clamp(min=0).long()].float().mean(1)  # [T, D]
        out = (query[..., :D_V].float() * 0.5 + w[:, None, :D_V]).to(torch.bfloat16)
        lse = query.float().sum(-1) * scale + idx.float().mean(-1, keepdim=True)
        return out, lse

    def bank(query, kv, idx, out, dout, lse, scale):  # dq depends on the bank's records and indices too
        w = kv[idx.clamp(min=0).long()].float().mean(1)[:, None, :]  # [T, 1, D]
        dq = torch.cat([out.float() * 1.25 + dout.float() + w[..., :D_V],
                        query[..., D_V:].float() * lse[..., None] - w[..., D_V:]], -1)
        dkv = kv.float() * scale + idx.float().mean()
        return dq.to(torch.bfloat16), dkv.to(torch.bfloat16)

    monkeypatch.setattr(bw, "_replay", replay)
    monkeypatch.setattr(bw, "dequant_records", lambda cache: cache)  # the "records" are the bf16 rows here
    monkeypatch.setattr(bw, "pin_vllm_stream", lambda: None)
    monkeypatch.setitem(bw._BANK_HOOK, "bank_backward", bank)
    monkeypatch.setitem(bw._LSE_BASE, "base", "2")
    return bank


def _old_backward(bw, bank, ctx, g):
    """The pre-block expressions, verbatim (full-length fp32: ``.float()`` of each bank's outputs, then the sum)."""
    query, own_cache, src_cache, p_idx, w_idx, _, slot_mapping = ctx.saved_tensors
    kv_src, kv_own = bw.dequant_records(src_cache), bw.dequant_records(own_cache)
    p_out, p_lse = bw._replay(query, kv_src, p_idx, ctx.scale)
    w_out, w_lse = bw._replay(query, kv_own, w_idx, ctx.scale)
    p_lse = p_lse * math.log(2) if bw._LSE_BASE["base"] == "2" else p_lse
    w_lse = w_lse * math.log(2) if bw._LSE_BASE["base"] == "2" else w_lse
    m = torch.maximum(p_lse, w_lse)
    pe, we = torch.exp(p_lse - m), torch.exp(w_lse - m)
    lse = m + torch.log(pe + we)
    out = ((p_out.float() * (pe / (pe + we)).unsqueeze(-1))
           + (w_out.float() * (we / (pe + we)).unsqueeze(-1))).to(torch.bfloat16)
    lse_r = bw._to_replay_base(lse).contiguous()
    dq_p, dkv_p = (t.float() for t in bank(query, kv_src, p_idx, out, g, lse_r, ctx.scale))
    dq_w, dkv_w = (t.float() for t in bank(query, kv_own, w_idx, out, g, lse_r, ctx.scale))
    dc, dpe = bw._split_dkv(dkv_w, slot_mapping, ctx.kv_rank)
    sc, spe = bw._split_dkv(dkv_p, slot_mapping, ctx.kv_rank)
    bf = torch.bfloat16
    dq_p.add_(dq_w)
    return dq_p.to(query.dtype), dc.to(bf), dpe.to(bf), sc.to(bf), spe.to(bf)


def _case(tokens, seed, device="cpu"):
    g = torch.Generator(device=device).manual_seed(seed)

    def rnd(*shape, s=1.0):
        return (torch.randn(*shape, generator=g, device=device) * s).to(torch.bfloat16)

    query, own, src = rnd(tokens, HEADS, D_QK), rnd(tokens, D_QK), rnd(tokens, D_QK)
    p_idx = torch.randint(0, tokens, (tokens, 8), generator=g, device=device, dtype=torch.int32)
    w_idx = torch.randint(-1, tokens, (tokens, 3), generator=g, device=device, dtype=torch.int32)
    slot_mapping = torch.randperm(tokens, generator=g, device=device)
    ctx = SimpleNamespace(saved_tensors=(query, own, src, p_idx, w_idx, torch.zeros(tokens, HEADS + 2), slot_mapping),
                          scale=D_QK**-0.5, kv_rank=KV_RANK)
    return ctx, rnd(tokens, HEADS, D_V)


def _bits(t):
    return t.contiguous().view(torch.int16)


class TestRowBlocks:
    @pytest.mark.parametrize("rows", [1 << 30, 64, 7, 1], ids=["one-block", "dividing", "non-dividing", "per-row"])
    def test_bitwise_the_full_length_expressions(self, monkeypatch, rows):
        bw = _bw()
        bank = _fake_kernels(monkeypatch, bw)
        monkeypatch.setattr(bw, "BANK_ROWS", rows)
        ctx, g = _case(320, 0)
        ref = _old_backward(bw, bank, ctx, g)
        got = bw._DualBankMLA.backward(ctx, g)
        assert all(x is None for x in got[5:]) and len(got) == 12
        for name, a, b in zip(("dq", "dc", "dpe", "sc", "spe"), got[:5], ref, strict=True):
            assert a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape, name
            assert torch.equal(_bits(a), _bits(b)), name


def _real_case(tokens):
    """Production heads/width, fp8 records, top-k 2048 prefix bank and 128-token window bank."""
    from megatron.lite.model.glm_loop.vllm.primitive.attention import module

    heads, d, topk, window = 64, 576, 2048, 128
    g = torch.Generator(device="cuda").manual_seed(0)
    blocks = tokens // module.BLOCK
    nope = (torch.randn(tokens * 2, 512, generator=g, device="cuda") * 2).clamp(-448, 448).to(torch.float8_e4m3fn)
    scales = torch.ones(tokens * 2, 4, device="cuda")
    rope = torch.randn(tokens * 2, 64, generator=g, device="cuda").to(torch.bfloat16)
    rec = torch.cat([nope.view(torch.uint8), scales.view(torch.uint8), rope.view(torch.uint8)], 1)
    own, src = (r.reshape(blocks, module.BLOCK, -1).contiguous() for r in rec.chunk(2))
    query = (torch.randn(tokens, heads, d, generator=g, device="cuda") * 0.3).to(torch.bfloat16)
    p_idx = torch.randint(0, tokens, (tokens, topk), generator=g, device="cuda", dtype=torch.int32)
    pos = torch.arange(tokens, device="cuda", dtype=torch.int32)[:, None]
    w_idx = pos + torch.arange(0, -window, -1, device="cuda", dtype=torch.int32)
    w_idx = torch.where(w_idx >= 0, w_idx, -1)
    dout = (torch.randn(tokens, heads, 512, generator=g, device="cuda") * 0.01).to(torch.bfloat16)
    ctx = SimpleNamespace(saved_tensors=(query, own, src, p_idx, w_idx, torch.zeros(tokens, heads, device="cuda"),
                                         torch.arange(tokens, device="cuda")), scale=d**-0.5, kv_rank=512)
    return ctx, dout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_real_kernels_bitwise_the_old_backward(monkeypatch):
    """Real replay, dequant and cuDNN bank adjoints (deterministic), T = 4096 with BANK_ROWS = 1024 (4 blocks): all
    five gradients bitwise the verbatim old backward. The new backward is first checked to repeat itself."""
    bw = _bw()
    monkeypatch.setattr(bw, "DSA_DETERMINISTIC", True)
    monkeypatch.setattr(bw, "BANK_ROWS", 1024, raising=False)  # the old tree has none: there this checks the reference
    monkeypatch.setitem(bw._LSE_BASE, "base", "2")
    ctx, dout = _real_case(4096)
    got = bw._DualBankMLA.backward(ctx, dout)[:5]
    again = bw._DualBankMLA.backward(ctx, dout)[:5]
    ref = _old_backward(bw, bw._bank_backward, ctx, dout)
    for name, a, b, c in zip(("dq", "dc", "dpe", "sc", "spe"), got, again, ref, strict=True):
        assert torch.equal(_bits(a), _bits(b)), f"{name}: the backward does not repeat itself"
        assert a.dtype == c.dtype == torch.bfloat16 and a.shape == c.shape, name
        assert torch.equal(_bits(a), _bits(c)), name
        assert a.float().abs().sum() > 0, name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_dual_bank_backward_holds_no_full_length_fp32(monkeypatch):
    """Real kernels at production heads/width: the backward's peak above its inputs stays below 8 bf16 copies of the
    query (measured 6.98; the old full-length fp32 merge and dq sum: 9.78)."""
    bw = _bw()
    ctx, dout = _real_case(32768)
    query = ctx.saved_tensors[0]
    monkeypatch.setitem(bw._LSE_BASE, "base", "2")  # the replay LSE's base only scales the merge weights here
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    grads = bw._DualBankMLA.backward(ctx, dout)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    q_bytes = query.numel() * 2
    print(f"BANK_PEAK tree={bw.__file__} peak_gib={peak / 2**30:.2f} query_copies={peak / q_bytes:.2f}")
    assert all(torch.isfinite(t.float()).all() for t in grads[:5])
    assert peak < 8 * q_bytes
