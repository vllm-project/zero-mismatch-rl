# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SiLU-mul backward in fixed token-row blocks: bitwise the full-length expression (CPU), and no full-length fp32
temporaries (GPU: peak memory)."""

import pytest
import torch


def _dense():
    from megatron.lite.model.glm_loop.vllm.primitive import dense

    return dense


def _old_backward(x, g):
    """The pre-block expression, verbatim."""
    gate, up = x.float().chunk(2, -1)
    s = torch.sigmoid(gate)
    gf = g.float()
    d_gate = gf * up * s * (1 + gate * (1 - s))
    d_up = gf * gate * s
    return torch.cat((d_gate, d_up), -1).to(x.dtype)


def _bits(t):
    return t.contiguous().view(torch.int16)


@pytest.mark.parametrize("rows", [1 << 30, 64, 7, 1], ids=["one-block", "dividing", "non-dividing", "per-row"])
def test_bitwise_the_full_length_expression(monkeypatch, rows):
    dense = _dense()
    monkeypatch.setattr(dense, "SILU_ROWS", rows, raising=False)  # old tree: checks the reference is the old code
    gen = torch.Generator().manual_seed(0)
    x = (torch.randn(300, 2 * 40, generator=gen) * 3).to(torch.bfloat16).requires_grad_()
    g = torch.randn(300, 40, generator=gen).to(torch.bfloat16)
    y = dense._SiluMul.apply(x, lambda t: torch.nn.functional.silu(t[:, :40]) * t[:, 40:])
    (dx,) = torch.autograd.grad(y, x, g)
    ref = _old_backward(x.detach(), g)
    assert dx.dtype == ref.dtype == torch.bfloat16 and dx.shape == ref.shape
    assert torch.equal(_bits(dx), _bits(ref))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_backward_holds_no_full_length_fp32():
    """Production width (2 x 12288), 32768 rows: the backward's peak above its inputs stays below 4 bf16 copies of
    x. dx itself is 1 copy; one 8192-row block's fp32 temporaries (gate, up, s, g, two products: ~7 fp32 half-width
    quarter-length tensors) are ~1.75 copies. The old full-length fp32 expression needs 9 (measured)."""
    dense = _dense()
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(32768, 2 * 12288, generator=gen, device="cuda").to(torch.bfloat16)
    g = torch.randn(32768, 12288, generator=gen, device="cuda").to(torch.bfloat16)
    ctx = type("Ctx", (), {"saved_tensors": (x,)})()
    ref = _old_backward(x, g)  # computed and kept before the measured window
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    dx, _ = dense._SiluMul.backward(ctx, g)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    x_bytes = x.numel() * 2
    print(f"SILU_PEAK tree={dense.__file__} peak_gib={peak / 2**30:.2f} x_copies={peak / x_bytes:.2f}")
    assert torch.equal(_bits(dx), _bits(ref))
    assert peak < 4 * x_bytes
