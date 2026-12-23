# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The forward's whole-row kernels at the production row length (GPU, T = 139264, production shapes): each takes
all rows in one call with tensors of more than 2^31 elements, so a 32-bit row offset would wrap from row 58255
(``[T, 64, 576]``), 65536 (``[T, 64, 512]``, ``[T, 32768]``) or 131072 (``[T, 16384]``) on. Every one is per-row (the
batch-invariance contract), so the rows of the whole-row call must equal, bitwise, the same rows computed by a call
on that slice alone, in windows on both sides of each boundary and at the end of the row. A control shows the
comparison sees a one-row shift.

Kernels: ``concat_mla_q``, ``fused_q`` (with and without the indexer), and the batch-invariant
GEMMs of ``q_b_proj`` ([T, 2048] x [2048, 16384]), ``o_proj`` ([T, 16384] x [16384, 6144]), the dense MLP
([T, 6144] x [6144, 24576], [T, 12288] x [12288, 6144]) and the W_UK / W_UV ``bmm``s over the 64 heads."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

T, HEADS, R, ROPE, NOPE, V = 139264, 64, 512, 64, 192, 256
IDX_HEADS, IDX_DIM = 32, 128
CUTS = [58254, 65536, 131072]
WINDOWS = [(0, 32)] + [(c - 32, c + 32) for c in CUTS] + [(T - 32, T)]


@pytest.fixture(scope="module", autouse=True)
def batch_invariant():
    from megatron.lite.model.glm_loop.vllm.primitive import runtime

    runtime.init_batch_invariance()  # as the trainer: before this process's first GEMM


def _g(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def _rand(shape, seed, scale=1.0, dtype=torch.bfloat16):
    return (torch.randn(shape, generator=_g(seed), device="cuda") * scale).to(dtype)


def _bits(t):
    t = t.contiguous()
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()])


def _w_uk_out(seed):
    """``[T, H, 512]`` laid out as the W_UK ``bmm`` leaves it (``[H, T, 512]`` transposed: head stride T * 512)."""
    return _rand((HEADS, T, R), seed).transpose(0, 1)


def _rows_match(whole, sliced_fn, what):
    """``sliced_fn(a, b)`` computes rows [a, b) alone; each window bitwise equal to the whole-row call's rows, and
    a one-row shift of the first boundary window is seen as a difference (the comparison is not blind)."""
    for a, b in WINDOWS:
        part = sliced_fn(a, b)
        assert torch.equal(_bits(whole[a:b]), _bits(part)), (what, a, b)
    a, b = WINDOWS[1]
    assert not torch.equal(_bits(whole[a + 1 : b + 1]), _bits(sliced_fn(a, b))), (what, "control")


def test_concat_mla_q():
    from megatron.lite.model.glm_loop.vllm.primitive.attention import backward

    ql_nope, q_pe = _w_uk_out(1), _rand((T, HEADS, ROPE), 2)
    whole = backward._ConcatQ.apply(ql_nope, q_pe)
    _rows_match(whole, lambda a, b: backward._ConcatQ.apply(ql_nope[a:b].contiguous(), q_pe[a:b].contiguous()),
                "concat_mla_q")


@pytest.mark.parametrize("indexer", [False, True], ids=["shared-slot", "indexer-slot"])
def test_fused_q(indexer):
    """As ``_QRope`` calls it: positions = the rope row numbers, the gathered rope cache, the strided indexer head
    weights (a column slice of ``wk_weights_proj``'s output)."""
    from vllm.models.deepseek_v32.common.kernels import fused_q

    rows = torch.arange(T, device="cuda")
    rope = _rand((T, ROPE), 3)
    q_pe, ql_nope = _rand((T, HEADS, ROPE), 4), _w_uk_out(5)
    k_scale = torch.ones(1, dtype=torch.float32, device="cuda")
    index_q = _rand((T, IDX_HEADS, IDX_DIM), 6) if indexer else None
    kw = _rand((T, IDX_DIM + IDX_HEADS), 7)
    weights = kw[:, IDX_DIM:] if indexer else None

    def call(a, b):
        whole_row = (a, b) == (0, T)  # production layouts; a slice is made contiguous (small offsets)
        sl = (lambda t: None if t is None else t if whole_row else t[a:b].contiguous())
        return fused_q(rows[a:b], sl(q_pe), rope, sl(index_q), rope if indexer else None, sl(ql_nope),
                       k_scale, sl(weights), 0.125 if indexer else 0.0, IDX_HEADS**-0.5 if indexer else 0.0,
                       has_indexer=indexer, index_rope_interleave=True, quantize_mqa=False)

    whole = call(0, T)
    outs = [2] + ([0, 1] if indexer else [])  # q_pe roped; the indexer's fp8 q and head weights
    for i in outs:
        _rows_match(whole[i], lambda a, b, i=i: call(a, b)[i], f"fused_q[{i}]")


@pytest.mark.parametrize("k,n", [(2048, 16384), (16384, 6144), (6144, 24576), (12288, 6144)],
                         ids=["q_b_proj", "o_proj", "dense-gate-up", "dense-down"])
def test_wide_linear(k, n):
    x, w = _rand((T, k), 12, 0.5), _rand((n, k), 13, k**-0.5)
    whole = torch.nn.functional.linear(x, w)
    _rows_match(whole, lambda a, b: torch.nn.functional.linear(x[a:b].contiguous(), w), f"linear[{k}x{n}]")


def test_w_uk_and_w_uv_bmm():
    """``ql_nope = bmm(q_nope^T, W_UK_T)^T`` from the strided ``q_b_proj`` view, and ``_UVProj``'s ``bmm`` into
    the transposed ``[T, H * v]`` output."""
    from megatron.lite.model.glm_loop.vllm.primitive.attention import backward

    q = _rand((T, HEADS * (NOPE + ROPE)), 14).view(T, HEADS, NOPE + ROPE)
    w_uk_t, w_uv = _rand((HEADS, NOPE, R), 15, NOPE**-0.5), _rand((HEADS, R, V), 16, R**-0.5)

    def uk(a, b):
        part = q[:, :, :NOPE] if (a, b) == (0, T) else q[a:b, :, :NOPE].contiguous()
        return torch.bmm(part.transpose(0, 1), w_uk_t).transpose(0, 1)

    whole = uk(0, T)
    _rows_match(whole, uk, "bmm W_UK")
    latent = _rand((T, HEADS, R), 17)
    out = backward._UVProj.apply(latent, w_uv, HEADS, V)
    _rows_match(out, lambda a, b: backward._UVProj.apply(latent[a:b].contiguous(), w_uv, HEADS, V), "bmm W_UV")
