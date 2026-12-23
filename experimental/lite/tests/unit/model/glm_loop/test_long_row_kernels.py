# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The backward's whole-row kernels at the production row length (GPU): the sparse-attention replay
(``flash_mla_sparse_fwd``) and the cuDNN DSA bank adjoint take all T = 139264 query rows in one call; a query row's
offset (row * 64 * 576) passes 2^31 from row 58255 on. Each query row's result depends only on its own inputs, so the
rows of the whole-row call must equal the same rows computed by a call on that slice alone, on both sides of the
int32 boundary and at the end of the row."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

T, HEADS, D, TOPK = 139264, 64, 576, 2048
INT32_ROWS = (2**31 - 1) // (HEADS * D)  # 58254
WINDOWS = [(0, 64), (INT32_ROWS - 64, INT32_ROWS + 64), (2 * INT32_ROWS - 32, 2 * INT32_ROWS + 32), (T - 64, T)]


def _bw():
    from megatron.lite.model.glm_loop.vllm.primitive.attention import backward

    return backward


@pytest.fixture(scope="module")
def case():
    bw = _bw()
    from megatron.lite.model.glm_loop.vllm.primitive.attention import module

    g = torch.Generator(device="cuda").manual_seed(0)
    nope = (torch.randn(T, 512, generator=g, device="cuda") * 2).clamp(-448, 448).to(torch.float8_e4m3fn)
    scales = torch.ones(T, 4, device="cuda")
    rope = torch.randn(T, 64, generator=g, device="cuda").to(torch.bfloat16)
    rec = torch.cat([nope.view(torch.uint8), scales.view(torch.uint8), rope.view(torch.uint8)], 1)
    kv = bw.dequant_records(rec.reshape(T // module.BLOCK, module.BLOCK, -1).contiguous())
    del nope, scales, rope, rec
    q = (torch.randn(T, HEADS, D, generator=g, device="cuda") * 0.3).to(torch.bfloat16)
    idx = torch.randint(0, T, (T, TOPK), generator=g, device="cuda", dtype=torch.int32)
    idx[:, -TOPK // 4 :] = torch.where(torch.rand(T, TOPK // 4, generator=g, device="cuda") < 0.5, -1,
                                       idx[:, -TOPK // 4 :])
    dout = (torch.randn(T, HEADS, 512, generator=g, device="cuda") * 0.01).to(torch.bfloat16)
    return q, kv, idx, dout, D**-0.5


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def test_replay_rows_equal_their_slice(case):
    bw = _bw()
    q, kv, idx, _, scale = case
    out, lse = bw._replay(q, kv, idx, scale)
    assert out.shape[0] == lse.shape[0] == T
    for a, b in WINDOWS:
        o, s = bw._replay(q[a:b].contiguous(), kv, idx[a:b].contiguous(), scale)
        assert torch.equal(_bits(out[a:b]), _bits(o)), (a, b, (out[a:b].float() - o.float()).abs().max().item())
        assert torch.equal(_bits(lse[a:b]), _bits(s)), (a, b)


def _ulp(t):
    """bf16 spacing at |t| (subnormal floor 2^-133)."""
    e = torch.floor(torch.log2(t.abs().float().clamp_min(2.0**-126)))
    return torch.exp2(e - 7)


def _dkv_close(got, ref):
    """Elementwise: zero exactly where the reference is zero, else within one bf16 ulp of the reference (a single
    row's contributions summed in another order at most)."""
    got, ref = got.float(), ref.float()
    zero = ref == 0
    return bool(torch.equal(got[zero], ref[zero])) and bool(((got - ref).abs() <= _ulp(ref))[~zero].all())


def test_bank_adjoint_rows_equal_their_slice(case, monkeypatch):
    """dq rows bitwise in every window. dkv row by row: the whole-row call with ``dout`` nonzero in one query row
    only must equal that row's own one-row call, element by element (a wrapped row offset reads another row's q,
    out or lse and scatters into other cache rows). Rows on both sides of each int32 boundary and the last; a
    control (the neighbouring row's dkv) must fail the comparison."""
    bw = _bw()
    monkeypatch.setattr(bw, "DSA_DETERMINISTIC", True)
    q, kv, idx, dout, scale = case
    out, lse = bw._replay(q, kv, idx, scale)
    dq, _ = bw._bank_backward(q, kv, idx, out, dout, lse, scale)
    for a, b in WINDOWS:
        dq_s, _ = bw._bank_backward(q[a:b].contiguous(), kv, idx[a:b].contiguous(), out[a:b].contiguous(),
                                    dout[a:b].contiguous(), lse[a:b].contiguous(), scale)
        assert torch.equal(_bits(dq[a:b]), _bits(dq_s)), (a, b, (dq[a:b].float() - dq_s.float()).abs().max().item())
    del dq

    def row_dkv(r):
        return bw._bank_backward(q[r : r + 1].contiguous(), kv, idx[r : r + 1].contiguous(),
                                 out[r : r + 1].contiguous(), dout[r : r + 1].contiguous(),
                                 lse[r : r + 1].contiguous(), scale)[1]

    for r in (INT32_ROWS, INT32_ROWS + 1, 2 * INT32_ROWS + 1, T - 1):
        masked = torch.zeros_like(dout)
        masked[r] = dout[r]
        _, dkv_z = bw._bank_backward(q, kv, idx, out, masked, lse, scale)
        del masked
        ref = row_dkv(r)
        nz = int((ref != 0).sum())
        print(f"DKV_ROW {r} nonzero={nz} bitwise={torch.equal(_bits(dkv_z), _bits(ref))}")
        assert nz > 0 and _dkv_close(dkv_z, ref), r
        assert not _dkv_close(dkv_z, row_dkv(r - 1)), ("control", r)
        del dkv_z
