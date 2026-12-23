# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The first slot's input norm must be the rollout's ``fused_embed_norm``, not ``RMSNorm.forward_cuda``."""

from types import SimpleNamespace

import pytest
import torch

from megatron.lite.model.glm_loop.vllm import model as M

DIM = 6144


@pytest.mark.parametrize(
    "index,residual,want",
    [(0, False, "embed"), (3, False, "plain"), (1, True, "add")],
    ids=["first-slot", "region-start", "inner-slot"],
)
def test_slot_picks_the_input_norm(monkeypatch, index, residual, want):
    used = []

    def plain(norm, x, r=None):
        used.append("plain" if r is None else "add")
        return x if r is None else (x, r)

    monkeypatch.setattr(M.dense, "rms_norm", plain)
    monkeypatch.setattr(M.dense, "embed_rms_norm", lambda norm, x: used.append("embed") or x)
    monkeypatch.setattr(M, "attention", lambda block, slot, state, x, **k: x)
    block = SimpleNamespace(input_layernorm=None, post_attention_layernorm=None, is_moe=True)
    model = SimpleNamespace(
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(hf_text_config=None)),
        weights=SimpleNamespace(layers=[block]), cfg=SimpleNamespace(window=1, index_topk=1),
        _moe=lambda b, x, i, c: x,
    )
    x = torch.ones(2, 4)
    slot = SimpleNamespace(index=index, physical=0)
    state = SimpleNamespace(save=lambda k, v: None)
    M.GlmLoopModel._slot(model, slot, state, x, x if residual else None, None)
    assert used[0] == want


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_bitwise_the_rollout_kernel():
    from vllm.model_executor.determinism.batch_invariant import rms_norm_batch_invariant
    from vllm.model_executor.layers.fused_embed_norm import fused_embed_norm

    from megatron.lite.model.glm_loop.vllm.primitive import dense

    gen = torch.Generator(device="cuda").manual_seed(0)
    table = (torch.randn(8192, DIM, generator=gen, device="cuda") * 0.02).bfloat16()
    weight = torch.rand(DIM, generator=gen, device="cuda").bfloat16()
    ids = torch.randint(0, len(table), (4096,), generator=gen, device="cuda")
    norm = SimpleNamespace(weight=weight, variance_epsilon=1e-5)
    hidden = table[ids].requires_grad_(True)
    got = dense.embed_rms_norm(norm, hidden)
    assert torch.equal(got, fused_embed_norm(ids, table, chain_weight=weight, eps=1e-5)[1])
    # Control: the unfused norm rounds some rows differently, so the comparison is not blind.
    assert not torch.equal(got, rms_norm_batch_invariant(hidden.detach(), weight, 1e-5))
    got.backward(torch.ones_like(got))
    assert torch.isfinite(hidden.grad).all() and hidden.grad.any()
