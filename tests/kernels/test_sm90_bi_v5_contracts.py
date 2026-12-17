# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exhaustive 0-bit-diff contract tests for SM90 BI v5 kernels.

Covers:
1. ``mxfp8_e4m3_quantize`` exact IEEE-754 bit equality vs ``_mxfp8_e4m3_quantize_torch``
   across all 65,536 BF16 bit patterns (linear, shuffled, finite-only), FP32/BF16/FP16
   scale boundaries, mixed-amax opposite-sign blocks, NaN/+Inf/-Inf at every lane 0..31,
   empty/1D/3D tensors, non-contiguous and +2B unaligned slices, and DS4.1 shapes.
2. ``block32_route_and_schedule`` exact equality vs v4 ``argsort`` +
   ``block32_build_schedule_from_sorted`` across EP shapes, int32/int64 ids, -1 slots,
   all-empty rank, zero-token input, duplicate top-k ids, and exact tile boundaries
   (0, 1, 15, 16, 17, 31, 32, 33, 48).
3. ``block32_silu_mul_mxfp8_quant`` exact 0-bit-diff vs ``silu_mul_bf16`` +
   ``_mxfp8_e4m3_quantize_torch`` for clamp in ``(None, 7.0, 3.5)`` with sentinel rows.
4. End-to-end MoE v5 vs v4 exact 0-bit-diff for ``apply_router_weight_on_input`` in
   ``(False, True)`` across EP16 decode token counts ``(128, 512, 1024)``.
5. MoE v5 CUDA Graph capture and replay under mutated activations, weights, and routing
   (new random routing, duplicate hot expert, all non-local routing) vs eager v4.
6. ``_select_sm90_k32_variant`` policy unit tests (CPU-safe) and ``block32_scaled_mm_variant``
   0-bit-diff verification on SM90 CUDA.

Build note: compile ``csrc/batch_invariant/block32_mxfp4_grouped_mm.cu`` WITHOUT
``--use_fast_math`` or ``--ftz=true`` so ``log2f``/``exp2f``/subnormal rounding stay
IEEE-754 exact.
"""

from __future__ import annotations

import importlib

import pytest
import torch

from vllm.model_executor.kernels.batch_invariant import _select_sm90_k32_variant


def _load_v5_ext():
    if not torch.cuda.is_available():
        return None
    for name in (
        "vllm.block32_mxfp4_grouped_mm_sm90",
        "vllm.block32_mxfp4_grouped_mm_sm100",
    ):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        if all(
            hasattr(mod, fn)
            for fn in (
                "mxfp8_e4m3_quantize",
                "block32_route_and_schedule",
                "block32_gather_mxfp8",
                "block32_gather_mul_mxfp8_quant",
                "block32_silu_mul_mxfp8_quant",
                "block32_build_schedule_from_sorted",
                "block32_mxfp4_grouped_mm",
                "block32_mxfp4_finalize",
            )
        ):
            return mod
    return None


@pytest.fixture(scope="module")
def v5_ext():
    ext = _load_v5_ext()
    if ext is None:
        pytest.skip("SM90/SM100 block32_mxfp4_grouped_mm v5 CUDA extension not loaded")
    return ext


def _assert_quant_exact(ext, x: torch.Tensor, label: str) -> None:
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        _mxfp8_e4m3_quantize_torch,
    )

    rq, rs = _mxfp8_e4m3_quantize_torch(x, is_sf_swizzled_layout=False)
    cq, cs = ext.mxfp8_e4m3_quantize(x)
    assert rq.shape == cq.shape and rs.shape == cs.shape, label
    assert rq.dtype == cq.dtype and rs.dtype == cs.dtype, label
    assert torch.equal(rq.view(torch.uint8), cq.view(torch.uint8)), f"{label}: code diff"
    assert torch.equal(rs, cs), f"{label}: scale diff"


def test_select_sm90_k32_variant_policy() -> None:
    # C++ auto dispatch (variant=0) selects TMA/FP16-WGMMA on SM90 and tcgen05 on SM100
    # without Python bypasses to legacy cp.async v2 kernels.
    for shape in (
        (1, 5120, 5120),
        (4, 5120, 5120),
        (8, 2112, 5120),
        (8, 16384, 512),
        (16, 12288, 1536),
        (32, 12288, 1536),
        (32, 8192, 1536),
        (64, 8192, 1536),
        (64, 5120, 8192),
        (96, 5120, 8192),
        (128, 4096, 5120),
        (2048, 30720, 5120),
    ):
        assert _select_sm90_k32_variant(*shape) == 0, shape


def test_mxfp8_quantize_exhaustive_bf16_and_specials(v5_ext) -> None:
    dev = torch.device("cuda")
    all_u16 = torch.arange(65536, device=dev, dtype=torch.int32).to(torch.uint16)
    all_bf16 = all_u16.view(torch.bfloat16)
    _assert_quant_exact(v5_ext, all_bf16.reshape(2048, 32), "all_65536_bf16_linear")

    torch.manual_seed(123)
    perm = torch.randperm(65536, device=dev)
    _assert_quant_exact(v5_ext, all_bf16[perm].reshape(1024, 64), "all_65536_bf16_shuffled")

    finite_bf16 = all_bf16[torch.isfinite(all_bf16)]
    pad = (32 - (finite_bf16.numel() % 32)) % 32
    if pad:
        finite_bf16 = torch.cat(
            [finite_bf16, torch.zeros(pad, device=dev, dtype=torch.bfloat16)]
        )
    _assert_quant_exact(v5_ext, finite_bf16.reshape(-1, 32), "all_finite_bf16")

    fmax = float(torch.finfo(torch.float32).max)
    special_f32 = [
        0.0,
        -0.0,
        1e-45,
        -1e-45,
        1e-40,
        1.1754942e-38,
        1.17549435e-38,
        1.1754945e-38,
        1e-35,
        1e-20,
        448.0 * (2.0**-126),
        448.0,
        447.99997,
        448.00003,
        448.0 * 2.0,
        448.0 * 16.0,
        1e10,
        1e37,
        fmax,
        -fmax,
        float("inf"),
        float("-inf"),
        float("nan"),
    ]
    for k in range(-120, 120, 7):
        v = 448.0 * (2.0**k)
        if v < 3.4e38:
            special_f32.extend([v, v * (1.0 - 1e-7), v * (1.0 + 1e-7)])
    rows = []
    for v in special_f32:
        r = torch.zeros(32, device=dev, dtype=torch.float32)
        r[0] = v
        r[1] = -0.0
        r[17] = v * 0.5 if abs(v) < 1e38 else v
        rows.append(r)
    sp_t = torch.stack(rows, dim=0)
    _assert_quant_exact(v5_ext, sp_t, "special_fp32")
    _assert_quant_exact(v5_ext, sp_t.to(torch.bfloat16), "special_bf16")
    _assert_quant_exact(v5_ext, sp_t.to(torch.float16), "special_fp16")


def test_mxfp8_quantize_mixed_amax_nan_inf_lanes_and_layouts(v5_ext) -> None:
    dev = torch.device("cuda")
    anchors = [
        0.0,
        1e-38,
        1e-20,
        1e-5,
        0.25,
        1.0,
        446.0,
        448.0,
        450.0,
        1024.0,
        1e10,
        1e30,
        3.3895313892515355e38,
    ]
    torch.manual_seed(999)
    mixed_rows = []
    for a in anchors:
        base = (
            torch.randn(64, 32, device=dev, dtype=torch.float32) * max(a, 1e-30)
        ).to(torch.bfloat16)
        base[:, 0] = torch.tensor(a, device=dev, dtype=torch.bfloat16)
        base[:, 15] = torch.tensor(-a, device=dev, dtype=torch.bfloat16)
        mixed_rows.append(base)
    _assert_quant_exact(v5_ext, torch.cat(mixed_rows, dim=0), "mixed_amax_sign_bf16")

    for tag, sval in [
        ("nan", float("nan")),
        ("pinf", float("inf")),
        ("ninf", float("-inf")),
    ]:
        for dt in (torch.bfloat16, torch.float32):
            blk = torch.randn(32, 32, device=dev, dtype=dt)
            for lane in range(32):
                blk[lane, lane] = sval
            _assert_quant_exact(v5_ext, blk, f"{tag}_every_lane_{dt}")

    eq, es = v5_ext.mxfp8_e4m3_quantize(
        torch.empty((0, 128), device=dev, dtype=torch.bfloat16)
    )
    assert eq.shape == (0, 128) and eq.dtype == torch.float8_e4m3fn
    assert es.shape == (0, 4) and es.dtype == torch.uint8

    _assert_quant_exact(v5_ext, torch.randn(512, device=dev, dtype=torch.bfloat16), "1d")
    _assert_quant_exact(
        v5_ext, torch.randn(4, 17, 256, device=dev, dtype=torch.bfloat16), "3d"
    )
    big = torch.randn(32, 129, device=dev, dtype=torch.bfloat16)
    _assert_quant_exact(v5_ext, big[:, 1:], "noncontig_slice")
    raw_1d = torch.randn(1025, device=dev, dtype=torch.bfloat16)
    _assert_quant_exact(v5_ext, raw_1d[1:].view(8, 128), "unaligned_2b")

    for shape in (
        (1, 5120),
        (8, 5120),
        (32, 5120),
        (64, 5120),
        (64, 8192),
        (64, 15360),
        (257, 1536),
    ):
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            _assert_quant_exact(
                v5_ext,
                torch.randn(*shape, device=dev, dtype=dt) * 3.0,
                f"rand_{shape}_{dt}",
            )


@pytest.mark.parametrize(
    ("num_tokens", "topk", "g_experts", "local_experts", "use_map", "id_dt"),
    [
        (1, 6, 256, 16, True, torch.int32),
        (8, 6, 256, 16, True, torch.int64),
        (128, 6, 256, 16, True, torch.int32),
        (512, 6, 256, 16, True, torch.int32),
        (1024, 6, 256, 16, True, torch.int32),
        (1024, 6, 256, 32, True, torch.int32),
        (64, 6, 16, 16, False, torch.int32),
        (64, 6, 384, 48, True, torch.int32),
    ],
)
def test_route_and_schedule_matches_v4(
    v5_ext, num_tokens, topk, g_experts, local_experts, use_map, id_dt
) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(num_tokens + local_experts)
    topk_ids = torch.randint(0, g_experts, (num_tokens, topk), device=dev, dtype=id_dt)
    topk_ids[0, 0] = -1
    emap = None
    if use_map:
        emap = torch.full((g_experts,), -1, device=dev, dtype=torch.int32)
        emap[32 : 32 + local_experts] = torch.arange(
            local_experts, device=dev, dtype=torch.int32
        )
    total_slots = num_tokens * topk
    max_tiles = min(total_slots, local_experts) + (total_slots // 16)

    flat = topk_ids.reshape(-1).to(torch.int64)
    if emap is not None:
        local = torch.where(
            flat >= 0,
            emap[flat.clamp(0, g_experts - 1)].to(torch.int64),
            torch.full_like(flat, -1),
        )
    else:
        local = flat
    eff = torch.where(
        (local >= 0) & (local < local_experts),
        local,
        torch.full_like(local, local_experts),
    )
    order = torch.argsort(
        eff * (total_slots + 1) + torch.arange(total_slots, device=dev), stable=True
    )
    eo_r, te_r, tm_r, s2p_r = v5_ext.block32_build_schedule_from_sorted(
        eff.index_select(0, order), order, local_experts, max_tiles
    )
    eo_v, te_v, tm_v, s2p_v, p2s_v = v5_ext.block32_route_and_schedule(
        topk_ids, emap, local_experts, max_tiles
    )
    m_valid = int(eo_r[local_experts].item())
    assert torch.equal(eo_r, eo_v)
    assert torch.equal(te_r, te_v)
    assert torch.equal(tm_r, tm_v)
    assert torch.equal(s2p_r, s2p_v)
    assert torch.equal(order[:m_valid].to(torch.int32), p2s_v[:m_valid])


def test_route_and_schedule_edge_cases(v5_ext) -> None:
    dev = torch.device("cuda")
    emap = torch.full((256,), -1, device=dev, dtype=torch.int32)
    emap[100:116] = torch.arange(16, device=dev, dtype=torch.int32)

    # All non-local tokens
    topk_empty = torch.zeros((32, 6), device=dev, dtype=torch.int32)
    eo_e, te_e, _, s2p_e, _ = v5_ext.block32_route_and_schedule(
        topk_empty, emap, 16, 16 + 12
    )
    assert int(eo_e[16].item()) == 0
    assert bool((te_e == -1).all())
    assert bool((s2p_e == -1).all())

    # Zero tokens
    topk_zero = torch.empty((0, 6), device=dev, dtype=torch.int32)
    eo_z, te_z, _, s2p_z, _ = v5_ext.block32_route_and_schedule(
        topk_zero, emap, 16, 0
    )
    assert int(eo_z[16].item()) == 0
    assert te_z.numel() == 0 and s2p_z.numel() == 0

    # Duplicate top-k ids + exact tile boundaries per expert
    target_counts = [0, 1, 15, 16, 17, 31, 32, 33, 0, 2, 16, 0, 48, 0, 7, 15]
    flat_dup: list[int] = []
    for e_id, cnt in enumerate(target_counts):
        flat_dup.extend([e_id] * cnt)
    while len(flat_dup) % 6 != 0:
        flat_dup.append(-1)
    topk_dup = torch.tensor(flat_dup, device=dev, dtype=torch.int32).reshape(-1, 6)
    tot = topk_dup.numel()
    mt = min(tot, 16) + (tot // 16)
    flat64 = topk_dup.reshape(-1).to(torch.int64)
    eff = torch.where((flat64 >= 0) & (flat64 < 16), flat64, torch.full_like(flat64, 16))
    ord_r = torch.argsort(eff * (tot + 1) + torch.arange(tot, device=dev), stable=True)
    eo_r, te_r, tm_r, s2p_r = v5_ext.block32_build_schedule_from_sorted(
        eff[ord_r], ord_r, 16, mt
    )
    eo_v, te_v, tm_v, s2p_v, p2s_v = v5_ext.block32_route_and_schedule(
        topk_dup, None, 16, mt
    )
    mv = int(eo_r[16].item())
    assert torch.equal(eo_r, eo_v)
    assert torch.equal(te_r, te_v)
    assert torch.equal(tm_r, tm_v)
    assert torch.equal(s2p_r, s2p_v)
    assert torch.equal(ord_r[:mv].to(torch.int32), p2s_v[:mv])


@pytest.mark.parametrize("clamp_limit", [None, 7.0, 3.5])
def test_silu_mul_mxfp8_quant_exact(v5_ext, clamp_limit) -> None:
    from vllm.model_executor.kernels.batch_invariant import (
        require_batch_invariant_kernel,
        silu_mul_bf16,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        _mxfp8_e4m3_quantize_torch,
    )

    require_batch_invariant_kernel()
    dev = torch.device("cuda")
    torch.manual_seed(42)
    mm1 = (torch.randn(512, 4608, device=dev, dtype=torch.bfloat16) * 4.0).contiguous()
    mm1[0, 0] = 7.0
    mm1[0, 1] = 100.0
    mm1[0, 2] = -100.0
    mm1[0, 3] = 0.0
    mm1[0, 4] = -0.0
    mm1[0, 2304] = -7.0
    mm1[0, 2305] = 50.0
    mm1[0, 2306] = -50.0
    m_valid = 73
    eo = torch.zeros(17, device=dev, dtype=torch.int32)
    eo[16] = m_valid
    mid_ref = silu_mul_bf16(mm1, clamp_limit=clamp_limit)
    rq, rs = _mxfp8_e4m3_quantize_torch(mid_ref[:m_valid], is_sf_swizzled_layout=False)
    vq, vs = v5_ext.block32_silu_mul_mxfp8_quant(mm1, eo, 16, clamp_limit)
    assert torch.equal(rq.view(torch.uint8), vq[:m_valid].view(torch.uint8))
    assert torch.equal(rs, vs[:m_valid])


def _run_moe_v4_ref(
    ext, hs, tids, tw, w1, w1_s, w2, w2_s, emap, local_experts, g_experts, apply_rw, out
) -> None:
    from vllm.model_executor.kernels.batch_invariant import silu_mul_bf16
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        _mxfp8_e4m3_quantize_torch,
    )

    num_tokens, topk = tids.shape
    total_slots = num_tokens * topk
    max_tiles = min(total_slots, local_experts) + (total_slots // 16)
    flat = tids.reshape(-1).to(torch.int64)
    local = torch.where(
        flat >= 0,
        emap[flat.clamp(0, g_experts - 1)].to(torch.int64),
        torch.full_like(flat, -1),
    )
    eff = torch.where(
        (local >= 0) & (local < local_experts),
        local,
        torch.full_like(local, local_experts),
    )
    order = torch.argsort(
        eff * (total_slots + 1) + torch.arange(total_slots, device=hs.device),
        stable=True,
    )
    se = eff.index_select(0, order)
    tok = torch.div(order, topk, rounding_mode="floor")
    ap = hs.index_select(0, tok).contiguous()
    if apply_rw:
        ws = tw.reshape(-1).index_select(0, order).unsqueeze(-1)
        ap = (ap.float() * ws.float()).to(hs.dtype)
    a1q, a1s = _mxfp8_e4m3_quantize_torch(ap, False)
    eo, te, tm, s2p = ext.block32_build_schedule_from_sorted(
        se, order, local_experts, max_tiles
    )
    mm1 = ext.block32_mxfp4_grouped_mm(a1q, a1s, w1, w1_s, eo, te, tm)
    mid = silu_mul_bf16(mm1, clamp_limit=7.0)
    a2q, a2s = _mxfp8_e4m3_quantize_torch(mid, False)
    mm2 = ext.block32_mxfp4_grouped_mm(a2q, a2s, w2, w2_s, eo, te, tm)
    ext.block32_mxfp4_finalize(mm2, s2p, tw, out, apply_rw)


def _run_moe_v5(
    ext, hs, tids, tw, w1, w1_s, w2, w2_s, emap, local_experts, apply_rw, out
) -> None:
    num_tokens, topk = tids.shape
    total_slots = num_tokens * topk
    max_tiles = min(total_slots, local_experts) + (total_slots // 16)
    eo, te, tm, s2p, p2s = ext.block32_route_and_schedule(
        tids, emap, local_experts, max_tiles
    )
    if apply_rw:
        a1q, a1s = ext.block32_gather_mul_mxfp8_quant(
            hs, tw, p2s, eo, local_experts, topk
        )
    else:
        tq, ts = ext.mxfp8_e4m3_quantize(hs)
        a1q, a1s = ext.block32_gather_mxfp8(tq, ts, p2s, eo, local_experts, topk)
    mm1 = ext.block32_mxfp4_grouped_mm(a1q, a1s, w1, w1_s, eo, te, tm)
    a2q, a2s = ext.block32_silu_mul_mxfp8_quant(mm1, eo, local_experts, 7.0)
    mm2 = ext.block32_mxfp4_grouped_mm(a2q, a2s, w2, w2_s, eo, te, tm)
    ext.block32_mxfp4_finalize(mm2, s2p, tw, out, apply_rw)


@pytest.mark.parametrize("num_tokens", [128, 512, 1024])
@pytest.mark.parametrize("apply_rw", [False, True])
def test_moe_v5_matches_v4_zero_bit_diff(v5_ext, num_tokens, apply_rw) -> None:
    from vllm.model_executor.kernels.batch_invariant import (
        require_batch_invariant_kernel,
    )

    require_batch_invariant_kernel()
    dev = torch.device("cuda")
    hidden, inter, local_e, g_e, topk = 5120, 2304, 16, 384, 6
    torch.manual_seed(100 + num_tokens)
    w1 = torch.randint(0, 256, (local_e, inter * 2, hidden // 2), device=dev, dtype=torch.uint8)
    w1_s = torch.randint(120, 132, (local_e, inter * 2, hidden // 32), device=dev, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (local_e, hidden, inter // 2), device=dev, dtype=torch.uint8)
    w2_s = torch.randint(120, 132, (local_e, hidden, inter // 32), device=dev, dtype=torch.uint8)
    emap = torch.full((g_e,), -1, device=dev, dtype=torch.int32)
    emap[:local_e] = torch.arange(local_e, device=dev, dtype=torch.int32)

    hs = torch.randn(num_tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.5
    tids = torch.randint(0, g_e, (num_tokens, topk), device=dev, dtype=torch.int32)
    tw = torch.softmax(torch.randn(num_tokens, topk, device=dev, dtype=torch.float32), dim=-1)
    out_v4 = torch.empty_like(hs)
    out_v5 = torch.empty_like(hs)
    _run_moe_v4_ref(v5_ext, hs, tids, tw, w1, w1_s, w2, w2_s, emap, local_e, g_e, apply_rw, out_v4)
    _run_moe_v5(v5_ext, hs, tids, tw, w1, w1_s, w2, w2_s, emap, local_e, apply_rw, out_v5)
    assert torch.equal(out_v4.view(torch.uint16), out_v5.view(torch.uint16))


@pytest.mark.parametrize("apply_rw", [False, True])
def test_moe_v5_cudagraph_replay_mutated_routing(v5_ext, apply_rw) -> None:
    from vllm.model_executor.kernels.batch_invariant import (
        require_batch_invariant_kernel,
    )

    require_batch_invariant_kernel()
    dev = torch.device("cuda")
    num_tokens, hidden, inter, local_e, g_e, topk = 128, 5120, 2304, 16, 384, 6
    torch.manual_seed(777)
    w1 = torch.randint(0, 256, (local_e, inter * 2, hidden // 2), device=dev, dtype=torch.uint8)
    w1_s = torch.randint(120, 132, (local_e, inter * 2, hidden // 32), device=dev, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (local_e, hidden, inter // 2), device=dev, dtype=torch.uint8)
    w2_s = torch.randint(120, 132, (local_e, hidden, inter // 32), device=dev, dtype=torch.uint8)
    emap = torch.full((g_e,), -1, device=dev, dtype=torch.int32)
    emap[:local_e] = torch.arange(local_e, device=dev, dtype=torch.int32)

    hs = torch.randn(num_tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.5
    tids = torch.randint(0, g_e, (num_tokens, topk), device=dev, dtype=torch.int32)
    tw = torch.softmax(torch.randn(num_tokens, topk, device=dev, dtype=torch.float32), dim=-1)
    out_ref = torch.empty_like(hs)
    out_cg = torch.empty_like(hs)

    # Warmup before capture
    _run_moe_v5(v5_ext, hs, tids, tw, w1, w1_s, w2, w2_s, emap, local_e, apply_rw, out_ref)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_moe_v5(v5_ext, hs, tids, tw, w1, w1_s, w2, w2_s, emap, local_e, apply_rw, out_cg)

    graph.replay()
    assert torch.equal(out_ref.view(torch.uint16), out_cg.view(torch.uint16))

    for new_tids in (
        torch.randint(0, g_e, (num_tokens, topk), device=dev, dtype=torch.int32),
        torch.full((num_tokens, topk), 3, device=dev, dtype=torch.int32),
        torch.full((num_tokens, topk), g_e - 1, device=dev, dtype=torch.int32),
    ):
        hs.copy_(torch.randn_like(hs) * 0.7)
        tids.copy_(new_tids)
        tw.copy_(torch.softmax(torch.randn_like(tw), dim=-1))
        out_cg.fill_(1.25)
        graph.replay()
        _run_moe_v4_ref(
            v5_ext, hs, tids, tw, w1, w1_s, w2, w2_s, emap, local_e, g_e, apply_rw, out_ref
        )
        assert torch.equal(out_ref.view(torch.uint16), out_cg.view(torch.uint16))


def test_block32_scaled_mm_variants_zero_bit_diff() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from vllm.model_executor.kernels.batch_invariant import (
        require_batch_invariant_kernel,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    require_batch_invariant_kernel()
    op_var = getattr(torch.ops.vllm_batch_invariant, "block32_scaled_mm_variant", None)
    if op_var is None:
        pytest.skip("block32_scaled_mm_variant op not available")

    dev = torch.device("cuda")
    torch.manual_seed(2026)
    for m in (8, 32, 64, 96):
        for n, k in ((2112, 5120), (12288, 1536), (5120, 8192), (8192, 1536)):
            a = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * 0.5
            w = torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.5
            aq, as_ = mxfp8_e4m3_quantize(a, is_sf_swizzled_layout=False)
            wq, ws_ = mxfp8_e4m3_quantize(w, is_sf_swizzled_layout=False)
            ref = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
            torch.ops.vllm_batch_invariant.block32_scaled_mm(
                aq, as_, wq, ws_, ref, False, 1
            )
            for variant in (2, 3, 4):
                got = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
                op_var(aq, as_, wq, ws_, got, False, 1, variant)
                assert torch.equal(ref.view(torch.uint16), got.view(torch.uint16)), (
                    f"variant={variant} mismatch at ({m}, {n}, {k})"
                )


@pytest.mark.parametrize("byte_offset", [1, 2, 7])
def test_block32_gather_mxfp8_unaligned_offset_slice(v5_ext, byte_offset) -> None:
    """Contiguous prequantized FP8 slice with non-16B-aligned data_ptr must not fault."""
    dev = torch.device("cuda")
    torch.manual_seed(314 + byte_offset)
    m, k, local_e, g_e, topk = 64, 5120, 16, 384, 6
    raw_q = torch.randint(
        0, 256, (m * k + 32,), device=dev, dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    raw_s = torch.randint(
        118, 134, (m * (k // 32) + 16,), device=dev, dtype=torch.uint8
    )
    tok_q_unaligned = raw_q[byte_offset : byte_offset + m * k].view(m, k)
    tok_s_unaligned = raw_s[1 : 1 + m * (k // 32)].view(m, k // 32)
    assert tok_q_unaligned.is_contiguous()
    assert tok_q_unaligned.data_ptr() % 16 == byte_offset % 16
    assert tok_s_unaligned.is_contiguous()
    assert tok_s_unaligned.data_ptr() % 16 == 1

    tok_q_aligned = tok_q_unaligned.clone()
    tok_s_aligned = tok_s_unaligned.clone()
    assert tok_q_aligned.data_ptr() % 16 == 0

    emap = torch.full((g_e,), -1, device=dev, dtype=torch.int32)
    emap[:local_e] = torch.arange(local_e, device=dev, dtype=torch.int32)
    tids = torch.randint(0, g_e, (m, topk), device=dev, dtype=torch.int32)
    max_tiles = min(m * topk, local_e) + (m * topk // 16)
    eo, _, _, _, p2s = v5_ext.block32_route_and_schedule(tids, emap, local_e, max_tiles)
    m_valid = int(eo[local_e].item())
    assert m_valid > 0

    ref_q, ref_s = v5_ext.block32_gather_mxfp8(
        tok_q_aligned, tok_s_aligned, p2s, eo, local_e, topk
    )
    got_q, got_s = v5_ext.block32_gather_mxfp8(
        tok_q_unaligned, tok_s_unaligned, p2s, eo, local_e, topk
    )
    torch.cuda.synchronize()
    assert torch.equal(
        ref_q[:m_valid].view(torch.uint8), got_q[:m_valid].view(torch.uint8)
    )
    assert torch.equal(ref_s[:m_valid], got_s[:m_valid])

    # Also check direct PyTorch index_select equivalence and non-contiguous input
    tok_idx = torch.div(p2s[:m_valid].to(torch.int64), topk, rounding_mode="floor")
    assert torch.equal(
        tok_q_aligned.view(torch.uint8).index_select(0, tok_idx),
        got_q[:m_valid].view(torch.uint8),
    )
    assert torch.equal(tok_s_aligned.index_select(0, tok_idx), got_s[:m_valid])

    padded_q = torch.randint(0, 256, (m, k + 1), device=dev, dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    nc_q = padded_q[:, 1:]
    assert not nc_q.is_contiguous()
    nc_out_q, nc_out_s = v5_ext.block32_gather_mxfp8(
        nc_q, tok_s_aligned, p2s, eo, local_e, topk
    )
    assert torch.equal(
        nc_q.contiguous().view(torch.uint8).index_select(0, tok_idx),
        nc_out_q[:m_valid].view(torch.uint8),
    )
    assert torch.equal(tok_s_aligned.index_select(0, tok_idx), nc_out_s[:m_valid])


@pytest.mark.parametrize("clamp_limit", [None, 7.0])
def test_block32_silu_mul_mxfp8_quant_unaligned_offset_slice(
    v5_ext, clamp_limit
) -> None:
    """Contiguous +2B offset BF16 slice passed to silu_mul_mxfp8_quant must stay exact."""
    from vllm.model_executor.kernels.batch_invariant import (
        require_batch_invariant_kernel,
        silu_mul_bf16,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        _mxfp8_e4m3_quantize_torch,
    )

    require_batch_invariant_kernel()
    dev = torch.device("cuda")
    torch.manual_seed(512)
    m, two_n = 64, 4608
    raw = (torch.randn(m * two_n + 8, device=dev, dtype=torch.bfloat16) * 3.0)
    mm1_unaligned = raw[1 : 1 + m * two_n].view(m, two_n)
    assert mm1_unaligned.is_contiguous()
    assert mm1_unaligned.data_ptr() % 16 == 2

    m_valid = 37
    eo = torch.zeros(17, device=dev, dtype=torch.int32)
    eo[16] = m_valid
    mid_ref = silu_mul_bf16(mm1_unaligned.clone(), clamp_limit=clamp_limit)
    rq, rs = _mxfp8_e4m3_quantize_torch(mid_ref[:m_valid], is_sf_swizzled_layout=False)
    vq, vs = v5_ext.block32_silu_mul_mxfp8_quant(mm1_unaligned, eo, 16, clamp_limit)
    torch.cuda.synchronize()
    assert torch.equal(rq.view(torch.uint8), vq[:m_valid].view(torch.uint8))
    assert torch.equal(rs, vs[:m_valid])


def test_block32_gather_mul_mxfp8_quant_unaligned_offset_slice(v5_ext) -> None:
    """Contiguous +2B offset BF16 hidden_states and +4B offset weights must stay exact."""
    dev = torch.device("cuda")
    torch.manual_seed(613)
    m, k, local_e, g_e, topk = 32, 5120, 16, 384, 6
    raw_h = torch.randn(m * k + 8, device=dev, dtype=torch.bfloat16) * 0.5
    hs_unaligned = raw_h[1 : 1 + m * k].view(m, k)
    raw_w = torch.rand(m * topk + 4, device=dev, dtype=torch.float32)
    tw_unaligned = raw_w[1 : 1 + m * topk].view(m, topk)
    assert hs_unaligned.is_contiguous() and hs_unaligned.data_ptr() % 16 == 2
    assert tw_unaligned.is_contiguous() and tw_unaligned.data_ptr() % 16 == 4

    emap = torch.full((g_e,), -1, device=dev, dtype=torch.int32)
    emap[:local_e] = torch.arange(local_e, device=dev, dtype=torch.int32)
    tids = torch.randint(0, g_e, (m, topk), device=dev, dtype=torch.int32)
    max_tiles = min(m * topk, local_e) + (m * topk // 16)
    eo, _, _, _, p2s = v5_ext.block32_route_and_schedule(tids, emap, local_e, max_tiles)
    m_valid = int(eo[local_e].item())

    rq, rs = v5_ext.block32_gather_mul_mxfp8_quant(
        hs_unaligned.clone(), tw_unaligned.clone(), p2s, eo, local_e, topk
    )
    gq, gs = v5_ext.block32_gather_mul_mxfp8_quant(
        hs_unaligned, tw_unaligned, p2s, eo, local_e, topk
    )
    torch.cuda.synchronize()
    assert torch.equal(rq[:m_valid].view(torch.uint8), gq[:m_valid].view(torch.uint8))
    assert torch.equal(rs[:m_valid], gs[:m_valid])
