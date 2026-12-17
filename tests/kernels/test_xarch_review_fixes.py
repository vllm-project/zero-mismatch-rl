# SPDX-License-Identifier: Apache-2.0
"""Targeted regressions closing the 3 review issues on vllm/deepseek-v4.1-flash-v035-xarch-optin:

  1. RMSNorm reshape-copy writeback bug (batch_invariant.py) for contiguous views,
     strided 2D views, dim-(0,1)-transposed 3D reshape-copy, mixed view+copy, and
     non-contiguous last-dim / weight layouts (BF16 & FP32, with/without residual).
  2. exp2_poly_rn IEEE-754 boundary contract (xarch_attn.cu + Triton _xarch_exp2_poly_rn):
     exact x = -126.0f normal floor, subnormals in (-150, -126), underflow <= -150,
     high finite range [127.5, 128.0) (e.g. 127.75), overflow >= 128.0, canonical qNaN,
     <= 1 ULP vs FP64 exp2 across 50k+ inputs, plus Engram gate, softmax_xarch,
     sparse_mla_fwd_xarch boundary & CUDA Graph capture+replay regressions.
  3. Fail-closed acceptance verifier (verify_xarch_pd_acceptance.py): positive test +
     11 negative tests (missing arm, extra arm, missing eval, missing prompt, missing
     position, missing bin kind, missing native LP, NaN/Inf, 1-bit flip, disjoint-time
     per-rank concurrency, zero graph replay).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import pathlib
import struct
import sys

import numpy as np
import pytest
import torch

# Ensure sibling verifier module is importable under pytest regardless of CWD
_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from verify_xarch_pd_acceptance import verify_acceptance_bundle  # noqa: E402


def _u32_hex(val: float) -> str:
    return f"0x{struct.unpack('<I', struct.pack('<f', float(val)))[0]:08x}"


def _sha256_tensor(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


def _ulp_diff_f32(a: np.float32, b: np.float32) -> int:
    if np.isnan(a) and np.isnan(b):
        return 0
    if np.isnan(a) or np.isnan(b):
        return 10**9
    if np.isinf(a) and np.isinf(b):
        return 0 if np.sign(a) == np.sign(b) else 10**9
    if np.isinf(a) or np.isinf(b):
        return 10**9
    ua = int(np.frombuffer(np.float32(a).tobytes(), dtype=np.uint32)[0])
    ub = int(np.frombuffer(np.float32(b).tobytes(), dtype=np.uint32)[0])
    if ua == 0x80000000:
        ua = 0
    if ub == 0x80000000:
        ub = 0
    return abs(ua - ub)


# =============================================================================
# 1. Fail-closed acceptance verifier positive + 11 negative unit tests (CPU)
# =============================================================================
def _make_valid_bundle() -> dict:
    def _pos_rec(tok: int, lp: float, tag: str) -> dict:
        sha_l = hashlib.sha256(f"logits:{tag}".encode()).hexdigest()
        sha_p = hashlib.sha256(f"logprobs:{tag}".encode()).hexdigest()
        return {
            "token_id": tok,
            "native_lp_u32": _u32_hex(lp),
            "top20_u32": [_u32_hex(lp), _u32_hex(lp - 0.5)],
            "bins": {
                "logits_tail1.bin": {"sha256": sha_l, "all_finite": True, "num_elems": 129280},
                "logprobs_tail1.bin": {"sha256": sha_p, "all_finite": True, "num_elems": 129280},
            },
        }

    positions = {
        "P0_short": {"0": _pos_rec(101, -0.25, "p0k0"), "1": _pos_rec(202, -0.75, "p0k1")},
        "P5_long_8192": {"0": _pos_rec(303, -1.25, "p5k0"), "7": _pos_rec(404, -0.125, "p5k7")},
    }
    prov = {
        "git_sha": "deadbeef" * 5,
        "ext_so_sha256": "1" * 64,
        "weight_snapshot": "2cba9e42aa026125f3ed06c6d98c1db82f7ca027",
        "kv_dtype": "fp8_ds_mla",
        "graph_mode": "FULL_AND_PIECEWISE",
    }
    good_samples = [
        {"t": 1.0, "per_rank": {str(r): 32.0 for r in range(8)}},
        {"t": 1.2, "per_rank": {str(r): 64.0 for r in range(8)}},
    ]
    return {
        "schema": {
            "vocab_size": 129280,
            "expected_arms": ["sm90_dp8_bs64", "sm100_cp8"],
            "expected_pairs": [
                {"label": "SM90_DP8_bs64 vs SM100_CP8", "arm_a": "sm90_dp8_bs64", "arm_b": "sm100_cp8"}
            ],
            "expected_positions": {"P0_short": [0, 1], "P5_long_8192": [0, 7]},
        },
        "arms": {
            "sm90_dp8_bs64": {
                "provenance": copy.deepcopy(prov),
                "dp_size": 8,
                "target_per_rank": 64,
                "metrics_samples": copy.deepcopy(good_samples),
                "require_graph_replay": True,
                "graph_proof": {"captured_graphs": 35, "replay_count": 128},
                "eval": {"positions": copy.deepcopy(positions)},
            },
            "sm100_cp8": {
                "provenance": copy.deepcopy(prov),
                "eval": {"positions": copy.deepcopy(positions)},
            },
        },
    }


def test_verifier_valid_bundle_passes():
    rep = verify_acceptance_bundle(_make_valid_bundle())
    assert rep["all_pass"] is True
    assert rep["failure_count"] == 0
    assert rep["pairs_checked"] == 1


@pytest.mark.parametrize(
    "case_name,mutator",
    [
        ("missing_arm", lambda b: b["arms"].pop("sm100_cp8")),
        ("extra_unknown_arm", lambda b: b["arms"].__setitem__("rogue_arm", copy.deepcopy(b["arms"]["sm100_cp8"]))),
        ("missing_eval", lambda b: b["arms"]["sm100_cp8"].pop("eval")),
        ("missing_prompt", lambda b: b["arms"]["sm100_cp8"]["eval"]["positions"].pop("P5_long_8192")),
        ("missing_position", lambda b: b["arms"]["sm100_cp8"]["eval"]["positions"]["P5_long_8192"].pop("7")),
        (
            "missing_bin_kind",
            lambda b: b["arms"]["sm100_cp8"]["eval"]["positions"]["P0_short"]["0"]["bins"].pop("logits_tail1.bin"),
        ),
        (
            "missing_native_lp",
            lambda b: b["arms"]["sm100_cp8"]["eval"]["positions"]["P0_short"]["0"].pop("native_lp_u32"),
        ),
        (
            "nan_native_lp",
            lambda b: b["arms"]["sm100_cp8"]["eval"]["positions"]["P0_short"]["0"].__setitem__(
                "native_lp_u32", "0x7fc00000"
            ),
        ),
        (
            "non_finite_bin_flag",
            lambda b: b["arms"]["sm100_cp8"]["eval"]["positions"]["P0_short"]["0"]["bins"]["logits_tail1.bin"].__setitem__(
                "all_finite", False
            ),
        ),
        (
            "one_bit_lp_diff",
            lambda b: b["arms"]["sm100_cp8"]["eval"]["positions"]["P0_short"]["1"].__setitem__(
                "native_lp_u32", _u32_hex(-0.7500001)
            ),
        ),
        (
            "disjoint_per_rank_concurrency",
            lambda b: b["arms"]["sm90_dp8_bs64"].__setitem__(
                "metrics_samples",
                [
                    {"t": 1.0, "per_rank": {str(r): (64.0 if r < 4 else 16.0) for r in range(8)}},
                    {"t": 1.2, "per_rank": {str(r): (16.0 if r < 4 else 64.0) for r in range(8)}},
                ],
            ),
        ),
        (
            "zero_graph_replay",
            lambda b: b["arms"]["sm90_dp8_bs64"]["graph_proof"].__setitem__("replay_count", 0),
        ),
    ],
)
def test_verifier_negative_cases_fail_closed(case_name, mutator):
    bundle = _make_valid_bundle()
    mutator(bundle)
    rep = verify_acceptance_bundle(bundle)
    assert rep["all_pass"] is False, f"{case_name} unexpectedly passed!"
    assert rep["failure_count"] > 0, f"{case_name} recorded 0 failures!"


# =============================================================================
# 2. RMSNorm reshape-copy & non-contiguous layout regressions (GPU, XARCH=1)
# =============================================================================
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("has_weight", [True, False])
@pytest.mark.parametrize(
    "layout_mode",
    [
        "contig_3d",
        "strided_2d_view",
        "both_transpose_01_reshape_copy",
        "in_view_res_transpose_01_copy",
        "in_transpose_01_copy_res_view",
        "last_dim_noncontig",
        "noncontig_weight",
    ],
)
def test_rmsnorm_xarch_residual_layouts_and_writeback(monkeypatch, dtype, has_weight, layout_mode):
    from vllm.model_executor.determinism.batch_invariant import rms_norm_batch_invariant

    monkeypatch.setenv("VLLM_BI_CROSS_ARCH", "1")
    torch.manual_seed(20261210)
    B, T, H = 3, 4, 256
    eps = 1e-6

    x_ref_in = torch.randn((B, T, H), dtype=dtype, device="cuda")
    r_ref_in = torch.randn((B, T, H), dtype=dtype, device="cuda")
    w_base = torch.randn((H,), dtype=dtype, device="cuda") if has_weight else None

    # Contiguous baseline under rms_norm_batch_invariant
    x_contig = x_ref_in.clone()
    r_contig = r_ref_in.clone()
    out_contig, res_contig = rms_norm_batch_invariant(x_contig, w_base, eps, residual=r_contig)

    # FP64 independent mathematical reference
    r_fp64 = r_ref_in.double() + x_ref_in.double()
    rms_fp64 = torch.rsqrt(r_fp64.pow(2).mean(dim=-1, keepdim=True) + eps)
    y_fp64 = r_fp64 * rms_fp64 * (w_base.double() if w_base is not None else 1.0)

    # Construct the specific layout case
    if layout_mode == "contig_3d":
        x = x_ref_in.clone()
        r = r_ref_in.clone()
        w = w_base
    elif layout_mode == "strided_2d_view":
        x_buf = torch.full((B * T, H + 64), 7.5, dtype=dtype, device="cuda")
        r_buf = torch.full((B * T, H + 64), -3.25, dtype=dtype, device="cuda")
        x_buf[:, :H].copy_(x_ref_in.reshape(B * T, H))
        r_buf[:, :H].copy_(r_ref_in.reshape(B * T, H))
        x = x_buf[:, :H]
        r = r_buf[:, :H]
        w = w_base
    elif layout_mode == "both_transpose_01_reshape_copy":
        # Classic bug repro: transpose(0, 1) keeps stride(-1) == 1, yet reshape(-1, H) copies!
        x = x_ref_in.transpose(0, 1).contiguous().transpose(0, 1)
        r = r_ref_in.transpose(0, 1).contiguous().transpose(0, 1)
        assert x.stride(-1) == 1 and not x.is_contiguous()
        assert r.stride(-1) == 1 and not r.is_contiguous()
        w = w_base
    elif layout_mode == "in_view_res_transpose_01_copy":
        x = x_ref_in.clone()
        r = r_ref_in.transpose(0, 1).contiguous().transpose(0, 1)
        assert x.is_contiguous() and r.stride(-1) == 1 and not r.is_contiguous()
        w = w_base
    elif layout_mode == "in_transpose_01_copy_res_view":
        x = x_ref_in.transpose(0, 1).contiguous().transpose(0, 1)
        r = r_ref_in.clone()
        assert x.stride(-1) == 1 and not x.is_contiguous() and r.is_contiguous()
        w = w_base
    elif layout_mode == "last_dim_noncontig":
        x = x_ref_in.transpose(-1, -2).contiguous().transpose(-1, -2)
        r = r_ref_in.transpose(-1, -2).contiguous().transpose(-1, -2)
        assert x.stride(-1) != 1 and r.stride(-1) != 1
        w = w_base
    elif layout_mode == "noncontig_weight":
        x = x_ref_in.transpose(0, 1).contiguous().transpose(0, 1)
        r = r_ref_in.transpose(0, 1).contiguous().transpose(0, 1)
        if w_base is not None:
            w_pad = torch.empty((H * 2,), dtype=dtype, device="cuda")
            w_pad[::2].copy_(w_base)
            w = w_pad[::2]
            assert not w.is_contiguous()
        else:
            w = None
    else:
        raise ValueError(layout_mode)

    x_before = x.clone()
    r_before = r.clone()
    out, res = rms_norm_batch_invariant(x, w, eps, residual=r)

    # Verify in-place mutation actually updated caller's original tensors!
    assert out is x and res is r
    assert not torch.equal(x, x_before), f"{layout_mode}: input tensor was NOT written back!"
    assert not torch.equal(r, r_before), f"{layout_mode}: residual tensor was NOT written back!"

    # Bit-exact equality vs contiguous path
    exp_out = out_contig.reshape(x.shape)
    exp_res = res_contig.reshape(r.shape)
    assert torch.equal(out.contiguous().view(torch.uint8), exp_out.contiguous().view(torch.uint8))
    assert torch.equal(res.contiguous().view(torch.uint8), exp_res.contiguous().view(torch.uint8))

    # Accuracy vs independent FP64 reference
    atol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    assert torch.allclose(out.double(), y_fp64.reshape(x.shape), atol=atol, rtol=atol)
    assert torch.allclose(res.double(), r_fp64.reshape(r.shape), atol=atol, rtol=atol)

    if layout_mode == "strided_2d_view":
        assert torch.all(x_buf[:, H:] == 7.5)
        assert torch.all(r_buf[:, H:] == -3.25)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rmsnorm_xarch_empty_and_no_residual(monkeypatch):
    from vllm.model_executor.determinism.batch_invariant import rms_norm_batch_invariant

    monkeypatch.setenv("VLLM_BI_CROSS_ARCH", "1")
    w = torch.ones((64,), dtype=torch.bfloat16, device="cuda")
    # Empty 3D tensor
    e_in = torch.empty((0, 3, 64), dtype=torch.bfloat16, device="cuda")
    e_res = torch.empty((0, 3, 64), dtype=torch.bfloat16, device="cuda")
    eo, er = rms_norm_batch_invariant(e_in, w, 1e-6, residual=e_res)
    assert eo.shape == (0, 3, 64) and er.shape == (0, 3, 64)
    # Non-residual transposed 3D
    x = torch.randn((2, 3, 64), dtype=torch.bfloat16, device="cuda")
    y_c = rms_norm_batch_invariant(x.clone(), w, 1e-6)
    y_t = rms_norm_batch_invariant(x.transpose(0, 1).contiguous().transpose(0, 1), w, 1e-6)
    assert torch.equal(y_c.view(torch.uint8), y_t.contiguous().view(torch.uint8))


# =============================================================================
# 3. exp2_poly_rn boundary, FP64 ULP, Engram gate, softmax & Graph replay (GPU)
# =============================================================================
def _build_exp2_test_vector() -> np.ndarray:
    specials = [
        -float("inf"),
        -200.0,
        -150.5,
        -150.0,
        float(np.nextafter(np.float32(-150.0), np.float32(0.0))),
        -149.999,
        -149.5,
        -149.0,
        -148.5,
        -140.0,
        -127.0,
        -126.5,
        float(np.nextafter(np.float32(-126.0), np.float32(-200.0))),
        -126.0,
        float(np.nextafter(np.float32(-126.0), np.float32(0.0))),
        -125.5,
        -125.0,
        -1.0,
        -0.5,
        -0.0,
        0.0,
        0.5,
        1.0,
        126.5,
        127.0,
        127.49999,
        127.5,
        127.75,
        127.99,
        float(np.nextafter(np.float32(128.0), np.float32(0.0))),
        128.0,
        128.5,
        200.0,
        float("inf"),
        float("nan"),
    ]
    parts = [
        np.array(specials, dtype=np.float32),
        np.linspace(-150.0, -125.0, 20000, dtype=np.float32),
        np.linspace(-4.0, 4.0, 20000, dtype=np.float32),
        np.linspace(126.5, float(np.nextafter(np.float32(128.0), np.float32(0.0))), 10000, dtype=np.float32),
    ]
    return np.concatenate(parts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_exp2_poly_rn_xarch_boundaries_and_fp64_ulp():
    from vllm.model_executor.kernels.batch_invariant import exp2_poly_rn_xarch

    x_np = _build_exp2_test_vector()
    x_gpu = torch.from_numpy(x_np).cuda()
    y_gpu = exp2_poly_rn_xarch(x_gpu)
    y_np = y_gpu.cpu().numpy()

    # Exact critical boundary assertions (the exact cases flagged in review #65)
    def _val_at(target: float) -> tuple[np.float32, int]:
        t = torch.tensor([target], dtype=torch.float32, device="cuda")
        out = exp2_poly_rn_xarch(t).cpu().numpy()[0]
        bits = int(np.frombuffer(np.float32(out).tobytes(), dtype=np.uint32)[0])
        return out, bits

    v_m150, b_m150 = _val_at(-150.0)
    assert b_m150 == 0x00000000, f"exp2(-150) should be +0.0, got 0x{b_m150:08x}"

    v_m149, b_m149 = _val_at(-149.0)
    assert b_m149 == 0x00000001, f"exp2(-149) should be 2^-149 (0x00000001), got 0x{b_m149:08x}"

    v_m126, b_m126 = _val_at(-126.0)
    assert b_m126 == 0x00800000, f"exp2(-126) should be 2^-126 (0x00800000), got 0x{b_m126:08x}"

    v_127_5, _ = _val_at(127.5)
    assert math.isfinite(float(v_127_5)) and _ulp_diff_f32(v_127_5, np.float32(2.0**127.5)) <= 1

    v_127_75, _ = _val_at(127.75)
    assert math.isfinite(float(v_127_75)) and _ulp_diff_f32(v_127_75, np.float32(2.0**127.75)) <= 1

    x_hi = float(np.nextafter(np.float32(128.0), np.float32(0.0)))
    v_hi, _ = _val_at(x_hi)
    assert math.isfinite(float(v_hi)) and _ulp_diff_f32(v_hi, np.float32(2.0**x_hi)) <= 1

    _, b_128 = _val_at(128.0)
    assert b_128 == 0x7F800000, f"exp2(128.0) should be +Inf, got 0x{b_128:08x}"

    _, b_nan = _val_at(float("nan"))
    assert b_nan == 0x7FC00000, f"exp2(NaN) should be canonical qNaN 0x7fc00000, got 0x{b_nan:08x}"

    # Full 50k+ point ULP check vs FP64 reference
    max_ulp = 0
    for xv, yv in zip(x_np, y_np):
        if np.isnan(xv):
            ref = np.float32("nan")
        elif xv <= -150.0:
            ref = np.float32(0.0)
        elif xv >= 128.0:
            ref = np.float32("inf")
        else:
            ref = np.float32(2.0 ** float(xv))
        u = _ulp_diff_f32(yv, ref)
        if u > max_ulp:
            max_ulp = u
    assert max_ulp <= 1, f"exp2_poly_rn_xarch max ULP error {max_ulp} > 1!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_xarch_exp2_poly_rn_boundaries():
    import triton
    import triton.language as tl
    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        _xarch_exp2_poly_rn,
    )

    @triton.jit
    def _k_triton_exp2(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = _xarch_exp2_poly_rn(x)
        tl.store(y_ptr + offs, y, mask=mask)

    x_np = np.array(
        [
            -float("inf"), -150.0, float(np.nextafter(np.float32(-150.0), np.float32(0.0))),
            -149.0, -127.0, -126.5, -126.0, -1.0, -0.5, 0.0, 127.5, 127.75,
            float(np.nextafter(np.float32(128.0), np.float32(0.0))), 128.0, float("inf"), float("nan"),
        ],
        dtype=np.float32,
    )
    x_gpu = torch.from_numpy(x_np).cuda()
    y_gpu = torch.empty_like(x_gpu)
    _k_triton_exp2[(1,)](x_gpu, y_gpu, x_np.size, BLOCK=32)
    y_np = y_gpu.cpu().numpy()

    # Exact critical checks: -150->0, -149->2^-149, -126->2^-126, 127.75 finite, 128->+Inf, NaN->NaN
    assert y_np[1] == 0.0
    assert int(np.frombuffer(y_np[3].tobytes(), dtype=np.uint32)[0]) == 0x00000001
    assert int(np.frombuffer(y_np[6].tobytes(), dtype=np.uint32)[0]) == 0x00800000
    assert math.isfinite(float(y_np[10])) and math.isfinite(float(y_np[11])) and math.isfinite(float(y_np[12]))
    assert math.isinf(float(y_np[13])) and float(y_np[13]) > 0
    assert math.isnan(float(y_np[15]))
    for idx in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
        ref = np.float32(2.0 ** float(x_np[idx]))
        assert _ulp_diff_f32(y_np[idx], ref) <= 2, f"Triton exp2 idx={idx} x={x_np[idx]} got={y_np[idx]} ref={ref}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_engram_and_sparse_mla_boundaries_and_cudagraph_replay():
    from vllm.model_executor.kernels.batch_invariant import (
        engram_post_wkv_xarch,
        softmax_xarch,
        sparse_mla_fwd_xarch,
    )

    torch.manual_seed(777)
    # 1. Engram gate extreme negative/positive dot (exercises exp2_poly_rn on both sides of 0)
    T, HC, D = 8, 4, 256
    h = torch.randn((T, HC, D), dtype=torch.bfloat16, device="cuda")
    kv = torch.randn((T, (HC + 1) * D), dtype=torch.bfloat16, device="cuda")
    # Force row 0 anti-aligned (strongly negative dot) and row 1 strongly aligned
    kv[0, :D] = -h[0, 0] * 100.0
    kv[1, :D] = h[1, 0] * 100.0
    qw = torch.ones((HC, D), dtype=torch.bfloat16, device="cuda")
    kw = torch.ones((HC, D), dtype=torch.bfloat16, device="cuda")
    mask = torch.tensor([1, 1, 1, 0, 1, 1, 1, 1], dtype=torch.bool, device="cuda")
    out_eager = engram_post_wkv_xarch(h, kv, qw, kw, mask, T, 1e-6, 1e-6)
    assert torch.isfinite(out_eager).all()
    # Masked token (row 3) must preserve hidden_states unchanged
    assert torch.equal(out_eager[3], h[3])

    # 2. softmax_xarch extreme spreads hitting -126 / subnormal / -Inf
    s_in = torch.tensor(
        [
            [0.0, -87.33654, -87.5, -103.5, -104.5, -1e9],
            [100.0, 12.66346, 0.0, -100.0, -1e9, -float("inf")],
        ],
        dtype=torch.float32,
        device="cuda",
    )
    sm = softmax_xarch(s_in, log_mode=False)
    assert torch.isfinite(sm).all()
    assert torch.allclose(sm.sum(dim=-1), torch.ones(2, device="cuda"), atol=1e-5)

    # 3. sparse_mla_fwd_xarch with partial lengths, 0-length row, and real CUDA Graph replay!
    B, H, DV, TOPK, SLOTS = 4, 32, 512, 64, 128
    q = torch.randn((B, H, DV), dtype=torch.bfloat16, device="cuda")
    kv_pool = torch.randn((SLOTS, 1, DV), dtype=torch.bfloat16, device="cuda")
    idx = torch.randint(0, SLOTS, (B, 1, TOPK), dtype=torch.int32, device="cuda")
    idx[2, 0, 10:20] = -1  # holes
    lens = torch.tensor([64, 32, 24, 0], dtype=torch.int32, device="cuda")
    sink = torch.randn((H,), dtype=torch.float32, device="cuda")

    eager_out, _ = sparse_mla_fwd_xarch(q, kv_pool, idx, 1.0 / math.sqrt(DV), sink, lens)
    assert torch.isfinite(eager_out).all()

    # Real CUDA Graph capture + mutated replay verification
    g_q = q.clone()
    g_kv = kv_pool.clone()
    g_idx = idx.clone()
    g_lens = lens.clone()
    g_out = torch.empty_like(eager_out)

    # Warmup on side stream before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            sparse_mla_fwd_xarch(g_q, g_kv, g_idx, 1.0 / math.sqrt(DV), sink, g_lens, out=g_out)
    torch.cuda.current_stream().wait_stream(s)

    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        sparse_mla_fwd_xarch(g_q, g_kv, g_idx, 1.0 / math.sqrt(DV), sink, g_lens, out=g_out)

    # Replay 3 times with mutated inputs and assert bit-exact match vs eager every time
    for step in range(3):
        torch.manual_seed(900 + step)
        q_new = torch.randn_like(g_q)
        idx_new = torch.randint(0, SLOTS, g_idx.shape, dtype=torch.int32, device="cuda")
        lens_new = torch.tensor([64, 16 + step * 8, 5, 0], dtype=torch.int32, device="cuda")
        g_q.copy_(q_new)
        g_idx.copy_(idx_new)
        g_lens.copy_(lens_new)
        cg.replay()
        ref_out, _ = sparse_mla_fwd_xarch(q_new, g_kv, idx_new, 1.0 / math.sqrt(DV), sink, lens_new)
        assert torch.equal(g_out.view(torch.uint8), ref_out.view(torch.uint8)), (
            f"CUDA Graph replay step {step} drifted vs eager!"
        )


def dump_cross_arch_digests(out_path: pathlib.Path) -> dict[str, str]:
    """Produce CPU-seeded deterministic SHA-256 digests for SM90 <-> SM100 0-bit-diff comparison."""
    from vllm.model_executor.determinism.batch_invariant import rms_norm_batch_invariant
    from vllm.model_executor.kernels.batch_invariant import (
        engram_post_wkv_xarch,
        exp2_poly_rn_xarch,
        softmax_xarch,
        sparse_mla_fwd_xarch,
    )

    os.environ["VLLM_BI_CROSS_ARCH"] = "1"
    rng = np.random.default_rng(20261210)
    digests: dict[str, str] = {}

    # 1. exp2_poly_rn_xarch full boundary + 50k sweep
    x_exp2 = torch.from_numpy(_build_exp2_test_vector()).cuda()
    digests["exp2_poly_rn_xarch_50k"] = _sha256_tensor(exp2_poly_rn_xarch(x_exp2))

    # 2. RMSNorm transposed 3D reshape-copy (BF16)
    x_np = rng.standard_normal((3, 4, 256)).astype(np.float32)
    r_np = rng.standard_normal((3, 4, 256)).astype(np.float32)
    w_np = rng.standard_normal((256,)).astype(np.float32)
    x_t = torch.from_numpy(x_np).to(torch.bfloat16).cuda().transpose(0, 1).contiguous().transpose(0, 1)
    r_t = torch.from_numpy(r_np).to(torch.bfloat16).cuda().transpose(0, 1).contiguous().transpose(0, 1)
    w_t = torch.from_numpy(w_np).to(torch.bfloat16).cuda()
    o_t, res_t = rms_norm_batch_invariant(x_t, w_t, 1e-6, residual=r_t)
    digests["rmsnorm_t01_out_bf16"] = _sha256_tensor(o_t)
    digests["rmsnorm_t01_res_bf16"] = _sha256_tensor(res_t)

    # 3. Engram extreme gate
    h_e = torch.from_numpy(rng.standard_normal((8, 4, 256)).astype(np.float32)).to(torch.bfloat16).cuda()
    kv_e = torch.from_numpy(rng.standard_normal((8, 5 * 256)).astype(np.float32)).to(torch.bfloat16).cuda()
    kv_e[0, :256] = -h_e[0, 0] * 100.0
    kv_e[1, :256] = h_e[1, 0] * 100.0
    qw_e = torch.from_numpy(rng.standard_normal((4, 256)).astype(np.float32)).to(torch.bfloat16).cuda()
    kw_e = torch.from_numpy(rng.standard_normal((4, 256)).astype(np.float32)).to(torch.bfloat16).cuda()
    m_e = torch.tensor([1, 1, 1, 0, 1, 1, 1, 1], dtype=torch.bool, device="cuda")
    digests["engram_extreme_gate"] = _sha256_tensor(
        engram_post_wkv_xarch(h_e, kv_e, qw_e, kw_e, m_e, 8, 1e-6, 1e-6)
    )

    # 4. softmax_xarch extreme spread
    s_np = np.array(
        [[0.0, -87.33654, -87.5, -103.5, -104.5, -1e9], [100.0, 12.66346, 0.0, -100.0, -1e9, -np.inf]],
        dtype=np.float32,
    )
    digests["softmax_extreme_spread"] = _sha256_tensor(softmax_xarch(torch.from_numpy(s_np).cuda(), log_mode=False))

    # 5. sparse_mla_fwd_xarch with holes + 0-len
    q_m = torch.from_numpy(rng.standard_normal((4, 32, 512)).astype(np.float32)).to(torch.bfloat16).cuda()
    kv_m = torch.from_numpy(rng.standard_normal((128, 1, 512)).astype(np.float32)).to(torch.bfloat16).cuda()
    idx_m = torch.from_numpy(rng.integers(0, 128, size=(4, 1, 64), dtype=np.int32)).cuda()
    idx_m[2, 0, 10:20] = -1
    lens_m = torch.tensor([64, 32, 24, 0], dtype=torch.int32, device="cuda")
    sink_m = torch.from_numpy(rng.standard_normal((32,)).astype(np.float32)).cuda()
    mla_out, _ = sparse_mla_fwd_xarch(q_m, kv_m, idx_m, 1.0 / math.sqrt(512), sink_m, lens_m)
    digests["sparse_mla_holes_zero"] = _sha256_tensor(mla_out)

    out_path.write_text(json.dumps(digests, indent=2) + "\n", encoding="utf-8")
    return digests


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--dump-digest":
        d = dump_cross_arch_digests(pathlib.Path(sys.argv[2]))
        print(json.dumps(d, indent=2))
        sys.exit(0)
    sys.exit(pytest.main(["-v", __file__]))
