# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The remaining whole-row calls at the production row length (GPU, T = 139264) whose operands pass 2^31 elements,
each through the production code: the dense MLP's ``silu_and_mul`` forward ([T, 24576] -> [T, 12288]);
``lora._LinearFn.backward`` (dx = dy x W_deq and the merge-STE master gradients) for ``q_b_proj`` (dy [T, 16384]),
the dense gate-up (dy [T, 24576], two master pairs) and ``o_proj`` (x and dx [T, 16384]); ``_UVProj.backward``
([64, T, 512] input gradient, W_UV gradient); and autograd's backward of the W_UK ``bmm`` (``module.uk_proj``: the
q_nope gradient [T, 64, 192] of the [T, 64, 256] ``q_b_proj`` output, from a cotangent that is the [..., :512] view
of the [T, 64, 576] query gradient, and the W_UK gradient). A 32-bit offset would wrap inside these tensors.

Per-row results: the rows of the whole-row call equal the same rows computed by a call on that slice alone, in
windows on both sides of every boundary and at the end of the row. The forward kernel is per element: bitwise. The
backward GEMMs are not required bitwise (backward run-to-run determinism is not a requirement; a slice may take
another GEMM kernel), so they are compared as values, element by element (bitwise or within 2^-7 relative of the
element plus 2^-7 of the window's rms; a wrapped offset reads other rows: errors of the order of the values
themselves). The weight-side reductions over T are compared against the sum of four quarter-row calls (control:
three quarters only must fail). A one-row shift control shows every per-row comparison sees a moved row."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

T, HEADS, R, V, RANK, NOPE, ROPE = 139264, 64, 512, 256, 32, 192, 64
CUTS = [32768, 58254, 65536, 87382, 131072]  # 2^31 / width for the widths below, and 2^15 / 2^16 / 2^17 rows
TAIL_ROWS = (1, 8)  # rows whose inputs a tail control replaces: past every 2^31-element boundary
WINDOWS = [(0, 32)] + [(c - 32, c + 32) for c in CUTS] + [(T - 32, T)]


@pytest.fixture(scope="module", autouse=True)
def batch_invariant():
    from megatron.lite.model.glm_loop.vllm.primitive import runtime

    runtime.init_batch_invariance()  # as the trainer


def _rand(shape, seed, scale=1.0, dtype=torch.bfloat16):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape, generator=g, device="cuda") * scale).to(dtype)


def _bits(t):
    t = t.contiguous()
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()])


def _close(a, b):
    """Bitwise, or every element within 2^-7 of itself plus 2^-7 of the window's rms."""
    if torch.equal(_bits(a), _bits(b)):
        return True
    af, bf = a.float(), b.float()
    tol = 2**-7 * bf.abs() + 2**-7 * bf.pow(2).mean().sqrt()
    return bool(((af - bf).abs() <= tol).all())


def _rows_match(whole, sliced_fn, what, bitwise):
    same = (lambda x, y: torch.equal(_bits(x), _bits(y))) if bitwise else _close
    for a, b in WINDOWS:
        assert same(whole[a:b], sliced_fn(a, b)), (what, a, b)
    a, b = WINDOWS[2]
    assert not same(whole[a + 1 : b + 1], sliced_fn(a, b)), (what, "control")


def _tail(t, k):
    """``t`` with its last ``k`` rows replaced by its first ``k`` (an offset that wraps for the tail rows only)."""
    out = t.clone()
    out[T - k :] = t[:k]
    return out


def _reduction_matches(whole, quarters, what, tails=None):
    """A sum over T against the sum of four quarter-row calls (fp64 accumulation of the quarters).

    Tolerance: each quarter q_i and the whole-row result W are rounded once to their output dtype (BF16 for
    ``_UVProj``'s weight gradient; unit roundoff 2^-8, the fp32 accumulation error is far below it). So
    |W - sum q_i| <= 2^-8 (|W| + sum |q_i|) <= 2^-7 sum |q_i|, since |W| ~ |sum q_i| <= sum |q_i|. The bound is
    relative to the quarters' magnitudes, not to the sum's: quarters that cancel leave their rounding in the
    reference. 2^-7 of the reference's rms is added for elements near zero. A wrapped 32-bit offset reads other rows:
    errors of the order of the values (rms), far above this. Controls, same tolerance, must fail: one quarter
    missing, and ``tails`` (k -> the whole-row result with only the last k rows' inputs replaced by the first k
    rows', past every 2^31-element boundary): a wrap confined to a few rows of the sum."""
    parts = [p.double() for p in quarters]
    ref, mag = sum(parts), sum(p.abs() for p in parts)
    tol = 2**-7 * mag + 2**-7 * ref.pow(2).mean().sqrt()
    err = (whole.double() - ref).abs()
    print(f"REDUCTION {what}: max err {float(err.max()):.4g}, max err / tol {float((err / tol).max()):.4g}")
    assert bool((err <= tol).all()), (what, float(err.max()))
    bad = sum(parts[:3])  # a quarter of the rows missing
    assert not bool(((whole.double() - bad).abs() <= tol).all()), (what, "control")
    for k, wrong in (tails or {}).items():
        r = (wrong.double() - ref).abs() / tol
        print(f"REDUCTION {what}: tail {k} rows wrong: max err / tol {float(r.max()):.4g}, "
              f"{int((r > 1).sum())} of {r.numel()} elements outside")
        assert not bool((r <= 1).all()), (what, "tail control", k)


def test_silu_and_mul_forward():
    """vLLM's ``silu_and_mul`` kernel as the dense MLP's ``act_fn`` calls it: [T, 2 * 12288] -> [T, 12288]."""
    import vllm._custom_ops  # noqa: F401  (registers torch.ops._C)

    x = _rand((T, 2 * 12288), 1)

    def act(a, b):
        xi = x if (a, b) == (0, T) else x[a:b].contiguous()
        out = torch.empty((xi.shape[0], 12288), dtype=xi.dtype, device="cuda")
        torch.ops._C.silu_and_mul(out, xi)
        return out

    _rows_match(act(0, T), act, "silu_and_mul", bitwise=True)


def _linear_backward(x, dy, w, masters, scale=2.0):
    """``lora._LinearFn.backward`` on a saved context as the forward leaves it (input x, masters A_i, B_i); the base
    is a stand-in that holds the cached ``W_deq`` [out, in], which ``dequantized_weight`` returns."""
    from megatron.lite.model.glm_loop.vllm.primitive import lora

    wrapper = SimpleNamespace(base=SimpleNamespace(_glm_loop_wdeq=w), adapter=SimpleNamespace(scale=scale))
    ctx = SimpleNamespace(saved_tensors=(x, *masters), needs_input_grad=(True, False) + (True,) * len(masters),
                          slices=[m.shape[0] for m in masters[1::2]], wrapper=wrapper, n=len(masters) // 2)
    out = lora._LinearFn.backward(ctx, dy)
    assert out[1] is None and len(out) == 2 + len(masters)
    return out[0], list(out[2:])


@pytest.mark.parametrize(
    "k,slices",
    [(2048, [16384]), (6144, [12288, 12288]), (16384, [6144])],
    ids=["q_b_proj", "dense-gate-up", "o_proj"],
)
def test_lora_ste_backward(k, slices):
    """``_LinearFn.backward`` for x [T, k], dy [T, sum(slices)]: dx per row; each master pair's gradients
    dA = s (g B)^T x and dB = s g^T (x A^T) (sums over T, fp32) against four quarter-row calls."""
    n = sum(slices)
    dy, x = _rand((T, n), 2, 0.1), _rand((T, k), 4)
    w = _rand((n, k), 3, k**-0.5)
    masters = []
    for i, rows in enumerate(slices):
        masters += [_rand((RANK, k), 5 + 2 * i, k**-0.5, torch.float32),
                    _rand((rows, RANK), 6 + 2 * i, RANK**-0.5, torch.float32)]
    sl = lambda t, a, b: t if (a, b) == (0, T) else t[a:b].contiguous()  # noqa: E731

    def grads(a, b):
        return _linear_backward(sl(x, a, b), sl(dy, a, b), w, masters)

    dx, d_masters = grads(0, T)
    _rows_match(dx, lambda a, b: grads(a, b)[0], f"dx[{n}x{k}]", bitwise=False)
    quarters = [grads(i * (T // 4), (i + 1) * (T // 4)) for i in range(4)]
    tails = {r: _linear_backward(_tail(x, r), dy, w, masters)[1] for r in TAIL_ROWS}
    for i, d in enumerate(d_masters):
        _reduction_matches(d, [q[1][i] for q in quarters], f"d{'AB'[i % 2]}{i // 2}[{n}x{k}]",
                           {r: t[i] for r, t in tails.items()})


def test_uv_proj_backward():
    """``_UVProj.backward``: the input gradient bmm([64, T, 256] x [64, 256, 512]) -> [64, T, 512] (per row) and
    the W_UV gradient bmm([64, 512, T] x [64, T, 256]) (a sum over T), from the transposed [T, 64 * 256] gradient
    the forward's output layout gives."""
    from megatron.lite.model.glm_loop.vllm.primitive.attention import backward

    latent0, g0 = _rand((T, HEADS, R), 7), _rand((T, HEADS * V), 8, 0.1)
    w0 = _rand((HEADS, R, V), 9, R**-0.5)

    def grads(a, b, src=None):
        src = latent0 if src is None else src
        latent = (src if (a, b) == (0, T) else src[a:b].contiguous()).detach().requires_grad_()
        w = w0.detach().requires_grad_()
        out = backward._UVProj.apply(latent, w, HEADS, V)
        out.backward(g0 if (a, b) == (0, T) else g0[a:b].contiguous())
        return latent.grad, w.grad

    d_latent, d_w = grads(0, T)
    _rows_match(d_latent, lambda a, b: grads(a, b)[0], "UVProj dlatent", bitwise=False)
    quarters = [grads(i * (T // 4), (i + 1) * (T // 4))[1] for i in range(4)]
    _reduction_matches(d_w, quarters, "UVProj dW_UV", {r: grads(0, T, _tail(latent0, r))[1] for r in TAIL_ROWS})


def test_uk_proj_backward():
    """Autograd's backward of ``module.uk_proj`` (the W_UK ``bmm``): the q gradient [T, 64, 256] (its q_nope part
    from bmm([64, T, 512] x [64, 512, 192])) per row, and the W_UK gradient (a sum over T), from the cotangent the
    query concatenation gives: the [..., :512] view of a [T, 64, 576] gradient."""
    from megatron.lite.model.glm_loop.vllm.primitive.attention import module

    q0 = _rand((T, HEADS * (NOPE + ROPE)), 20).view(T, HEADS, NOPE + ROPE)
    w0, g0 = _rand((HEADS, NOPE, R), 21, NOPE**-0.5), _rand((T, HEADS, R + ROPE), 22, 0.1)

    def grads(a, b, src=None):
        whole, src = (a, b) == (0, T), q0 if src is None else src
        q = (src if whole else src[a:b].contiguous()).detach().requires_grad_()
        w = w0.detach().requires_grad_()
        out = module.uk_proj(q[:, :, :NOPE], w)
        out.backward((g0 if whole else g0[a:b].contiguous())[..., :R])
        return q.grad, w.grad

    d_q, d_w = grads(0, T)
    _rows_match(d_q, lambda a, b: grads(a, b)[0], "W_UK dq", bitwise=False)
    quarters = [grads(i * (T // 4), (i + 1) * (T // 4))[1] for i in range(4)]
    _reduction_matches(d_w, quarters, "W_UK dW", {r: grads(0, T, _tail(q0, r))[1] for r in TAIL_ROWS})
