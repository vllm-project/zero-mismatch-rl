# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import contextlib
from types import SimpleNamespace

import pytest
import torch

from megatron.lite.model.glm_loop.layout import Layout, index_pattern, slot_table
from megatron.lite.model.glm_loop.vllm import model as M

LAYOUTS = [(2, 2, 2, 1, "FSFSF"), (1, 2, 2, 1, "FSFS"), (0, 3, 2, 0, "FSS"), (1, 4, 2, 2, "FSSFSSF"),
           (3, 5, 3, 2, "FSSFSFSSFS")]
LAYOUT_IDS = ["p2l2k2c1", "p1l2k2c1-mixed-block", "p0", "l4-long-regions", "p3l5k3c2"]
LONG = (1, 4, 2, 2, "FSSFSSF")
LONG_BLOCKS_3 = [[0], [1, 2, 3], [4], [5, 6, 7], [8], [9, 10]]


def _slots(P, L, K, C, physical):
    layout = Layout(P, L, K, C)
    kinds = ["full" if c == "F" else "shared" for c in physical]
    return slot_table(index_pattern(kinds, layout), layout), layout.region_boundaries, P + L + C


def _same_bytes(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape
            and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


class TestSlotBlocks:
    @pytest.mark.parametrize(
        "layout,n_blk,expected",
        [
            ((2, 2, 2, 1, "FSFSF"), 1, [[0], [1], [2], [3], [4], [5], [6]]),
            ((2, 2, 2, 1, "FSFSF"), 2, [[0, 1], [2, 3], [4, 5], [6]]),
            ((2, 2, 2, 1, "FSFSF"), 99, [[0, 1], [2, 3], [4, 5], [6]]),
            (LONG, 3, LONG_BLOCKS_3),
            (LONG, 2, [[0], [1, 2], [3, 4], [5, 6], [7, 8], [9, 10]]),
        ],
        ids=["one", "two", "whole-regions", "long-region-three", "long-region-two"],
    )
    def test_partitions(self, layout, n_blk, expected):
        slots, bounds, _ = _slots(*layout)
        assert [[s.index for s in b] for b in M.slot_blocks(slots, bounds, n_blk)] == expected

    @pytest.mark.parametrize("n_blk", [1, 2, 3, 5, 8])
    def test_boundaries_open_blocks_and_blocks_are_maximal(self, n_blk):
        slots, bounds, _ = _slots(3, 5, 3, 2, "FSSFSFSSFS")
        blocks = M.slot_blocks(slots, bounds, n_blk)
        assert [s.index for b in blocks for s in b] == [s.index for s in slots]
        for k, b in enumerate(blocks):
            assert 1 <= len(b) <= n_blk and all(s.index not in bounds for s in b[1:])
            nxt = blocks[k + 1][0].index if k + 1 < len(blocks) else None
            assert len(b) == n_blk or nxt is None or nxt in bounds  # only a boundary or the end cuts early

    @pytest.mark.parametrize(
        "recompute,n_blk,check,ok",
        [(True, 1, False, True), (True, 4, True, True), (False, 1, False, True), (True, 0, False, False),
         (True, 1.5, False, False), (True, True, False, False), (False, 2, False, False), (False, 1, True, False)],
        ids=["default", "blocks-checked", "off", "zero", "float", "bool", "blocks-without-recompute",
             "check-without-recompute"],
    )
    def test_arguments(self, recompute, n_blk, check, ok):
        with contextlib.nullcontext() if ok else pytest.raises(ValueError):
            M.check_recompute_args(recompute, n_blk, check)


class TestTensorDigest:
    def test_any_single_word_change_differs(self):
        x = torch.randn(257, 33).bfloat16()
        base = M.tensor_digest(x)
        assert torch.equal(base, M.tensor_digest(x.clone()))
        flat = x.reshape(-1).view(torch.int16)
        for i in (0, 1, 4000, flat.numel() - 1):
            y = flat.clone()
            y[i] ^= 1
            assert not torch.equal(base, M.tensor_digest(y.view(torch.bfloat16).reshape(x.shape)))

    def test_balanced_periodic_and_lane_changes_differ(self):
        a = torch.tensor([0x3F90, 0x3F90, 0x3F90], dtype=torch.int16)
        b = torch.tensor([0x3F91, 0x3F8E, 0x3F91], dtype=torch.int16)
        assert not torch.equal(M.tensor_digest(a), M.tensor_digest(b))
        x = torch.arange(70000, dtype=torch.int16)
        y = x.clone()
        y[[3, 3 + 65521]] = y[[3 + 65521, 3]]
        assert not torch.equal(M.tensor_digest(x), M.tensor_digest(y))
        rows = torch.randn(4, 8)
        assert not torch.equal(M.tensor_digest(rows), M.tensor_digest(rows[[1, 0, 2, 3]]))
        da, db = M.tensor_digest(a), M.tensor_digest(b)
        assert da[-2] != db[-2] and da[-1] != db[-1]  # both lanes see the change

    def test_structure_is_part_of_the_digest(self):
        x = torch.arange(8, dtype=torch.float32)
        assert not torch.equal(M.tensor_digest(x, None), M.tensor_digest(None, x))
        assert not torch.equal(M.tensor_digest(torch.zeros(4)), M.tensor_digest(torch.zeros(8).bfloat16()))
        assert not torch.equal(M.tensor_digest(x.reshape(2, 4)), M.tensor_digest(x.reshape(4, 2)))
        z = torch.zeros(6, dtype=torch.int16)
        assert not torch.equal(M.tensor_digest(z[:4]), M.tensor_digest(z))  # trailing zero words
        assert not torch.equal(M.tensor_digest(x, x), M.tensor_digest(x))

    def test_chunks_and_strides_do_not_change_the_digest(self, monkeypatch):
        x = torch.randn(1000, 7)
        whole = M.tensor_digest(x)
        strided = torch.randn(7, 1000).t()
        strided.copy_(x)
        monkeypatch.setattr(M, "_DIGEST_CHUNK", 37)
        assert torch.equal(M.tensor_digest(x), whole)
        assert torch.equal(M.tensor_digest(strided), whole)

    @pytest.mark.parametrize("t", [torch.randn(1, 5000, 16).transpose(1, 2), torch.randn(7, 1000).t(),
                                   torch.randn(5000)[::2]], ids=["row-split", "row-ranges", "1d"])
    def test_strided_copies_are_bounded(self, monkeypatch, t):
        whole = M.tensor_digest(t.contiguous())
        copies, real = [], torch.Tensor.contiguous

        def spy(self, *a, **k):
            if not self.is_contiguous():
                copies.append(self.numel() * self.element_size() // 2)
            return real(self, *a, **k)

        monkeypatch.setattr(M, "_DIGEST_CHUNK", 64)
        monkeypatch.setattr(torch.Tensor, "contiguous", spy)
        digest = M.tensor_digest(t)
        monkeypatch.setattr(torch.Tensor, "contiguous", real)
        assert copies and max(copies) <= 64
        assert torch.equal(digest, whole)

    def test_same_bytes_other_dtype_and_one_element_strides(self):
        h = torch.randn(16).half()
        assert not torch.equal(M.tensor_digest(h), M.tensor_digest(h.view(torch.bfloat16)))
        one = torch.arange(4.0)[::2][:1]
        assert torch.equal(M.tensor_digest(one), M.tensor_digest(one.clone()))

    def test_lanes_match_an_independent_reference(self):
        def mix(x):
            m = (1 << 64) - 1
            z = (x + 0x9E3779B97F4A7C15) & m
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
            return z ^ (z >> 31)

        def signed(v):
            v &= (1 << 64) - 1
            return v - (1 << 64) if v >> 63 else v

        words = [0x3F90, 0xBEEF, 0x0001, 0xFFFF]
        t = torch.tensor([w - (1 << 16) if w >> 15 else w for w in words], dtype=torch.int16)
        lane0 = signed(sum(w * mix(p) for p, w in enumerate(words)))
        lane1 = signed(sum(w * mix(p ^ 0x5DEECE66D) for p, w in enumerate(words)))
        assert M.tensor_digest(t)[-2:].tolist() == [lane0, lane1]


def _model(n_physical, block_assert=False, corrupt=None, cache_topk=False, cache_records=False):
    """A GlmLoopModel shell whose ``_slot`` is a small differentiable function that, like the real one,
    reads its group's top-k, its prefix source's two records and the DP token counts from shared state,
    and writes its own. ``corrupt`` = "h" / "r": the backward rerun of the final slot changes that output."""
    model = object.__new__(M.GlmLoopModel)
    torch.nn.Module.__init__(model)
    model.block_assert = block_assert
    model.block_checks = 0
    model._dp_tokens = (1.0, None)
    model._recomputing = False
    model.w = torch.nn.Parameter(torch.linspace(0.5, 1.5, n_physical, dtype=torch.float64))
    model.seen = []
    model.final_slot = None
    runs = {}

    def slot_fn(slot, state, h, r, capture):
        model.seen.append((slot.index, model._recomputing))
        runs[slot.index] = runs.get(slot.index, 0) + 1
        if slot.indexer and not (cache_topk and slot.group in state.group_topk):  # cache_topk: compute if absent
            state.group_topk[slot.group] = h.detach().sum()
        topk = state.group_topk[slot.group]
        src = 0.0
        if slot.later:
            kv_c, kv_pe = state.kv_handles[slot.prefix_source]
            src = state.mla_cache[slot.prefix_source] + 0.01 * (kv_c * kv_pe).mean()
        own = 0.0
        if cache_records:  # compute-if-absent use of the slot's own records
            if slot.index not in state.mla_cache:
                state.mla_cache[slot.index] = h.detach().mean()
            if slot.index not in state.kv_handles:
                state.kv_handles[slot.index] = (h.detach().max(), h.detach().min())
            own = state.mla_cache[slot.index] + 0.5 * state.kv_handles[slot.index][0]
        out = torch.tanh(h * model.w[slot.physical] + 0.1 * topk + src + own) * model._dp_tokens[0]
        res = (h if r is None else r) + out
        rerun = runs[slot.index] > 1 and slot.index == model.final_slot
        if rerun and corrupt == "h":
            out = out + 1e-12
        if rerun and corrupt == "r":
            res = res + 1e-12
        if not cache_records:
            state.mla_cache[slot.index] = out.mean()
            state.kv_handles[slot.index] = (out * 0.5, torch.cos(out))
        return out, res

    model._slot = slot_fn
    return model


def _overwrite(state, model):
    """Later forward work overwrites the shared state before backward runs."""
    for k in list(state.group_topk):
        state.group_topk[k] = torch.tensor(1e3, dtype=torch.float64)
    for n, k in enumerate(list(state.mla_cache)):
        if n % 3 == 1:  # backward may find entries gone: a rerun must not leave its own behind
            del state.mla_cache[k], state.kv_handles[k]
            continue
        state.mla_cache[k] = torch.tensor(-7.0, dtype=torch.float64)
        state.kv_handles[k] = (torch.full((6,), 99.0, dtype=torch.float64),) * 2
    model._dp_tokens = (3.0, None)
    return dict(state.group_topk), dict(state.kv_handles), dict(state.mla_cache), model._dp_tokens


def _run(model, slots, bounds, n_blk, checkpointed, capture=None, corrupt_at=None, backwards=1):
    model.final_slot = slots[-1].index if corrupt_at is None else corrupt_at
    state = SimpleNamespace(group_topk={}, mla_cache={}, kv_handles={})
    h0 = torch.linspace(-1, 1.3, 6, dtype=torch.float64).requires_grad_()
    h, r = h0, None
    for blk in M.slot_blocks(slots, bounds, n_blk):
        if checkpointed:
            h, r = model._checkpointed_block(blk, state, h, r, capture)
        else:
            for s in blk:
                h, r = model._slot(s, state, h, r, capture)
    loss = (h * h * torch.linspace(1, 2, 6, dtype=torch.float64)).sum() + (r * r).sum()
    forward_dp = model._dp_tokens
    out = SimpleNamespace(h=h.detach(), r=r.detach(), state=state, overwritten=_overwrite(state, model), error=None,
                          model=model, forward_dp=forward_dp)
    try:
        for i in range(backwards):
            loss.backward(retain_graph=i < backwards - 1)
    except RuntimeError as e:
        out.error = e
    out.gw, out.gh = model.w.grad, h0.grad
    return out


def _state_untouched(got):
    """Dict entries as backward found them; DP token counts as the (re)run set them, the forward's."""
    groups, kv, mla, _ = got.overwritten
    st = got.state
    same = lambda d, ref: d.keys() == ref.keys() and all(d[k] is ref[k] for k in ref)  # noqa: E731
    return same(st.group_topk, groups) and same(st.kv_handles, kv) and same(st.mla_cache, mla) \
        and got.model._dp_tokens is got.forward_dp


@pytest.fixture(autouse=True)
def _no_stream(monkeypatch):
    monkeypatch.setattr(M.dense, "pin_vllm_stream", lambda: None)


class TestCheckpointedBlock:
    @pytest.mark.parametrize("block_assert", [False, True], ids=["plain", "assert"])
    @pytest.mark.parametrize("n_blk", [1, 2, 3, 4, 99])
    @pytest.mark.parametrize("layout", LAYOUTS, ids=LAYOUT_IDS)
    def test_bytes_and_grads_equal_no_recompute(self, layout, n_blk, block_assert):
        slots, bounds, n_phys = _slots(*layout)
        ref = _run(_model(n_phys), slots, bounds, 1, checkpointed=False)
        got = _run(_model(n_phys, block_assert), slots, bounds, n_blk, checkpointed=True)
        assert got.error is None
        for name in ("h", "r", "gw", "gh"):
            assert _same_bytes(getattr(got, name), getattr(ref, name)), name
        # Every rerun put back what it touched (own records, prefix sources, top-k): state is as backward found it.
        assert _state_untouched(got)

    @pytest.mark.parametrize("capture", [None, "full", "ids"], ids=["train", "capture", "ids-only-capture"])
    def test_only_reruns_skip_and_only_the_last_slot_of_a_block(self, capture):
        # a full capture (bisecting against vLLM) reruns every routed expert; an ids-only capture (the skew arm)
        # keeps the production skip
        capture = {"full": {}, "ids": M.MoeIdsCapture()}.get(capture)
        slots, bounds, n_phys = _slots(*LONG)
        model = _model(n_phys)
        _run(model, slots, bounds, 3, checkpointed=True, capture=capture)
        forward, rerun = model.seen[:len(slots)], model.seen[len(slots):]
        assert not any(skip for _, skip in forward)
        expected = set() if type(capture) is dict else {b[-1] for b in LONG_BLOCKS_3}
        assert {i for i, skip in rerun if skip} == expected

    def test_block_assert_checks_every_block_and_skips_nothing(self):
        slots, bounds, n_phys = _slots(*LONG)
        model = _model(n_phys, block_assert=True)
        _run(model, slots, bounds, 3, checkpointed=True)
        assert model.block_checks == len(LONG_BLOCKS_3)
        assert not any(skip for _, skip in model.seen)

    def test_every_backward_of_a_retained_graph_is_a_checked_rerun(self):
        slots, bounds, n_phys = _slots(*LONG)
        ref = _run(_model(n_phys), slots, bounds, 1, checkpointed=False, backwards=2)
        model = _model(n_phys, block_assert=True)
        got = _run(model, slots, bounds, 3, checkpointed=True, backwards=2)
        assert got.error is None and _state_untouched(got)
        assert _same_bytes(got.gw, ref.gw) and _same_bytes(got.gh, ref.gh)
        assert model.block_checks == 2 * len(LONG_BLOCKS_3)

    @pytest.mark.parametrize("target", [None, 6], ids=["coda", "later-cycle"])
    @pytest.mark.parametrize("which", ["h", "r"])
    def test_block_assert_catches_either_output_and_cleans_up(self, which, target):
        slots, bounds, n_phys = _slots(*LONG)
        model = _model(n_phys, True, corrupt=which)
        got = _run(model, slots, bounds, 3, checkpointed=True, corrupt_at=target)
        assert got.error is not None and "block-boundary mismatch" in str(got.error)
        assert _state_untouched(got)


class TestRerunStartsFromBlockEntry:
    @pytest.mark.parametrize("n_blk", [1, 3])
    @pytest.mark.parametrize("layout", LAYOUTS, ids=LAYOUT_IDS)
    @pytest.mark.parametrize("cache", ["topk", "records"])
    def test_compute_if_absent(self, layout, n_blk, cache):
        slots, bounds, n_phys = _slots(*layout)
        kw = {"cache_topk": cache == "topk", "cache_records": cache == "records"}
        ref = _run(_model(n_phys, **kw), slots, bounds, 1, checkpointed=False)
        got = _run(_model(n_phys, **kw), slots, bounds, n_blk, checkpointed=True)
        assert _same_bytes(got.gw, ref.gw) and _same_bytes(got.gh, ref.gh)


def _old_checkpointed_slot(self, slot, state, hidden, residual, capture):
    """The per-slot checkpoint as it was before blocks (numerical reference for n_blk = 1)."""
    from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

    topk = None if slot.indexer else state.group_topk.get(slot.group)
    src = slot.prefix_source if slot.later else None
    src_state = (state.mla_cache.get(src), state.kv_handles.get(src)) if src is not None else None
    dp_tokens = self._dp_tokens
    calls = [0]

    def body(h, r):
        if topk is not None:
            state.group_topk[slot.group] = topk
        if src_state is not None:
            state.mla_cache[src], state.kv_handles[src] = src_state
        self._dp_tokens = dp_tokens
        self._recomputing = calls[0] > 0 and capture is None
        recompute = calls[0] > 0
        calls[0] += 1
        own = (state.kv_handles.get(slot.index), state.mla_cache.get(slot.index)) if recompute else None
        try:
            return self._slot(slot, state, h, r, capture)
        finally:
            self._recomputing = False
            if own is not None:
                for d, v in ((state.kv_handles, own[0]), (state.mla_cache, own[1])):
                    if v is None:
                        d.pop(slot.index, None)
                    else:
                        d[slot.index] = v

    with set_checkpoint_early_stop(False):
        return checkpoint(body, hidden, residual, use_reentrant=False, preserve_rng_state=False)


class TestDefaultMatchesOldPerSlot:
    @pytest.mark.parametrize("layout", LAYOUTS, ids=LAYOUT_IDS)
    def test_outputs_grads_and_skips(self, layout):
        slots, bounds, n_phys = _slots(*layout)
        old = _model(n_phys)
        old._checkpointed_block = lambda blk, *a: _old_checkpointed_slot(old, blk[0], *a)
        ref = _run(old, slots, bounds, 1, checkpointed=True)
        new = _model(n_phys)
        got = _run(new, slots, bounds, 1, checkpointed=True)
        for name in ("h", "r", "gw", "gh"):
            assert _same_bytes(getattr(got, name), getattr(ref, name)), name
        assert new.seen == old.seen
        assert new._dp_tokens is got.forward_dp and old._dp_tokens is ref.forward_dp


class TestConfiguration:
    def test_constructor_checks_before_building(self, monkeypatch):
        monkeypatch.setattr(M, "init_runtime", lambda *a, **k: pytest.fail("built before the argument check"))
        with pytest.raises(ValueError):
            M.GlmLoopModel(SimpleNamespace(hf_path="x"), recompute=False, recompute_block=2)

    def test_constructor_keeps_the_settings(self, monkeypatch):
        rt = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=None))
        monkeypatch.setattr(M, "init_runtime", lambda *a, **k: rt)
        monkeypatch.setattr(M, "load_weights", lambda cfg, vc: SimpleNamespace(layers=[]))
        monkeypatch.setattr(M.GlmLoopModel, "_build_rope", lambda self: None)
        model = M.GlmLoopModel(SimpleNamespace(hf_path="x", layout=Layout(1, 2, 2, 1)), recompute=True, recompute_block=3,
                               block_assert=True)
        assert (model.recompute, model.recompute_block, model.block_assert, model.block_checks) == (True, 3, True, 0)

    def test_defaults_are_per_slot_without_check(self, monkeypatch):
        from megatron.lite.model.glm_loop.vllm import protocol

        rt = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=None))
        monkeypatch.setattr(M, "init_runtime", lambda *a, **k: rt)
        monkeypatch.setattr(M, "load_weights", lambda cfg, vc: SimpleNamespace(layers=[]))
        monkeypatch.setattr(M.GlmLoopModel, "_build_rope", lambda self: None)
        for kw in ({}, {"recompute": True}):
            model = M.GlmLoopModel(SimpleNamespace(hf_path="x", layout=Layout(1, 2, 2, 1)), **kw)
            assert (model.recompute_block, model.block_assert) == (1, False)
        cfg = protocol.ImplConfig(hf_path="x")
        assert (cfg.recompute_block, cfg.block_assert) == (1, False)

    def test_protocol_passes_block_settings(self, monkeypatch):
        from megatron.lite.model.glm_loop.vllm import protocol

        seen = {}
        monkeypatch.setattr(M, "GlmLoopModel", lambda cfg, **kw: seen.update(kw) or SimpleNamespace())
        protocol._build(None, protocol.ImplConfig(hf_path="x", recompute=True, recompute_block=3, block_assert=True))
        assert (seen["recompute"], seen["recompute_block"], seen["block_assert"]) == (True, 3, True)


class TestMoeSkip:
    def test_flag_skips_the_routed_experts(self, monkeypatch):
        calls = []

        def mlp(x):
            calls.append("experts")
            return x * 2

        monkeypatch.setattr(M, "forward_context", lambda *a: contextlib.nullcontext())
        routed = []

        def routing(m, x):
            calls.append("routing")
            return x * 2.0, x * 0.5, torch.argsort(x)

        def moe(m, x, run, cap, lora, masters):
            y, *rest = run(x)
            routed.append(rest)
            return y

        monkeypatch.setattr(M.moe_ops, "routing", routing)
        monkeypatch.setattr(M.moe_ops, "moe", moe)
        model = object.__new__(M.GlmLoopModel)
        model.vllm_config, model._dp_tokens, model.lora = None, (None, None), None
        block = SimpleNamespace(mlp=mlp, physical=0)
        xs = [torch.tensor(v, requires_grad=True) for v in ([0.3, -1.0, 2.0], [1.5, 0.2, -0.7], [-2.0, 0.9, 0.1])]
        modes = ((False, ["experts", "routing"]), (True, ["routing"]), (False, ["experts", "routing"]))
        for x, (flag, expect) in zip(xs, modes, strict=True):  # one physical layer, different inputs per call
            calls.clear()
            model._recomputing = flag
            model._moe(block, x, 0, None)
            assert calls == expect
        assert len(routed) == len(xs)
        for x, got in zip(xs, routed, strict=True):
            assert all(_same_bytes(a, b) for a, b in zip(got, [x * 0.5, torch.argsort(x), x * 2.0], strict=True))


class _MoeFn(torch.autograd.Function):
    """Like the real MoE function: ``run`` gives the routed output and the routing; backward uses only the saved
    input and routing weights (mlp(x) = x * we * sigmoid(x * g), weights = sigmoid(x * g))."""

    @staticmethod
    def forward(ctx, x, we, g, run):
        y, weights, ids, logits = run(x.clone())
        ctx.save_for_backward(x, weights, we, g)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, s, we, g = ctx.saved_tensors
        ds = s * (1 - s)
        dx = dy * (we * s + x * we * ds * g)
        return dx, (dy * x * s).sum().reshape(we.shape), (dy * x * we * ds * x).sum().reshape(g.shape), None


class TestRealMoeUnderBlocks:
    """The real ``_moe`` inside checkpointed blocks: forward values and gradients equal a plain autograd
    reference, and every block size, with and without the check, gives the same bytes."""

    def _arm(self, monkeypatch, n_blk, mode, block_assert=False):
        slots, bounds, n_phys = _slots(*LONG)
        model = _model(n_phys, block_assert)
        we = torch.nn.Parameter(torch.linspace(0.6, 1.4, n_phys, dtype=torch.float64))
        g = torch.nn.Parameter(torch.linspace(-0.5, 0.7, n_phys, dtype=torch.float64))
        model.we, model.g = we, g
        model.vllm_config = None
        model.lora = SimpleNamespace(expert_masters=lambda p: (we[p:p + 1], g[p:p + 1]))  # per physical layer

        def routing(m, x):
            logits = x * g[m.physical]
            return logits, torch.sigmoid(logits), torch.argsort(x)

        monkeypatch.setattr(M, "forward_context", lambda *a: contextlib.nullcontext())
        monkeypatch.setattr(M.moe_ops, "routing", routing)
        monkeypatch.setattr(M.moe_ops, "moe", lambda m, x, run, cap, lora, masters: _MoeFn.apply(x, *masters, run))

        def slot_fn(slot, state, h, r, capture):
            p = slot.physical
            x = torch.tanh(h * model.w[p])
            if mode == "reference":
                y = x * we[p] * torch.sigmoid(x * g[p])
            else:  # as in the real slot, the MoE output is the slot's last saved-tensor op
                block = SimpleNamespace(physical=p, mlp=lambda xin: xin * we[p] * torch.sigmoid(xin * g[p]))
                block.mlp.physical = p
                y = model._moe(block, x, slot.index, capture)
            return y, (h if r is None else r) + y

        model._slot = slot_fn
        got = _run(model, slots, bounds, n_blk, checkpointed=mode == "blocks")
        got.gwe, got.gg = we.grad, g.grad
        return got

    @pytest.mark.parametrize("block_assert", [False, True], ids=["unchecked", "checked"])
    @pytest.mark.parametrize("n_blk", [1, 3])
    def test_outputs_and_grads(self, monkeypatch, n_blk, block_assert):
        ref = self._arm(monkeypatch, 1, "reference")
        plain = self._arm(monkeypatch, 1, "plain")
        got = self._arm(monkeypatch, n_blk, "blocks", block_assert)
        assert got.error is None and got.model._recomputing is False
        for name in ("h", "r", "gw", "gh", "gwe", "gg"):
            assert torch.allclose(getattr(plain, name), getattr(ref, name), rtol=1e-12, atol=1e-12), name
            assert _same_bytes(getattr(got, name), getattr(plain, name)), name
        assert got.model.block_checks == (len(M.slot_blocks(*_slots(*LONG)[:2], n_blk)) if block_assert else 0)


class _RecordedMoe(torch.autograd.Function):
    """Per-row MoE stand-in that logs its forward and backward calls (the real one's backward is an EP
    collective: every rank must run the same number)."""

    @staticmethod
    def forward(ctx, x, run, log):
        y, weights, ids, logits = run(x.clone())
        ctx.log = log
        log.append("fwd")
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        ctx.log.append("bwd")
        return dy * (1.0 + x), None, None


class TestMoeChunks:
    """``_moe`` in fixed chunks: the same rows, outputs and routed ids as one call; every rank runs as many calls
    as the rank with most rows, a rank out of rows runs a one-row zero call whose backward still runs."""

    def _run(self, monkeypatch, own, counts, chunk, capture=None, detach_dropped=False, grad=True, ckpt=False):
        monkeypatch.setattr(M, "MOE_CHUNK_TOKENS", chunk)
        contexts, log = [], []
        monkeypatch.setattr(M, "forward_context", lambda cfg, n, across: contexts.append(
            (n, None if across is None else across.tolist())) or contextlib.nullcontext())

        def routing(m, x):
            return x * 2.0, torch.sigmoid(x), (x * 7).long() % 5

        monkeypatch.setattr(M.moe_ops, "routing", routing)

        def moe(m, x, run, cap, lora, masters):
            y = _RecordedMoe.apply(x, run, log)
            if detach_dropped and not x.abs().sum():  # a dropped call whose output left the graph
                y = y.detach()
            if cap is not None:
                cap["ids"] = (x.detach() * 7).long() % 5
            return y

        monkeypatch.setattr(M.moe_ops, "moe", moe)
        model = object.__new__(M.GlmLoopModel)
        model.vllm_config, model.lora, model._recomputing = None, None, False
        model._dp_tokens = (own, None if counts is None else torch.tensor(counts))
        x = torch.linspace(-2.0, 3.0, own * 3, dtype=torch.float64).reshape(own, 3).requires_grad_()
        block = SimpleNamespace(mlp=lambda xin: torch.tanh(xin) * 1.5, physical=0)
        if not grad:
            with torch.no_grad():
                y = model._moe(block, x, 4, capture)
            return SimpleNamespace(y=y, g=None, contexts=contexts, log=log, capture=capture)
        if ckpt:  # the chunk loop under a non-reentrant checkpoint: forward, rerun in backward, backward
            from torch.utils.checkpoint import checkpoint

            y = checkpoint(lambda t: model._moe(block, t, 4, capture), x, use_reentrant=False)
        else:
            y = model._moe(block, x, 4, capture)
        y.sum().backward()
        return SimpleNamespace(y=y.detach(), g=x.grad, contexts=contexts, log=log, capture=capture)

    def test_chunks_are_one_call_bitwise(self, monkeypatch):
        ref = self._run(monkeypatch, 10, [10, 3], 1 << 30, M.MoeIdsCapture())
        got = self._run(monkeypatch, 10, [10, 3], 4, M.MoeIdsCapture())
        assert _same_bytes(got.y, ref.y) and _same_bytes(got.g, ref.g)
        assert list(got.capture) == ["slot004.moe_ids"]
        assert torch.equal(got.capture["slot004.moe_ids"], ref.capture["slot004.moe_ids"])
        # every call's DP context: this rank's rows (at least 1) and every rank's rows of the call (at least 1)
        assert got.contexts == [(4, [4, 3]), (4, [4, 1]), (2, [2, 1])]

    def test_no_grad_chunks_have_the_per_call_contexts(self, monkeypatch):
        """The rollout-side forward (no grad: logprob checks): same per-call DP contexts as with grad, output bitwise
        the one-call output, nothing captured."""
        ref = self._run(monkeypatch, 3, [10, 3], 1 << 30, grad=False)
        got = self._run(monkeypatch, 3, [10, 3], 4, M.MoeIdsCapture(), grad=False)
        assert ref.contexts == [(3, [10, 3])]
        assert got.contexts == [(3, [4, 3]), (1, [4, 1]), (1, [2, 1])]
        assert _same_bytes(got.y, ref.y) and dict(got.capture) == {} and got.log == []

    def test_short_rank_captures_only_its_own_rows(self, monkeypatch):
        got = self._run(monkeypatch, 3, [10, 3], 4, M.MoeIdsCapture())
        ids = got.capture["slot004.moe_ids"]
        assert ids.shape[0] == 3 and not ids.requires_grad

    @pytest.mark.parametrize("own", [10, 3], ids=["full-rank", "short-rank"])
    def test_chunks_under_a_checkpoint(self, monkeypatch, own):
        """Forward and the backward's rerun each run every call (dropped ones included), backward once per call:
        the same counts on a full and on a short rank."""
        got = self._run(monkeypatch, own, [10, 3], 4, ckpt=True)
        ref = self._run(monkeypatch, own, [10, 3], 4)
        assert got.log.count("fwd") == 6 and got.log.count("bwd") == 3
        assert _same_bytes(got.y, ref.y) and _same_bytes(got.g, ref.g)

    def test_a_dropped_call_outside_the_graph_raises(self, monkeypatch):
        with pytest.raises(RuntimeError, match="dropped MoE call"):
            self._run(monkeypatch, 3, [10, 3], 4, detach_dropped=True)

    @pytest.mark.parametrize("own,counts", [(10, [10, 3]), (3, [10, 3])], ids=["full-rank", "short-rank"])
    def test_expert_master_grads_equal_one_call(self, monkeypatch, own, counts):
        """Full-weight mode (expert masters fed to every call): the masters' gradients summed over the chunk calls
        equal the one-call gradients (float64: to summation order), and a short rank's dropped calls add nothing
        (its one-call reference has no peer rows, so no dropped call)."""
        we = torch.nn.Parameter(torch.tensor([1.3], dtype=torch.float64))
        g = torch.nn.Parameter(torch.tensor([0.4], dtype=torch.float64))

        def arm(chunk, across):
            we.grad = g.grad = None
            monkeypatch.setattr(M, "MOE_CHUNK_TOKENS", chunk)
            monkeypatch.setattr(M, "forward_context", lambda *a: contextlib.nullcontext())
            monkeypatch.setattr(M.moe_ops, "routing", lambda m, x: (x * g, torch.sigmoid(x * g), (x * 7).long() % 5))
            monkeypatch.setattr(M.moe_ops, "moe", lambda m, x, run, cap, lora, masters: _MoeFn.apply(x, *masters, run))
            model = object.__new__(M.GlmLoopModel)
            model.vllm_config, model._recomputing = None, False
            model.lora = SimpleNamespace(expert_masters=lambda p: (we, g))
            model._dp_tokens = (own, torch.tensor(across))
            x = torch.linspace(-2.0, 3.0, own * 3, dtype=torch.float64).reshape(own, 3).requires_grad_()
            block = SimpleNamespace(mlp=lambda xin: xin * we * torch.sigmoid(xin * g), physical=0)
            y = model._moe(block, x, 4, None)
            (y * torch.cos(y)).sum().backward()
            return y.detach(), x.grad, we.grad.clone(), g.grad.clone()

        ref = arm(1 << 30, [own, own])
        got = arm(4, counts)
        assert _same_bytes(got[0], ref[0])
        for a, b in zip(got[1:], ref[1:]):
            assert a.shape == b.shape and bool(a.abs().sum()) and torch.allclose(a, b, rtol=1e-13, atol=0), (a, b)

    def test_short_rank_runs_every_call_and_its_backward(self, monkeypatch):
        got = self._run(monkeypatch, 3, [10, 3], 4)
        assert got.contexts == [(3, [4, 3]), (1, [4, 1]), (1, [2, 1])]  # rank 1 of the same three calls
        assert got.log.count("fwd") == got.log.count("bwd") == 3  # the dropped calls' collectives run too
        assert got.y.shape == (3, 3) and torch.isfinite(got.g).all()


def _attention_module():
    from megatron.lite.model.glm_loop.vllm.primitive.attention import module

    return module


class TestDriver:
    """``hidden_states`` drives the blocks: the checkpoint sees the configured partition, every slot runs
    once per forward, regions are entered at block starts, and the result does not depend on the block size."""

    def _driver(self, monkeypatch, layout, n_blk, recompute, grad=True, taps=None, offload="0", capture=None,
                real_save=False):
        if offload is None:
            monkeypatch.delenv("MLITE_GLM_OFFLOAD_CKPT", raising=False)
        else:
            monkeypatch.setenv("MLITE_GLM_OFFLOAD_CKPT", offload)
        slots, bounds, n_phys = _slots(*layout)
        model = _model(n_phys)
        model.recompute, model.recompute_block = recompute, n_blk
        model.cfg = SimpleNamespace(slots=slots, layout=SimpleNamespace(region_boundaries=bounds))
        model.max_model_len = 64
        model.vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=None))
        model.weights = SimpleNamespace(embed_tokens=torch.linspace(-1, 1, 24, dtype=torch.float64).reshape(4, 6),
                                        norm=None)
        model.rope_rows = lambda positions: None
        entered, blocks = [], []

        def enter(slot, h, r, region, tap):
            entered.append(slot)
            out = (h if r is None else h + r) * 0.5
            tap(slot, out)
            return out, None

        real_block = model._checkpointed_block

        def block_spy(blk, *a):
            blocks.append([s.index for s in blk])
            return real_block(blk, *a)

        model._enter_region = enter
        model._checkpointed_block = block_spy
        expected_ids, sources = {}, {}
        if real_save:  # each slot's output goes through the real ``_moe`` (recording stand-in kernel, 2 chunks of
            slot_fn = model._slot  # 4 rows) and is saved through the real ForwardState.save
            monkeypatch.setattr(M, "MOE_CHUNK_TOKENS", 4)
            monkeypatch.setattr(M, "forward_context", lambda *a: contextlib.nullcontext())
            monkeypatch.setattr(M.moe_ops, "routing", lambda m, x: (x, torch.sigmoid(x), (x * 7).long() % 5))

            def moe(m, x, run, cap, lora, masters):
                y, _, ids, _ = run(x)
                if cap is not None:
                    cap["ids"] = ids.detach()
                return y + 0 * x
            monkeypatch.setattr(M.moe_ops, "moe", moe)
            model.lora, mlp = None, SimpleNamespace(mlp=lambda t: t * 1.0, physical=0)

            def saving_slot(slot, state, h, r, cap):
                out, res = slot_fn(slot, state, h, r, cap)
                expected_ids[f"slot{slot.index:03d}.moe_ids"] = (out.detach() * 7).long() % 5
                out = model._moe(mlp, out, slot.index, cap)
                state.save(f"slot{slot.index:03d}.mlp", out)
                sources[f"slot{slot.index:03d}.mlp"] = (out, out.detach().clone())  # the saved tensor, its bytes
                return out, res

            model._slot = saving_slot
        monkeypatch.setattr(M, "Packed", lambda lens, device: SimpleNamespace(
            num_tokens=sum(lens), positions=torch.arange(sum(lens))))
        states = []

        def new_state(packed, rope):
            st = SimpleNamespace(group_topk={}, mla_cache={}, kv_handles={}, capture=None, save=lambda *a: None)
            if real_save:
                st.save = lambda key, value: _attention_module().ForwardState.save(st, key, value)
            states.append(st)
            return st

        monkeypatch.setattr(M, "ForwardState", new_state)
        monkeypatch.setattr(M, "tokens_across_dp", lambda cfg, n: None)
        monkeypatch.setattr(M.dense, "rms_norm", lambda w, x, r=None: x * 1.0 if r is None else (x + r, x + r))
        with contextlib.nullcontext() if grad else torch.no_grad():
            out = model.hidden_states(torch.tensor([0, 1, 2, 3, 1, 0]), [6], capture, taps=taps)
            if grad:
                out.pow(2).sum().backward()
        calls = [i for i, _ in model.seen[:len(slots)]]
        return SimpleNamespace(out=out.detach(), g=model.w.grad, calls=calls, entered=entered, blocks=blocks,
                               slots=slots, bounds=bounds, taps=taps, states=states, expected_ids=expected_ids,
                               sources=sources)

    @pytest.mark.parametrize("n_blk", [1, 2, 3])
    @pytest.mark.parametrize("layout", LAYOUTS[2:], ids=LAYOUT_IDS[2:])
    def test_same_result_every_slot_once_regions_entered(self, monkeypatch, layout, n_blk):
        ref = self._driver(monkeypatch, layout, 1, False)
        got = self._driver(monkeypatch, layout, n_blk, True)
        assert _same_bytes(got.out, ref.out) and _same_bytes(got.g, ref.g)
        assert got.calls == [s.index for s in got.slots]
        assert got.entered == [b for b in got.bounds if b < len(got.slots)]
        assert all(len(b) <= n_blk for b in got.blocks) and sum(map(len, got.blocks)) == len(got.slots)

    @pytest.mark.parametrize("capture", ["full", "ids"], ids=["full-capture", "ids-only-capture"])
    def test_only_a_full_capture_keeps_slot_activations(self, monkeypatch, capture):
        # ForwardState.save copies every slot's activations into ``state.capture``: on for a full capture, off for
        # the ids-only one (the skew arm's), whose ids come from the MoE call itself
        capture = {"full": {}, "ids": M.MoeIdsCapture()}[capture]
        got = self._driver(monkeypatch, LAYOUTS[2], 1, True, capture=capture)
        assert len(got.states) == 1
        assert got.states[0].capture is (capture if type(capture) is dict else None)

    @pytest.mark.parametrize("n_blk", [1, 2])
    @pytest.mark.parametrize("kind", ["full", "ids"], ids=["full-capture", "ids-only-capture"])
    def test_real_save_keeps_activations_only_for_a_full_capture(self, monkeypatch, kind, n_blk):
        """Through the real ``_moe`` (chunked), the real ``ForwardState.save`` and checkpoint recompute: an ids-only
        capture ends with every slot's routed ids, in row order, and nothing else; a full capture also has every
        slot's output, as detached copies."""
        capture = {"full": {}, "ids": M.MoeIdsCapture()}[kind]
        got = self._driver(monkeypatch, LAYOUTS[2], n_blk, True, capture=capture, real_save=True)
        ids = {f"slot{s.index:03d}.moe_ids" for s in got.slots}
        acts = {f"slot{s.index:03d}.mlp" for s in got.slots} | {"final"}
        assert set(capture) == (ids | acts if kind == "full" else ids)
        assert all(not v.requires_grad for v in capture.values())
        assert all(torch.equal(capture[k], got.expected_ids[k]) for k in ids)
        if kind == "full":  # copies: the saved tensors reused in place afterwards leave the capture as saved
            with torch.no_grad():
                for src, _ in got.sources.values():
                    src.add_(1.0)
            for k, (src, snap) in got.sources.items():
                assert _same_bytes(capture[k], snap)
                assert capture[k].untyped_storage().data_ptr() != src.untyped_storage().data_ptr()

    def test_checkpoint_sees_the_configured_blocks(self, monkeypatch):
        assert self._driver(monkeypatch, LONG, 3, True).blocks == LONG_BLOCKS_3

    def test_no_grad_runs_every_slot_without_checkpoint(self, monkeypatch):
        ref = self._driver(monkeypatch, LONG, 1, False, grad=False)
        got = self._driver(monkeypatch, LONG, 3, True, grad=False)
        assert got.blocks == [] and got.calls == [s.index for s in got.slots] and _same_bytes(got.out, ref.out)

    @pytest.mark.parametrize("layout", LAYOUTS[2:], ids=LAYOUT_IDS[2:])
    def test_per_slot_taps_match_no_recompute(self, monkeypatch, layout):
        ref = self._driver(monkeypatch, layout, 1, False, taps={})
        got = self._driver(monkeypatch, layout, 1, True, taps={})
        assert set(got.taps) == set(ref.taps) == {s.index for s in got.slots} | {"final"}
        assert all(_same_bytes(got.taps[k], ref.taps[k]) for k in ref.taps)

    def test_taps_under_no_grad_are_accepted(self, monkeypatch):
        got = self._driver(monkeypatch, LONG, 3, True, grad=False, taps={})
        assert got.taps == {}

    @pytest.mark.parametrize("env,recompute,expect", [("1", True, 1), (None, True, 1), ("0", True, 0), ("1", False, 0)])
    def test_offload_context_selection(self, monkeypatch, env, recompute, expect):
        used = []

        @contextlib.contextmanager
        def ctx():
            used.append(True)
            yield

        monkeypatch.setattr(M, "_ckpt_offload_context", ctx)
        self._driver(monkeypatch, LONG, 1, recompute, offload=env)
        assert used == [True] * expect

    @pytest.mark.parametrize("exact,kind", [(None, "exact"), ("1", "exact"), ("0", "save_on_cpu")])
    def test_offload_kind(self, monkeypatch, exact, kind):
        """Exact-size pool blocks by default; MLITE_GLM_OFFLOAD_EXACT=0 restores torch's save_on_cpu(pin_memory)."""
        from megatron.lite.model.glm_loop.vllm.primitive import offload

        got = []
        monkeypatch.setattr(offload, "save_on_cpu_exact", lambda pool=None: got.append("exact") or "exact-ctx")
        monkeypatch.setattr(torch.autograd.graph, "save_on_cpu",
                            lambda pin_memory: got.append(f"save_on_cpu:{pin_memory}") or "soc-ctx")
        if exact is None:
            monkeypatch.delenv("MLITE_GLM_OFFLOAD_EXACT", raising=False)
        else:
            monkeypatch.setenv("MLITE_GLM_OFFLOAD_EXACT", exact)
        M._ckpt_offload_context()
        assert got == (["exact"] if kind == "exact" else ["save_on_cpu:True"])

    def test_taps_with_blocks_are_refused(self, monkeypatch):
        with pytest.raises(ValueError, match="taps need recompute_block == 1"):
            self._driver(monkeypatch, LONG, 2, True, taps={})


def _nested_model(n_physical, block_assert=False, corrupt=False):
    """``_model`` whose slot is norm stand-in -> attention part (reads its group top-k and prefix source records,
    writes its own, like ``attention``) -> MLP part, the attention call routed like ``GlmLoopModel._slot``.
    ``corrupt``: the third attention run of a slot (the nested rerun) changes its output."""
    model = _model(n_physical, block_assert)
    runs = {}

    def attn_part(slot, state, x):
        runs[slot.index] = runs.get(slot.index, 0) + 1
        if slot.indexer:
            state.group_topk[slot.group] = x.detach().sum()
        src = 0.0
        if slot.later:
            kv_c, kv_pe = state.kv_handles[slot.prefix_source]
            src = state.mla_cache[slot.prefix_source] + 0.01 * (kv_c * kv_pe).mean()
        a = torch.sin(x * model.w[slot.physical] + 0.1 * state.group_topk[slot.group] + src)
        if corrupt and runs[slot.index] == 3:
            a = a + 1e-12
        state.mla_cache[slot.index] = a.mean()
        state.kv_handles[slot.index] = (a * 0.5, torch.cos(a))
        return a

    def slot_fn(slot, state, h, r, capture):
        model.seen.append((slot.index, model._recomputing))
        res = h if r is None else r + h
        x = res * 0.7

        def fn(x_):
            return attn_part(slot, state, x_)

        a = model._attention_checkpoint(slot, state, fn, x) if getattr(model, "_attn_nested", False) else fn(x)
        return torch.tanh(a * a + x), res + a

    model._slot = slot_fn
    model.attn_runs = runs
    return model


class TestNestedAttentionRecompute:
    @pytest.mark.parametrize("block_assert", [False, True], ids=["plain", "assert"])
    @pytest.mark.parametrize("n_blk", [1, 2, 3])
    @pytest.mark.parametrize("layout", LAYOUTS, ids=LAYOUT_IDS)
    def test_bytes_grads_state_and_reruns(self, monkeypatch, layout, n_blk, block_assert):
        """MLITE_GLM_ATTN_RECOMPUTE=1: every slot's attention runs a third time (its nested rerun in backward),
        from the state its first call saw although later work overwrote it; outputs and grads equal the
        unchecked run bitwise and the shared state is left as backward found it."""
        slots, bounds, n_phys = _slots(*layout)
        ref = _run(_nested_model(n_phys), slots, bounds, 1, checkpointed=False)
        monkeypatch.setenv("MLITE_GLM_ATTN_RECOMPUTE", "1")
        got = _run(_nested_model(n_phys, block_assert), slots, bounds, n_blk, checkpointed=True)
        assert got.error is None
        assert _same_bytes(got.h, ref.h) and _same_bytes(got.r, ref.r)
        assert _same_bytes(got.gw, ref.gw) and _same_bytes(got.gh, ref.gh)
        assert got.model.attn_runs == {s.index: 3 for s in slots}
        assert _state_untouched(got)
        assert getattr(got.model, "_attn_nested", False) is False
        assert getattr(got.model, "attn_checks", 0) == (len(slots) if block_assert else 0)

    @pytest.mark.parametrize("env", [None, "0"], ids=["unset", "off"])
    def test_default_off_keeps_two_runs(self, monkeypatch, env):
        slots, bounds, n_phys = _slots(*LONG)
        if env is None:
            monkeypatch.delenv("MLITE_GLM_ATTN_RECOMPUTE", raising=False)
        else:
            monkeypatch.setenv("MLITE_GLM_ATTN_RECOMPUTE", env)
        got = _run(_nested_model(n_phys), slots, bounds, 1, checkpointed=True)
        assert got.error is None and got.model.attn_runs == {s.index: 2 for s in slots}

    def test_block_assert_catches_a_differing_rerun_and_cleans_up(self, monkeypatch):
        slots, bounds, n_phys = _slots(*LONG)
        monkeypatch.setenv("MLITE_GLM_ATTN_RECOMPUTE", "1")
        got = _run(_nested_model(n_phys, block_assert=True, corrupt=True), slots, bounds, 1, checkpointed=True)
        assert got.error is not None and "attention rerun of slot" in str(got.error)
        assert _state_untouched(got)
