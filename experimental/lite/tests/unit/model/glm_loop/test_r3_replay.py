# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""R3 router replay in the glm_loop trainer: the rollout's ``routed_experts`` visit ``v`` forces slot ``v``'s routed
experts (dense visit 0 included in the count, never consulted), with the routing weights recomputed on the forced ids
from the live logits. CPU: a stand-in for vLLM's ``grouped_topk``, the real ``_moe`` / ``moe_ops.routing`` / ``moe_ops.moe``
forward, the real ``RouterReplay`` and ``RouterReplayDriver``."""
import contextlib
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from megatron.lite.model.glm_loop.layout import Layout
from megatron.lite.model.glm_loop.vllm import model as M
from megatron.lite.model.glm_loop.vllm import protocol as P
from megatron.lite.primitive.modules.router_replay import RouterReplay, RouterReplayAction

E, K, H, C = 8, 2, 4, 2.5  # experts, top_k, hidden, routed_scaling_factor
SPLIT = 2  # rows per grouped_topk kernel call


def _grouped_topk(scores, groups, topk_group, topk, renormalize, scale, bias, scoring_func, is_padding=None):
    """vLLM's ``grouped_topk`` as GLM Loop calls it (one group, sigmoid): weights ``c * s / S``. As under
    VLLM_BATCH_INVARIANT, a long input is split by calling the module attribute again."""
    assert (groups, topk_group, renormalize, scoring_func, is_padding) == (1, 1, True, 1, None)
    if scores.shape[0] > SPLIT:
        args = (groups, topk_group, topk, renormalize, scale, bias, scoring_func)
        parts = [sys.modules["vllm._custom_ops"].grouped_topk(rows, *args) for rows in scores.split(SPLIT)]
        return tuple(torch.cat(p) for p in zip(*parts))
    s = torch.sigmoid(scores.float())
    ids = (s + bias).topk(topk, -1).indices
    w = s.gather(1, ids)
    return scale * w / w.sum(-1, keepdim=True), ids.to(torch.int32)


@pytest.fixture(autouse=True)
def _vllm_ops(monkeypatch):
    ops = types.ModuleType("vllm._custom_ops")
    ops.grouped_topk = _grouped_topk
    vllm = types.ModuleType("vllm")
    vllm._custom_ops = ops
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", ops)


class _Gate:
    def __init__(self, w, bias):
        self.w, self.e_score_correction_bias = w, bias

    def __call__(self, x):
        return x.float() @ self.w.t(), None


class _Mlp:
    """A MegaMoE-installed ``DeepseekV2MoE`` stand-in: its forward routes its own rows with ``ops.grouped_topk``."""

    routed_scaling_factor = C

    def __init__(self, gate_w, bias):
        self.gate = _Gate(gate_w, bias)
        self.experts = SimpleNamespace(routed_experts=SimpleNamespace(top_k=K))
        self.fused_ids = []

    def live(self, x):
        return _grouped_topk(self.gate(x)[0], 1, 1, K, True, C, self.gate.e_score_correction_bias, 1)

    def shared_experts(self, x):
        return torch.zeros_like(x)

    def __call__(self, x):
        w, ids = sys.modules["vllm._custom_ops"].grouped_topk(
            self.gate(x)[0], 1, 1, K, True, C, self.gate.e_score_correction_bias, 1, None)
        self.fused_ids.append(ids)
        return (w.unsqueeze(-1) * x.unsqueeze(1) * (ids.unsqueeze(-1) + 1)).sum(1).to(x.dtype)


def _mlp(seed):
    g = torch.Generator().manual_seed(seed)
    return _Mlp(torch.randn(E, H, generator=g), torch.zeros(E))


def _model(monkeypatch, slots=7, chunk=None):
    monkeypatch.setattr(M, "forward_context", lambda *a: contextlib.nullcontext())
    if chunk is not None:
        monkeypatch.setattr(M, "MOE_CHUNK_TOKENS", chunk)
    model = object.__new__(M.GlmLoopModel)
    model.vllm_config, model._dp_tokens, model.lora, model.ep_size = None, (None, None), None, 1
    model.r3_routers = [SimpleNamespace(router_replay=None) for _ in range(slots)]
    return model


def _replay(model, slot, target, action=RouterReplayAction.REPLAY_FORWARD):
    rr = RouterReplay()
    rr.target_topk_idx = target
    rr.replay_backward_list.append(target)
    rr.replay_backward_mask_list.append(None)
    rr.router_replay_action = action
    model.r3_routers[slot].router_replay = rr
    return rr


@pytest.fixture(autouse=True)
def _clean_replay():
    RouterReplay.clear_global_router_replay_instances()
    RouterReplay.reset_replay_stats()
    yield
    RouterReplay.clear_global_router_replay_instances()


def _target(rows, seed=7):
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(rows)])


def _same_sets(a, b):
    return torch.equal(a.long().sort(-1).values, b.long().sort(-1).values)


class TestForcedIds:
    """Replay forces the given ids: perturbed logits change the live routing, not the replayed one."""

    @pytest.mark.parametrize("grad,chunk", [(True, None), (False, None), (True, 3), (False, 3)],
                             ids=["grad", "no-grad", "grad-chunked", "no-grad-chunked"])
    def test_perturbed_logits_keep_the_replayed_ids(self, monkeypatch, grad, chunk):
        rows = 8
        x = torch.randn(rows, H)
        target = _target(rows)
        seen = []
        for seed in (1, 2):  # two different gates: the live routing differs
            model = _model(monkeypatch, chunk=chunk)
            mlp = _mlp(seed)
            live = mlp.live(x)[1]
            seen.append(live)
            _replay(model, 4, target)
            capture = {}
            with torch.set_grad_enabled(grad):
                model._moe(SimpleNamespace(mlp=mlp, physical=4), x.clone().requires_grad_(grad), 4, capture)
            fused = torch.cat(mlp.fused_ids)
            assert _same_sets(fused, target)
            if grad:
                assert _same_sets(capture["slot004.moe_ids"], target)
        assert not _same_sets(seen[0], seen[1])
        assert RouterReplay.replay_stats()["calls"] == 2  # one select_indices per slot visit, chunked or not

    def test_unforced_slot_and_record_route_natively(self, monkeypatch):
        x = torch.randn(5, H)
        model, mlp = _model(monkeypatch), _mlp(3)
        live = mlp.live(x)[1]
        rr = _replay(model, 4, _target(5), action=RouterReplayAction.RECORD)
        with torch.no_grad():
            model._moe(SimpleNamespace(mlp=mlp, physical=4), x, 4, None)
        assert torch.equal(mlp.fused_ids[0], live) and torch.equal(rr.recorded_topk_idx, live)
        _replay(model, 4, _target(5))
        with torch.no_grad():
            model._moe(SimpleNamespace(mlp=mlp, physical=4), x, 4, None)
        assert sys.modules["vllm._custom_ops"].grouped_topk is _grouped_topk  # restored

    def test_recompute_consumes_the_backward_queue_once(self, monkeypatch):
        x = torch.randn(6, H)
        target = _target(6, seed=11)
        model, mlp = _model(monkeypatch, chunk=4), _mlp(5)
        rr = _replay(model, 2, target, action=RouterReplayAction.REPLAY_BACKWARD)
        rr.target_topk_idx = None  # the recompute reads the queue, not the forward target
        with torch.enable_grad():
            model._moe(SimpleNamespace(mlp=mlp, physical=2), x.requires_grad_(True), 2, None)
        assert _same_sets(torch.cat(mlp.fused_ids), target) and not rr.replay_backward_list

    def test_causal_mask_rows_stay_native(self, monkeypatch):
        x = torch.randn(4, H)
        model, mlp = _model(monkeypatch), _mlp(9)
        live = mlp.live(x)[1]
        target = _target(4, seed=3)
        rr = _replay(model, 1, target)
        rr.target_replay_mask = torch.tensor([True, True, True, False])
        with torch.no_grad():
            model._moe(SimpleNamespace(mlp=mlp, physical=1), x, 1, None)
        got = mlp.fused_ids[0]
        assert _same_sets(got[:3], target[:3]) and torch.equal(got[3], live[3])

    def test_a_router_bypassing_kernel_is_loud(self, monkeypatch):
        x = torch.randn(3, H)
        model, mlp = _model(monkeypatch), _mlp(4)
        mlp.__class__ = type("_Monolithic", (_Mlp,), {"__call__": lambda self, t: t * 2})
        _replay(model, 3, _target(3))
        with torch.no_grad(), pytest.raises(RuntimeError, match="did not route through"):
            model._moe(SimpleNamespace(mlp=mlp, physical=3), x, 3, None)


class TestReplayedWeights:
    """The weights are recomputed on the replayed ids (``c * s / S`` of the live logits); a row whose replayed ids
    equal the live selection as a set keeps the router's own ids and weights bitwise."""

    def test_weights_follow_the_replayed_ids(self, monkeypatch):
        rows = 6
        x = torch.randn(rows, H)
        model, mlp = _model(monkeypatch), _mlp(21)
        z = mlp.gate(x)[0]
        w_live, live = mlp.live(x)
        target = _target(rows, seed=5)
        target[0] = live[0].flip(0)  # same set, other order
        _replay(model, 5, target)
        got = {}
        real = M.moe_ops.forced_routing

        @contextlib.contextmanager
        def recording(m, ids):  # records what the forced router returns
            with real(m, ids) as calls:
                ops = sys.modules["vllm._custom_ops"]
                inner, outer = ops.grouped_topk, []

                def rec(*a, **k):
                    outer.append(1)
                    out = inner(*a, **k)
                    outer.pop()
                    if not outer:
                        got["w"], got["ids"] = out
                    return out

                ops.grouped_topk = rec
                yield calls

        monkeypatch.setattr(M.moe_ops, "forced_routing", recording)
        with torch.no_grad():
            model._moe(SimpleNamespace(mlp=mlp, physical=5), x, 5, None)
        s = torch.sigmoid(z.float()).gather(1, got["ids"].long())
        expect = C * s / s.sum(-1, keepdim=True)
        assert _same_sets(got["ids"][1:], target[1:])
        torch.testing.assert_close(got["w"][1:], expect[1:], rtol=1e-6, atol=1e-7)
        assert torch.equal(got["ids"][0], live[0]) and torch.equal(got["w"][0], w_live[0])
        changed = ~(got["ids"][1:].sort(-1).values == live[1:].long().sort(-1).values).all(-1)
        assert changed.any()  # the replay moved rows, and their weights are not the live ones
        assert not torch.allclose(got["w"][1:][changed], w_live[1:][changed])

    def test_routing_vjp_guard_sees_consistent_weights(self, monkeypatch):
        rows = 5
        x = torch.randn(rows, H)
        model, mlp = _model(monkeypatch), _mlp(13)
        target = _target(rows, seed=17)
        _replay(model, 6, target)
        seen = {}
        real_moe = M.moe_ops.moe

        def moe(m, xin, run, cap, lora, masters):
            y, w, ids, logits = run(xin)
            seen.update(w=w, ids=ids, z=logits)
            return real_moe(m, xin, lambda xc: (y, w, ids, logits), cap, lora, masters)

        monkeypatch.setattr(M.moe_ops, "moe", moe)
        with torch.enable_grad():
            model._moe(SimpleNamespace(mlp=mlp, physical=6), x.requires_grad_(True), 6, None)
        assert _same_sets(seen["ids"], target)
        *_, bad, live = M.moe_ops.routing_weight_check(seen["z"], seen["ids"], seen["w"], C)
        assert not bad[live].any()


class TestVisitToSlot:
    """The rollout's ``routed_experts`` [rows, visits, top_k] has one row per layer visit, dense visit 0 included:
    the driver attaches one replay per slot (``router_replay_roots``) and visit ``v`` replays at slot ``v``."""

    @staticmethod
    def _built(monkeypatch, layout):
        cfg = SimpleNamespace(layout=layout, hf_path="unused")
        monkeypatch.setattr(M, "init_runtime", lambda *a, **k: SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=None)))
        monkeypatch.setattr(M, "load_weights", lambda *a, **k: SimpleNamespace(layers=[]))
        monkeypatch.setattr(M.GlmLoopModel, "_build_rope", lambda self: None)
        return M.GlmLoopModel(cfg)

    def test_one_holder_per_slot_in_slot_order(self, monkeypatch):
        layout = Layout(2, 2, 2, 1)
        model = self._built(monkeypatch, layout)
        roots = P.router_replay_roots(model)
        assert len(roots) == layout.effective_layers == 7
        assert roots == list(model.r3_routers)

    @pytest.mark.parametrize("visits,ok", [(7, True), (6, False)], ids=["every-visit", "moe-visits-only"])
    def test_driver_maps_visit_v_to_slot_v(self, monkeypatch, visits, ok):
        from megatron.lite.runtime.backends.mlite.router_replay import RouterReplayDriver
        from megatron.lite.runtime.contracts.data import PackedBatch

        model = self._built(monkeypatch, Layout(2, 2, 2, 1))
        monkeypatch.setattr(M, "forward_context", lambda *a: contextlib.nullcontext())
        lens = [5, 4]
        n = sum(lens)
        g = torch.Generator().manual_seed(0)
        routed = [torch.stack([torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(visits)])
                               for _ in range(L - 1)]) for L in lens]  # one row fewer: the last token predicts none
        mask = torch.cat([torch.tensor([True] * (L - 1) + [False]) for L in lens])
        batch = PackedBatch(input_ids=torch.zeros(n, dtype=torch.long), labels=torch.zeros(n, dtype=torch.long),
                            seq_lens=torch.tensor(lens), routed_experts=torch.nested.as_nested_tensor(
                                routed, layout=torch.jagged), r3_replay_mask=mask)
        handle = SimpleNamespace(_extras={"protocol": P, "model_chunks": [model]}, _model=model)
        driver = RouterReplayDriver(handle, "replay")
        driver.begin()
        x = torch.randn(n, H)
        forced = {}

        def forward_step(m, b):
            for slot in range(1, 7):  # slot 0 is the dense prelude slot: never routed
                mlp = _mlp(100 + slot)
                with torch.no_grad():
                    m._moe(SimpleNamespace(mlp=mlp, physical=slot), x, slot, None)
                forced[slot] = mlp.fused_ids[0]
            return {}

        try:
            if not ok:
                with pytest.raises(ValueError, match="layer count mismatch"):
                    driver.wrap(forward_step)(model, batch)
                return
            driver.wrap(forward_step)(model, batch)
        finally:
            driver.end()
        rows = [0, 1, 2, 3, 5, 6, 7]  # tokens with a rollout route (not each sequence's last)
        for slot in range(1, 7):
            want = torch.cat([r[:, slot] for r in routed])
            assert _same_sets(forced[slot][rows], want), slot
        assert model.r3_routers[0].router_replay is None  # detached after the step


class TestEpReplay:
    """EP > 1: MegaMoE dispatches inside its kernel, so each rank routes its own rows; every rank runs the same
    number of calls, and a call without own rows sends one zero row, which routes natively."""

    @pytest.mark.parametrize("grad", [True, False], ids=["grad", "no-grad"])
    @pytest.mark.parametrize("rank", [0, 1, 2], ids=["full", "no-rows", "one-dropped-call"])
    def test_own_rows_carry_the_replayed_ids(self, monkeypatch, rank, grad):
        counts, chunk = [5, 0, 3], 4
        n = counts[rank]
        model, mlp = _model(monkeypatch, chunk=chunk), _mlp(1)
        model.ep_size, model._dp_tokens = len(counts), (n, torch.tensor(counts))
        monkeypatch.setattr(M.moe_ops, "moe", lambda m, x, run, cap, *a: _capture_ids(run(x), cap))
        target = _target(n, seed=40 + rank) if n else torch.zeros((0, K), dtype=torch.long)
        _replay(model, 3, target)
        capture = {}
        with torch.set_grad_enabled(grad):
            model._moe(SimpleNamespace(mlp=mlp, physical=3), torch.randn(n, H).requires_grad_(grad), 3, capture)
        assert len(mlp.fused_ids) == 2  # ceil(5 / 4) calls on every rank
        zero = mlp.live(torch.zeros(1, H))[1]
        for call, ids in enumerate(mlp.fused_ids):
            want = target[call * chunk : (call + 1) * chunk]
            assert _same_sets(ids, want) if len(want) else torch.equal(ids, zero)
        if grad and n:
            assert _same_sets(capture["slot003.moe_ids"], target)


def _capture_ids(out, cap):
    y, _, ids, _ = out
    cap["ids"] = ids
    return y
