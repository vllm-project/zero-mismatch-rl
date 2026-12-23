# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import json
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

from megatron.lite.model.glm_loop.vllm import payload as P  # noqa: E402


class _Base(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.w, self.input_size = w, w.shape[1]

    def forward(self, x):
        return (x @ self.w.t(),)


class TestMergedSTE:
    def test_forward_is_base_and_grads_are_ste(self, monkeypatch):
        from megatron.lite.model.glm_loop.vllm.primitive import lora as L

        monkeypatch.setenv("MLITE_GLM_DEQ_CACHE", "0")
        monkeypatch.setattr("megatron.lite.model.glm_loop.vllm.primitive.dense.pin_vllm_stream", lambda: None)
        torch.manual_seed(3)
        text = SimpleNamespace(num_attention_heads=1, qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=8,
                               q_lora_rank=16, hidden_size=16, first_k_dense_replace=1, intermediate_size=8,
                               moe_intermediate_size=8, n_shared_experts=1, kv_lora_rank=8, n_routed_experts=2)
        adapter = L.LoraAdapter(text, SimpleNamespace(physical_layers=1), rank=4, alpha=8, merged=True)
        a, b = adapter.weight("0.self_attn.o_proj", "A"), adapter.weight("0.self_attn.o_proj", "B")
        with torch.no_grad():
            a.copy_(torch.randn_like(a))
            b.copy_(torch.randn_like(b))
        w = (torch.randn(16, 8, device="cuda") * 0.1).bfloat16()
        lin = L.LinearWithLoRA(_Base(w), adapter, ["0.self_attn.o_proj"])
        x = torch.randn(5, 8, device="cuda").bfloat16().requires_grad_()
        y, _ = lin(x)
        assert torch.equal(y, x @ w.t())
        dy = torch.randn_like(y)
        y.backward(dy)
        xr = x.detach().float().requires_grad_()
        yr = xr @ w.float().t() + 2.0 * (xr.detach() @ a.t()) @ b.t()
        gx, ga, gb = torch.autograd.grad(yr, [xr, a, b], dy.float())
        assert torch.allclose(x.grad.float(), gx, rtol=1e-2, atol=1e-2)
        assert torch.allclose(a.grad, ga, rtol=1e-4, atol=1e-4) and torch.allclose(b.grad, gb, rtol=1e-4, atol=1e-4)


class _Wrap(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Linear(2, 2, bias=False)


class TestServedDigests:
    def test_rollout_names(self):
        w = torch.nn.Module()
        w.embed_tokens = torch.nn.Parameter(torch.zeros(3, 2))
        w.lm_head = torch.nn.Parameter(torch.ones(3, 2))
        w.norm = torch.nn.Module()
        w.norm.weight = torch.nn.Parameter(torch.full((2,), 2.0))
        w.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(3)])
        for i, layer in enumerate(w.layers):
            layer.o_proj = _Wrap()
            layer.o_proj.base.weight.data.fill_(float(i))
            layer.self_attn = torch.nn.Module()
            layer.self_attn.W_UK_T, layer.self_attn.W_UV = torch.full((1,), float(i)), torch.full((1,), 10.0 + i)
        w.loop_damp_gates = torch.nn.ModuleList([torch.nn.Linear(2, 1)])
        mega = torch.nn.Module()
        mega.prefix, mega.w2_weight = "layers.1.mlp.mega_experts", torch.nn.Parameter(torch.full((1,), 7.0))
        w.mega_experts = lambda: [mega]
        layout = SimpleNamespace(first_loop_end=2, coda_shift=4, effective_layers=7,
                                 physical=lambda s: s if s < 2 else (1 if s < 6 else 2))
        model = SimpleNamespace(weights=w, cfg=SimpleNamespace(layout=layout))
        got = P.served_digests(model, lambda t: float(t.detach().sum()))
        derived = {f"language_model.model.layers.{s}.self_attn.{a}": float(layout.physical(s)) + (10.0 if a == "W_UV" else 0.0)
                   for s in range(7) for a in ("W_UK_T", "W_UV")}
        assert got == derived | {
            "layers.1.mlp.mega_experts.w2_weight": 7.0,
            "language_model.model.embed_tokens.weight": 0.0,
            "language_model.lm_head.weight": 6.0,
            "language_model.model.norm.weight": 4.0,
            "language_model.model.layers.0.o_proj.weight": 0.0,
            "language_model.model.layers.1.o_proj.weight": 4.0,
            "language_model.model.layers.6.o_proj.weight": 8.0,
            "language_model.model.loop_damp_gates.0.weight": float(w.loop_damp_gates[0].weight.sum()),
            "language_model.model.loop_damp_gates.0.bias": float(w.loop_damp_gates[0].bias.sum()),
        }



@pytest.fixture(scope="class")
def vllm_tp1():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps

    from megatron.lite.model.glm_loop.vllm.primitive import runtime

    own_world = ps._WORLD is None and not torch.distributed.is_initialized()
    own_mp = False
    try:
        with set_current_vllm_config(VllmConfig()):
            if ps._WORLD is None:
                ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="nccl",
                                                distributed_init_method=f"tcp://127.0.0.1:{runtime._free_port()}")
            if not ps.model_parallel_is_initialized():
                own_mp = True
                ps.ensure_model_parallel_initialized(1, 1)
        yield
    finally:
        try:
            if own_mp:
                ps.destroy_model_parallel()
        finally:
            if own_world:
                ps.destroy_distributed_environment()


@pytest.mark.usefixtures("vllm_tp1")
class TestIndexerSplit:
    def _indexer(self):
        from vllm.config import VllmConfig

        from megatron.lite.model.glm_loop.vllm.primitive import runtime
        from megatron.lite.model.glm_loop.vllm.primitive import weights as W

        hf = SimpleNamespace(index_n_heads=4, index_head_dim=128, q_lora_rank=64, hidden_size=256)
        with runtime.module_build_context(VllmConfig()):
            return W.Indexer(hf, None, "language_model.model.layers.0.self_attn.indexer")

    def test_rollout_parameter_names(self):
        names = {n for n, _ in self._indexer().named_parameters()}
        assert {"wq_b.weight", "wk.weight", "weights_proj.weight"} <= names
        assert not any(n.startswith("wk_weights_proj.") for n in names)

    def test_post_load_refills_fused_copy(self):
        from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

        ind = self._indexer()
        wk = torch.randn(128, 256, device="cuda").bfloat16()
        wp = torch.randn(4, 256, device="cuda").bfloat16()
        ind.wk.weight.data = wk.clone()
        ind.weights_proj.weight.data = wp.clone()
        finalize_model_weights(ind)
        assert torch.equal(ind.wk_weights_proj.weight, torch.cat([wk, wp]))

def _text(**kw):
    base = dict(num_attention_heads=2, qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=4, q_lora_rank=8,
                kv_lora_rank=8, hidden_size=16, first_k_dense_replace=1, intermediate_size=8, moe_intermediate_size=6,
                n_shared_experts=1, n_routed_experts=8)
    base.update(kw)
    return SimpleNamespace(**base)


class TestFullTargets:
    def test_target_set_and_factor_lookup(self):
        from megatron.lite.model.glm_loop.vllm.primitive import lora as L

        ad = L.LoraAdapter(_text(), SimpleNamespace(physical_layers=2), rank=2, alpha=4, merged=True, ep_rank=1, ep_size=2)
        assert {"0.self_attn.q_a_proj", "0.self_attn.kv_a_proj_with_mqa", "0.self_attn.kv_b_proj",
                "1.mlp.shared_experts.down_proj"} <= set(ad.targets)
        assert ad.targets["0.self_attn.kv_a_proj_with_mqa"] == (16, 12) and ad.targets["0.self_attn.kv_b_proj"] == (8, 16)
        assert ad.experts == [1] and (ad.expert_first, ad.n_local) == (4, 4)
        a, b = ad.factors("1.mlp.experts.6.gate_proj")
        assert a is ad.weight("1.mlp.experts.gate_proj", "A") and b.shape == (6, 2)
        assert b.data_ptr() == ad.weight("1.mlp.experts.gate_proj", "B")[2].data_ptr()
        a, b = ad.factors("1.mlp.experts.4.down_proj")
        assert a.data_ptr() == ad.weight("1.mlp.experts.down_proj", "A")[0].data_ptr()
        assert b is ad.weight("1.mlp.experts.down_proj", "B")
        assert ad.factors("1.mlp.experts.3.up_proj") is None  # rank 0's expert
        assert ad.factors("0.self_attn.indexer.wq_b") is None
        assert {n for n, ab, p in ad.named_lora() if p in set(ad.inner_parameters())} == {
            "1.mlp.experts.gate_proj", "1.mlp.experts.up_proj", "1.mlp.experts.down_proj"}

    def test_lora_route_keeps_its_targets(self):
        from megatron.lite.model.glm_loop.vllm.primitive import lora as L

        ad = L.LoraAdapter(_text(), SimpleNamespace(physical_layers=2), rank=2, alpha=4)
        assert not ad.experts and not any("q_a" in k or "kv_b" in k for k in ad.targets)

    def test_inner_init_does_not_depend_on_ep(self):
        from megatron.lite.model.glm_loop.vllm.primitive import lora as L

        full = L.LoraAdapter(_text(), SimpleNamespace(physical_layers=2), rank=2, alpha=4, merged=True)
        half = L.LoraAdapter(_text(), SimpleNamespace(physical_layers=2), rank=2, alpha=4, merged=True, ep_rank=1,
                             ep_size=2)
        full.init_peft(5)
        half.init_peft(5)
        da, ha = full.weight("1.mlp.experts.down_proj", "A"), half.weight("1.mlp.experts.down_proj", "A")
        assert torch.equal(da[4:], ha) and float(ha.abs().max()) > 0
        assert torch.equal(full.weight("0.self_attn.q_a_proj", "A"), half.weight("0.self_attn.q_a_proj", "A"))


class TestKvbSTE:
    @pytest.mark.parametrize("part", ["uk", "uv"])
    def test_fold_matches_autograd(self, part):
        from megatron.lite.model.glm_loop.vllm.primitive import lora as L

        torch.manual_seed(4)
        H, nope, v, c, r, s = 3, 4, 5, 6, 2, 2.0
        a = torch.randn(r, c, dtype=torch.float64, requires_grad=True)
        b = torch.randn(H * (nope + v), r, dtype=torch.float64, requires_grad=True)
        w = torch.randn(H * (nope + v), c, dtype=torch.float64)
        full = (w + s * (b @ a)).view(H, nope + v, c)
        ref = full[:, :nope] if part == "uk" else full[:, nope:].transpose(1, 2)
        vis = ref.detach().clone()
        out = L._KvbSTE.apply(vis, a, b, part, SimpleNamespace(scale=s), nope)
        assert torch.equal(out, vis)
        g = torch.randn_like(vis)
        da, db = torch.autograd.grad(out, [a, b], g)
        ra, rb = torch.autograd.grad(ref, [a, b], g)
        assert torch.allclose(da, ra) and torch.allclose(db, rb)


class TestExpertFactorGrads:
    def test_matches_autograd(self):
        from megatron.lite.model.glm_loop.vllm.primitive.moe import module as moe_ops

        torch.manual_seed(5)
        n, hid, inter, r, E, e, s = 7, 6, 5, 3, 4, 2, 2.0
        ms = [torch.randn(r, hid), torch.randn(E, inter, r), torch.randn(r, hid), torch.randn(E, inter, r),
              torch.randn(E, r, inter), torch.randn(hid, r)]
        ms = [m.double().requires_grad_() for m in ms]
        x, dgu, h, gy = (torch.randn(n, hid), torch.randn(n, 2 * inter), torch.randn(n, inter), torch.randn(n, hid))
        a_g, b_g, a_u, b_u, a_d, b_d = ms
        w13 = s * torch.cat([b_g[e] @ a_g, b_u[e] @ a_u])
        w2 = s * (b_d @ a_d[e])
        loss = (dgu.double() * (x.double() @ w13.t())).sum() + (gy.double() * (h.double() @ w2.t())).sum()
        ref = torch.autograd.grad(loss, ms)
        d = [torch.zeros_like(m) for m in ms]
        moe_ops._expert_factor_grads(e, x, dgu, h, gy, [m.detach() for m in ms], d, s)
        for got, want in zip(d, ref):
            assert torch.allclose(got, want, rtol=1e-5, atol=1e-6)


class TestBasePath:
    def test_full_weight_requires_base_path(self):
        from megatron.lite.model.glm_loop.vllm.protocol import ImplConfig, _build

        with pytest.raises(ValueError, match="base_path"):
            _build(None, ImplConfig(hf_path="/nonexistent", full_weight=True))


class TestResidentBase:
    def test_read_once_and_yield_copies(self, tmp_path):
        from safetensors.torch import save_file

        json.dump({"text_config": dict(n_routed_experts=2, num_hidden_layers=1)}, open(tmp_path / "config.json", "w"))
        t = {"model.language_model.layers.0.input_layernorm.weight": torch.ones(4, dtype=torch.bfloat16)}
        save_file(t, tmp_path / "m.safetensors")
        json.dump({"weight_map": {n: "m.safetensors" for n in t}}, open(tmp_path / "model.safetensors.index.json", "w"))
        stats = {}
        base = P.resident_base(str(tmp_path), 0, 1, stats)
        assert P.resident_base(str(tmp_path), 0, 1) is base and stats["disk_read_gib"] > 0
        assert isinstance(stats["page_nodes"], dict) and "numa_node" in stats  # placement reaches PAYLOAD_EXPORT
        (name, got), = list(P.iter_rank_payload(str(tmp_path), None, 0, 1, device="cpu"))
        got.fill_(5)
        assert torch.equal(base[name], t[name])

    def test_one_pinned_buffer_without_rounding(self, tmp_path):
        from safetensors.torch import save_file

        json.dump({"text_config": dict(n_routed_experts=2, num_hidden_layers=2)}, open(tmp_path / "config.json", "w"))
        t = {f"model.language_model.layers.{i}.mlp.experts.{e}.w.weight": torch.full((3, 70 + e), i + e, dtype=d)
             for i, d in enumerate((torch.bfloat16, torch.float32)) for e in range(2)}
        save_file(t, tmp_path / "m.safetensors")
        json.dump({"weight_map": {n: "m.safetensors" for n in t}}, open(tmp_path / "model.safetensors.index.json", "w"))
        base = P.resident_base(str(tmp_path), 1, 2)
        assert sorted(base) == sorted(n for n in t if ".experts.1." in n)
        storages = {v.untyped_storage().data_ptr() for v in base.values()}
        assert len(storages) == 1 and all(v.is_pinned() and torch.equal(v, t[n]) for n, v in base.items())
        assert base[next(iter(base))].untyped_storage().nbytes() == 448 + 896  # 3x71 bf16, 3x71 fp32, 64-byte aligned


class TestByLayer:
    @pytest.mark.parametrize(
        "names,groups",
        [
            (["p.layers.0.a", "p.layers.0.b", "p.layers.1.a"], [(0, 2), (1, 1)]),
            (["p.embed", "p.layers.3.a", "p.layers.3.b", "lm_head"], [(None, 1), (3, 2), (None, 1)]),
            (["p.layers.1.a", "p.layers.10.a", "p.layers.1.b"], [(1, 1), (10, 1), (1, 1)]),
            (["p.layers.2.x", "p.norm", "p.layers.2.y"], [(2, 1), (None, 1), (2, 1)]),
            ([], []),
        ],
        ids=["consecutive-runs", "top-level-alone", "no-prefix-collision", "split-by-other", "empty"],
    )
    def test_groups_keep_stream_order(self, names, groups):
        stream = [(n, i) for i, n in enumerate(names)]
        out = list(P.by_layer(iter(stream), "p."))
        assert [(k, len(items)) for k, items in out] == groups
        assert [x for _, items in out for x in items] == stream

