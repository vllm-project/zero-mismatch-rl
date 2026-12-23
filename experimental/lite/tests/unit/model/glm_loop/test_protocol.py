# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import contextlib
import importlib.util
from types import SimpleNamespace

import pytest
import torch

from megatron.lite.model.glm_loop.vllm import protocol
from megatron.lite.model.registry import (
    get_train_runtime_module,
    resolve_model_type_from_hf,
    resolve_runtime_model_name,
)
from megatron.lite.runtime.contracts import ParallelConfig


class TestRegistry:
    @pytest.mark.parametrize("hf_type", ["glm_loop", "glm_loop_text"], ids=["top", "text"])
    def test_hf_model_type_resolves(self, hf_type):
        name = resolve_model_type_from_hf({"model_type": hf_type})
        assert name == "glm_loop"
        assert get_train_runtime_module(resolve_runtime_model_name(name, "vllm")) is protocol


class TestPackageLayout:
    @pytest.mark.parametrize("mod", ["vjp", "reduce", "share", "verl_ext", "attention", "lora", "weights", "runtime"],
                             ids=lambda m: m)
    def test_old_module_gone(self, mod):
        assert importlib.util.find_spec(f"megatron.lite.model.glm_loop.vllm.{mod}") is None

    @pytest.mark.parametrize("mod", ["dense", "logprob", "lora", "weights", "runtime", "attention.module",
                                     "attention.backward", "moe.module", "moe.communication"], ids=lambda m: m)
    def test_primitive_module_present(self, mod):
        assert importlib.util.find_spec(f"megatron.lite.model.glm_loop.vllm.primitive.{mod}") is not None


def _model_cfg(experts=8):
    return SimpleNamespace(text=SimpleNamespace(n_routed_experts=experts))


def _impl(**kw):
    parallel = kw.pop("parallel", ParallelConfig())
    return protocol.ImplConfig(hf_path="/x", lora_rank=kw.pop("lora_rank", 32), parallel=parallel, **kw)


class TestValidateContract:
    @pytest.mark.parametrize(
        "parallel,err",
        [
            (ParallelConfig(tp=2), NotImplementedError),
            (ParallelConfig(tp=0), NotImplementedError),
            (ParallelConfig(cp=2), NotImplementedError),
            (ParallelConfig(pp=2), NotImplementedError),
            (ParallelConfig(vpp=2), NotImplementedError),
            (ParallelConfig(etp=0), NotImplementedError),
            (ParallelConfig(ep=2, etp=2), NotImplementedError),
            (ParallelConfig(ep=3), ValueError),
            (ParallelConfig(ep=0), ValueError),
        ],
        ids=["tp2", "tp0", "cp2", "pp2", "vpp2", "etp0", "etp2", "ep-not-dividing", "ep0"],
    )
    def test_rejects_parallel(self, parallel, err):
        with pytest.raises(err):
            protocol._validate_contract(_model_cfg(), _impl(parallel=parallel), world=max(parallel.ep, 1))

    def test_rejects_no_lora(self):
        with pytest.raises(NotImplementedError, match="LoRA"):
            protocol._validate_contract(_model_cfg(), _impl(lora_rank=0), world=1)

    @pytest.mark.parametrize("world,ep", [(8, 4), (2, 1)], ids=["expert-dp", "ep1-multi-rank"])
    def test_rejects_world_not_ep(self, world, ep):
        with pytest.raises(NotImplementedError, match="world == ep"):
            protocol._validate_contract(_model_cfg(), _impl(parallel=ParallelConfig(ep=ep)), world=world)

    @pytest.mark.parametrize("ep", [1, 4, 8], ids=["ep1", "ep4", "ep8"])
    def test_accepts_ep(self, ep):
        protocol._validate_contract(_model_cfg(), _impl(parallel=ParallelConfig(ep=ep)), world=ep)

    def test_lora_without_full_weight_rejected(self):
        with pytest.raises(NotImplementedError, match="full-weight"):
            protocol._build(None, protocol.ImplConfig(hf_path="/x", lora_rank=32))


class TestExport:
    def test_requires_checkpoint_format(self):
        with pytest.raises(NotImplementedError):
            next(protocol.export_hf_weights([None], None, SimpleNamespace(ep_rank=0)))

    def test_rank_is_ep_rank(self, monkeypatch):
        from megatron.lite.model.glm_loop.vllm import payload

        config = pytest.importorskip("vllm.config")
        seen, model = [], SimpleNamespace(vllm_config="cfg")
        monkeypatch.setattr(config, "set_current_vllm_config", lambda c: contextlib.nullcontext(seen.append(c)))
        monkeypatch.setattr(payload, "export_rank_payload", lambda m, r: iter([seen.append((m, r))]))
        list(protocol.export_hf_weights([model], None, SimpleNamespace(dp_rank=6, ep_rank=2), target="checkpoint"))
        assert seen == ["cfg", (model, 2)]


class TestRecomputeSpec:
    @pytest.mark.parametrize(
        "spec,want",
        [(False, False), (True, True), ("full", True), (["full"], True), ([], False)],
        ids=["false", "true", "str-full", "list-full", "empty"],
    )
    def test_accepted(self, spec, want):
        assert protocol._recompute_enabled(spec) is want

    @pytest.mark.parametrize("spec", ["selective", ["attn"], ["full", "moe"], None], ids=["str", "module", "two", "none"])
    def test_rejected(self, spec):
        with pytest.raises(ValueError):
            protocol._recompute_enabled(spec)


class TestImplKeys:
    @pytest.mark.parametrize("key", ["ep_size", "share_dir"], ids=lambda k: k)
    def test_removed_key_rejected(self, key):
        with pytest.raises(ValueError, match=key):
            protocol.validate_impl_cfg_keys({"full_weight": True, key: None})

    def test_current_keys_pass(self):
        protocol.validate_impl_cfg_keys({"full_weight": True, "base_path": "/b", "lora_rank": 32})


LINEAR_R1 = [-1, -1, 0, 1, -1, -1, -1, -1]  # EP4 rank 1 of 8 experts


class TestPlacement:
    """``_check_placement``: vLLM DP size / EP rank / eplb and every MoE layer's expert map vs ``init_parallel``."""

    @staticmethod
    def _model(monkeypatch, maps, dp=4, eplb=False, vllm_rank=1):
        from megatron.lite.model.glm_loop.vllm.primitive.moe import communication

        monkeypatch.setattr(communication, "_ep_rank", lambda: vllm_rank)

        class Experts(torch.nn.Module):
            expert_map = None

            def __init__(self, emap):
                super().__init__()
                self.expert_map = emap

        layers = [SimpleNamespace(is_moe=False, physical=0)]
        for i, m in enumerate(maps):
            emap = None if m is None else torch.tensor(m)
            layers.append(SimpleNamespace(is_moe=True, physical=i + 1, mlp=SimpleNamespace(experts=Experts(emap))))
        pc = SimpleNamespace(data_parallel_size=dp, enable_eplb=eplb)
        return SimpleNamespace(vllm_config=SimpleNamespace(parallel_config=pc),
                               cfg=SimpleNamespace(text=SimpleNamespace(n_routed_experts=8)),
                               weights=SimpleNamespace(layers=layers))

    def test_linear_placement_passes(self, monkeypatch):
        protocol._check_placement(self._model(monkeypatch, [LINEAR_R1] * 2), SimpleNamespace(ep_size=4, ep_rank=1))

    @pytest.mark.parametrize(
        "kw",
        [
            {"maps": [LINEAR_R1, [-1, -1, 1, 0, -1, -1, -1, -1]]},
            {"maps": [LINEAR_R1, [-1, -1, -1, -1, 0, 1, -1, -1]]},
            {"maps": [LINEAR_R1, None]},
            {"maps": [LINEAR_R1], "dp": 2},
            {"maps": [LINEAR_R1], "vllm_rank": 0},
            {"maps": [LINEAR_R1], "eplb": True},
        ],
        ids=["permuted", "wrong-range", "no-map", "dp-size", "ep-rank", "eplb"],
    )
    def test_mismatch_rejected(self, kw, monkeypatch):
        with pytest.raises(RuntimeError):
            protocol._check_placement(self._model(monkeypatch, **kw), SimpleNamespace(ep_size=4, ep_rank=1))


class TestForwardStep:
    def test_passes_batch_and_loss_context(self, monkeypatch):
        from megatron.lite.runtime.contracts.loss import LossContext, use_loss_context

        config = pytest.importorskip("vllm.config")
        seen = {}
        monkeypatch.setattr(config, "set_current_vllm_config", lambda c: contextlib.nullcontext(seen.update(cfg=c)))

        class Model:
            vllm_config = "cfg"

            def __call__(self, **kw):
                return seen.update(kw) or {}

        model = Model()
        batch = SimpleNamespace(input_ids=torch.arange(5), seq_lens=torch.tensor([2, 3]), labels=torch.arange(5),
                                loss_mask=torch.ones(5))
        with use_loss_context(LossContext(temperature=0.7, calculate_entropy=True)):
            protocol._forward_step(model, batch)
        assert seen["cfg"] == "cfg"
        assert seen["input_ids"] is batch.input_ids and seen["seq_lens"] is batch.seq_lens
        assert seen["labels"] is batch.labels and seen["loss_mask"] is batch.loss_mask
        assert seen["temperature"] == 0.7 and seen["calculate_entropy"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestModelForward:
    """``GlmLoopModel.forward`` on a stub trunk: per-sequence next-token targets, 0 at each sequence's end."""

    def _stub(self, vocab=11, hidden=4):
        from megatron.lite.model.glm_loop.vllm.model import GlmLoopModel

        head = torch.randn(vocab, hidden, device="cuda").bfloat16().requires_grad_()

        class Stub:
            forward = GlmLoopModel.forward
            weights = SimpleNamespace(lm_head=head)
            rollout_vocab_size = None

            def hidden_states(self, ids, lens):
                self.lens = lens
                return head[ids % vocab] * 0.5

            def token_logprobs(self, h, targets):
                return torch.log_softmax(h.float() @ head.float().t(), -1).gather(1, targets[:, None])[:, 0]

        return Stub(), head

    def test_targets_and_zero_at_sequence_end(self):
        stub, head = self._stub()
        ids = torch.tensor([3, 5, 7, 1, 2], device="cuda")
        out = stub.forward(ids, torch.tensor([2, 3]), labels=ids.clone())
        assert stub.lens == [2, 3]
        rows = torch.tensor([0, 2, 3], device="cuda")
        want_rows = stub.token_logprobs(stub.hidden_states(ids, [5])[rows], torch.tensor([5, 1, 2], device="cuda"))
        want = torch.zeros(5, device="cuda").index_put((rows,), want_rows)
        assert torch.equal(out["log_probs"], want)
        assert out["loss"].item() == 0.0 and out["loss"].requires_grad and "entropy" not in out

    def test_entropy_values_without_grad(self):
        from megatron.lite.model.glm_loop.vllm.primitive.logprob import entropy

        stub, head = self._stub()
        ids = torch.tensor([1, 2, 3], device="cuda")
        out = stub.forward(ids, [3], calculate_entropy=True)
        want = entropy(stub.hidden_states(ids, [3])[:2].detach(), head.detach())
        assert out["log_probs"].requires_grad and not out["entropy"].requires_grad
        assert torch.equal(out["entropy"][:2], want) and out["entropy"][2] == 0

    @pytest.mark.parametrize(
        "kw,err",
        [({"temperature": 0.7}, NotImplementedError), ({"labels": torch.tensor([2, 3, 4])}, ValueError)],
        ids=["temperature", "shifted-labels"],
    )
    def test_rejects(self, kw, err):
        stub, _ = self._stub()
        with pytest.raises(err):
            stub.forward(torch.tensor([1, 2, 3], device="cuda"), [3], **kw)


def test_release_scratch_drops_workspace_and_keeps_persistent_resources():
    workspace = pytest.importorskip("vllm.v1.worker.workspace")
    from megatron.lite.model.glm_loop.vllm.primitive import runtime

    previous = workspace._manager
    try:
        workspace.reset_workspace_manager()
        workspace.init_workspace_manager(torch.device("cpu"))
        manager = workspace.current_workspace_manager()
        manager._ensure_workspace_size(1 << 20)
        kept = manager.get_persistent_resource("k", lambda: torch.ones(3))
        assert manager._current_workspaces[0] is not None
        protocol.release_scratch(None)
        assert manager._current_workspaces == [None] * len(manager._current_workspaces)
        assert manager.get_persistent_resource("k", lambda: torch.zeros(3)) is kept
        assert manager._ensure_workspace_size(1 << 10).numel() == 1 << 10
        manager.lock()
        manager._ensure_workspace_size(1 << 10)
        runtime.release_scratch()
        assert manager._current_workspaces[0] is not None
    finally:
        workspace._manager = previous
