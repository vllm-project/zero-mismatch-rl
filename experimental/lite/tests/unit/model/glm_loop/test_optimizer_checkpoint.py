# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("vllm")

from megatron.lite.model.glm_loop.vllm import protocol as proto  # noqa: E402

REP, INNER = "params.0|self_attn|q_b_proj|A", "params.3|mlp|experts|gate_proj|B"


class _Lora(torch.nn.Module):
    def __init__(self, rep, inner):
        super().__init__()
        self.params = torch.nn.ParameterDict({REP.split(".", 1)[1]: rep, INNER.split(".", 1)[1]: inner})

    def inner_parameters(self):
        return [self.params[INNER.split(".", 1)[1]]]


def _cfg(clip=1.0, weight_decay=0.0):
    return SimpleNamespace(optimizer="adam", lr=1e-3, weight_decay=weight_decay, clip_grad=clip, adam_beta1=0.9,
                           adam_beta2=0.98, adam_eps=1e-8, offload_fraction=None, use_precision_aware_optimizer=None)


def _impl(optimizer="fsdp2", clip=1.0, weight_decay=0.0):
    return SimpleNamespace(optimizer=optimizer, optimizer_config=_cfg(clip, weight_decay))


class TestFactorClasses:
    @pytest.mark.parametrize(
        "name,inner",
        [
            (INNER, True),
            ("params.3|mlp|experts|up_proj|B", True),
            ("params.3|mlp|experts|down_proj|A", True),
            ("3|mlp|experts|down_proj|A", True),
            ("params.3|mlp|experts|gate_proj|A", False),
            ("params.3|mlp|experts|down_proj|B", False),
            ("params.3|mlp|shared_experts|gate_proj|B", False),
            (REP, False),
        ],
        ids=["gate-B", "up-B", "down-A", "bare-key", "outer-gate-A", "outer-down-B", "shared", "attention"],
    )
    def test_classifier_and_placement(self, name, inner):
        from torch.distributed.tensor import Replicate, Shard

        assert proto.EXPERT_CLASSIFIER(name) is inner
        want = [Replicate(), Replicate(), Shard(0), Replicate()] if inner else [Replicate()] * 4
        assert proto.PLACEMENT_FN(name) == want

    def test_checkpoint_module_is_the_adapter(self):
        lora = torch.nn.Linear(1, 1)
        assert proto.checkpoint_module(SimpleNamespace(lora=lora)) is lora


class TestOptimizerBackend:
    @pytest.mark.parametrize("backend,error", [(None, None), ("dist_opt", NotImplementedError)],
                             ids=["forward-only", "unsupported"])
    def test_backend_selection(self, backend, error):
        model = SimpleNamespace(lora=_Lora(torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(2))))
        if error is None:
            assert proto._build_optimizer(model, _impl(backend), None) is None
        else:
            with pytest.raises(error):
                proto._build_optimizer(model, _impl(backend), None)

    def test_classifier_must_match_adapter(self):
        lora = _Lora(torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(2)))
        lora.inner_parameters = lambda: []
        ps = SimpleNamespace(dp_size=1, expert_dp_size=1, ep_size=1, dp_group=None, ep_group=None)
        with pytest.raises(RuntimeError, match="classifier"):
            proto._build_optimizer(SimpleNamespace(lora=lora), _impl(), ps)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _two_rank_step(rank, port, out):
    """World 2 = EP 2 on gloo: replicated grads differ per rank, inner grads are the rank's own experts."""
    from megatron.lite.primitive.parallel.state import ParallelState

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    world = dist.group.WORLD
    ps = ParallelState(dp_group=world, ep_group=world, ep_size=2, dp_size=2, expert_dp_size=1)
    rep = torch.nn.Parameter(torch.zeros(3))
    inner = torch.nn.Parameter(torch.zeros(1, 2))
    rep.grad = torch.tensor([2.0 + 2 * rank, 0.0, 0.0])  # SUM 6 / 2 = 3 on both ranks
    inner.grad = torch.tensor([[0.0, 8.0]]) if rank == 0 else torch.tensor([[0.0, 0.0]])  # * 1/2 -> 4 on rank 0
    opt = proto._build_optimizer(SimpleNamespace(lora=_Lora(rep, inner)), _impl(clip=1.0), ps)
    ok, norm, _ = opt.step()
    out[rank] = (ok, norm, rep.grad.clone(), inner.grad.clone())
    dist.destroy_process_group()


class TestSection17Reduction:
    def test_two_ranks(self):
        out = mp.Manager().dict()
        mp.spawn(_two_rank_step, args=(_free_port(), out), nprocs=2, join=True)
        coef = 1.0 / (5.0 + 1e-6)  # norm = sqrt(3^2 [replicated once] + 4^2 [inner summed over EP]) = 5
        for rank in (0, 1):
            ok, norm, rep, inner = out[rank]
            assert ok and abs(norm - 5.0) < 1e-5
            assert torch.allclose(rep, torch.tensor([3.0 * coef, 0.0, 0.0]))
            want = torch.tensor([[0.0, 4.0 * coef]]) if rank == 0 else torch.zeros(1, 2)
            assert torch.allclose(inner, want)


class TestAdamWUpdate:
    def test_two_steps_match_torch_adamw(self):
        """One rank: every LoRA master in one decay group with the recipe's hyper-parameters, and two steps with
        weight decay equal torch AdamW (foreach=False) bitwise, including a step with an all-zero factor gradient."""
        from megatron.lite.primitive.parallel.state import ParallelState

        torch.manual_seed(0)
        rep, inner = torch.nn.Parameter(torch.randn(3, 2)), torch.nn.Parameter(torch.randn(2, 1, 2))
        ref = [torch.nn.Parameter(rep.detach().clone()), torch.nn.Parameter(inner.detach().clone())]
        ps = ParallelState(ep_size=1, dp_size=1, expert_dp_size=1)
        opt = proto._build_optimizer(SimpleNamespace(lora=_Lora(rep, inner)), _impl(clip=0.0, weight_decay=0.1), ps)
        groups = opt.optimizer.param_groups
        assert len(groups) == 1 and {id(p) for p in groups[0]["params"]} == {id(rep), id(inner)}
        g = groups[0]
        assert (g["lr"], g["betas"], g["eps"], g["weight_decay"], g["foreach"]) == (1e-3, (0.9, 0.98), 1e-8, 0.1, False)
        torch_opt = torch.optim.AdamW(ref, lr=1e-3, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.1, foreach=False)
        for step in range(2):
            grads = [torch.randn(3, 2), torch.zeros(2, 1, 2) if step == 0 else torch.randn(2, 1, 2)]
            rep.grad, inner.grad = grads[0].clone(), grads[1].clone()
            ok, _, _ = opt.step()
            for p, gr in zip(ref, grads, strict=True):
                p.grad = gr
            torch_opt.step()
            assert ok
            assert torch.equal(rep, ref[0]) and torch.equal(inner, ref[1])


class TestProtocolSurface:
    def test_unpack_forward_output(self):
        from megatron.lite.runtime.contracts import PackedBatch

        ids = torch.arange(5)
        batch = PackedBatch(input_ids=ids, labels=ids, seq_lens=torch.tensor([2, 3]))
        rows = proto.unpack_forward_output(None, batch, torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])).unbind()
        assert [r.tolist() for r in rows] == [[1.0, 2.0], [3.0, 4.0, 5.0]]
        with pytest.raises(ValueError):
            proto.unpack_forward_output(None, batch, torch.zeros(4))

    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"target": "bf16"}, {"target": "checkpoint", "export_dtype": "bfloat16"},
         {"target": "checkpoint", "cpu": True}, {"target": "checkpoint", "limit": 3}],
        ids=["no-target", "bf16", "export-dtype", "cpu", "unknown-kwarg"],
    )
    def test_export_rejects_other_formats(self, kwargs):
        with pytest.raises(NotImplementedError):
            next(proto.export_hf_weights([None], None, SimpleNamespace(ep_rank=0), **kwargs))

    def test_export_streams_this_ranks_checkpoint_payload(self, monkeypatch):
        import contextlib
        import sys

        from megatron.lite.model.glm_loop.vllm import payload

        seen = []
        monkeypatch.setitem(sys.modules, "vllm.config",
                            SimpleNamespace(set_current_vllm_config=lambda cfg: (seen.append(cfg),
                                                                                 contextlib.nullcontext())[1]))
        monkeypatch.setattr(payload, "export_rank_payload", lambda model, rank: iter([(f"t{rank}", model)]))
        model = SimpleNamespace(vllm_config="vc")
        out = list(proto.export_hf_weights([model], None, SimpleNamespace(ep_rank=3), target="checkpoint",
                                           buffer_max_size_bytes=2 * 1024**3, cpu=False))
        assert out == [("t3", model)] and seen == ["vc"]

    def test_impl_config_default_optimizer(self):
        assert proto.ImplConfig(hf_path="/x").optimizer == "fsdp2"

