# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

VERL_EXAMPLE_ROOT = Path(__file__).resolve().parents[3] / "examples" / "verl"
if str(VERL_EXAMPLE_ROOT) not in sys.path:
    sys.path.insert(0, str(VERL_EXAMPLE_ROOT))

pytestmark = pytest.mark.optional


@pytest.fixture(autouse=True)
def _single_process_dist(monkeypatch) -> None:
    pytest.importorskip("verl", reason="VERL is required for this optional example test.")
    import verl_mlite.engine.mlite_engine as engine_module

    monkeypatch.setattr(engine_module.dist, "is_initialized", lambda: False)


def _engine(protocol, resync_format="checkpoint"):
    from verl_mlite.engine.config import MegatronLiteEngineConfig
    from verl_mlite.engine.mlite_engine import MegatronLiteEngine

    engine = MegatronLiteEngine(
        model_config=SimpleNamespace(local_path="/tmp/m", hf_config={"model_type": "glm_loop"}, mtp=None),
        engine_config=MegatronLiteEngineConfig(custom_backend_module=None, impl_cfg={"use_thd": True},
                                               resync_format=resync_format, export_dtype=None),
        optimizer_config=SimpleNamespace(optimizer="adam", lr=1e-3, clip_grad=1.0, weight_decay=0.0,
                                         lr_warmup_steps_ratio=0.0, total_training_steps=4, lr_warmup_steps=0,
                                         override_optimizer_config={}),
        checkpoint_config={},
    )
    model = SimpleNamespace(lora=torch.nn.Linear(2, 2, bias=False), base_path="/base")
    opt = torch.optim.AdamW(model.lora.parameters(), lr=1e-3)
    engine.module = model
    engine.runtime = object()
    engine.handle = SimpleNamespace(
        _optimizer=opt, _lr_scheduler=None, _config=SimpleNamespace(parallel=SimpleNamespace()),
        _parallel_state=SimpleNamespace(), _extras={"protocol": protocol},
    )
    return engine, model, opt


def _glm_like_protocol():
    return SimpleNamespace(
        checkpoint_module=lambda model: model.lora,
        served_digests=lambda model, digest: {"w": digest(model.lora.weight)},
        base_identity=lambda model: f"id:{model.base_path}",
    )


class TestCheckpointFormatHooks:
    @pytest.mark.parametrize("fmt,expected", [("checkpoint", True), ("bf16", False), (None, False)],
                             ids=["checkpoint", "bf16", "none"])
    def test_checkpoint_format_from_resync_format(self, fmt, expected):
        engine, _, _ = _engine(_glm_like_protocol(), fmt)
        assert engine.checkpoint_format is expected

    def test_load_proof_hooks_delegate_to_the_protocol(self):
        engine, model, _ = _engine(_glm_like_protocol())
        assert engine.base_identity() == "id:/base"
        assert engine.served_digests(lambda t: tuple(t.shape)) == {"w": (2, 2)}
        engine.handle._extras["protocol"] = SimpleNamespace()
        with pytest.raises(NotImplementedError):
            engine.base_identity()

    def test_save_and_load_use_the_checkpoint_module(self, tmp_path, monkeypatch):
        import verl_mlite.engine.mlite_engine as engine_module

        engine, model, opt = _engine(_glm_like_protocol())
        seen = []
        monkeypatch.setattr(engine_module, "save_training_checkpoint", lambda m, *a, **k: seen.append(m))
        monkeypatch.setattr(engine_module, "load_training_checkpoint", lambda m, *a, **k: seen.append(m) or 1)
        engine.save_checkpoint(str(tmp_path), global_step=1)
        engine.load_checkpoint(str(tmp_path))
        assert seen == [model.lora, model.lora]


def _perturb(case, tmp_path, model, opt):
    if case == "moment":
        opt.state[model.lora.weight]["exp_avg"].add_(1e-7)
    elif case == "param":
        model.lora.weight.data.add_(1e-7)
    elif case == "rng":
        torch.rand(1)
    elif case == "sidecar":
        (tmp_path / "state_hash_rank0.json").unlink()


class TestStateHash:
    @pytest.mark.parametrize(
        "case,loaded_step,ok",
        [(None, 3, True), ("moment", 3, False), ("param", 3, False), ("rng", 3, False), (None, 2, False),
         ("sidecar", 3, False)],
        ids=["unchanged", "moment", "param", "rng", "step", "missing-sidecar"],
    )
    def test_verified_after_load(self, tmp_path, monkeypatch, case, loaded_step, ok):
        import verl_mlite.engine.mlite_engine as engine_module

        monkeypatch.delenv("MLITE_CKPT_STATE_HASH", raising=False)
        engine, model, opt = _engine(_glm_like_protocol())
        model.lora.weight.grad = torch.ones_like(model.lora.weight)
        opt.step()
        monkeypatch.setattr(engine_module, "save_training_checkpoint", lambda *a, **k: None)
        monkeypatch.setattr(engine_module, "load_training_checkpoint", lambda *a, **k: loaded_step)
        engine.save_checkpoint(str(tmp_path), global_step=3)
        _perturb(case, tmp_path, model, opt)
        if ok:
            engine.load_checkpoint(str(tmp_path))
        else:
            with pytest.raises(RuntimeError, match="differs"):
                engine.load_checkpoint(str(tmp_path))

    @pytest.mark.parametrize("env,protocol,expected", [("0", "glm", True), ("0", "plain", False), ("1", "plain", True)],
                             ids=["checkpoint-module", "plain", "env"])
    def test_enabled_by_checkpoint_module_or_env(self, tmp_path, monkeypatch, env, protocol, expected):
        import verl_mlite.engine.mlite_engine as engine_module

        monkeypatch.setenv("MLITE_CKPT_STATE_HASH", env)
        engine, model, _ = _engine(_glm_like_protocol() if protocol == "glm" else SimpleNamespace())
        engine.module = model.lora if protocol == "plain" else engine.module
        monkeypatch.setattr(engine_module, "save_training_checkpoint", lambda *a, **k: None)
        engine.save_checkpoint(str(tmp_path), global_step=1)
        assert (tmp_path / "state_hash_rank0.json").exists() is expected

    def test_hash_detects_moments_on_the_wrong_parameter(self):
        from verl_mlite.engine.mlite_engine import training_state_hash

        a, b = torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(2))
        module = torch.nn.ParameterDict({"a": a, "b": b})
        opt = torch.optim.AdamW([a, b], lr=1.0)
        a.grad, b.grad = torch.ones(2), 2 * torch.ones(2)
        opt.step()
        h = training_state_hash(module, opt)
        sa, sb = opt.state[a], opt.state[b]
        opt.state[a], opt.state[b] = sb, sa
        assert training_state_hash(module, opt) != h


def _rank_ok(rank, port, out):
    import torch.distributed as dist
    from verl_mlite.engine.mlite_engine import _all_ranks_ok

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    out[rank] = _all_ranks_ok(rank == 0)
    dist.destroy_process_group()


def _load_fails_on_rank1(rank, port, path, out):
    from datetime import timedelta

    import torch.distributed as dist
    import verl_mlite.engine.mlite_engine as engine_module

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=120))
    engine, _, _ = _engine(_glm_like_protocol())

    def load(*a, **k):
        if rank == 1:
            raise OSError("truncated optimizer file")
        return 3

    engine_module.save_training_checkpoint = lambda *a, **k: None
    engine_module.load_training_checkpoint = load
    engine.save_checkpoint(path, global_step=3)
    try:
        engine.load_checkpoint(path)
        out[rank] = "loaded"
    except Exception as e:
        out[rank] = f"{type(e).__name__}: {e}"
    dist.destroy_process_group()


def _free_port():
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class TestAllRanksVerdict:
    def test_one_failing_rank_fails_every_rank(self):
        import torch.multiprocessing as mp

        out = mp.Manager().dict()
        mp.spawn(_rank_ok, args=(_free_port(), out), nprocs=2, join=True)
        assert dict(out) == {0: False, 1: False}

    def test_rank_local_load_error_reaches_every_rank(self, tmp_path):
        import torch.multiprocessing as mp

        out = mp.Manager().dict()
        mp.spawn(_load_fails_on_rank1, args=(_free_port(), str(tmp_path), out), nprocs=2, join=True)
        assert dict(out) == {0: "RuntimeError: checkpoint load failed on another rank",
                             1: "OSError: truncated optimizer file"}


def _raise_if_rejected(reply):
    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import (
        _raise_if_rejected as check,
    )

    return check(reply)


class _Socket:
    def __init__(self, reject_bucket=None, verdict_ok=True):
        self.sent, self._reject, self._ok = [], reject_bucket, verdict_ok
        self.sender, self.received = None, {}

    def send_pyobj(self, msg):
        self.sent.append(msg)
        for name, m in msg["bucket_meta"].items():
            n = m["shape"].numel() * m["dtype"].itemsize
            self.received[name] = self.sender.buffer[m["offset"] : m["offset"] + n].clone()

    def recv(self):
        import pickle

        if self.sent[-1].get("is_last"):
            return pickle.dumps({"ok": self._ok, "error": "" if self._ok else "manifest differs"})
        if len(self.sent) == self._reject:
            return pickle.dumps({"ok": False, "error": "bucket rejected"})
        return b""


class _TrailerSender:
    use_shm = False
    bucket_size = 64
    _mlite_prefetch_allow_cpu = True

    def __init__(self, socket):
        self.socket = socket
        self.buffer = torch.zeros(self.bucket_size, dtype=torch.uint8)

    def _init_socket(self):
        pass

    def _init_buffer(self):
        pass

    def _cleanup(self):
        pass

    def _direct_send_large_weight(self, name, weight):
        self.socket.sent.append({"direct": name})
        self.socket.received[name] = weight.view(-1).view(torch.uint8).clone()

    async def async_send_weights(self, weights, trailer=None):
        raise AssertionError("the prefetch wrapper sends this stream")


class TestSenderPrefetchGate:
    @pytest.mark.parametrize("value,installed", [("0", False), ("off", False), ("1", True), (None, True)],
                             ids=["0", "off", "1", "unset"])
    def test_env_gate_keeps_the_original_sender(self, monkeypatch, value, installed):
        from verl_mlite.compat import _install_bucketed_sender_prefetch

        if value is None:
            monkeypatch.delenv("MLITE_SENDER_PREFETCH", raising=False)
        else:
            monkeypatch.setenv("MLITE_SENDER_PREFETCH", value)

        class Sender(_TrailerSender):
            pass

        original = Sender.async_send_weights
        assert _install_bucketed_sender_prefetch(Sender) is installed
        assert (Sender.async_send_weights is original) is not installed


class TestSenderPrefetchTrailer:
    @staticmethod
    def _send(socket, numels, trailer=True):
        import asyncio

        from verl_mlite.compat import _install_bucketed_sender_prefetch

        class Sender(_TrailerSender):
            pass

        assert _install_bucketed_sender_prefetch(Sender)
        produced = []

        def stream():
            for i, n in enumerate(numels):
                produced.append(i)
                yield f"model.layers.0.w{i}", torch.arange(n, dtype=torch.int32) * 7 + i

        def make_trailer():
            return {"produced": len(produced)}

        sender = Sender(socket)
        socket.sender = sender
        asyncio.run(sender.async_send_weights(stream(), trailer=make_trailer if trailer else None))
        return produced

    @pytest.mark.parametrize("numels", [[4, 4, 4, 4, 4, 4, 4], [8, 8, 8, 8]], ids=["partial-last", "eof"])
    def test_trailer_rides_the_last_message_after_every_weight(self, numels):
        socket = _Socket()
        produced = self._send(socket, numels)
        assert [m["is_last"] for m in socket.sent] == [False] * (len(socket.sent) - 1) + [True]
        assert socket.sent[-1]["trailer"] == {"produced": len(numels)} and len(produced) == len(numels)
        assert all("trailer" not in m for m in socket.sent[:-1])
        assert sum(len(m["bucket_meta"]) for m in socket.sent) == len(numels)

    def test_every_byte_arrives_including_oversized_weights(self):
        numels = [4, 40, 4, 4, 4, 40]
        socket = _Socket()
        self._send(socket, numels)
        assert [m.get("direct") for m in socket.sent].count(None) == len(socket.sent) - 2
        assert socket.sent[-1]["is_last"] and socket.sent[-1]["trailer"] == {"produced": len(numels)}
        for i, n in enumerate(numels):
            want = (torch.arange(n, dtype=torch.int32) * 7 + i).view(torch.uint8)
            assert torch.equal(socket.received[f"model.layers.0.w{i}"], want)

    def test_stream_reusing_an_oversized_buffer(self):
        import asyncio
        import time

        from verl_mlite.compat import _install_bucketed_sender_prefetch

        class Sender(_TrailerSender):
            def _direct_send_large_weight(self, name, weight):
                time.sleep(0.2)
                super()._direct_send_large_weight(name, weight)

        assert _install_bucketed_sender_prefetch(Sender)

        def stream():
            buf = torch.empty(40, dtype=torch.int32)
            yield "model.layers.0.a", buf.fill_(1)
            yield "model.layers.0.b", buf.fill_(2)

        socket = _Socket()
        socket.sender = Sender(socket)
        asyncio.run(socket.sender.async_send_weights(stream(), trailer=dict))
        assert [int(socket.received[f"model.layers.0.{n}"].view(torch.int32)[0]) for n in "ab"] == [1, 2]

    def test_prints_the_time_of_every_bucket(self, monkeypatch, capsys):
        import asyncio
        import json
        import time

        from verl_mlite.compat import _install_bucketed_sender_prefetch

        class Sender(_TrailerSender):
            pass

        class SlowReceiver(_Socket):
            def recv(self):
                time.sleep(0.05)
                return super().recv()

        assert _install_bucketed_sender_prefetch(Sender)
        numels = [4, 4, 4, 4, 4, 4, 40, 4]

        def stream():
            for i, n in enumerate(numels):
                time.sleep(0.02)
                yield f"model.layers.0.w{i}", torch.arange(n, dtype=torch.int32)

        monkeypatch.setenv("MLITE_PREFETCH_TIMING", "1")
        socket = SlowReceiver()
        socket.sender = Sender(socket)
        asyncio.run(socket.sender.async_send_weights(stream(), trailer=dict))
        lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("MLITE_PREFETCH_TIMING ")]
        assert len(lines) == 1
        t = json.loads(lines[0].split(" ", 1)[1])
        replies = sum("direct" not in m for m in socket.sent)
        assert t["buckets"] == sum(bool(m.get("bucket_meta")) for m in socket.sent) and t["direct"] == 1
        assert len(t["per_bucket"]["producer"]) == len(t["per_bucket"]["sender"]) >= t["buckets"] + t["direct"]
        assert t["producer"]["pull"] >= 0.9 * 0.02 * len(numels)
        assert t["sender"]["send"] >= 0.9 * 0.05 * replies
        assert t["ok"] and t["wall"] >= t["sender"]["send"] + t["init"] + t["pre_sync"]

    def test_prints_the_time_of_a_rejected_update(self, monkeypatch, capsys):
        import json

        monkeypatch.setenv("MLITE_PREFETCH_TIMING", "1")
        with pytest.raises(RuntimeError, match="bucket rejected"):
            self._send(_Socket(reject_bucket=1), [4] * 9)
        lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("MLITE_PREFETCH_TIMING ")]
        assert len(lines) == 1 and json.loads(lines[0].split(" ", 1)[1])["ok"] is False

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_times_the_stream_work_of_a_cuda_bucket(self, monkeypatch, capsys):
        import asyncio
        import json
        import time

        from verl_mlite.compat import _install_bucketed_sender_prefetch

        class Sender(_TrailerSender):
            _mlite_prefetch_allow_cpu = False

            def __init__(self, socket):
                super().__init__(socket)
                self.buffer = torch.zeros(self.bucket_size, dtype=torch.uint8, device="cuda")

        assert _install_bucketed_sender_prefetch(Sender)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        torch.cuda._sleep(50_000_000)
        torch.cuda.synchronize()
        one_sleep = time.perf_counter() - t0  # this GPU's clock

        def stream():
            for i in range(6):
                torch.cuda._sleep(50_000_000)  # stream work queued inside the weight stream
                yield f"model.layers.0.w{i}", torch.full((4,), i, dtype=torch.int32, device="cuda")

        monkeypatch.setenv("MLITE_PREFETCH_TIMING", "1")
        socket = _Socket()
        socket.sender = Sender(socket)
        asyncio.run(socket.sender.async_send_weights(stream(), trailer=dict))
        line = [x for x in capsys.readouterr().out.splitlines() if x.startswith("MLITE_PREFETCH_TIMING ")]
        t = json.loads(line[0].split(" ", 1)[1])
        assert t["producer"]["gpu_pull"] >= 4 * one_sleep and t["producer"]["gpu_skipped"] == 0  # six sleeps
        assert t["producer"]["gpu_copy"] >= 0 and t["sender"]["gpu_d2d"] >= 0
        for i in range(6):
            assert torch.equal(socket.received[f"model.layers.0.w{i}"].view(torch.int32).cpu(), torch.full((4,), i))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_stream_switch_is_not_timed_as_pull(self, monkeypatch, capsys):
        import asyncio
        import json

        from verl_mlite.compat import _install_bucketed_sender_prefetch

        class Sender(_TrailerSender):
            _mlite_prefetch_allow_cpu = False

            def __init__(self, socket):
                super().__init__(socket)
                self.buffer = torch.zeros(self.bucket_size, dtype=torch.uint8, device="cuda")

        assert _install_bucketed_sender_prefetch(Sender)
        side = torch.cuda.Stream()

        def stream():
            with torch.cuda.stream(side):  # enters the side stream inside a pull
                torch.cuda._sleep(400_000_000)  # earlier work on the side stream, not queued by a pull
                yield "model.layers.0.w", torch.full((4,), 3, dtype=torch.int32, device="cuda")
            yield "model.layers.0.v", torch.full((4,), 5, dtype=torch.int32, device="cuda")  # leaves it in a pull

        monkeypatch.setenv("MLITE_PREFETCH_TIMING", "1")
        socket = _Socket()
        socket.sender = Sender(socket)
        asyncio.run(socket.sender.async_send_weights(stream(), trailer=dict))
        t = json.loads([x for x in capsys.readouterr().out.splitlines()
                        if x.startswith("MLITE_PREFETCH_TIMING ")][0].split(" ", 1)[1])
        assert t["producer"]["gpu_skipped"] >= 2 and t["producer"]["gpu_pull"] < 0.05
        assert torch.equal(socket.received["model.layers.0.w"].view(torch.int32).cpu(), torch.full((4,), 3))
        assert torch.equal(socket.received["model.layers.0.v"].view(torch.int32).cpu(), torch.full((4,), 5))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_waits_for_the_callers_stream(self):
        import asyncio

        from verl_mlite.compat import _install_bucketed_sender_prefetch

        class Sender(_TrailerSender):
            _mlite_prefetch_allow_cpu = False

            def __init__(self, socket):
                super().__init__(socket)
                self.buffer = torch.zeros(self.bucket_size, dtype=torch.uint8, device="cuda")

        assert _install_bucketed_sender_prefetch(Sender)
        weight = torch.zeros(4, dtype=torch.int32, device="cuda")
        socket = _Socket()
        socket.sender = Sender(socket)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            torch.cuda._sleep(200_000_000)
            weight.fill_(7)
            asyncio.run(socket.sender.async_send_weights(iter([("model.layers.0.w", weight)]), trailer=dict))
        torch.cuda.synchronize()
        assert torch.equal(socket.received["model.layers.0.w"].view(torch.int32).cpu(), torch.full((4,), 7))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_stream_that_switches_cuda_streams(self):
        import asyncio

        from verl_mlite.compat import _install_bucketed_sender_prefetch

        class Sender(_TrailerSender):
            _mlite_prefetch_allow_cpu = False

            def __init__(self, socket):
                super().__init__(socket)
                self.buffer = torch.zeros(self.bucket_size, dtype=torch.uint8, device="cuda")

        assert _install_bucketed_sender_prefetch(Sender)
        weight = torch.zeros(4, dtype=torch.int32, device="cuda")
        side = torch.cuda.Stream()

        def stream():
            with torch.cuda.stream(side):
                torch.cuda._sleep(200_000_000)
                weight.fill_(7)
                yield "model.layers.0.w", weight

        socket = _Socket()
        socket.sender = Sender(socket)
        asyncio.run(socket.sender.async_send_weights(stream(), trailer=dict))
        torch.cuda.synchronize()
        assert torch.equal(socket.received["model.layers.0.w"].view(torch.int32).cpu(), torch.full((4,), 7))

    @pytest.mark.parametrize("mode", ["inference", "no_grad", "grad", "grad_in_inference"])
    def test_producer_runs_in_the_callers_autograd_mode(self, mode):
        import asyncio

        from verl_mlite.compat import _install_bucketed_sender_prefetch

        class Sender(_TrailerSender):
            pass

        assert _install_bucketed_sender_prefetch(Sender)
        seen = []

        def stream():
            for i in range(3):
                seen.append((torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
                yield f"model.layers.0.w{i}", torch.full((4,), i, dtype=torch.int32)

        def grad_in_inference():
            import contextlib

            stack = contextlib.ExitStack()
            stack.enter_context(torch.inference_mode())
            stack.enter_context(torch.enable_grad())
            return stack

        guard = {"inference": torch.inference_mode, "no_grad": torch.no_grad, "grad": torch.enable_grad,
                 "grad_in_inference": grad_in_inference}[mode]
        socket = _Socket()
        with guard():
            socket.sender = Sender(socket)
            want = (torch.is_grad_enabled(), torch.is_inference_mode_enabled())
            asyncio.run(socket.sender.async_send_weights(stream(), trailer=dict))
        assert seen == [want] * 3 and len(socket.received) == 3

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_stream_reusing_a_pinned_host_buffer(self):
        import asyncio

        from verl_mlite.compat import _install_bucketed_sender_prefetch

        class Sender(_TrailerSender):
            _mlite_prefetch_allow_cpu = False

            def __init__(self, socket):
                super().__init__(socket)
                self.buffer = torch.zeros(self.bucket_size, dtype=torch.uint8, device="cuda")

        assert _install_bucketed_sender_prefetch(Sender)
        host = torch.zeros(4, dtype=torch.int32).pin_memory()
        side = torch.cuda.Stream()

        def stream():
            with torch.cuda.stream(side):
                torch.cuda._sleep(200_000_000)
                yield "model.layers.0.a", host.fill_(1)
                yield "model.layers.0.b", host.fill_(2)

        socket = _Socket()
        socket.sender = Sender(socket)
        asyncio.run(socket.sender.async_send_weights(stream(), trailer=dict))
        torch.cuda.synchronize()
        got = [int(socket.received[f"model.layers.0.{n}"].view(torch.int32)[0]) for n in "ab"]
        assert got == [1, 2]

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_stream_rewriting_a_cuda_buffer_after_a_stream_switch(self):
        import asyncio

        from verl_mlite.compat import _install_bucketed_sender_prefetch

        class Sender(_TrailerSender):
            _mlite_prefetch_allow_cpu = False

            def __init__(self, socket):
                super().__init__(socket)
                self.buffer = torch.zeros(self.bucket_size, dtype=torch.uint8, device="cuda")

        assert _install_bucketed_sender_prefetch(Sender)
        buf = torch.ones(4, dtype=torch.int32, device="cuda")
        slow = torch.cuda.Stream()

        def stream():
            with torch.cuda.stream(slow):
                torch.cuda._sleep(200_000_000)
                yield "model.layers.0.a", buf
            buf.fill_(2)
            yield "model.layers.0.b", buf

        socket = _Socket()
        socket.sender = Sender(socket)
        asyncio.run(socket.sender.async_send_weights(stream(), trailer=dict))
        torch.cuda.synchronize()
        got = [int(socket.received[f"model.layers.0.{n}"].view(torch.int32)[0]) for n in "ab"]
        assert got == [1, 2]

    def test_noncontiguous_weight_and_duplicate_name(self):
        import asyncio

        from verl_mlite.compat import _install_bucketed_sender_prefetch

        class Sender(_TrailerSender):
            pass

        assert _install_bucketed_sender_prefetch(Sender)
        w = torch.arange(6, dtype=torch.int32).reshape(2, 3).t()
        socket = _Socket()
        socket.sender = Sender(socket)
        asyncio.run(socket.sender.async_send_weights(iter([("model.layers.0.t", w)]), trailer=dict))
        assert torch.equal(socket.received["model.layers.0.t"], w.contiguous().view(-1).view(torch.uint8))
        socket = _Socket()
        socket.sender = Sender(socket)
        dup = [("model.layers.0.w", torch.ones(4, dtype=torch.int32))] * 2
        with pytest.raises(ValueError, match="twice"):
            asyncio.run(socket.sender.async_send_weights(iter(dup), trailer=dict))

    def test_rejected_bucket_raises(self):
        socket = _Socket(reject_bucket=1)
        with pytest.raises(RuntimeError, match="bucket rejected"):
            self._send(socket, [8, 8, 8, 8, 8])
        assert len(socket.sent) == 1

    def test_rejection_stops_production_within_an_item(self):
        import asyncio
        import time

        from verl_mlite.compat import _install_bucketed_sender_prefetch

        class Sender(_TrailerSender):
            pass

        assert _install_bucketed_sender_prefetch(Sender)
        produced = []

        def stream():
            for i in range(12):
                time.sleep(0.05)
                produced.append(i)
                yield f"model.layers.0.w{i}", torch.full((4,), i, dtype=torch.int32)

        socket = _Socket(reject_bucket=1)
        socket.sender = Sender(socket)
        with pytest.raises(RuntimeError, match="bucket rejected"):
            asyncio.run(socket.sender.async_send_weights(stream(), trailer=dict))
        assert len(produced) <= 6

    def test_not_ok_verdict_raises(self):
        with pytest.raises(RuntimeError, match="manifest differs"):
            self._send(_Socket(verdict_ok=False), [4, 4, 4])

    def test_rejected_last_bucket_raises_without_trailer(self):
        socket = _Socket(verdict_ok=False)
        with pytest.raises(RuntimeError, match="manifest differs"):
            self._send(socket, [4, 4, 4], trailer=False)
        assert "trailer" not in socket.sent[-1]
