import asyncio
import functools
import json
from types import SimpleNamespace

import pytest
import torch


class _FakeSender:
    """Stands in for BucketedWeightSender: drains the stream, then plays the receiver's verdict on the trailer."""

    received = None

    def __init__(self, zmq_handle, bucket_size_mb, use_shm):
        pass

    async def async_send_weights(self, weights, trailer=None):
        from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import manifest_hash, tensor_digest

        got = {n: tensor_digest(t) for n, t in weights}
        sent = trailer()
        if sent["manifest"] != manifest_hash(got) or sent["served"] != _FakeSender.received:
            raise RuntimeError("weight receiver rejected the update")


def _adapter(monkeypatch, has_server):
    from verl.workers.rollout.vllm_rollout import vllm_rollout

    monkeypatch.setattr(vllm_rollout, "BucketedWeightSender", _FakeSender)
    rpc = []

    async def execute(method, non_block=False, **kw):
        rpc.append(method)
        if not has_server:
            return None

        async def done():
            return [None]

        return asyncio.ensure_future(done())

    async def remote(*a, **k):
        return None

    a = vllm_rollout.ServerAdapter.__new__(vllm_rollout.ServerAdapter)
    a.config = SimpleNamespace(checkpoint_engine=SimpleNamespace(update_weights_bucket_megabytes=1))
    a.zmq_handle, a.use_shm, a._has_server, a.replica_rank, a.rollout_rank = "ipc:///tmp/x", True, has_server, 0, 0
    a.server_handle = SimpleNamespace(clear_kv_cache=SimpleNamespace(remote=remote),
                                      set_global_steps=SimpleNamespace(remote=remote))
    a._execute_method = execute
    return a, rpc


@pytest.mark.parametrize("has_server", [True, False], ids=["server-rank", "non-server-rank"])
@pytest.mark.parametrize("served_ok", [True, False], ids=["post-load-equal", "post-load-differs"])
def test_full_weight_update_checks_this_rank(monkeypatch, has_server, served_ok):
    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import manifest_hash, tensor_digest

    adapter, rpc = _adapter(monkeypatch, has_server)
    w = {"a": torch.arange(6.0), "b": torch.ones(2, 2, dtype=torch.bfloat16)}
    _FakeSender.received = {"a": "x"} if served_ok else {"a": "y"}
    run = adapter.update_weights(iter(w.items()), global_steps=3, checkpoint_format=True, served=lambda: {"a": "x"})
    if served_ok:
        assert asyncio.run(run) == manifest_hash({n: tensor_digest(t) for n, t in w.items()})
    else:
        with pytest.raises(RuntimeError, match="rejected"):
            asyncio.run(run)
    assert rpc == ["update_checkpoint_weights_from_ipc"]


def test_server_collective_rpc_returns_the_result():
    from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer

    async def rpc(**kw):
        return ["r0", "r1"]

    server = vLLMHttpServer.__new__(vLLMHttpServer)
    server.engine = SimpleNamespace(collective_rpc=rpc)
    assert asyncio.run(server.collective_rpc("m")) == ["r0", "r1"]


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.arange(4.0), requires_grad=False)
        self.experts = torch.nn.Module()
        self.experts.w13_weight_scale_inv = torch.nn.Parameter(torch.ones(2), requires_grad=False)
        self.experts.quant_method = SimpleNamespace(
            moe_quant_config=SimpleNamespace(_w1=SimpleNamespace(scale=self.experts.w13_weight_scale_inv), _w2=None))

    def load_weights(self, weights):
        for n, t in weights:
            self.get_parameter(n).copy_(t)
        return {n for n, _ in weights}


@pytest.mark.parametrize("fault", [None, "served", "quant-config", "derived", "derived-missing"])
def test_check_served_weights(fault):
    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import tensor_digest
    from verl.workers.rollout.vllm_rollout.utils import check_served_weights

    model = _Model()
    # a fused copy kept as a plain attribute (not a registered parameter), served under its own name
    model.experts.__dict__["fused"] = SimpleNamespace(weight=torch.arange(3.0))
    served = {"w": tensor_digest(model.w), "experts.fused.weight": tensor_digest(torch.arange(3.0))}
    if fault == "served":
        served["w"] = tensor_digest(model.w + 1)
    elif fault == "quant-config":
        model.experts.quant_method.moe_quant_config._w1.scale = torch.zeros(2)
    elif fault == "derived":
        model.experts.fused.weight += 1
    elif fault == "derived-missing":
        del model.experts.__dict__["fused"]
    if fault is None:
        check_served_weights(model, served)
    else:
        with pytest.raises(RuntimeError):
            check_served_weights(model, served)


def test_full_weight_update_runs_the_weight_update_session(monkeypatch):
    import vllm.model_executor.model_loader.reload as reload

    from verl.workers.rollout.vllm_rollout import bucketed_weight_transfer as bwt
    from verl.workers.rollout.vllm_rollout import utils

    calls = []

    def own_receiver(**kw):
        calls.append("own_receiver")
        raise RuntimeError("receiver outside the weight-update session")

    monkeypatch.setattr(reload, "start_reload", lambda m: calls.append("start_reload"))
    monkeypatch.setattr(reload, "finish_reload", lambda *a: calls.append("finish_reload"))
    monkeypatch.setattr(bwt, "BucketedWeightReceiver", own_receiver)
    ext = utils.vLLMColocateWorkerExtension.__new__(utils.vLLMColocateWorkerExtension)
    ext.model_runner = SimpleNamespace(model=_Model(), vllm_config=SimpleNamespace(model_config=None))
    ext.device = torch.device("cpu")
    ext._get_zmq_handle = lambda: "ipc:///tmp/h"
    ext.start_weight_update = lambda: calls.append("start_weight_update")
    ext.update_weights = lambda info: calls.append(("update_weights", info))
    ext.finish_weight_update = lambda: calls.append("finish_weight_update")
    try:
        ext.update_checkpoint_weights_from_ipc()
    except Exception as e:
        calls.append(type(e).__name__)
    assert calls == ["start_weight_update", ("update_weights", {"zmq_handle": "ipc:///tmp/h"}), "finish_weight_update"]


class _FakeTorchDevice:
    def synchronize(self):
        pass

    def ipc_collect(self):
        pass

    def empty_cache(self):
        pass


class _TwoBucketModel(torch.nn.Module):
    """Two tensors of 0.6 MiB: one bucket each at bucket_size_mb=1."""

    _ckpt_param_names = frozenset(("a", "b"))  # vLLM's mark of a model it reloads directly

    def __init__(self, alias=False, fail_first=False, alias_attr=False):
        super().__init__()
        self.a = torch.nn.Parameter(torch.zeros(150_000), requires_grad=False)
        self.b = torch.nn.Parameter(torch.zeros(150_000), requires_grad=False)
        self.alias, self.fail_first, self.alias_attr, self.calls = alias, fail_first, alias_attr, 0

    def load_weights(self, weights):
        self.calls += 1
        if self.fail_first:
            raise RuntimeError("loader failed")
        for n, t in weights:
            if self.alias:
                self.get_parameter(n).data = t  # keeps the received tensor
            else:
                self.get_parameter(n).copy_(t)
            if self.alias_attr and n == "b":
                self.__dict__["derived"] = t  # a derived copy kept as a plain attribute, aliasing the bucket
        return {n for n, _ in weights}


@pytest.mark.parametrize(
    "fault", [None, "manifest", "served", "finish", "alias", "alias_attr", "first_bucket", "abandoned"]
)
def test_verl_ipc_engine_answers_after_finish(monkeypatch, fault):
    import threading
    import uuid

    import vllm.model_executor.model_loader.reload as reload

    from verl.workers.rollout.vllm_rollout import bucketed_weight_transfer as bwt
    from verl.workers.rollout.vllm_rollout import utils

    monkeypatch.setattr(bwt, "get_torch_device", lambda: _FakeTorchDevice())
    monkeypatch.setattr(bwt, "BucketedWeightReceiver", functools.partial(bwt.BucketedWeightReceiver, use_shm=True))
    events = []
    model = _TwoBucketModel(
        alias=fault == "alias", fail_first=fault == "first_bucket", alias_attr=fault == "alias_attr"
    )

    def finish(m, cfg, dev):
        events.append(("finish", m.a[:2].tolist(), m.b[:2].tolist()))
        if fault == "finish":
            raise RuntimeError("direct reload: the update did not load 1 parameters")

    monkeypatch.setattr(reload, "start_reload", lambda m: events.append("start"))
    monkeypatch.setattr(reload, "finish_reload", finish)
    engine = object.__new__(utils.VerlIPCWeightTransferEngine)
    engine.model, engine.model_config, engine.device = model, None, torch.device("cpu")
    engine._receiver, engine._received, engine._addresses, engine._syncs = None, {}, None, 0
    engine._plan, engine._planned, engine._stream, engine._timing, engine._no_plan = None, None, [], {}, None
    engine._recorded, engine._failed, engine._capture = None, None, None
    engine._steps = None
    handle = f"ipc:///tmp/test-verl-ipc-{uuid.uuid4().hex}.sock"
    new = {"a": torch.full((150_000,), 3.0), "b": torch.full((150_000,), 5.0)}

    def trailer():
        sent = {n: bwt.tensor_digest(t) for n, t in new.items()}
        served = {n: bwt.tensor_digest(t + (1 if fault == "served" and n == "a" else 0)) for n, t in new.items()}
        if fault == "alias_attr":
            served["derived"] = bwt.tensor_digest(new["b"])
        manifest = "0" if fault == "manifest" else bwt.manifest_hash(sent)
        return {"manifest": manifest, "served": served}

    result = {}

    def send():
        try:
            asyncio.run(
                bwt.BucketedWeightSender(zmq_handle=handle, bucket_size_mb=1, use_shm=True).async_send_weights(
                    iter(new.items()), trailer=trailer
                )
            )
            result["sender"] = "accepted"
        except RuntimeError as e:
            result["sender"] = str(e)
        events.append("sender_done")

    th = threading.Thread(target=send, daemon=True)
    th.start()
    raised = None
    try:
        engine.start_weight_update()
        engine.receive_weights(utils.VerlIPCUpdateInfo(zmq_handle=handle))
        events.append("received")
        if fault == "abandoned":
            engine.start_weight_update()  # the previous update never finished
        else:
            engine.finish_weight_update()
    except RuntimeError as e:
        raised = str(e)
    th.join(30)
    assert not th.is_alive(), "the sender got no verdict"
    loaded = ("finish", [3.0, 3.0], [5.0, 5.0])
    if fault is None:
        assert raised is None and result["sender"] == "accepted"
        assert events == ["start", "received", loaded, "sender_done"]
        return
    assert "rejected" in result["sender"]
    if fault == "abandoned":
        assert raised is None and "new weight update started" in result["sender"]
        return
    assert raised and events[-1] == "sender_done"
    expected = {"manifest": "differ from the sent payload", "served": "P(payload)", "finish": "did not load",
                "alias": "changed address", "alias_attr": "alias the transfer bucket",
                "first_bucket": "loader failed"}[fault]
    assert expected in raised and expected in result["sender"]
    # alias: the kept view of bucket 1 now shows bucket 2 (the hazard the check refuses)
    corrupt = ("finish", [5.0, 5.0], [5.0, 5.0])
    assert (loaded in events) == (fault in ("served", "finish", "alias_attr"))
    assert (corrupt in events) == (fault == "alias")
    if fault == "first_bucket":
        assert model.calls == 1


def _record_worker(tmp_path):
    from verl.workers.engine_workers import ActorRolloutRefWorker

    worker = SimpleNamespace(actor=SimpleNamespace(engine=SimpleNamespace(base_identity=lambda: "B")))
    worker._write_record = ActorRolloutRefWorker._write_record
    worker._pending_record = None
    worker._resume_record = None
    return ActorRolloutRefWorker, worker, str(tmp_path / "rec.json")


def test_resume_record_binding(tmp_path):
    W, worker, path = _record_worker(tmp_path)
    worker._pending_record = (path, {"base": "B", "version": 1})
    assert W._check_resume_record(worker, 1, "P1") is None
    W._commit_record(worker, 1, "P1")
    assert json.load(open(path)) == {"base": "B", "version": 1, "payload": "P1"}
    worker._resume_record, worker._resume_record_path = json.load(open(path)), path
    assert W._check_resume_record(worker, 1, "P1") is None
    with pytest.raises(RuntimeError, match="resume record"):
        W._check_resume_record(worker, 1, "P2")
    assert worker._resume_record is not None  # kept until every rank passed


@pytest.mark.parametrize("case", ["bound_later", "version", "base"])
def test_resume_from_record_of_a_failed_sync(tmp_path, case):
    W, worker, path = _record_worker(tmp_path)
    W._write_record(path, {"base": "B", "version": 3})
    worker._resume_record, worker._resume_record_path = json.load(open(path)), path
    if case == "bound_later":
        rebind = W._check_resume_record(worker, 3, "P3")
        assert json.load(open(path)) == {"base": "B", "version": 3}
        W._commit_record(worker, 3, "P3", rebind)
        assert json.load(open(path)) == {"base": "B", "version": 3, "payload": "P3"}
        assert worker._resume_record is None
        return
    if case == "base":
        worker.actor.engine.base_identity = lambda: "other"
    with pytest.raises(RuntimeError, match="resume record"):
        W._check_resume_record(worker, 4 if case == "version" else 3, "P3")
    assert json.load(open(path)) == {"base": "B", "version": 3}


@pytest.mark.parametrize("resume", ["resume", "save"])
@pytest.mark.parametrize("verdict", ["all_ok", "other_rank_failed", "this_rank_failed"])
def test_full_weight_sync_binds_records_only_after_every_rank_passed(tmp_path, monkeypatch, verdict, resume):
    import functools

    import torch.distributed as dist

    from verl.workers import engine_workers

    W, worker, path = _record_worker(tmp_path)
    W._write_record(path, {"base": "B", "version": 5})
    if resume == "resume":  # resumed from a record whose sync never passed
        worker._resume_record, worker._resume_record_path = json.load(open(path)), path
    saved = str(tmp_path / "save.json")
    W._write_record(saved, {"base": "B", "version": 5})
    worker._pending_record = (saved, {"base": "B", "version": 5})
    worker.actor.engine.served_digests = lambda digest: {"x": digest(torch.zeros(4))}
    committed = []

    async def update_weights(stream, global_steps, checkpoint_format, served):
        served()
        if verdict == "this_rank_failed":
            raise RuntimeError("receiver refused")
        return "P5"

    async def commit_version(step):
        committed.append(step)

    worker.rollout = SimpleNamespace(update_weights=update_weights, commit_version=commit_version)
    for m in ("_check_resume_record", "_commit_record", "_bind_record"):
        if hasattr(W, m):
            setattr(worker, m, functools.partial(getattr(W, m), worker))

    def all_reduce(t, op=None):
        if verdict == "other_rank_failed":
            t[0] = 0

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(engine_workers, "get_device_name", lambda: "cpu")
    run = W._update_full_weight(worker, iter(()), 5)
    if verdict == "all_ok":
        asyncio.run(run)
        assert committed == [5]
        assert json.load(open(saved))["payload"] == "P5"
        assert ("payload" in json.load(open(path))) == (resume == "resume")
    else:
        with pytest.raises(RuntimeError, match="restart"):
            asyncio.run(run)
        assert committed == []
        assert "payload" not in json.load(open(path)) and "payload" not in json.load(open(saved))


@pytest.mark.parametrize("fault", [None, "master", "exp_avg", "step", "lr", "opt_steps", "swapped_state"])
def test_glm_state_hash(fault):
    from verl.workers.engine.megatron_lite.engine import MegatronLiteEngine as E

    p, q = torch.nn.Parameter(torch.randn(4, 3)), torch.nn.Parameter(torch.randn(4, 3))
    opt = torch.optim.AdamW([p, q], lr=1e-3, foreach=False)
    p.grad, q.grad = torch.randn(4, 3), torch.randn(4, 3)
    opt.step()
    names, opt_names, steps = ["a", "b"], ["a", "b"], 1
    params = {"a": p.detach().clone(), "b": q.detach().clone()}
    ref = E._glm_state_hash(names, params, opt.state_dict(), opt_names, steps)
    if fault == "master":
        params["a"][0, 0] += 1e-3
    elif fault == "exp_avg":
        opt.state[p]["exp_avg"][1, 1] = opt.state[p]["exp_avg"][1, 1].nextafter(torch.tensor(1.0))
    elif fault == "step":
        opt.state[p]["step"] += 1
    elif fault == "lr":
        opt.param_groups[0]["lr"] = 2e-3
    elif fault == "opt_steps":
        steps = 2
    elif fault == "swapped_state":  # moments attached to the other same-shaped parameter
        opt_names = ["b", "a"]
    assert (E._glm_state_hash(names, params, opt.state_dict(), opt_names, steps) == ref) == (fault is None)


@pytest.mark.parametrize("fault", [None, "head_moved", "head_restrided", "param_rebound", "cfg_scale", "new_buffer",
                                   "buffer_to_param", "served_buffer"])
def test_check_addresses(fault):
    from verl.workers.rollout.vllm_rollout.utils import check_addresses, tensor_addresses

    model = torch.nn.Linear(4, 4)
    model.W_UK_T = torch.zeros(2, 3)
    model.w13_weight_scale_inv = torch.nn.Parameter(torch.ones(2))
    cfg = SimpleNamespace(_w1=SimpleNamespace(scale=model.w13_weight_scale_inv), _w2=None)
    model.quant_method = SimpleNamespace(moe_quant_config=cfg)
    model.register_buffer("buf", torch.zeros(2))
    before = tensor_addresses(model)
    assert {"W_UK_T", "weight", "bias", "moe_quant_config._w1.scale"} <= set(before)
    if fault == "head_moved":
        model.W_UK_T = torch.zeros(2, 3)
    elif fault == "head_restrided":
        model.W_UK_T = model.W_UK_T.view(3, 2)
    elif fault == "param_rebound":
        model.weight = torch.nn.Parameter(torch.zeros(4, 4))
    elif fault == "cfg_scale":
        cfg._w1.scale = model.w13_weight_scale_inv.detach().clone()
    elif fault == "new_buffer":
        model.register_buffer("extra", torch.zeros(1))
    elif fault == "buffer_to_param":
        del model.buf
        model.buf = torch.nn.Parameter(torch.zeros(2))
    elif fault == "served_buffer":
        model.buf = torch.zeros(2)
    served = {"buf": "d"} if fault == "served_buffer" else ()
    if fault is None:
        with torch.no_grad():
            model.weight.copy_(torch.ones(4, 4))
        assert check_addresses(model, before) == (0, 0, [])
    elif fault == "new_buffer":
        assert check_addresses(model, before) == (0, 1, ["extra"])
    else:
        with pytest.raises(RuntimeError, match="changed address"):
            check_addresses(model, before, served)


def test_held_minus_served_census():
    from verl.workers.rollout.vllm_rollout.utils import held_minus_served

    model = torch.nn.Module()
    model.visual = torch.nn.Linear(2, 2)
    model.lin = torch.nn.Linear(2, 2)
    model.lin.W_UV = torch.zeros(1)
    model.register_buffer("rotary_emb_cos_sin", torch.zeros(1))
    census = held_minus_served(model, {"lin.weight": "d"})
    assert census == {"vision": 2, "rotary": 1, "head_weight": 1, "other": 1, "other_names": ["lin.bias"]}


def test_replay_refuses_a_different_prompt_batch(tmp_path):
    from verl.utils.debug import glm5_dump

    def batch(ids):
        return SimpleNamespace(batch={"input_ids": torch.tensor(ids)}, non_tensor_batch={"uid": ["a", "b"]})

    path = str(tmp_path / "gen.pkl")
    glm5_dump.save_gen(path, ["g1", "g2"], batch([[1, 2], [3, 4]]))
    assert glm5_dump.load_gen(path, batch([[1, 2], [3, 4]])) == ["g1", "g2"]
    with pytest.raises(RuntimeError, match="prompt batch differs"):
        glm5_dump.load_gen(path, batch([[1, 2], [3, 5]]))


def _ipc_sync(engine, handle, new, bwt, utils):
    """One full sync through the real sender/receiver over shared memory; returns the sender's outcome."""
    import threading

    result = {}

    def trailer():
        sent = {n: bwt.tensor_digest(t) for n, t in new.items()}
        return {"manifest": bwt.manifest_hash(sent), "served": sent}

    def send():
        try:
            asyncio.run(
                bwt.BucketedWeightSender(zmq_handle=handle, bucket_size_mb=1, use_shm=True).async_send_weights(
                    iter(new.items()), trailer=trailer
                )
            )
            result["sender"] = "accepted"
        except RuntimeError as e:
            result["sender"] = str(e)

    th = threading.Thread(target=send, daemon=True)
    th.start()
    try:
        engine.start_weight_update()
        engine.receive_weights(utils.VerlIPCUpdateInfo(zmq_handle=handle))
        engine.finish_weight_update()
        result["engine"] = "ok"
    except RuntimeError as e:
        result["engine"] = str(e)
    th.join(30)
    assert not th.is_alive(), "the sender got no verdict"
    return result


@pytest.mark.parametrize("case", ["same", "shape", "extra", "missing", "reorder", "off"])
def test_verl_ipc_engine_plans_from_the_second_sync(monkeypatch, case):
    """Sync 1 loads through load_weights and records the stream; sync 2 traces the plan from that record right after
    start_reload and loads through load_planned; a stream that differs from the plan fails the sync."""
    import uuid

    import vllm.model_executor.model_loader.reload as reload

    from verl.workers.rollout.vllm_rollout import bucketed_weight_transfer as bwt
    from verl.workers.rollout.vllm_rollout import utils

    monkeypatch.setattr(bwt, "get_torch_device", lambda: _FakeTorchDevice())
    monkeypatch.setattr(bwt, "BucketedWeightReceiver", functools.partial(bwt.BucketedWeightReceiver, use_shm=True))
    if case == "off":
        monkeypatch.setenv("VERL_IPC_LOAD_PLAN", "0")
    events = []
    model = _TwoBucketModel()
    monkeypatch.setattr(reload, "start_reload", lambda m: events.append("start"))
    monkeypatch.setattr(reload, "finish_reload", lambda m, c, d: events.append("finish"))

    def plan_loads(m, metas):
        events.append(("plan", [(x.name, x.dtype, tuple(x.shape)) for x in metas]))
        return SimpleNamespace(entries={x.name: SimpleNamespace(writes=()) for x in metas})

    def load_planned(m, plan, weights):
        events.append(("planned", [n for n, _ in weights]))
        for n, t in weights:
            m.get_parameter(n).copy_(t)

    monkeypatch.setattr(reload, "plan_loads", plan_loads)
    monkeypatch.setattr(reload, "load_planned", load_planned)
    engine = object.__new__(utils.VerlIPCWeightTransferEngine)
    engine.model, engine.model_config, engine.device = model, None, torch.device("cpu")
    engine._receiver, engine._received, engine._addresses, engine._syncs = None, {}, None, 0
    engine._plan, engine._planned, engine._stream, engine._timing, engine._no_plan = None, None, [], {}, None
    engine._recorded, engine._failed, engine._capture = None, None, None
    engine._steps = None
    handle = f"ipc:///tmp/test-verl-ipc-{uuid.uuid4().hex}.sock"
    first = {"a": torch.full((150_000,), 3.0), "b": torch.full((150_000,), 5.0)}
    assert _ipc_sync(engine, handle, first, bwt, utils) == {"sender": "accepted", "engine": "ok"}
    assert model.calls == 2 and events == ["start", "finish"]  # one load_weights call per bucket
    events.clear()
    second = {"a": torch.full((150_000,), 4.0), "b": torch.full((150_000,), 6.0)}
    if case == "shape":
        second["b"] = torch.full((150_001,), 6.0)
    elif case == "extra":
        second["c"] = torch.full((10,), 1.0)
    elif case == "missing":
        del second["b"]
    elif case == "reorder":
        second = {"b": second["b"], "a": second["a"]}
    got = _ipc_sync(engine, handle, second, bwt, utils)
    stream = [("a", torch.float32, (150_000,)), ("b", torch.float32, (150_000,))]
    if case == "off":
        assert got == {"sender": "accepted", "engine": "ok"} and model.calls == 4
        assert events == ["start", "finish"]
        return
    assert events[:2] == ["start", ("plan", stream)]
    if case == "same":
        assert got == {"sender": "accepted", "engine": "ok"}
        assert events[2:] == [("planned", ["a"]), ("planned", ["b"]), "finish"] and model.calls == 2
        assert model.a[0].item() == 4.0 and model.b[0].item() == 6.0
        return
    want = {"shape": "differs from the planned stream", "extra": "differs from the planned stream",
            "reorder": "differs from the planned stream", "missing": "planned buckets"}[case]
    assert want in got["engine"] and "rejected" in got["sender"]
    # a failed sync is fatal for the engine: the plan is dropped and every later sync is refused
    assert engine._plan is None and engine._no_plan
    with pytest.raises(RuntimeError, match="restart the engine"):
        engine.start_weight_update()


def test_verl_ipc_finish_without_a_receive_is_not_a_success(monkeypatch):
    """A finish with no completed receive (a failed receive, or a second finish) reruns the post-load processing but
    raises: nothing was verified."""
    import vllm.model_executor.model_loader.reload as reload

    from verl.workers.rollout.vllm_rollout import utils

    events = []
    monkeypatch.setattr(reload, "start_reload", lambda m: events.append("start"))
    monkeypatch.setattr(reload, "finish_reload", lambda m, c, d: events.append("finish"))
    engine = object.__new__(utils.VerlIPCWeightTransferEngine)
    engine.model, engine.model_config, engine.device = _TwoBucketModel(), None, torch.device("cpu")
    engine._receiver, engine._received, engine._addresses, engine._syncs = None, {}, None, 0
    engine._plan, engine._planned, engine._stream, engine._timing, engine._no_plan = None, None, [], {}, None
    engine._recorded, engine._failed, engine._capture = None, None, None
    engine._steps = None
    engine.start_weight_update()
    with pytest.raises(RuntimeError, match="finish without a completed receive"):
        engine.finish_weight_update()
    assert events == ["start", "finish"]


class _LayerwiseModel(torch.nn.Module):
    """A model vLLM reloads layerwise, with a MegaMoE held outside the module tree: ``load_weights`` keeps the received
    tensors, ``finish`` writes them (a layer whose tensors span buckets)."""

    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Module()
        self.mlp.w13_weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)  # emptied stock experts
        mega = torch.nn.Module()
        mega.w13_weight = torch.nn.Parameter(torch.zeros(3, 200_001, dtype=torch.uint8), requires_grad=False)
        mega.w13_weight_scale = torch.nn.Parameter(torch.zeros(500_001, dtype=torch.uint8), requires_grad=False)
        self.mlp._glm_loop_ep_mega = SimpleNamespace(mega=mega)
        self.pending = []

    def load_weights(self, weights):
        self.pending += weights
        return {n for n, _ in weights}

    def finish(self, *_):
        mega = self.mlp._glm_loop_ep_mega.mega
        for name, t in self.pending:
            getattr(mega, name.rsplit(".", 1)[1]).copy_(t)
        self.pending = []


def _mega_payload(k):
    gen = torch.Generator().manual_seed(k)
    return {f"mlp.mega_experts.{n}": torch.randint(0, 255, shape, dtype=torch.uint8, generator=gen)
            for n, shape in (("w13_weight", (3, 200_001)), ("w13_weight_scale", (500_001,)))}


@pytest.mark.parametrize("fault", [None, "moved", "stale"])
def test_layerwise_reload_keeps_uint8_tensors_across_buckets(monkeypatch, fault):
    """Layerwise reload: every sync loads copies of the bucket's tensors (the sender overwrites the bucket), never
    plans, and checks the MegaMoE weights' bytes and addresses."""
    import socket

    import vllm.model_executor.model_loader.reload as reload

    from verl.workers.rollout.vllm_rollout import bucketed_weight_transfer as bwt
    from verl.workers.rollout.vllm_rollout import utils

    monkeypatch.setattr(bwt, "get_torch_device", lambda: _FakeTorchDevice())
    monkeypatch.setattr(bwt, "BucketedWeightReceiver", functools.partial(bwt.BucketedWeightReceiver, use_shm=True))
    model = _LayerwiseModel()
    monkeypatch.setattr(reload, "start_reload", lambda m: None)
    monkeypatch.setattr(reload, "finish_reload", model.finish)
    engine = object.__new__(utils.VerlIPCWeightTransferEngine)
    engine.model, engine.model_config, engine.device = model, None, torch.device("cpu")
    engine._receiver, engine._received, engine._addresses, engine._syncs = None, {}, None, 0
    engine._plan, engine._planned, engine._stream, engine._timing, engine._no_plan = None, None, [], {}, None
    engine._recorded, engine._failed, engine._capture = None, None, None
    engine._steps = None
    mega = model.mlp._glm_loop_ep_mega.mega
    for k in range(2):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            handle = f"tcp://127.0.0.1:{s.getsockname()[1]}"
        if k == 1 and fault == "moved":
            def moved(*a):
                model.finish(*a)
                mega.w13_weight.data = mega.w13_weight.data.clone()

            monkeypatch.setattr(reload, "finish_reload", moved)
        elif k == 1 and fault == "stale":
            monkeypatch.setattr(reload, "finish_reload", lambda *a: model.pending.clear())
        new = _mega_payload(k)
        got = _ipc_sync(engine, handle, new, bwt, utils)
        if k == 1 and fault:
            want = {"moved": "changed address", "stale": "differ from the trainer's P(payload)"}[fault]
            assert want in got["engine"] and "rejected" in got["sender"]
            return
        assert got == {"sender": "accepted", "engine": "ok"}
        for name, t in new.items():
            assert torch.equal(getattr(mega, name.rsplit(".", 1)[1]), t)
    assert engine._plan is None


def test_mega_experts_are_held_and_shared_ones_listed_once():
    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import tensor_digest
    from verl.workers.rollout.vllm_rollout.utils import check_served_weights, held_minus_served, mega_experts

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(torch.nn.Module() for _ in range(2))
    model.layers[0].mlp = _LayerwiseModel().mlp
    model.layers[1].mlp = model.layers[0].mlp  # a later loop cycle
    assert list(mega_experts(model)) == ["layers.0.mlp.mega_experts"]
    mega = model.layers[0].mlp._glm_loop_ep_mega.mega
    served = {f"layers.0.mlp.mega_experts.{n}": tensor_digest(p) for n, p in mega.named_parameters()}
    served["layers.0.mlp.w13_weight"] = served["layers.1.mlp.w13_weight"] = tensor_digest(torch.empty(0))
    check_served_weights(model, served)
    assert held_minus_served(model, served) == {}
    with pytest.raises(RuntimeError, match="missing"):
        check_served_weights(model, {**served, "layers.0.mlp.mega_experts.w2_weight": "x"})


def test_rollout_path_line_counts_real_steps_by_graph_mode(monkeypatch):
    from types import SimpleNamespace as NS

    import vllm.compilation.counter as counter
    import vllm.envs as envs
    import vllm.v1.worker.gpu.model_runner as model_runner

    from verl.workers.rollout.vllm_rollout import utils

    monkeypatch.setattr(model_runner, "make_cudagraph_stats", lambda desc, n: NS(runtime_mode=desc), raising=False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True, raising=False)
    monkeypatch.setattr(counter, "compilation_counter", NS(num_cudagraph_captured=9), raising=False)
    cfg = NS(
        observability_config=NS(cudagraph_metrics=True),
        parallel_config=NS(data_parallel_rank=3, data_parallel_size=4, enable_expert_parallel=True),
        cache_config=NS(cache_dtype="fp8_ds_mla"),
        model_config=NS(enforce_eager=False),
        kernel_config=NS(moe_backend="deep_gemm_mega_moe"),
    )
    steps = utils.count_graph_modes(cfg)
    for mode in ("FULL", "FULL", "NONE"):
        assert model_runner.make_cudagraph_stats(mode, 1).runtime_mode == mode
    line = utils.rollout_path_line(1, cfg, torch.nn.Linear(1, 1), steps)
    assert line == (
        "GLM5_ROLLOUT_PATH sync=1 rank=3 bi=1 eager=0 captured=9 full=2 piecewise=0 none=1 "
        "moe=deep_gemm_mega_moe mega_modules=0 ep=1 dp=4 kv=fp8_ds_mla"
    )
    cfg.observability_config.cudagraph_metrics = False
    assert utils.count_graph_modes(cfg) is None
