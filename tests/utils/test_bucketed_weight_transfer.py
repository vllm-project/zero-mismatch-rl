# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for BucketedWeightSender and BucketedWeightReceiver.

Sender and receiver run in separate processes to match real-world usage
and because CUDA IPC requires distinct processes.
"""

import asyncio
import multiprocessing as mp
import uuid

import pytest
import torch

from verl.utils.device import get_device_name, get_torch_device, is_support_ipc

PROCESS_TIMEOUT = 60

# Use string checks to avoid initializing CUDA in the main pytest process,
# which would make subsequent fork-based multiprocessing in other tests unsafe.
HAS_ACCELERATOR = get_device_name() != "cpu"
HAS_CUDA = "cuda" in get_device_name()


def _unique_zmq_handle():
    return f"ipc:///tmp/test-bwt-{uuid.uuid4().hex}.sock"


def _generate_weights(weight_specs, seed):
    """Deterministically generate weights on the best available device from specs.

    Args:
        weight_specs: list of (name, shape, dtype) tuples
        seed: random seed for reproducibility
    Returns:
        list of (name, tensor_on_device) tuples
    """
    device_name = get_device_name()
    device = torch.device(f"{device_name}:0")
    get_torch_device().manual_seed(seed)
    weights = []
    for name, shape, dtype in weight_specs:
        # Generate in float32 then cast, since torch.randn doesn't support all dtypes
        t = torch.randn(shape, dtype=torch.float32, device=device).to(dtype)
        weights.append((name, t))
    return weights


class _FakeSocket:
    def __init__(self):
        self.messages = []

    def send_pyobj(self, message):
        self.messages.append(message)

    def recv(self):
        return b""


class _FakeTorchDevice:
    def synchronize(self):
        pass

    def ipc_collect(self):
        pass

    def empty_cache(self):
        pass


def test_sender_accepts_strided_tensor(monkeypatch):
    from verl.workers.rollout.vllm_rollout import bucketed_weight_transfer

    base = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    weight = base[:, 0, :]
    buffer = torch.empty(weight.nbytes, dtype=torch.uint8)
    socket = _FakeSocket()
    sender = bucketed_weight_transfer.BucketedWeightSender(
        zmq_handle="ipc:///tmp/test-bwt-unused.sock",
        bucket_size_mb=1,
        use_shm=True,
    )

    assert not weight.is_contiguous()
    with pytest.raises(RuntimeError):
        weight.view(-1).view(torch.uint8)

    monkeypatch.setattr(sender, "_init_socket", lambda: setattr(sender, "socket", socket))
    monkeypatch.setattr(sender, "_init_buffer", lambda: setattr(sender, "buffer", buffer))
    monkeypatch.setattr(sender, "_cleanup", lambda: None)
    monkeypatch.setattr(bucketed_weight_transfer, "get_torch_device", lambda: _FakeTorchDevice())

    asyncio.run(sender.async_send_weights(iter([("strided", weight)])))

    recovered = buffer.view(dtype=weight.dtype).view(weight.shape)

    assert socket.messages == [
        {
            "bucket_meta": {
                "strided": {
                    "name": "strided",
                    "shape": weight.shape,
                    "dtype": weight.dtype,
                    "offset": 0,
                    "handle": None,
                }
            },
            "is_last": True,
        }
    ]
    assert buffer.dtype == torch.uint8
    assert buffer.numel() == weight.nbytes
    assert torch.equal(recovered, weight)


def test_sender_rejects_duplicate_name_in_bucket(monkeypatch):
    from verl.workers.rollout.vllm_rollout import bucketed_weight_transfer

    w = torch.ones(4, dtype=torch.float32)
    sender = bucketed_weight_transfer.BucketedWeightSender(
        zmq_handle="ipc:///tmp/test-bwt-unused.sock", bucket_size_mb=1, use_shm=True
    )
    monkeypatch.setattr(sender, "_init_socket", lambda: setattr(sender, "socket", _FakeSocket()))
    monkeypatch.setattr(sender, "_init_buffer", lambda: setattr(sender, "buffer", torch.empty(1 << 20, dtype=torch.uint8)))
    monkeypatch.setattr(sender, "_cleanup", lambda: None)
    monkeypatch.setattr(bucketed_weight_transfer, "get_torch_device", lambda: _FakeTorchDevice())

    with pytest.raises(ValueError, match="twice"):
        asyncio.run(sender.async_send_weights(iter([("w", w), ("w", 2 * w)])))


def test_mixed_dtypes_at_odd_offsets(monkeypatch):
    from verl.workers.rollout.vllm_rollout import bucketed_weight_transfer as bwt

    weights = [
        ("fp8", torch.arange(3, dtype=torch.float32).to(torch.float8_e4m3fn)),
        ("bf16", torch.tensor([1.5], dtype=torch.bfloat16)),
        ("f32", torch.arange(3, dtype=torch.float32)),
    ]
    buffer = torch.zeros(1 << 20, dtype=torch.uint8)
    socket = _FakeSocket()
    sender = bwt.BucketedWeightSender(zmq_handle="ipc:///tmp/test-bwt-unused.sock", bucket_size_mb=1, use_shm=True)
    monkeypatch.setattr(sender, "_init_socket", lambda: setattr(sender, "socket", socket))
    monkeypatch.setattr(sender, "_init_buffer", lambda: setattr(sender, "buffer", buffer))
    monkeypatch.setattr(sender, "_cleanup", lambda: None)
    monkeypatch.setattr(bwt, "get_torch_device", lambda: _FakeTorchDevice())

    asyncio.run(sender.async_send_weights(iter(weights)))
    (msg,) = socket.messages
    for name, w in weights:
        m = msg["bucket_meta"][name]
        got = buffer[m["offset"] : m["offset"] + w.nbytes].view(m["dtype"]).view(m["shape"])
        assert torch.equal(got.view(torch.uint8), w.view(torch.uint8))


def test_rejected_last_bucket_raises_without_trailer(monkeypatch):
    import pickle

    from verl.workers.rollout.vllm_rollout import bucketed_weight_transfer as bwt

    class Rejecting(_FakeSocket):
        def recv(self):
            return pickle.dumps({"ok": False, "error": "load failed"}) if self.messages[-1]["is_last"] else b""

    sender = bwt.BucketedWeightSender(zmq_handle="ipc:///tmp/test-bwt-unused.sock", bucket_size_mb=1, use_shm=True)
    monkeypatch.setattr(sender, "_init_socket", lambda: setattr(sender, "socket", Rejecting()))
    monkeypatch.setattr(sender, "_init_buffer", lambda: setattr(sender, "buffer", torch.empty(1 << 20, dtype=torch.uint8)))
    monkeypatch.setattr(sender, "_cleanup", lambda: None)
    monkeypatch.setattr(bwt, "get_torch_device", lambda: _FakeTorchDevice())

    with pytest.raises(RuntimeError, match="load failed"):
        asyncio.run(sender.async_send_weights(iter([("w", torch.ones(4))])))


@pytest.mark.parametrize(
    "a,b",
    [
        (torch.tensor([0x3F800000, 0x40000000], dtype=torch.int32), torch.tensor([0x3F800002, 0x3FFFFFFF], dtype=torch.int32)),
        (torch.arange(1, 9, dtype=torch.float32), torch.arange(1, 9, dtype=torch.float32).flip(0)),
        (torch.zeros(4, dtype=torch.float32), torch.zeros(2, 2, dtype=torch.float32)),
        (torch.zeros(4, dtype=torch.float32), torch.zeros(4, dtype=torch.int32)),
    ],
    ids=["weighted-sum-collision", "swap-order", "same-bytes-other-shape", "same-bytes-other-dtype"],
)
def test_tensor_digest_tells_tensors_apart(a, b):
    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import tensor_digest

    assert tensor_digest(a) == tensor_digest(a.clone())
    assert tensor_digest(a) != tensor_digest(b)


@pytest.mark.parametrize("ok", [True, False], ids=["accepted", "rejected"])
def test_trailer_and_verdict(monkeypatch, ok):
    import threading

    from verl.workers.rollout.vllm_rollout import bucketed_weight_transfer as bwt

    monkeypatch.setattr(bwt, "get_torch_device", lambda: _FakeTorchDevice())
    handle = _unique_zmq_handle()
    seen = {}

    def receive():
        r = bwt.BucketedWeightReceiver(zmq_handle=handle, device=torch.device("cpu"), use_shm=True)

        def on_bucket(weights, is_last):
            for n, t in weights:
                seen[n] = t.clone()
            if is_last:
                seen["trailer"] = r.trailer
                return {"ok": ok, "error": "" if ok else "post-load bytes differ"}
            return None

        r.receive_weights(on_bucket)

    th = threading.Thread(target=receive, daemon=True)
    th.start()
    sender = bwt.BucketedWeightSender(zmq_handle=handle, bucket_size_mb=1, use_shm=True)
    run = sender.async_send_weights(iter([("a", torch.arange(4.0))]), trailer=lambda: {"manifest": "m"})
    if ok:
        asyncio.run(run)
    else:
        with pytest.raises(RuntimeError, match="post-load bytes differ"):
            asyncio.run(run)
    th.join(30)
    assert seen["trailer"] == {"manifest": "m"} and torch.equal(seen["a"], torch.arange(4.0))


# ---------------------------------------------------------------------------
# Process entry points (must be module-level for pickling with spawn)
# ---------------------------------------------------------------------------
def _sender_fn(zmq_handle, weight_specs, seed, bucket_size_mb, use_shm):
    """Sender process: generate weights, move to device, send."""
    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightSender

    weights = _generate_weights(weight_specs, seed)
    sender = BucketedWeightSender(
        zmq_handle=zmq_handle,
        bucket_size_mb=bucket_size_mb,
        use_shm=use_shm,
    )
    asyncio.run(sender.async_send_weights(iter(weights)))


def _receiver_fn(zmq_handle, use_shm, result_queue):
    """Receiver process: receive weights, send back (name, dtype, shape, checksum)."""
    from verl.utils.device import get_device_name
    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightReceiver

    device = torch.device(f"{get_device_name()}:0")
    receiver = BucketedWeightReceiver(
        zmq_handle=zmq_handle,
        device=device,
        use_shm=use_shm,
    )
    received = []
    receiver.receive_weights(
        on_bucket_received=lambda w, is_last: received.extend([(name, t.clone()) for name, t in w])
    )
    # Only send lightweight metadata + checksum back through the queue
    summaries = [(name, t.dtype, tuple(t.shape), t.float().sum().item()) for name, t in received]
    result_queue.put(summaries)


# ---------------------------------------------------------------------------
# Test helper
# ---------------------------------------------------------------------------
def _transfer_and_validate(weight_specs, bucket_size_mb, use_shm):
    """Spawn sender + receiver processes, then validate received tensors."""
    zmq_handle = _unique_zmq_handle()
    seed = 42
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()

    sender_p = ctx.Process(
        target=_sender_fn,
        args=(zmq_handle, weight_specs, seed, bucket_size_mb, use_shm),
    )
    receiver_p = ctx.Process(
        target=_receiver_fn,
        args=(zmq_handle, use_shm, result_queue),
    )

    # Start sender first (it binds), then receiver (it connects)
    sender_p.start()
    receiver_p.start()

    sender_p.join(timeout=PROCESS_TIMEOUT)
    receiver_p.join(timeout=PROCESS_TIMEOUT)

    assert sender_p.exitcode == 0, f"Sender process failed with exit code {sender_p.exitcode}"
    assert receiver_p.exitcode == 0, f"Receiver process failed with exit code {receiver_p.exitcode}"

    summaries = result_queue.get(timeout=5)

    # Regenerate expected weights on device with the same seed
    expected = _generate_weights(weight_specs, seed)

    assert len(summaries) == len(expected), f"Expected {len(expected)} weights, got {len(summaries)}"

    for (exp_name, exp_tensor), (recv_name, recv_dtype, recv_shape, recv_cksum) in zip(
        expected, summaries, strict=False
    ):
        assert exp_name == recv_name, f"Name mismatch: expected {exp_name}, got {recv_name}"
        assert tuple(exp_tensor.shape) == recv_shape, (
            f"Shape mismatch for {exp_name}: expected {tuple(exp_tensor.shape)}, got {recv_shape}"
        )
        assert exp_tensor.dtype == recv_dtype, (
            f"Dtype mismatch for {exp_name}: expected {exp_tensor.dtype}, got {recv_dtype}"
        )
        exp_sum = exp_tensor.float().sum().item()
        assert exp_sum == recv_cksum, f"Data mismatch for {exp_name}"


# ---------------------------------------------------------------------------
# Shared memory tests
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not (HAS_ACCELERATOR and not HAS_CUDA), reason="Requires (shm only tested)")
class TestBucketedWeightTransferSHM:
    """Test BucketedWeightSender/Receiver via shared memory path."""

    def test_single_small_weight(self):
        specs = [("layer.weight", (32, 16), torch.float32)]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=True)

    def test_multiple_weights_single_bucket(self):
        specs = [
            ("layer0.weight", (16, 16), torch.float32),
            ("layer0.bias", (16,), torch.float32),
            ("layer1.weight", (16, 8), torch.bfloat16),
        ]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=True)

    def test_multiple_buckets(self):
        # ~64 KB each x 20 = ~1.25 MB, bucket = 1 MB => spans 2 buckets
        specs = [(f"layer{i}.weight", (128, 128), torch.float32) for i in range(20)]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=True)

    def test_mixed_dtypes(self):
        specs = [
            ("fp32_param", (64, 64), torch.float32),
            ("bf16_param", (64, 64), torch.bfloat16),
            ("fp16_param", (32, 32), torch.float16),
        ]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=True)

    def test_empty_weights(self):
        _transfer_and_validate([], bucket_size_mb=1, use_shm=True)


# ---------------------------------------------------------------------------
# CUDA IPC tests (CUDA only — IPC is not supported on NPU)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not is_support_ipc(), reason="Requires IPC support")
class TestBucketedWeightTransferIPC:
    """Test BucketedWeightSender/Receiver via CUDA IPC path."""

    def test_single_small_weight(self):
        specs = [("layer.weight", (32, 16), torch.float32)]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=False)

    def test_multiple_weights_single_bucket(self):
        specs = [
            ("layer0.weight", (16, 16), torch.float32),
            ("layer0.bias", (16,), torch.float32),
            ("layer1.weight", (16, 8), torch.bfloat16),
        ]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=False)

    def test_multiple_buckets(self):
        specs = [(f"layer{i}.weight", (128, 128), torch.float32) for i in range(20)]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=False)

    def test_mixed_dtypes(self):
        specs = [
            ("fp32_param", (64, 64), torch.float32),
            ("bf16_param", (64, 64), torch.bfloat16),
            ("fp16_param", (32, 32), torch.float16),
        ]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=False)

    def test_empty_weights(self):
        _transfer_and_validate([], bucket_size_mb=1, use_shm=False)

    def test_exact_bucket_boundary(self):
        # 1 MB bucket = 1048576 bytes; float32 = 4 bytes => 262144 elements
        numel = (1 << 20) // 4
        specs = [("exact_fit", (numel,), torch.float32)]
        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=False)

    def test_large_weight(self):
        specs = [("embedding", (1024, 1024), torch.float32)]  # 4MB
        specs.extend([(f"layer{i}.weight", (128,), torch.bfloat16) for i in range(5)])
        specs.append(("gate_up_proj", (1024, 1024), torch.float32))  # 4MB
        specs.extend([(f"layer{i}.weight", (128,), torch.bfloat16) for i in range(20)])
        specs.append(("lm_head", (1024, 1024), torch.float32))  # 4MB

        _transfer_and_validate(specs, bucket_size_mb=1, use_shm=False)


# ---------------------------------------------------------------------------
# Persistent bucket (VERL_IPC_PERSISTENT_BUCKET=1): one CUDA bucket for every sync
# ---------------------------------------------------------------------------
def _persistent_sender_fn(zmq_handle, weight_specs, result_queue):
    import os

    os.environ["VERL_IPC_PERSISTENT_BUCKET"] = "1"
    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightSender

    bufs = []
    for seed in (1, 2):
        sender = BucketedWeightSender(zmq_handle=zmq_handle, bucket_size_mb=1, use_shm=False)
        original = sender._init_buffer

        def init_buffer(sender=sender, original=original):
            original()
            bufs.append(sender.buffer)

        sender._init_buffer = init_buffer
        asyncio.run(sender.async_send_weights(iter(_generate_weights(weight_specs, seed))))
    result_queue.put([bufs[0] is bufs[1], bufs[0].data_ptr() == bufs[1].data_ptr()])


def _persistent_receiver_fn(zmq_handle, result_queue):
    # no VERL_IPC_PERSISTENT_BUCKET here: the receiver follows the mode the sender sends with the handle
    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightReceiver

    out = []
    for _ in range(2):
        received = []
        BucketedWeightReceiver(zmq_handle=zmq_handle, device=torch.device("cuda:0")).receive_weights(
            on_bucket_received=lambda w, is_last: received.extend([(n, t.float().sum().item()) for n, t in w])
        )
        out.append(received)
    result_queue.put(out)


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA IPC")
def test_persistent_bucket_is_reused_and_carries_each_sync():
    specs = [("a", (300, 300), torch.float32), ("b", (200, 100), torch.bfloat16), ("c", (128,), torch.float32)]
    zmq_handle = _unique_zmq_handle()
    ctx = mp.get_context("spawn")
    sq, rq = ctx.Queue(), ctx.Queue()
    sp = ctx.Process(target=_persistent_sender_fn, args=(zmq_handle, specs, sq))
    rp = ctx.Process(target=_persistent_receiver_fn, args=(zmq_handle, rq))
    sp.start()
    rp.start()
    sp.join(timeout=PROCESS_TIMEOUT)
    rp.join(timeout=PROCESS_TIMEOUT)
    assert sp.exitcode == 0 and rp.exitcode == 0
    same, got = sq.get(timeout=5), rq.get(timeout=5)
    assert same == [True, True], "the second sync must reuse the first sync's bucket"
    for k, seed in enumerate((1, 2)):
        want = [(n, t.float().sum().item()) for n, t in _generate_weights(specs, seed)]
        assert got[k] == want, f"sync {k + 1} received other bytes"


def test_persistent_bucket_refuses_a_second_holder(monkeypatch):
    """Two senders of one process cannot hold the same persistent bucket at once (e.g. a sync started while an
    earlier one never cleaned up); the first one releases it on cleanup."""
    from verl.workers.rollout.vllm_rollout import bucketed_weight_transfer as bwt

    monkeypatch.setenv("VERL_IPC_PERSISTENT_BUCKET", "1")
    monkeypatch.setattr(bwt, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(bwt, "get_device_id", lambda: 0)
    monkeypatch.setattr(bwt, "reduce_tensor", lambda t: ("handle",))
    monkeypatch.setattr(bwt, "_BUCKETS", {})
    monkeypatch.setattr(bwt, "_BUCKETS_IN_USE", set())

    class _Sock:
        def send_pyobj(self, obj):
            pass

        def recv(self):
            return b""

    a = bwt.BucketedWeightSender(zmq_handle="ipc:///tmp/test-bwt-unused-a.sock", bucket_size_mb=1)
    b = bwt.BucketedWeightSender(zmq_handle="ipc:///tmp/test-bwt-unused-b.sock", bucket_size_mb=1)
    a.socket = _Sock()
    b.socket = _Sock()
    a._init_buffer()
    with pytest.raises(RuntimeError, match="held by another sender"):
        b._init_buffer()
    first = a.buffer
    a.socket = None
    a._cleanup()
    b._init_buffer()
    assert b.buffer is first
