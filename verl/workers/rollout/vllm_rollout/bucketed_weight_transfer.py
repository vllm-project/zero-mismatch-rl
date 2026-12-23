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
"""
Bucketed weight transfer via ZMQ + IPC (or shared memory fallback).

Not recommended depending on vllm for this file.
"""

import gc
import logging
import os
import pickle
import traceback
from multiprocessing import shared_memory
from typing import Callable, TypedDict

import torch
import zmq
from torch.multiprocessing.reductions import reduce_tensor

from verl.utils.device import get_device_id, get_device_name, get_torch_device, is_support_ipc

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class TensorMetadata(TypedDict):
    name: str
    shape: torch.Size
    dtype: torch.dtype
    offset: int
    handle: tuple


# copy from https://github.com/vllm-project/vllm/blob/main/examples/offline_inference/rlhf_utils.py
def rebuild_ipc(handle: tuple[Callable, tuple], device_id: int | None = None) -> torch.Tensor:
    func, args = handle
    list_args = list(args)
    if device_id is not None:
        # the key is to change device id to the current device id
        # in case two processes have different CUDA_VISIBLE_DEVICES
        list_args[6] = device_id
    buffer = func(*list_args)
    return buffer


def create_shared_memory(size: int, name: str):
    """Create shared memory for weight transfer. If already exists, attach to it."""
    try:
        shm = shared_memory.SharedMemory(name=name, create=True, size=size)
    except FileExistsError:
        shm = shared_memory.SharedMemory(name=name)
        assert shm.size >= size, f"Stale shm segment '{name}': expected {size} bytes, got {shm.size}"
    return shm


def rebuild_shared_memory(name: str, size: int, dtype=torch.uint8):
    """Rebuild tensor from shared memory."""
    shm = shared_memory.SharedMemory(name=name)
    tensor = torch.frombuffer(shm.buf[:size], dtype=dtype)

    return tensor, shm


_P = (1 << 31) - 1
_LANES = ((0x2545F4914F6CDD1D, 0x1D8E4E27C47D124F, 0x5851F42D4C957F2D),
          (0x3C6EF372FE94F82B, 0x6A09E667F3BCC909, 0x14057B7EF767814F),
          (0x0BF58476D1CE4E5B, 0x510E527FADE682D1, 0x1F83D9ABFB41BD6B),
          (0x34E5D6A1C2B3F48D, 0x5BE0CD19137E2179, 0x27BB2EE687B0B0FD))
_KEYS: dict = {}
_WORDS = 1 << 22
_SUB = 1 << 15


def _lane_keys(seed: int) -> tuple:
    """The four lanes' (mul, add, mul) keys: the fixed ``_LANES`` for seed 0, else 12 splitmix64 outputs of the seed
    (kept below 2^63 so they are exact int64 values)."""
    if seed == 0:
        return _LANES
    out, x = [], seed & (2**64 - 1)
    for _ in range(12):
        x = (x + 0x9E3779B97F4A7C15) & (2**64 - 1)
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & (2**64 - 1)
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & (2**64 - 1)
        out.append((z ^ (z >> 31)) & (2**63 - 1))
    return tuple(tuple(out[i : i + 3]) for i in range(0, 12, 3))


def _keys(device):
    seed = int(os.environ.get("VERL_WEIGHT_DIGEST_KEY", "0"), 0)
    k = _KEYS.get((device, seed))
    if k is None:
        k = torch.tensor(_lane_keys(seed), dtype=torch.int64).t().unsqueeze(-1).contiguous().to(device)
        if k.device.type == "cuda":
            torch.cuda.synchronize(k.device)  # ready before any stream reads the cached keys
        _KEYS[(device, seed)] = k
    return k


def _lanes_hash(v: torch.Tensor, start: int) -> torch.Tensor:
    """Per lane, sum_i v_i * w(start + i) mod _P, with per-position weights w in [1, _P) mixed from the position and
    the lane key; all four lanes in one pass, the result stays on the device."""
    k = _keys(v.device)
    x = torch.arange(start, start + v.numel(), dtype=torch.int64, device=v.device) * k[0] + k[1]
    x = x ^ ((x >> 29) & ((1 << 35) - 1))
    x = x * k[2]
    x = x ^ ((x >> 32) & 0xFFFFFFFF)
    w = (x & 0x7FFFFFFF) % (_P - 1) + 1
    prod = v * w
    pad = (-prod.shape[1]) % _SUB
    if pad:
        prod = torch.nn.functional.pad(prod, (0, pad))
    return (prod.view(len(_LANES), -1, _SUB).sum(dim=2) % _P).sum(dim=1) % _P


def _device_digest(t: torch.Tensor) -> str:
    """Keyed multilinear hash on the tensor's own device: the bytes as 16-bit words, four lanes mod 2^31-1, folded
    with dtype, shape and byte count. A check against accidental corruption, not a cryptographic digest: the lanes are
    linear, so whoever knows the keys can build two byte strings that collide. ``VERL_WEIGHT_DIGEST_KEY`` (an integer,
    the same in every process of a run; 0 = the fixed default keys) draws the per-position weights from a per-run key,
    so a byte difference that does not depend on the key is caught in all four lanes except with negligible
    probability. Use ``blake2b`` where inputs may be adversarial."""
    prefix, lanes = _device_lanes(t)
    return _gpu_format(prefix, lanes.tolist())


def _device_lanes(t: torch.Tensor) -> tuple[str, torch.Tensor]:
    """The dtype/shape/size prefix and the four lane sums of ``_device_digest``; the sums stay on the device. CUDA
    tensors use one fused Triton kernel (``VERL_WEIGHT_DIGEST_IMPL=torch`` forces the torch reference); both give the
    same lanes: every lane is sum_i v_i * w(i) mod _P with non-negative terms below 2^47, so any grouping of the sum
    (blocks of at most 2^15 words before each reduction) yields the same residue."""
    b = t.detach().contiguous().view(-1).view(torch.uint8)
    if b.device.type == "cuda" and os.environ.get("VERL_WEIGHT_DIGEST_IMPL", "triton") != "torch":
        return f"gpu:{t.dtype}{tuple(t.shape)}{b.numel()}", _triton_lanes(b)
    return _device_lanes_torch(t)


_TRITON_BLOCK = 4096  # words per program: a block sum stays below 2^12 * 2^47 < 2^63
_TRITON_KERNEL = None


def _triton_kernel():
    global _TRITON_KERNEL
    if _TRITON_KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def lanes_kernel(b_ptr, nbytes, k_ptr, out_ptr, P: tl.constexpr, BLOCK: tl.constexpr):
            pid = tl.program_id(0).to(tl.int64)
            pos = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)  # word index
            off = 2 * pos
            lo = tl.load(b_ptr + off, mask=off < nbytes, other=0).to(tl.int64)
            hi = tl.load(b_ptr + off + 1, mask=off + 1 < nbytes, other=0).to(tl.int64)
            v = lo + (hi << 8)  # little-endian 16-bit word; a missing high byte of an odd count is 0
            for lane in tl.static_range(4):
                x = pos * tl.load(k_ptr + lane) + tl.load(k_ptr + 4 + lane)  # wraps mod 2^64 like torch int64
                x = x ^ ((x >> 29) & ((1 << 35) - 1))
                x = x * tl.load(k_ptr + 8 + lane)
                x = x ^ ((x >> 32) & 0xFFFFFFFF)
                w = ((x & 0x7FFFFFFF).to(tl.int32) % (P - 1) + 1).to(tl.int64)
                tl.store(out_ptr + pid * 4 + lane, tl.sum(v * w, axis=0) % P)

        _TRITON_KERNEL = lanes_kernel
    return _TRITON_KERNEL


def _triton_lanes(b: torch.Tensor) -> torch.Tensor:
    """``_device_lanes_torch``'s lane sums of the bytes ``b`` (1-D uint8, CUDA) in one kernel launch plus one sum."""
    n = b.numel()
    blocks = max(1, -(-((n + 1) // 2) // _TRITON_BLOCK))
    part = torch.empty(blocks, len(_LANES), dtype=torch.int64, device=b.device)
    with torch.cuda.device(b.device):
        _triton_kernel()[(blocks,)](b, n, _keys(b.device).view(-1), part, P=_P, BLOCK=_TRITON_BLOCK)
    return part.sum(dim=0) % _P


_MULTI_KERNEL = None


def _triton_multi_kernel():
    global _MULTI_KERNEL
    if _MULTI_KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def multi_lanes_kernel(base_ptr, blk_t_ptr, blk_w0_ptr, t_off_ptr, t_n_ptr, k_ptr, out_ptr,
                               P: tl.constexpr, BLOCK: tl.constexpr):
            # one program per (tensor, block of that tensor): the same words, positions and weights as
            # lanes_kernel on that tensor alone, so the per-tensor sums are the same residues
            pid = tl.program_id(0).to(tl.int64)
            ti = tl.load(blk_t_ptr + pid).to(tl.int64)
            w0 = tl.load(blk_w0_ptr + pid)
            b_ptr = base_ptr + tl.load(t_off_ptr + ti)
            nbytes = tl.load(t_n_ptr + ti)
            pos = w0 + tl.arange(0, BLOCK).to(tl.int64)  # word index within the tensor
            off = 2 * pos
            lo = tl.load(b_ptr + off, mask=off < nbytes, other=0).to(tl.int64)
            hi = tl.load(b_ptr + off + 1, mask=off + 1 < nbytes, other=0).to(tl.int64)
            v = lo + (hi << 8)
            for lane in tl.static_range(4):
                x = pos * tl.load(k_ptr + lane) + tl.load(k_ptr + 4 + lane)
                x = x ^ ((x >> 29) & ((1 << 35) - 1))
                x = x * tl.load(k_ptr + 8 + lane)
                x = x ^ ((x >> 32) & 0xFFFFFFFF)
                w = ((x & 0x7FFFFFFF).to(tl.int32) % (P - 1) + 1).to(tl.int64)
                tl.store(out_ptr + pid * 4 + lane, tl.sum(v * w, axis=0) % P)

        _MULTI_KERNEL = multi_lanes_kernel
    return _MULTI_KERNEL


def _shared_byte_base(tensors: list) -> torch.Tensor | None:
    """A 1-D uint8 tensor over the storage all of ``tensors`` view (contiguous CUDA views of one storage, such as the
    tensors of one received bucket), or None when they do not all qualify."""
    if not tensors:
        return None
    first = tensors[0]
    if first.device.type != "cuda":
        return None
    st = first.untyped_storage()
    ptr = st.data_ptr()
    for t in tensors:
        if t.device != first.device or not t.is_contiguous() or t.untyped_storage().data_ptr() != ptr:
            return None
    return torch.empty(0, dtype=torch.uint8, device=first.device).set_(st, 0, (st.nbytes(),))


def _triton_lanes_many(base: torch.Tensor, tensors: list) -> torch.Tensor:
    """Per tensor, the lanes of ``_triton_lanes`` of its bytes, for tensors that are contiguous views of the uint8
    storage ``base``: one block table copy, one kernel launch and one segmented sum for all of them. Returns
    [len(tensors), 4] int64 on the device. Every tensor gets max(1, ceil(words / BLOCK)) blocks, as in
    ``_triton_lanes``, and the block sums are reduced per tensor mod _P, so the residues are identical."""
    import numpy as np

    base_ptr = base.data_ptr()
    nbytes = np.array([t.numel() * t.element_size() for t in tensors], dtype=np.int64)
    offs = np.array([t.data_ptr() - base_ptr for t in tensors], dtype=np.int64)
    nblk = np.maximum(1, -(-((nbytes + 1) // 2) // _TRITON_BLOCK))
    blk_t = np.repeat(np.arange(len(tensors), dtype=np.int64), nblk)
    starts = np.cumsum(nblk) - nblk
    blk_w0 = (np.arange(int(nblk.sum()), dtype=np.int64) - np.repeat(starts, nblk)) * _TRITON_BLOCK
    table = torch.from_numpy(np.concatenate([blk_t, blk_w0, offs, nbytes])).pin_memory()
    dev = base.device
    table = table.to(dev, non_blocking=True)
    nb = blk_t.size
    blk_t_d, blk_w0_d = table[:nb], table[nb : 2 * nb]
    offs_d, n_d = table[2 * nb : 2 * nb + len(tensors)], table[2 * nb + len(tensors) :]
    part = torch.empty(nb, len(_LANES), dtype=torch.int64, device=dev)
    with torch.cuda.device(dev):
        _triton_multi_kernel()[(nb,)](base, blk_t_d, blk_w0_d, offs_d, n_d, _keys(dev).view(-1), part,
                                       P=_P, BLOCK=_TRITON_BLOCK)
    lanes = torch.zeros(len(tensors), len(_LANES), dtype=torch.int64, device=dev)
    lanes.index_add_(0, blk_t_d, part)  # block residues < 2^31, so at most 2^32 blocks per tensor stay exact
    return lanes % _P


def _device_lanes_torch(t: torch.Tensor) -> tuple[str, torch.Tensor]:
    """Reference implementation of ``_device_lanes`` in torch ops (any device), chunked by ``_WORDS`` words."""
    b = t.detach().contiguous().view(-1).view(torch.uint8)
    lanes = torch.zeros(len(_LANES), dtype=torch.int64, device=b.device)
    for start in range(0, b.numel(), 2 * _WORDS):
        c = b[start : start + 2 * _WORDS].to(torch.int64)
        if c.numel() % 2:
            c = torch.nn.functional.pad(c, (0, 1))
        v = c[0::2] + (c[1::2] << 8)
        lanes = (lanes + _lanes_hash(v, start // 2)) % _P
    return f"gpu:{t.dtype}{tuple(t.shape)}{b.numel()}", lanes


def _gpu_format(prefix: str, lanes: list) -> str:
    import hashlib

    return hashlib.blake2b(f"{prefix}:{lanes}".encode(), digest_size=16).hexdigest()


def tensor_digest(t: torch.Tensor) -> str:
    """Digest of a tensor's dtype, shape and bytes. ``VERL_WEIGHT_DIGEST=blake2b`` (default): BLAKE2b-128 of the
    bytes copied to host. ``gpu``: ``_device_digest`` on the tensor's device. Every process of one run must use the
    same setting (the load proofs compare digests across processes)."""
    import hashlib

    if os.environ.get("VERL_WEIGHT_DIGEST", "blake2b") == "gpu":
        return _device_digest(t)
    h = hashlib.blake2b(f"{t.dtype}{tuple(t.shape)}".encode(), digest_size=16)
    h.update(t.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


class DigestBatch:
    """``tensor_digest`` of many tensors with one device-to-host fetch per device. ``add`` queues the on-device lanes
    without waiting for them (the ``blake2b`` backend digests at once); ``result`` waits and returns every digest added
    so far, by name (a name added twice keeps the later tensor). ``result`` synchronizes each device it reads lanes
    from, so ``add`` and ``result`` may run on different streams or threads; a tensor freed after ``add`` is not
    reused before its lanes ran (``record_stream``). Bytes another process may overwrite (a shared transfer bucket)
    must be resolved with ``result`` before they are released."""

    def __init__(self):
        self._done: dict[str, str] = {}
        self._pending: dict[str, tuple[str, torch.Tensor]] = {}

    def add(self, name: str, t: torch.Tensor) -> None:
        self._done.pop(name, None)
        self._pending.pop(name, None)
        if os.environ.get("VERL_WEIGHT_DIGEST", "blake2b") != "gpu":
            self._done[name] = tensor_digest(t)
            return
        if t.device.type == "cuda":
            t.record_stream(torch.cuda.current_stream(t.device))
        self._pending[name] = _device_lanes(t)

    def add_many(self, items: list) -> None:
        """``add`` of every (name, tensor) in ``items``, with the same digests. When the ``gpu`` backend's Triton
        implementation is active and the tensors are contiguous CUDA views of one storage (one received bucket),
        all lanes come from one fused launch (``VERL_WEIGHT_DIGEST_FUSED=0`` keeps the per-tensor launches)."""
        if (os.environ.get("VERL_WEIGHT_DIGEST", "blake2b") != "gpu"
                or os.environ.get("VERL_WEIGHT_DIGEST_IMPL", "triton") == "torch"
                or os.environ.get("VERL_WEIGHT_DIGEST_FUSED", "1") == "0"
                or len({n for n, _ in items}) != len(items)):
            for n, t in items:
                self.add(n, t)
            return
        tensors = [t.detach() for _, t in items]
        base = _shared_byte_base(tensors)
        if base is None:
            for n, t in items:
                self.add(n, t)
            return
        base.record_stream(torch.cuda.current_stream(base.device))  # one storage: one block to keep alive
        lanes = _triton_lanes_many(base, tensors)
        for i, (n, t) in enumerate(items):
            self._done.pop(n, None)
            self._pending[n] = (f"gpu:{t.dtype}{tuple(t.shape)}{t.numel() * t.element_size()}", lanes[i])

    def result(self) -> dict[str, str]:
        by_device: dict[torch.device, list[str]] = {}
        for name, (_, lanes) in self._pending.items():
            by_device.setdefault(lanes.device, []).append(name)
        for device, names in by_device.items():
            if device.type == "cuda":
                torch.cuda.synchronize(device)  # the lanes may have been queued on other streams
            for name, lanes in zip(names, torch.stack([self._pending[n][1] for n in names]).tolist(), strict=True):
                self._done[name] = _gpu_format(self._pending[name][0], lanes)
        self._pending.clear()
        return dict(self._done)


_BUCKETS: dict = {}  # (device, nbytes) -> the sender's CUDA bucket, kept across syncs when persistent
_BUCKETS_IN_USE: set = set()  # keys of persistent buckets a sender holds right now


def persistent_bucket() -> bool:
    """``VERL_IPC_PERSISTENT_BUCKET=1``: the sender allocates its CUDA bucket once per process and reuses it for every
    sync, and neither side frees memory after a sync. The bucket stays allocated between syncs (``bucket_size_mb`` of
    device memory on the trainer side)."""
    return os.environ.get("VERL_IPC_PERSISTENT_BUCKET", "0") == "1"


def manifest_hash(digests: dict[str, str]) -> str:
    import hashlib

    return hashlib.sha256("".join(f"{n}:{d};" for n, d in sorted(digests.items())).encode()).hexdigest()


class BucketedWeightSender:
    """
    Send model weights via bucketed IPC transfer over ZMQ.

    Packs weight tensors into a fixed-size communication buffer and sends them
    in buckets to the receiver. Supports CUDA IPC and shared memory fallback.

    Args:
        zmq_handle: ZMQ IPC socket path (e.g., "ipc:///tmp/rl-colocate-zmq-<uuid>.sock")
        bucket_size_mb: Communication buffer size in MB
        use_shm: Use shared memory instead of CUDA IPC (for NPU compatibility)
    """

    def __init__(
        self,
        zmq_handle: str,
        bucket_size_mb: int = 512,
        use_shm: bool = False,
    ):
        self.zmq_handle = zmq_handle
        self.bucket_size_mb = bucket_size_mb
        self.bucket_size = int(bucket_size_mb) << 20
        self.use_shm = use_shm

        self.zmq_context = zmq.Context.instance()
        self.socket = None
        self.buffer = None
        self.shm = None

    async def async_send_weights(self, weights, trailer=None):
        """
        Send weights to the receiver. Accepts a sync generator or async iterator.

        Args:
            weights: Generator or async iterator yielding (name, tensor) pairs
            trailer: optional callable, evaluated after the stream ends; its value travels with the last bucket and
                the receiver answers that bucket with a verdict ``{"ok": bool, "error": str}`` (raised here if not ok)
        """
        from verl.utils.sync_profile import nvtx
        from verl.workers.rollout.utils import ensure_async_iterator

        try:
            with nvtx("sender/init"):
                self._init_socket()
                self._init_buffer()

            # send bucket weights
            offset = 0
            bucket_meta: dict[str, TensorMetadata] = {}
            # dtype = PrecisionType.to_dtype(self.config.dtype)
            async for name, weight in ensure_async_iterator(weights):
                # model parameters are in fp32 full precision
                # (vermouth1992) we should not force cast weight here because some parameters
                # (such as moe gate) have to keep fp32 precision. If a weight is bf16 in the rollout side,
                # the rollout should automatically cast on demand. However, this would incur a higher weight
                # transfer volume.
                # weight = weight.to(dtype, non_blocking=True)

                # fill the tensor bucket; 8-byte aligned starts, so the receiver can view any dtype in place
                offset = (offset + 7) & ~7
                if offset + weight.nbytes > self.bucket_size and len(bucket_meta) > 0:
                    with nvtx("sender/bucket_flush"):
                        get_torch_device().synchronize()
                        self.socket.send_pyobj({"bucket_meta": bucket_meta, "is_last": False})
                        _raise_if_rejected(self.socket.recv())
                    bucket_meta = {}
                    offset = 0

                if offset + weight.nbytes > self.bucket_size:
                    assert not self.use_shm, (
                        f"Weight {name}({weight.shape}, {weight.dtype}) is too large to fit in the bucket."
                        f"Please increase rollout.update_weights_bucket_megabytes({self.bucket_size_mb} MB)."
                    )
                    self._direct_send_large_weight(name, weight)
                    continue

                if name in bucket_meta:
                    raise ValueError(f"tensor {name} appears twice in one bucket")
                bucket_meta[name] = {
                    "name": name,
                    "shape": weight.shape,
                    "dtype": weight.dtype,
                    "offset": offset,
                    "handle": None,
                }
                self.buffer[offset : offset + weight.nbytes].view(dtype=weight.dtype).view(weight.shape).copy_(
                    weight, non_blocking=True
                )
                offset += weight.nbytes

            # send the last bucket
            with nvtx("sender/last_bucket_sync"):
                get_torch_device().synchronize()
            last = {"bucket_meta": bucket_meta, "is_last": True}
            if trailer is not None:
                with nvtx("sender/trailer"):
                    last["trailer"] = trailer()
            with nvtx("sender/last_bucket_reply"):
                self.socket.send_pyobj(last)
                reply = self.socket.recv()
            _raise_if_rejected(reply)
            if trailer is not None:
                verdict = pickle.loads(reply)
                if not verdict["ok"]:
                    raise RuntimeError(f"weight receiver rejected the update: {verdict['error']}")
        finally:
            self._cleanup()

    def _init_socket(self):
        """Initialize ZMQ REQ socket and bind."""
        if self.zmq_handle.startswith("ipc://"):
            ipc_path = self.zmq_handle[len("ipc://") :]
            try:
                os.remove(ipc_path)
            except OSError:
                pass
        self.socket = self.zmq_context.socket(zmq.REQ)
        timeout_ms = int(os.environ.get("VERL_WEIGHT_SYNC_TIMEOUT_S", "120")) * 1000
        self.socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.socket.bind(self.zmq_handle)

    def _init_buffer(self):
        """build communication buffer"""
        buffer, shm = None, None
        if not self.use_shm:
            device = f"{get_device_name()}:{get_device_id()}"
            key = (device, self.bucket_size)
            if persistent_bucket():
                if key in _BUCKETS_IN_USE:
                    raise RuntimeError(f"persistent IPC bucket {key} is held by another sender in this process")
                _BUCKETS_IN_USE.add(key)
                self._bucket_key = key
            buffer = _BUCKETS.get(key) if persistent_bucket() else None
            if buffer is None:
                buffer = torch.empty(self.bucket_size, dtype=torch.uint8, device=device)
                if persistent_bucket():
                    _BUCKETS[key] = buffer
            handle = reduce_tensor(buffer)
            # the receiver follows the sender: it keeps its mapping and skips the memory release only if told to
            self.socket.send_pyobj({"handle": handle, "persistent": True} if persistent_bucket() else handle)
        else:
            import uuid

            # Create unique name for shared memory
            shm_name = f"verl_weights_{uuid.uuid4().hex}"
            shm = create_shared_memory(self.bucket_size, shm_name)
            buffer = torch.frombuffer(shm.buf, dtype=torch.uint8)

            comm_metadata = {"name": shm_name, "size": self.bucket_size}
            self.socket.send_pyobj(comm_metadata)

        self.socket.recv()
        self.buffer = buffer
        self.shm = shm

    def _cleanup(self):
        """clean up"""
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        if self.zmq_handle.startswith("ipc://"):
            ipc_path = self.zmq_handle[len("ipc://") :]
            try:
                os.remove(ipc_path)
            except OSError:
                pass
        del self.buffer
        self.buffer = None
        if self.shm is not None:
            self.shm.close()
            self.shm.unlink()
            del self.shm
            self.shm = None
        if getattr(self, "_bucket_key", None) is not None:
            _BUCKETS_IN_USE.discard(self._bucket_key)
            self._bucket_key = None
            return  # the bucket stays for the next sync; nothing to give back
        gc.collect()
        if is_support_ipc():
            get_torch_device().ipc_collect()
        get_torch_device().empty_cache()

    def _direct_send_large_weight(self, name: str, weight: torch.Tensor):
        """Send a weight larger than the bucket size via cuda ipc or share memory."""
        logger.debug(f"Direct sending large weight {name}({weight.shape}, {weight.dtype})")
        # TODO: support fallback to shared memory
        handle = reduce_tensor(weight)
        bucket_meta: dict[str, TensorMetadata] = {}
        bucket_meta[name] = {
            "name": name,
            "shape": weight.shape,
            "dtype": weight.dtype,
            "offset": 0,
            "handle": handle,
        }
        self.socket.send_pyobj({"bucket_meta": bucket_meta, "is_last": False})
        _raise_if_rejected(self.socket.recv())


def _raise_if_rejected(reply: bytes):
    """Raise on a receiver's ``{"ok": False}`` answer to a non-last bucket."""
    verdict = pickle.loads(reply) if reply else None
    if isinstance(verdict, dict) and verdict.get("ok") is False:
        raise RuntimeError(f"weight receiver rejected the update: {verdict.get('error')}")


class BucketedWeightReceiver:
    """
    Receive model weights via bucketed IPC transfer over ZMQ.

    Receives weight tensors from BucketedWeightSender and passes each
    bucket to a callback for processing (e.g., loading into the model).

    Args:
        zmq_handle: ZMQ IPC socket path (must match sender)
        device: Target device for received tensors
        use_shm: Use shared memory instead of CUDA IPC
    """

    def __init__(
        self,
        zmq_handle: str,
        device: torch.device,
        use_shm: bool = False,
    ):
        self.zmq_handle = zmq_handle
        self.device = device
        self.use_shm = use_shm

        self.zmq_context = zmq.Context.instance()
        self.socket = None
        self.buffer = None
        self.shm = None
        self.trailer = None

    def receive_weights(self, on_bucket_received: callable, defer_last_reply: bool = False):
        """
        Receive weights from sender and process each bucket via callback.

        Args:
            on_bucket_received: Callback function(weights: list[(name, tensor)],
            is_last: bool) called per bucket. ``is_last`` marks the final bucket
            of a weight-sync round so consumers that need the complete tensor set
            (e.g. vLLM ``add_lora``, which takes one adapter dict per call) can
            defer their finalization until the whole adapter has arrived.
            On the last bucket ``self.trailer`` holds the sender's trailer; a non-None return value of the callback
            for that bucket is sent back to the sender as its verdict.
            defer_last_reply: leave the last bucket unanswered and the socket open; ``reply`` sends the verdict
            later (after the post-load processing). A callback exception is answered at once with
            ``{"ok": False, "error": ...}``.
        """
        deferred = False
        try:
            self._init_socket()
            self._init_buffer()

            # receive bucket and update weights
            while True:
                metadata = self.socket.recv_pyobj()
                weights, tensor = [], None
                for name, meta in metadata["bucket_meta"].items():
                    shape, dtype, offset, handle = meta["shape"], meta["dtype"], meta["offset"], meta["handle"]
                    if handle is not None:
                        tensor = rebuild_ipc(handle, self.device.index)
                        weights.append((name, tensor))
                        continue
                    size = dtype.itemsize * shape.numel()
                    tensor = self.buffer[offset : offset + size].view(dtype=dtype).view(shape)
                    if self.use_shm:
                        tensor = tensor.to(self.device)
                    weights.append((name, tensor))
                is_last = metadata["is_last"]
                self.trailer = metadata.get("trailer")
                try:
                    reply = on_bucket_received(weights, is_last)
                    get_torch_device().synchronize()
                except Exception as e:
                    logger.exception("Weight update callback failed")
                    # release the bucket views the traceback holds, so the buffer can be closed
                    del weights, tensor
                    traceback.clear_frames(e.__traceback__)
                    self.socket.send(pickle.dumps({"ok": False, "error": repr(e)[:2000]}))
                    raise
                del weights, tensor
                if is_last and defer_last_reply:
                    deferred = True
                    break
                self.socket.send(b"" if reply is None else pickle.dumps(reply))
                if is_last:
                    break
        finally:
            if not deferred:
                self._cleanup()

    def reply(self, verdict: dict):
        """Answer the last bucket left open by ``receive_weights(defer_last_reply=True)``."""
        try:
            self.socket.send(pickle.dumps(verdict))
        finally:
            self._cleanup()

    def _init_socket(self):
        """Initialize ZMQ REP socket and connect."""
        self.socket = self.zmq_context.socket(zmq.REP)
        # as the sender: a peer that died must fail this rank, not hang the engine
        self.socket.setsockopt(zmq.RCVTIMEO, int(os.environ.get("VERL_WEIGHT_SYNC_TIMEOUT_S", "120")) * 1000)
        self.socket.connect(self.zmq_handle)

    def _init_buffer(self):
        """Receive and rebuild communication buffer from sender."""
        comm_metadata = self.socket.recv_pyobj()
        buffer, shm = None, None
        self.persistent = False
        if not self.use_shm:
            handle = comm_metadata
            if isinstance(comm_metadata, dict):
                handle, self.persistent = comm_metadata["handle"], bool(comm_metadata.get("persistent"))
            buffer = rebuild_ipc(handle, self.device.index)
            assert buffer.dtype == torch.uint8
        else:
            shm_name = comm_metadata["name"]
            shm_size = comm_metadata["size"]
            buffer, shm = rebuild_shared_memory(shm_name, shm_size, dtype=torch.uint8)
        self.socket.send(b"")
        self.buffer = buffer
        self.shm = shm

    def _cleanup(self):
        """clean up"""
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        # Synchronize before releasing the buffer to ensure all async ops
        # referencing it (e.g. clone, .to()) have completed.
        get_torch_device().synchronize()
        del self.buffer
        self.buffer = None
        if self.shm is not None:
            self.shm.close()
            del self.shm
            self.shm = None
        if getattr(self, "persistent", False):
            return  # the sender keeps this bucket for its next sync (its mode, sent with the handle)
        gc.collect()
        if is_support_ipc():
            get_torch_device().ipc_collect()
        get_torch_device().empty_cache()
