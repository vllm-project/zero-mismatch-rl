# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Exact-size page-locked offload of the tensors autograd saves outside the checkpointed blocks.

``torch.autograd.graph.save_on_cpu(pin_memory=True)`` takes every saved tensor from torch's pinned caching
allocator, which rounds each request up to a power of two: a block input of 1.594 GiB holds 2 GiB of page-locked
host memory. ``save_on_cpu_exact`` moves the same bytes (contiguous copies, blocking D2H on save, H2D on use) into
blocks of exactly the tensor's size, kept in a per-process pool and reused by later saves of the same size (the
sizes repeat every step). A block goes back to the pool when autograd drops the saved value, together with the
event of its last H2D copy; it is handed out again only after that event.
"""
from __future__ import annotations

import mmap
import threading
import weakref
from collections import defaultdict, deque

import torch


class _Block:
    """One page-locked host block of ``nbytes``; ``buf`` is a uint8 view of exactly ``nbytes``."""

    def __init__(self, nbytes: int, device_index: int | None, register: bool = True):
        from megatron.lite.primitive.ckpt import pinned_host as P

        self.nbytes = nbytes
        self.mapping = mmap.mmap(-1, max(nbytes, 1), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        self.buf = torch.frombuffer(self.mapping, dtype=torch.uint8)[:nbytes]
        node = P.gpu_numa_node(device_index) if device_index is not None else None
        if node is not None:
            P.mbind_preferred(self.buf.data_ptr(), max(nbytes, 1), node)
        self.registered = False
        if register:
            code = torch.cuda.cudart().cudaHostRegister(self.buf.data_ptr(), max(nbytes, 1), 0)
            if int(code) != 0:
                raise RuntimeError(f"cudaHostRegister of {nbytes} bytes failed: {code}")
            self.registered = True
            weakref.finalize(self, torch.cuda.cudart().cudaHostUnregister, self.buf.data_ptr())


class ExactPinnedPool:
    """Page-locked host blocks of exact sizes, reused by size. ``new_block(nbytes)`` makes one (injectable).

    ``give`` runs from a saved value's finalizer, which the garbage collector may run on any thread at any bytecode,
    also on a thread inside ``take`` holding the lock. So ``give`` never waits for the lock: it appends the block to a
    return queue (an atomic deque append) and drains the queue only if the lock is free right now; ``take`` and the
    in-use count drain it under the lock.

    A take that finds no free block of its size first releases the free blocks of every other size: the sizes follow
    the row length, so without this a process that measures (or trains on) several lengths would keep every length's
    blocks page-locked at once. At one length the sizes repeat every step and nothing is released."""

    def __init__(self, new_block=None):
        self._new = new_block or (lambda n: _Block(n, torch.cuda.current_device()))
        self._free: dict[int, list] = defaultdict(list)  # nbytes -> [(block, event or None)]
        self._returned: deque = deque()  # (block, event or None) given back, not yet in ``_free``
        self._lock = threading.Lock()
        self.held_bytes = 0  # every block this pool owns (free or in use)
        self._in_use = 0
        self.peak_in_use_bytes = 0

    def _drain(self) -> None:
        """Returned blocks -> free lists (the caller holds the lock); also takes blocks given back meanwhile."""
        while True:
            try:
                block, event = self._returned.popleft()
            except IndexError:
                return
            self._in_use -= block.nbytes
            self._free[block.nbytes].append((block, event))

    @property
    def in_use_bytes(self) -> int:
        with self._lock:
            self._drain()
            return self._in_use

    def take(self, nbytes: int):
        idle = []
        with self._lock:
            self._drain()
            free = self._free.get(nbytes)
            item = free.pop() if free else None
            if item is None:  # a size not held free: the free blocks of every other size go first
                for n in [n for n in self._free if n != nbytes]:
                    idle += self._free.pop(n)
                self.held_bytes -= sum(b.nbytes for b, _ in idle)
        while idle:  # each released (unregistered, unmapped) when its last reference goes here
            b, event = idle.pop()
            if event is not None:
                event.synchronize()  # its last H2D copy has read the block
            del b, event
        if item is None:
            block = self._new(nbytes)
            with self._lock:
                self.held_bytes += nbytes
        else:
            block, event = item
            if event is not None:
                event.synchronize()  # its last H2D copy has read the block
        with self._lock:
            self._drain()
            self._in_use += nbytes
            self.peak_in_use_bytes = max(self.peak_in_use_bytes, self._in_use)
        return block

    def give(self, block, event=None) -> None:
        self._returned.append((block, event))
        if self._lock.acquire(blocking=False):  # otherwise the lock's holder or the next take drains it
            try:
                self._drain()
            finally:
                self._lock.release()


class _Saved:
    """A saved tensor living in a pool block; the block returns to the pool when this object is dropped."""

    def __init__(self, pool: ExactPinnedPool, t: torch.Tensor):
        self.shape, self.dtype, self.device = t.shape, t.dtype, t.device
        nbytes = t.numel() * t.element_size()
        self.block = pool.take(nbytes)
        self.host = self.block.buf.view(t.dtype).view(t.shape)
        self.host.copy_(t)  # blocking D2H, as save_on_cpu
        self.last = [None]  # event of the last H2D copy out of the block
        weakref.finalize(self, pool.give, self.block, _LastEvent(self.last))

    def load(self) -> torch.Tensor:
        out = torch.empty(self.shape, dtype=self.dtype, device=self.device)
        out.copy_(self.host, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self.last[0] = ev
        return out


class _LastEvent:
    """The event recorded by the block's last H2D copy, read when the block is given back."""

    def __init__(self, box: list):
        self.box = box

    def synchronize(self) -> None:
        if self.box[0] is not None:
            self.box[0].synchronize()


_POOL: list = []


def default_pool() -> ExactPinnedPool:
    if not _POOL:
        _POOL.append(ExactPinnedPool())
    return _POOL[0]


def save_on_cpu_exact(pool: ExactPinnedPool | None = None):
    """``saved_tensors_hooks`` moving dense CUDA tensors into exact-size pool blocks; any other tensor takes
    ``save_on_cpu(pin_memory=True)``'s own path (a pinned copy)."""
    pool = pool or default_pool()

    def pack(t: torch.Tensor):
        if t.is_cuda and t.layout == torch.strided and t.numel() > 0:
            return _Saved(pool, t)
        packed = torch.empty(t.size(), dtype=t.dtype, layout=t.layout, pin_memory=not t.is_sparse)
        packed.copy_(t)
        return (t.device, packed)

    def unpack(p):
        if isinstance(p, _Saved):
            return p.load()
        device, packed = p
        return packed.to(device, non_blocking=True)

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)
