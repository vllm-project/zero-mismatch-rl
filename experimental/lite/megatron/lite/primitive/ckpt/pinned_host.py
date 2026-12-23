# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Safetensors tensors in one contiguous pinned host buffer placed on a GPU's own CPU socket.

``torch.Tensor.pin_memory`` takes every tensor from the caching host allocator, which rounds each block up to a power
of two (about 1.3x the bytes for checkpoint shards) and places pages wherever the allocating thread runs.
``load_pinned`` lays all tensors out back to back in one buffer, fills it from the files on a thread bound to the
GPU's local CPUs and page-locks it once with ``cudaHostRegister``. First touch alone spills the pages to the other
socket when page cache fills the local one (the kernel takes free remote pages before reclaiming local ones). So the
buffer gets a preferred-node memory policy for the GPU's node, the page cache of the files is dropped as they are
read, and after the fill the pages that still landed elsewhere are migrated to the GPU's node (a bound policy with
MPOL_MF_MOVE, whose migration targets may reclaim local cache but fail rather than invoke the OOM killer; pages it
cannot place stay where they are), then the preferred policy is restored.

Without such a policy (unknown node, or a container that may not call ``mbind``) automatic NUMA balancing keeps
unmapping the buffer's pages, page-locked or not, and copies to a coherently attached GPU (GH200/GB200) fall from
over 100 GiB/s to under 1 GiB/s while it does. The buffer then comes from ``cuMemHostAlloc``: the kernel does not scan
the driver's mappings.
"""
from __future__ import annotations

import ctypes
import itertools
import json
import logging
import math
import mmap
import os
import platform
import struct
import threading
import time
import weakref

import torch

ALIGN = 64
MPOL_PREFERRED, MPOL_BIND, MPOL_MF_MOVE = 1, 2, 2
DROP_EVERY = 256 << 20
_SYSCALLS = {"aarch64": (235, 236, 239), "x86_64": (237, 239, 279)}  # mbind, get_mempolicy, move_pages
_DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
    "BOOL": torch.bool, "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
}


def parse_cpulist(text: str) -> set[int]:
    """``"0-3,8"`` (the sysfs cpulist format) -> ``{0, 1, 2, 3, 8}``."""
    cpus: set[int] = set()
    for part in text.strip().split(","):
        if part:
            lo, _, hi = part.partition("-")
            cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def _pci_attr(device_index: int, attr: str) -> str | None:
    try:
        p = torch.cuda.get_device_properties(device_index)
        bus = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
        with open(f"/sys/bus/pci/devices/{bus}/{attr}") as f:
            return f.read()
    except (AttributeError, OSError, RuntimeError, ValueError):
        return None


def gpu_local_cpus(device_index: int) -> set[int] | None:
    """CPUs of the socket CUDA device ``device_index`` is attached to that this process may run on (None if
    unknown)."""
    text = _pci_attr(device_index, "local_cpulist")
    try:
        cpus = parse_cpulist(text) & os.sched_getaffinity(0) if text is not None else set()
    except (AttributeError, OSError, ValueError):
        return None
    return cpus or None


def gpu_numa_node(device_index: int) -> int | None:
    """NUMA node of the socket CUDA device ``device_index`` is attached to (None if unknown)."""
    text = _pci_attr(device_index, "numa_node")
    try:
        node = int(text) if text is not None else -1
    except ValueError:
        return None
    return node if node >= 0 else None


def _mbind(addr: int, nbytes: int, node: int, mode: int, flags: int) -> bool:
    nr = _SYSCALLS.get(platform.machine())
    if nr is None or not hasattr(os, "sched_setaffinity"):
        return False
    mask = (ctypes.c_ulong * (node // 64 + 1))()
    mask[node // 64] = 1 << (node % 64)
    libc = ctypes.CDLL(None, use_errno=True)
    rc = libc.syscall(ctypes.c_long(nr[0]), ctypes.c_void_p(addr), ctypes.c_ulong(nbytes), ctypes.c_long(mode),
                      mask, ctypes.c_ulong(64 * len(mask) + 1), ctypes.c_ulong(flags))
    if rc != 0:
        logging.getLogger(__name__).warning("mbind(mode %d) to NUMA node %d failed: errno %d", mode, node,
                                            ctypes.get_errno())
    return rc == 0


def mbind_preferred(addr: int, nbytes: int, node: int) -> bool:
    """Prefer NUMA node ``node`` for the not yet touched pages of ``[addr, addr + nbytes)`` (page aligned)."""
    return _mbind(addr, nbytes, node, MPOL_PREFERRED, 0)


def move_to_node(addr: int, nbytes: int, node: int) -> bool:
    """Migrate the pages of ``[addr, addr + nbytes)`` (page aligned) to NUMA node ``node`` (pages that cannot be
    placed stay), leaving the range with a preferred policy for ``node``: the bound policy needed for the move does
    not outlive it, so later faults in the range (swap-in, copy on fork) can still fall back to another node."""
    moved = _mbind(addr, nbytes, node, MPOL_BIND, MPOL_MF_MOVE)
    return mbind_preferred(addr, nbytes, node) and moved


def page_nodes(addr: int, nbytes: int, samples: int = 4096) -> dict[int, int]:
    """NUMA node -> number of pages, over ``samples`` pages spread evenly across ``[addr, addr + nbytes)``
    (``move_pages`` without moving; empty if unknown)."""
    nr = _SYSCALLS.get(platform.machine())
    page = mmap.PAGESIZE
    npages = -(-nbytes // page)
    count = max(1, min(samples, npages))
    if nr is None or not hasattr(os, "sched_setaffinity") or nbytes <= 0:
        return {}
    step = npages // count * page
    pages = (ctypes.c_void_p * count)(*(addr + i * step for i in range(count)))
    status = (ctypes.c_int * count)()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.syscall(ctypes.c_long(nr[2]), ctypes.c_long(0), ctypes.c_ulong(count), pages, None, status,
                    ctypes.c_long(0)) != 0:
        return {}
    out: dict[int, int] = {}
    for node in status:
        if node >= 0:  # negative: the page could not be queried (-errno), not a node
            out[node] = out.get(node, 0) + 1
    return out


def _drop_cache(fd: int, offset: int = 0, length: int = 0) -> None:
    """Best effort: drop cached pages of file ``fd`` (whole file by default); they compete with the buffer for the
    GPU's node."""
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


_BITS = {"U16": 16, "U32": 32, "U64": 64, "F8_E8M0": 8, "F8_E4M3FNUZ": 8, "F8_E5M2FNUZ": 8, "C64": 64, "F4": 4,
         "F6_E2M3": 6, "F6_E3M2": 6,
         **{k: 8 * v.itemsize for k, v in _DTYPES.items()}}


def _header(path: str) -> tuple[int, dict]:
    """Data start and tensor entries of a safetensors file, checked as the format requires: the entries tile the
    data section exactly, in order of their offsets, each as long as its dtype and shape say."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    end = 0
    for name, meta in sorted(header.items(), key=lambda kv: tuple(kv[1]["data_offsets"])):
        begin, stop = meta["data_offsets"]
        shape, bits = meta["shape"], _BITS.get(meta["dtype"])
        if bits is None or not all(type(d) is int and d >= 0 for d in shape):
            raise ValueError(f"{path}: unsupported dtype or shape for {name}")
        if begin != end or 8 * (stop - begin) != math.prod(shape) * bits:
            raise ValueError(f"{path}: invalid data offsets for {name}")
        end = stop
    if 8 + n + end != os.path.getsize(path):
        raise ValueError(f"{path}: data section is not {end} bytes")
    return 8 + n, header


def _layout(files: dict[str, list[str]]) -> tuple[list[tuple], int]:
    """``(path, name, file offset, nbytes, dtype, shape, buffer offset)`` of every tensor, and the buffer size."""
    items, size = [], 0
    for path, names in files.items():
        data_start, header = _header(path)
        for name in names:
            meta = header[name]
            begin, end = meta["data_offsets"]
            items.append((path, name, data_start + begin, end - begin, _DTYPES[meta["dtype"]], meta["shape"], size))
            size += -(-(end - begin) // ALIGN) * ALIGN
    return items, size


def _fill(buf: torch.Tensor, items: list[tuple]) -> None:
    """Copy the tensors out of the files; each file's page cache is dropped before reading it, each read range
    right after reading it (in chunks of at most ``DROP_EVERY`` bytes) and the whole file again after it."""
    view = memoryview(buf.numpy())
    for path, group in itertools.groupby(items, key=lambda item: item[0]):
        with open(path, "rb", buffering=0) as f:
            _drop_cache(f.fileno())
            try:
                for _, _, src, nbytes, _, _, dst in group:
                    f.seek(src)
                    done = 0
                    while done < nbytes:
                        got = f.readinto(view[dst + done : min(dst + nbytes, dst + done + DROP_EVERY)])
                        if not got:
                            raise OSError(f"{path}: truncated tensor data")
                        _drop_cache(f.fileno(), src + done, got)
                        done += got
            finally:
                _drop_cache(f.fileno())


class PinnedTensors:
    """``tensors``: name -> view into one host buffer. The buffer stays page-locked while this object lives;
    afterwards the views stay valid but unpinned. ``numa_node``: the node the buffer prefers (None: first touch);
    ``page_nodes``: node -> sampled pages of the buffer after filling it."""

    def __init__(self, buf: torch.Tensor, tensors: dict[str, torch.Tensor], registered: bool,
                 numa_node: int | None = None, page_nodes: dict[int, int] | None = None):
        self.buffer, self.tensors, self.numa_node, self.page_nodes = buf, tensors, numa_node, page_nodes or {}
        if registered:
            weakref.finalize(self, _unregister, buf.data_ptr())


def _unregister(ptr: int) -> None:
    torch.cuda.cudart().cudaHostUnregister(ptr)


def _cuda_driver():
    return ctypes.CDLL("libcuda.so.1")  # torch.cuda.cudart() does not expose the host allocator


def _driver_buffer(size: int) -> torch.Tensor:
    """``size`` page-locked bytes from ``cuMemHostAlloc``, freed with the last view of them. The calling thread needs a
    current CUDA context."""
    ptr = ctypes.c_void_p()
    code = _cuda_driver().cuMemHostAlloc(ctypes.byref(ptr), ctypes.c_size_t(size), ctypes.c_uint(1))  # portable
    if code != 0:
        raise RuntimeError(f"cuMemHostAlloc of {size} bytes failed: {code}")
    memory = (ctypes.c_ubyte * size).from_address(ptr.value)
    weakref.finalize(memory, _host_free, ptr.value).atexit = False
    return torch.frombuffer(memory, dtype=torch.uint8)


def _host_free(ptr: int) -> None:
    _cuda_driver().cuMemFreeHost(ctypes.c_void_p(ptr))


def load_pinned(files: dict[str, list[str]], device_index: int | None = None, pin: bool = True) -> PinnedTensors:
    """Read tensors ``files[path]`` of each safetensors file into one buffer. The buffer prefers the NUMA node of
    CUDA device ``device_index`` (default: the current device); the read and the page-locking run on a thread bound
    to its local CPUs (unbound when they are unknown); ``pin=False`` skips ``cudaHostRegister`` (and needs no
    CUDA)."""
    items, size = _layout(files)
    if pin and device_index is None:
        device_index = torch.cuda.current_device()
    cpus = gpu_local_cpus(device_index) if device_index is not None else None
    node = gpu_numa_node(device_index) if device_index is not None else None
    out: list = []

    def run():
        try:
            if cpus is not None:
                os.sched_setaffinity(0, cpus)
            # private anonymous, page aligned and untouched: the policy covers every page
            flags = {"flags": mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS} if hasattr(mmap, "MAP_PRIVATE") else {}
            mapping = mmap.mmap(-1, max(size, 1), **flags)
            buf = torch.frombuffer(mapping, dtype=torch.uint8)
            preferred = node if node is not None and mbind_preferred(buf.data_ptr(), buf.nbytes, node) else None
            driver = pin and preferred is None
            if driver:
                torch.cuda.set_device(device_index)  # a new thread starts on device 0
                torch.cuda.synchronize()  # makes the context current on this thread
                buf = _driver_buffer(max(size, 1))
            _fill(buf, items)
            log = logging.getLogger(__name__)
            placed = page_nodes(buf.data_ptr(), buf.nbytes)
            if preferred is not None and placed and placed.get(node, 0) < sum(placed.values()):
                first, t0 = placed, time.perf_counter()  # move pages that landed elsewhere, before pinning them
                move_to_node(buf.data_ptr(), buf.nbytes, node)
                placed = page_nodes(buf.data_ptr(), buf.nbytes)
                log.info("pinned host buffer: sampled pages per node %s after the fill, %s after migrating (%.1f s)",
                         first, placed, time.perf_counter() - t0)
            share = placed.get(node, 0) / sum(placed.values()) if node is not None and placed else None
            (log.warning if share is None or share < 0.9 else log.info)(
                "pinned host buffer: %.2f GiB, sampled pages per node %s (empty: placement unknown), GPU node %s",
                buf.nbytes / 2**30, placed, node)
            tensors = {name: buf[dst : dst + nbytes].view(dtype).view(shape)
                       for _, name, _, nbytes, dtype, shape, dst in items}
            if pin and not driver:  # last: nothing below can fail before PinnedTensors owns the registration
                torch.cuda.set_device(device_index)  # a new thread starts on device 0
                code = torch.cuda.cudart().cudaHostRegister(buf.data_ptr(), buf.nbytes, 1)  # portable
                if int(code) != 0:
                    raise RuntimeError(f"cudaHostRegister of {buf.nbytes} bytes failed: {code}")
            out.append(PinnedTensors(buf, tensors, registered=pin and not driver, numa_node=preferred,  # owns the registration
                                     page_nodes=placed))
        except BaseException as e:
            out.append(e)

    worker = threading.Thread(target=run, name="pinned-host-load")
    worker.start()
    worker.join()
    if isinstance(out[0], BaseException):
        raise out[0]
    return out[0]
