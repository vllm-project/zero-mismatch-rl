# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import ctypes
import os
import platform

import pytest
import torch

from megatron.lite.primitive.ckpt import pinned_host as ph


def _files(tmp_path):
    from safetensors.torch import save_file

    a = {
        "bf16": torch.arange(37 * 41, dtype=torch.float32).view(37, 41).to(torch.bfloat16),
        "fp8": (torch.arange(129, dtype=torch.float32) / 7).to(torch.float8_e4m3fn),
        "odd": torch.arange(7, dtype=torch.uint8),
        "scalar": torch.tensor(3.5, dtype=torch.float64),
    }
    b = {
        "flags": torch.tensor([True, False, True]),
        "empty": torch.empty(0, 5, dtype=torch.int32),
        "i64": -torch.arange(9, dtype=torch.int64).view(3, 3),
        "skipped": torch.ones(4),
    }
    save_file(a, tmp_path / "a.safetensors")
    save_file(b, tmp_path / "b.safetensors")
    files = {str(tmp_path / "a.safetensors"): ["fp8", "bf16", "odd", "scalar"],
             str(tmp_path / "b.safetensors"): ["empty", "i64", "flags"]}
    return files, {**a, **b}


def _bytes(t):
    return t.reshape(-1).view(torch.uint8)


class TestLoadPinned:
    def test_one_aligned_buffer_with_the_file_bytes(self, tmp_path):
        files, want = _files(tmp_path)
        got = ph.load_pinned(files, pin=False).tensors
        assert sorted(got) == sorted(n for names in files.values() for n in names)
        for n, t in got.items():
            assert t.dtype == want[n].dtype and t.shape == want[n].shape
            assert torch.equal(_bytes(t), _bytes(want[n]))
        assert len({t.untyped_storage().data_ptr() for t in got.values()}) == 1
        sizes = [t.nbytes for names in files.values() for t in (got[n] for n in names)]
        assert got["fp8"].untyped_storage().nbytes() == sum(-(-s // 64) * 64 for s in sizes)
        assert all(t.storage_offset() * t.element_size() % 64 == 0 for t in got.values())

    def test_unloaded_entry_of_a_dtype_torch_lacks(self, tmp_path):
        import json
        import struct

        header = {"a": {"dtype": "F8_E4M3FNUZ", "shape": [4], "data_offsets": [0, 4]},
                  "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}
        raw = json.dumps(header).encode()
        path = tmp_path / "x.safetensors"
        path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(range(12)))
        got = ph.load_pinned({str(path): ["b"]}, pin=False).tensors
        assert torch.equal(_bytes(got["b"]), torch.arange(4, 12, dtype=torch.uint8))

    def test_truncated_file_raises(self, tmp_path):
        files, _ = _files(tmp_path)
        path = str(tmp_path / "b.safetensors")
        with open(path, "r+b") as f:
            f.truncate(os.path.getsize(path) - 16)
        with pytest.raises(ValueError, match="data section"):
            ph.load_pinned(files, pin=False)

    @pytest.mark.parametrize(
        "offsets,error",
        [([[0, 8], [0, 8]], "invalid data offsets"), ([[0, 8], [8, 12]], "invalid data offsets"),
         ([[0, 8], [8, 16]], None), ([[0, 8], [16, 24]], "invalid data offsets")],
        ids=["overlap", "short", "valid", "gap"],
    )
    def test_header_is_validated(self, tmp_path, offsets, error):
        import json
        import struct

        header = {n: {"dtype": "F32", "shape": [2], "data_offsets": o} for n, o in zip("ab", offsets, strict=True)}
        raw = json.dumps(header).encode()
        path = tmp_path / "x.safetensors"
        path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(range(max(o[1] for o in offsets))))
        if error is None:
            got = ph.load_pinned({str(path): ["a", "b"]}, pin=False).tensors
            assert torch.equal(_bytes(got["b"]), torch.arange(8, 16, dtype=torch.uint8))
        else:
            with pytest.raises(ValueError, match=error):
                ph.load_pinned({str(path): ["a", "b"]}, pin=False)

    @pytest.mark.parametrize(
        "other",
        [{"dtype": "X9", "shape": [4]}, {"dtype": "F32", "shape": [-2, -1]}, {"dtype": "F32", "shape": [0.5]}],
        ids=["unknown-dtype", "negative-dims", "float-dim"],
    )
    def test_unloaded_entries_are_validated_too(self, tmp_path, other):
        import json
        import struct

        header = {"a": {**other, "data_offsets": [0, 4]}, "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}
        raw = json.dumps(header).encode()
        path = tmp_path / "x.safetensors"
        path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(12))
        with pytest.raises(ValueError, match="unsupported dtype or shape"):
            ph.load_pinned({str(path): ["b"]}, pin=False)

    @pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="needs Linux CPU affinity")
    def test_reads_on_a_thread_bound_to_the_gpu_socket(self, tmp_path, monkeypatch):
        files, _ = _files(tmp_path)
        mine = os.sched_getaffinity(0)
        local = {min(mine)}
        seen = []
        fill = ph._fill
        monkeypatch.setattr(ph, "gpu_local_cpus", lambda index: local if index == 3 else None)
        monkeypatch.setattr(ph, "_fill", lambda buf, items: seen.append(os.sched_getaffinity(0)) or fill(buf, items))
        ph.load_pinned(files, device_index=3, pin=False)
        assert seen == [local] and os.sched_getaffinity(0) == mine

    @pytest.mark.skipif(platform.machine() not in ("aarch64", "x86_64") or not hasattr(os, "sched_setaffinity"),
                        reason="needs Linux NUMA syscalls")
    def test_buffer_prefers_the_gpu_node(self, tmp_path, monkeypatch):
        files, want = _files(tmp_path)
        monkeypatch.setattr(ph, "gpu_numa_node", lambda index: 0 if index == 3 else None, raising=False)
        loaded = ph.load_pinned(files, device_index=3, pin=False)
        mode, mask = ctypes.c_int(-1), (ctypes.c_ulong * 16)()
        get_mempolicy = {"aarch64": 236, "x86_64": 239}[platform.machine()]
        libc = ctypes.CDLL(None, use_errno=True)
        buf = loaded.tensors["bf16"].untyped_storage()
        for addr in [t.data_ptr() for t in loaded.tensors.values() if t.numel()] + [buf.data_ptr() + buf.nbytes() - 1]:
            rc = libc.syscall(ctypes.c_long(get_mempolicy), ctypes.byref(mode), mask, ctypes.c_ulong(16 * 64 + 1),
                              ctypes.c_void_p(addr), ctypes.c_ulong(2))  # MPOL_F_ADDR
            assert rc == 0 and (mode.value, mask[0]) == (1, 1)  # MPOL_PREFERRED, node 0
        assert set(loaded.page_nodes) == {0}  # where the sampled pages landed
        assert torch.equal(_bytes(loaded.tensors["bf16"]), _bytes(want["bf16"]))

    @pytest.mark.skipif(not os.path.exists("/proc/self/maps"), reason="needs /proc")
    def test_buffer_is_private_memory(self, tmp_path):
        files, _ = _files(tmp_path)
        loaded = ph.load_pinned(files, pin=False)  # keeps the mapping alive while /proc/self/maps is read
        ptr = loaded.tensors["bf16"].untyped_storage().data_ptr()
        for line in open("/proc/self/maps"):
            lo, hi = (int(x, 16) for x in line.split()[0].split("-"))
            if lo <= ptr < hi:
                assert line.split()[1][3] == "p"  # not MAP_SHARED (shmem): page cache accounting, shared on fork
                break
        else:
            raise AssertionError("buffer mapping not found")

    @pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="needs posix_fadvise")
    def test_drops_the_page_cache_of_each_file_it_read(self, tmp_path, monkeypatch):
        files, want = _files(tmp_path)
        advised = []
        advise = os.posix_fadvise

        def record(fd, offset, length, advice):
            advised.append((os.path.realpath(f"/proc/self/fd/{fd}"), offset, length, advice))
            return advise(fd, offset, length, advice)

        monkeypatch.setattr(os, "posix_fadvise", record)
        monkeypatch.setattr(ph, "DROP_EVERY", 16, raising=False)  # windows smaller than the tensors
        ph.load_pinned(files, pin=False)
        assert {a[3] for a in advised} == {os.POSIX_FADV_DONTNEED}
        for p, names in files.items():
            mine = [a[1:3] for a in advised if a[0] == os.path.realpath(p)]
            assert mine[0] == mine[-1] == (0, 0)  # whole file before and after
            items, _ = ph._layout({p: names})
            assert mine[1:-1] == [(src + o, min(16, nbytes - o))  # then exactly the ranges it read, 16 at a time
                                  for _, _, src, nbytes, _, _, _ in items for o in range(0, nbytes, 16)]

    @pytest.mark.skipif(platform.machine() not in ("aarch64", "x86_64") or not hasattr(os, "sched_setaffinity"),
                        reason="needs Linux NUMA syscalls")
    def test_move_to_node_keeps_bytes_and_restores_the_preferred_policy(self):
        import mmap

        m = mmap.mmap(-1, 4 * mmap.PAGESIZE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        buf = torch.frombuffer(m, dtype=torch.uint8)
        buf.copy_(torch.arange(buf.numel()) % 251)
        assert ph.move_to_node(buf.data_ptr(), buf.nbytes, 0)
        assert torch.equal(buf, torch.arange(buf.numel()) % 251)
        assert set(ph.page_nodes(buf.data_ptr(), buf.nbytes)) == {0}
        mode, mask = ctypes.c_int(-1), (ctypes.c_ulong * 16)()
        libc = ctypes.CDLL(None, use_errno=True)
        get_mempolicy = {"aarch64": 236, "x86_64": 239}[platform.machine()]
        assert libc.syscall(ctypes.c_long(get_mempolicy), ctypes.byref(mode), mask, ctypes.c_ulong(16 * 64 + 1),
                            ctypes.c_void_p(buf.data_ptr()), ctypes.c_ulong(2)) == 0
        assert (mode.value, mask[0]) == (1, 1)  # MPOL_PREFERRED again, node 0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_pinned_and_copied_to_the_gpu(self, tmp_path):
        files, want = _files(tmp_path)
        loaded = ph.load_pinned(files)
        for n, t in loaded.tensors.items():
            assert t.is_pinned()
            assert torch.equal(_bytes(t.cuda(non_blocking=True).cpu()), _bytes(want[n]))


@pytest.mark.parametrize(
    "text,cpus",
    [("0-3\n", {0, 1, 2, 3}), ("0-1,8,10-11", {0, 1, 8, 10, 11}), ("72-143", set(range(72, 144))), ("", set())],
    ids=["range", "mixed", "second-socket", "empty"],
)
def test_parse_cpulist(text, cpus):
    assert ph.parse_cpulist(text) == cpus
