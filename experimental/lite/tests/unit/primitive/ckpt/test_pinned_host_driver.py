"""``load_pinned`` where the process may not set a memory policy: the buffer comes from the CUDA driver."""
import gc

import pytest
import torch
from megatron.lite.primitive.ckpt import pinned_host as P
from safetensors.torch import save_file

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("policy", [False, True], ids=["no-policy", "policy"])
def test_bytes_pinning_and_release(tmp_path, monkeypatch, policy):
    monkeypatch.setattr(P, "gpu_numa_node", lambda i: 0)
    monkeypatch.setattr(P, "mbind_preferred", lambda *a: policy)
    monkeypatch.setattr(P, "move_to_node", lambda *a: policy)
    freed, free = [], P._host_free
    monkeypatch.setattr(P, "_host_free", lambda ptr: (freed.append(ptr), free(ptr)))
    want = {"a": torch.randn(1000, 7), "b": torch.arange(5, dtype=torch.uint8), "c": torch.randn(3, 3).bfloat16()}
    path = str(tmp_path / "x.safetensors")
    save_file(want, path)
    got = P.load_pinned({path: list(want)}, device_index=torch.cuda.device_count() - 1)
    assert got.buffer.is_pinned()
    assert all(torch.equal(got.tensors[k], v) and torch.equal(got.tensors[k].cuda().cpu(), v) for k, v in want.items())
    ptr, view = got.buffer.data_ptr(), got.tensors["a"]
    del got
    gc.collect()
    assert freed == [] and torch.equal(view, want["a"])  # a view keeps the memory
    del view
    gc.collect()
    assert freed == ([] if policy else [ptr])
