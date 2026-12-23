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
"""DigestBatch.add_many: one fused launch for the tensors of a bucket gives exactly the per-tensor digests, and a
single flipped byte anywhere in the bucket changes the digest of exactly the tensor that holds it."""

import pytest
import torch

from verl.workers.rollout.vllm_rollout import bucketed_weight_transfer as bwt

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

BLOCK_BYTES = 2 * bwt._TRITON_BLOCK


def _bucket():
    """A uint8 buffer and named views of it like a received bucket: mixed dtypes, odd and empty sizes, tensors that
    straddle and end on block edges, and uint8 views at odd offsets."""
    g = torch.Generator().manual_seed(7)
    specs = [
        ("bf16", torch.bfloat16, (37, 41)),
        ("u8-odd", torch.uint8, (7,)),
        ("empty", torch.bfloat16, (0,)),
        ("u8-one", torch.uint8, (1,)),
        ("f32", torch.float32, (301, 257)),
        ("fp8", torch.float8_e4m3fn, (128, 200)),
        ("u8-edge", torch.uint8, (3 * BLOCK_BYTES + 1,)),
        ("u8-exact", torch.uint8, (2 * BLOCK_BYTES,)),
        ("i64", torch.int64, (1000,)),
        ("bf16-big", torch.bfloat16, (3_000_001,)),
        ("u8-tail", torch.uint8, (5,)),
    ]
    layout, off = [], 3  # the first tensor does not start at the storage's first byte
    for name, dtype, shape in specs:
        es = torch.empty(0, dtype=dtype).element_size()
        off = -(-off // es) * es
        n = es * int(torch.Size(shape).numel())
        layout.append((name, dtype, shape, off, n))
        off += n
    buf = torch.randint(0, 256, (off + 11,), dtype=torch.uint8, generator=g).cuda()
    return buf, layout


def _views(buf, layout):
    return [(n, buf[o : o + k].view(dtype=d).view(s)) for n, d, s, o, k in layout]


def _per_tensor(items):
    b = bwt.DigestBatch()
    for n, t in items:
        b.add(n, t)
    return b.result()


def _fused(items, monkeypatch):
    """add_many with the per-tensor kernel disabled, so the result can only come from the fused path."""
    with monkeypatch.context() as m:
        m.setattr(bwt, "_triton_lanes", lambda b: (_ for _ in ()).throw(AssertionError("per-tensor path used")))
        b = bwt.DigestBatch()
        b.add_many(items)
        return b.result()


@pytest.fixture
def gpu_digest(monkeypatch):
    monkeypatch.setenv("VERL_WEIGHT_DIGEST", "gpu")
    monkeypatch.delenv("VERL_WEIGHT_DIGEST_IMPL", raising=False)
    monkeypatch.delenv("VERL_WEIGHT_DIGEST_FUSED", raising=False)


@pytest.mark.parametrize("key", ["0", "0x5eed", "12345"], ids=["fixed", "key-5eed", "key-12345"])
def test_fused_equals_per_tensor_and_torch_reference(gpu_digest, monkeypatch, key):
    monkeypatch.setenv("VERL_WEIGHT_DIGEST_KEY", key)
    buf, layout = _bucket()
    items = _views(buf, layout)
    fused = _fused(items, monkeypatch)
    assert fused == _per_tensor(items)
    for n, t in items:
        prefix, lanes = bwt._device_lanes_torch(t)
        assert fused[n] == bwt._gpu_format(prefix, lanes.tolist()), n


def _flip_positions(layout):
    """(tensor, byte offset in the buffer) for the first and last byte of every non-empty tensor, and bytes on
    both sides of each block edge inside the larger tensors."""
    out = []
    for n, _, _, o, k in layout:
        if k == 0:
            continue
        out += [(n, o), (n, o + k - 1)]
        for e in range(BLOCK_BYTES, k, BLOCK_BYTES):
            out += [(n, o + e - 1), (n, o + e)]
    return out


def test_single_flipped_byte_is_caught_in_exactly_its_tensor(gpu_digest, monkeypatch):
    """The mutant check: for each position, flip one bit of one byte of the bucket; the fused digest of the tensor
    holding that byte must change and every other tensor's must not."""
    monkeypatch.setenv("VERL_WEIGHT_DIGEST_KEY", "0x5eed")
    buf, layout = _bucket()
    clean = _fused(_views(buf, layout), monkeypatch)
    positions = _flip_positions(layout)
    assert len(positions) > 40
    for bit, (name, pos) in enumerate(positions):
        bad = buf.clone()
        bad[pos] ^= 1 << (bit % 8)
        got = _fused(_views(bad, layout), monkeypatch)
        changed = {n for n in clean if got[n] != clean[n]}
        assert changed == {name}, (name, pos, changed)


def test_flip_in_gap_between_tensors_changes_nothing(gpu_digest, monkeypatch):
    """Bytes outside every view (alignment padding, the buffer's tail) are not read: the fused kernel addresses
    each tensor by its own offset and size, not the whole buffer."""
    buf, layout = _bucket()
    clean = _fused(_views(buf, layout), monkeypatch)
    gap = torch.ones(buf.numel(), dtype=torch.bool, device=buf.device)
    for _, _, _, o, k in layout:
        gap[o : o + k] = False
    assert int(gap.sum()) > 0
    bad = buf.clone()
    bad[gap] ^= 0xFF
    assert _fused(_views(bad, layout), monkeypatch) == clean


@pytest.mark.parametrize(
    "case",
    ["separate-storages", "non-contiguous", "fused-off", "impl-torch", "duplicate-name"],
)
def test_fallback_gives_per_tensor_digests(gpu_digest, monkeypatch, case):
    buf, layout = _bucket()
    items = _views(buf, layout)
    if case == "separate-storages":
        items = [(n, t.clone()) for n, t in items]
    elif case == "non-contiguous":
        items = items + [("f32-t", items[4][1].t())]
    elif case == "fused-off":
        monkeypatch.setenv("VERL_WEIGHT_DIGEST_FUSED", "0")
    elif case == "impl-torch":
        monkeypatch.setenv("VERL_WEIGHT_DIGEST_IMPL", "torch")
    elif case == "duplicate-name":
        items = items + [(items[0][0], items[1][1])]
    want = _per_tensor(items)
    b = bwt.DigestBatch()
    b.add_many(items)
    assert b.result() == want


def test_blake2b_backend_unchanged(monkeypatch):
    monkeypatch.delenv("VERL_WEIGHT_DIGEST", raising=False)
    buf, layout = _bucket()
    items = _views(buf, layout)
    b = bwt.DigestBatch()
    b.add_many(items)
    assert b.result() == {n: bwt.tensor_digest(t) for n, t in items}


def test_fused_beyond_2gib_offsets(gpu_digest, monkeypatch):
    """A view starting past byte 2^31 of the storage (int64 offsets in the block table)."""
    monkeypatch.setenv("VERL_WEIGHT_DIGEST_KEY", "0x5eed")
    buf = torch.randint(0, 256, ((1 << 31) + 4 * BLOCK_BYTES,), dtype=torch.uint8, device="cuda")
    items = [("lo", buf[:1001]), ("hi", buf[(1 << 31) + 1 : (1 << 31) + 3 * BLOCK_BYTES + 2].view(dtype=torch.uint8))]
    assert _fused(items, monkeypatch) == _per_tensor(items)


def test_fused_launch_time_report(gpu_digest, monkeypatch, capsys):
    """Prints add+result time per bucket of 512 MiB in 1500 tensors, per-tensor vs fused (not asserted)."""
    import time

    sizes = [(512 << 20) // 1500 // 2 * 2] * 1500
    buf = torch.randint(0, 256, (sum(sizes),), dtype=torch.uint8, device="cuda")
    offs = [0]
    for s in sizes[:-1]:
        offs.append(offs[-1] + s)
    pairs = enumerate(zip(offs, sizes, strict=True))
    items = [(f"w{i}", buf[o : o + s].view(dtype=torch.bfloat16)) for i, (o, s) in pairs]

    def run(fused):
        b = bwt.DigestBatch()
        if fused:
            b.add_many(items)
        else:
            for n, t in items:
                b.add(n, t)
        return b.result()

    out = {}
    for fused in (False, True):
        run(fused)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            r = run(fused)
        out[fused] = ((time.perf_counter() - t0) / 5 * 1e3, r)
    assert out[True][1] == out[False][1]
    with capsys.disabled():
        print(f"\nDIGEST_BUCKET_MS per_tensor={out[False][0]:.2f} fused={out[True][0]:.2f}")
