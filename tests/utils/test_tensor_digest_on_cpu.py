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
import pytest
import torch

from verl.workers.rollout.vllm_rollout import bucketed_weight_transfer as bwt


@pytest.fixture(params=["blake2b", "gpu"])
def digest(request, monkeypatch):
    monkeypatch.setenv("VERL_WEIGHT_DIGEST", request.param)
    monkeypatch.setattr(bwt, "_WORDS", 64)
    return bwt.tensor_digest


def _base():
    g = torch.Generator().manual_seed(0)
    return torch.randn(37, 41, generator=g).to(torch.bfloat16)


def _flip(t, byte, bit):
    out = t.clone()
    out.view(-1).view(torch.uint8)[byte] ^= 1 << bit
    return out


class TestTensorDigest:
    def test_equal_bytes_equal_digest(self, digest):
        t = _base()
        assert digest(t) == digest(t.clone()) == digest(t.t().contiguous().t().contiguous())

    @pytest.mark.parametrize("byte", [0, 1, 1517, 37 * 41 * 2 - 2, 37 * 41 * 2 - 1], ids=lambda b: f"byte{b}")
    @pytest.mark.parametrize("bit", range(8), ids=lambda b: f"bit{b}")
    def test_any_bit_flip_changes_digest(self, digest, byte, bit):
        t = _base()
        assert digest(_flip(t, byte, bit)) != digest(t)

    @pytest.mark.parametrize(
        "change",
        [
            lambda t: t.flatten().roll(1).view_as(t),
            lambda t: t.view(41, 37),
            lambda t: t.view(torch.int16),
            lambda t: t.flatten()[:-1],
        ],
        ids=["swap-elements", "shape", "dtype", "length"],
    )
    def test_layout_changes_digest(self, digest, change):
        t = _base()
        assert digest(change(t)) != digest(t)

    def test_odd_byte_count(self, digest):
        t = torch.arange(7, dtype=torch.uint8)
        assert digest(t) != digest(_flip(t, 6, 7))

    def test_chunk_boundary_position_matters(self, digest):
        t = torch.zeros(4 * 64 * 2 + 3, dtype=torch.uint8)
        a, b = t.clone(), t.clone()
        a[2 * 64] = 1
        b[2 * 64 + 2] = 1
        assert len({digest(t), digest(a), digest(b)}) == 3


def _ramp(n):
    """Deterministic values independent of the torch version's random generators."""
    return (torch.arange(n, dtype=torch.int64) * 2654435761 % 65521 - 32760).to(torch.float32) / 4096


@pytest.mark.parametrize("words", [1 << 22, 64, 1000], ids=["default-chunk", "chunk64", "chunk1000"])
def test_gpu_digest_values_are_stable(monkeypatch, words):
    """The on-device digest values do not depend on the chunk size and do not change across implementations: every
    process of a run (trainer, receivers) and every run compared against an earlier one must agree."""
    monkeypatch.setenv("VERL_WEIGHT_DIGEST", "gpu")
    monkeypatch.delenv("VERL_WEIGHT_DIGEST_KEY", raising=False)  # golden values are for the fixed default keys
    monkeypatch.setattr(bwt, "_WORDS", words)
    cases = [
        _ramp(37 * 41).view(37, 41).to(torch.bfloat16),
        torch.arange(7, dtype=torch.uint8),
        _ramp(3001 * 257).view(3001, 257),
        _ramp(128 * 200).view(128, 200).to(torch.float8_e4m3fn),
        _ramp(9_000_001).to(torch.bfloat16),
        -torch.arange(1000, dtype=torch.int64),
    ]
    assert [bwt.tensor_digest(t) for t in cases] == [
        "6484d957276a4a890e5b8b42465a4d71",
        "281b4b64ba7f816969c512d3efa7011d",
        "90f654b1a259803f03995c610eb78671",
        "6fd6104c53a57becb41d1bb164209937",
        "59f2f9ffe54b6be6c8128793a52d04d5",
        "db0f324f5f2fd3afe6f48e9f6e19d2eb",
    ]


class TestDigestKey:
    def test_default_key_is_the_fixed_one(self, monkeypatch):
        monkeypatch.setenv("VERL_WEIGHT_DIGEST", "gpu")
        t = _ramp(37 * 41).view(37, 41).to(torch.bfloat16)
        monkeypatch.delenv("VERL_WEIGHT_DIGEST_KEY", raising=False)
        a = bwt.tensor_digest(t)
        monkeypatch.setenv("VERL_WEIGHT_DIGEST_KEY", "0")
        assert bwt.tensor_digest(t) == a == "6484d957276a4a890e5b8b42465a4d71"

    def test_key_changes_digest_and_breaks_a_fixed_key_collision(self, monkeypatch):
        """A byte difference built to collide in all four lanes under the fixed keys does not collide under another
        key."""
        monkeypatch.setenv("VERL_WEIGHT_DIGEST", "gpu")
        delta = torch.tensor([-2, -35, -59, -82, -84, -8, -11, -100, -71, -140, -48, -30, 10, 0, -106, 0],
                             dtype=torch.int16)
        bits = torch.full_like(delta, 16384)
        a, b = bits.view(torch.bfloat16), (bits + delta).view(torch.bfloat16)
        monkeypatch.setenv("VERL_WEIGHT_DIGEST_KEY", "0")
        assert bwt.tensor_digest(a) == bwt.tensor_digest(b)
        monkeypatch.setenv("VERL_WEIGHT_DIGEST_KEY", "0x5eed")
        assert bwt.tensor_digest(a) != bwt.tensor_digest(b)
        k1 = bwt.tensor_digest(a)
        monkeypatch.setenv("VERL_WEIGHT_DIGEST_KEY", "12345")
        assert bwt.tensor_digest(a) != k1

    def test_keys_are_int64_and_follow_the_device(self, monkeypatch):
        monkeypatch.setenv("VERL_WEIGHT_DIGEST_KEY", "7")
        k = bwt._keys(torch.device("cpu"))
        assert k.dtype == torch.int64 and k.shape == (3, 4, 1)
        assert all(0 <= x < 2**63 for lane in bwt._lane_keys(7) for x in lane)


def test_backends_differ_and_gpu_is_tagged(monkeypatch):
    t = _base()
    monkeypatch.setenv("VERL_WEIGHT_DIGEST", "blake2b")
    a = bwt.tensor_digest(t)
    monkeypatch.setenv("VERL_WEIGHT_DIGEST", "gpu")
    assert bwt.tensor_digest(t) != a


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_digest_matches_across_devices(monkeypatch):
    monkeypatch.setenv("VERL_WEIGHT_DIGEST", "gpu")
    t = torch.randn(3001, 257).to(torch.bfloat16)
    assert bwt.tensor_digest(t) == bwt.tensor_digest(t.cuda())


def _batch_cases():
    return {
        "bf16": _ramp(37 * 41).view(37, 41).to(torch.bfloat16),
        "odd-u8": torch.arange(7, dtype=torch.uint8),
        "fp8": _ramp(128 * 200).view(128, 200).to(torch.float8_e4m3fn),
        "chunked": _ramp(3001 * 257).view(3001, 257),
        "i64": -torch.arange(1000, dtype=torch.int64),
        "empty": torch.empty(0, 5),
    }


class TestDigestBatch:
    def test_equals_tensor_digest(self, digest):
        batch = bwt.DigestBatch()
        cases = _batch_cases()
        for n, t in cases.items():
            batch.add(n, t)
        assert batch.result() == {n: digest(t) for n, t in cases.items()}

    def test_one_host_fetch_per_result(self, monkeypatch):
        monkeypatch.setenv("VERL_WEIGHT_DIGEST", "gpu")
        fetches = []
        tolist = torch.Tensor.tolist
        monkeypatch.setattr(torch.Tensor, "tolist", lambda self: fetches.append(self.shape) or tolist(self))
        batch = bwt.DigestBatch()
        for n, t in _batch_cases().items():
            batch.add(n, t)
        assert fetches == []
        first = batch.result()
        assert fetches == [(6, 4)]
        assert batch.result() == first and len(fetches) == 1

    def test_later_add_of_a_name_wins(self, digest):
        batch = bwt.DigestBatch()
        a, b = _ramp(64), _ramp(65)
        batch.add("w", a)
        batch.add("x", a)
        assert batch.result()["w"] == digest(a)
        batch.add("w", b)
        assert batch.result() == {"w": digest(b), "x": digest(a)}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_batch_queued_on_a_side_stream_resolves_on_another(monkeypatch):
    monkeypatch.setenv("VERL_WEIGHT_DIGEST", "gpu")
    cases = {n: t.cuda() for n, t in _batch_cases().items()}
    want = {n: bwt.tensor_digest(t) for n, t in cases.items()}  # also builds the cached keys
    batch = bwt.DigestBatch()
    side, other = torch.cuda.Stream(), torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        torch.cuda._sleep(200_000_000)
        for n, t in cases.items():
            batch.add(n, t)
    synced, sync = [], torch.cuda.synchronize
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: synced.append(device) or sync(device))
    with torch.cuda.stream(other):
        assert batch.result() == want
    assert synced, "result() must wait for lanes queued on another stream"  # the race itself is timing dependent
