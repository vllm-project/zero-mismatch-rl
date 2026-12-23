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
"""The fused Triton digest kernel gives exactly the lanes of the torch reference (the golden values of
test_tensor_digest_on_cpu.py are the torch reference's)."""

import time

import pytest
import torch

from verl.workers.rollout.vllm_rollout import bucketed_weight_transfer as bwt

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _ramp(n):
    return (torch.arange(n, dtype=torch.int64) * 2654435761 % 65521 - 32760).to(torch.float32) / 4096


def _cases():
    g = torch.Generator().manual_seed(1)
    return {
        "bf16-37x41": _ramp(37 * 41).view(37, 41).to(torch.bfloat16),
        "u8-odd-7": torch.arange(7, dtype=torch.uint8),
        "u8-one": torch.tensor([255], dtype=torch.uint8),
        "empty": torch.empty(0, dtype=torch.bfloat16),
        "f32-3001x257": _ramp(3001 * 257).view(3001, 257),
        "fp8": _ramp(128 * 200).view(128, 200).to(torch.float8_e4m3fn),
        "bf16-9M": _ramp(9_000_001).to(torch.bfloat16),
        "i64-neg": -torch.arange(1000, dtype=torch.int64),
        "u8-block-edge": torch.randint(0, 256, (2 * 4096 * 3 + 1,), dtype=torch.uint8, generator=g),
        "all-ones": torch.full((1 << 20,), 255, dtype=torch.uint8),
        "f32-noncontig": torch.randn(64, 96, generator=g).t(),
    }


@pytest.mark.parametrize("key", ["0", "0x5eed", "12345"], ids=["fixed", "key-5eed", "key-12345"])
@pytest.mark.parametrize("name", list(_cases()))
def test_triton_lanes_equal_torch_reference(monkeypatch, key, name):
    monkeypatch.setenv("VERL_WEIGHT_DIGEST_KEY", key)
    t = _cases()[name].cuda()
    p_ref, ref = bwt._device_lanes_torch(t)
    p_new, new = bwt._device_lanes(t)
    assert p_new == p_ref
    assert new.tolist() == ref.tolist()


@pytest.mark.parametrize("impl", ["triton", "torch"])
def test_gpu_golden_values_on_cuda(monkeypatch, impl):
    """The golden values of the CPU test file, on CUDA tensors through either implementation."""
    monkeypatch.setenv("VERL_WEIGHT_DIGEST", "gpu")
    monkeypatch.setenv("VERL_WEIGHT_DIGEST_IMPL", impl)
    monkeypatch.delenv("VERL_WEIGHT_DIGEST_KEY", raising=False)
    cases = [
        _ramp(37 * 41).view(37, 41).to(torch.bfloat16),
        torch.arange(7, dtype=torch.uint8),
        _ramp(3001 * 257).view(3001, 257),
        _ramp(128 * 200).view(128, 200).to(torch.float8_e4m3fn),
        _ramp(9_000_001).to(torch.bfloat16),
        -torch.arange(1000, dtype=torch.int64),
    ]
    assert [bwt.tensor_digest(t.cuda()) for t in cases] == [
        "6484d957276a4a890e5b8b42465a4d71",
        "281b4b64ba7f816969c512d3efa7011d",
        "90f654b1a259803f03995c610eb78671",
        "6fd6104c53a57becb41d1bb164209937",
        "59f2f9ffe54b6be6c8128793a52d04d5",
        "db0f324f5f2fd3afe6f48e9f6e19d2eb",
    ]


@pytest.mark.parametrize("byte", [0, 1, 8191, 8192, 8193, 3 * 8192 - 1], ids=lambda b: f"byte{b}")
def test_triton_bit_flip_at_block_edges_changes_digest(monkeypatch, byte):
    monkeypatch.setenv("VERL_WEIGHT_DIGEST", "gpu")
    t = torch.zeros(3 * 8192, dtype=torch.uint8, device="cuda")
    flipped = t.clone()
    flipped[byte] ^= 1
    assert bwt.tensor_digest(flipped) != bwt.tensor_digest(t)


def test_triton_lanes_beyond_2gib_and_on_a_second_device(monkeypatch):
    """Byte offsets past 2^31 (int64 addressing) and a tensor on a non-default device give the reference lanes."""
    monkeypatch.setenv("VERL_WEIGHT_DIGEST_KEY", "0x5eed")
    t = torch.randint(0, 256, ((1 << 31) + 3,), dtype=torch.uint8, device="cuda")
    t[-1] = 7
    assert bwt._device_lanes(t)[1].tolist() == bwt._device_lanes_torch(t)[1].tolist()
    del t
    if torch.cuda.device_count() > 1:
        u = torch.randint(0, 256, (5_000_001,), dtype=torch.uint8, device="cuda:1")
        assert bwt._device_lanes(u)[1].tolist() == bwt._device_lanes_torch(u)[1].tolist()


def test_triton_throughput_report(monkeypatch, capsys):
    """Prints the kernel's rate on 4 GiB (not asserted: a measurement for the sync budget)."""
    monkeypatch.setenv("VERL_WEIGHT_DIGEST", "gpu")
    t = torch.randint(0, 256, (4 << 30,), dtype=torch.uint8, device="cuda")
    bwt._device_lanes(t)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(3):
        bwt._device_lanes(t)
    torch.cuda.synchronize()
    rate = 3 * t.numel() / (time.perf_counter() - t0) / 1e9
    with capsys.disabled():
        print(f"\nDIGEST_TRITON_GBPS {rate:.1f}")
