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
"""The weight-derived tensors a model holds outside its parameters and buffers (plain attributes, tensors inside
held objects, dicts, lists) must keep their addresses through a weight update: captured CUDA graphs read them."""

from types import SimpleNamespace

import pytest
import torch


class _HeadWeights:  # like GLM Loop's head_mma.HeadWeights: a plain object with packed copies of a weight
    def __init__(self, w):
        self.uk = w[:2].clone()
        self.uv = w[2:].clone()
        self.uk_scale = torch.ones(3)
        self.heads = 2


def _model():
    model = torch.nn.Module()
    model.kv_b_proj = torch.nn.Linear(4, 4)
    model.kv_b_proj.__dict__["_glm_loop_fp8_heads"] = _HeadWeights(model.kv_b_proj.weight.detach())
    model.cache = {"prepared": torch.zeros(5), "flag": False}
    model.kernels = (SimpleNamespace(weight=torch.zeros(6)), None)
    model.W_UK_T = torch.zeros(2, 3)
    model.register_buffer("buf", torch.zeros(2))
    return model


def _heads(model):
    return model.kv_b_proj.__dict__["_glm_loop_fp8_heads"]


FAULTS = {
    # post-load processing rebuilds the cached object: every packed copy gets new storage
    "heads-rebuilt": lambda m: m.kv_b_proj.__dict__.update(_glm_loop_fp8_heads=_HeadWeights(m.kv_b_proj.weight)),
    "heads-popped": lambda m: m.kv_b_proj.__dict__.pop("_glm_loop_fp8_heads"),
    "scale-rebound": lambda m: setattr(_heads(m), "uk_scale", torch.ones(3)),
    "scale-restrided": lambda m: setattr(_heads(m), "uv", _heads(m).uv.t()),
    "dict-value": lambda m: m.cache.update(prepared=torch.zeros(5)),
    "kernel-weight": lambda m: setattr(m.kernels[0], "weight", torch.zeros(6)),
    "plain-attr": lambda m: setattr(m, "W_UK_T", torch.zeros(2, 3)),
}


@pytest.mark.parametrize("fault", list(FAULTS))
def test_moved_derived_tensor_raises(fault):
    from verl.workers.rollout.vllm_rollout.utils import check_derived_addresses, derived_addresses

    model = _model()
    before = derived_addresses(model)
    FAULTS[fault](model)
    with pytest.raises(RuntimeError, match="weight-derived tensors changed address"):
        check_derived_addresses(model, before)


def test_in_place_refresh_passes_and_new_tensors_are_allowed():
    from verl.workers.rollout.vllm_rollout.utils import check_derived_addresses, derived_addresses

    model = _model()
    before = derived_addresses(model)
    assert {
        "kv_b_proj._glm_loop_fp8_heads.uk",
        "kv_b_proj._glm_loop_fp8_heads.uv",
        "kv_b_proj._glm_loop_fp8_heads.uk_scale",
        "cache.prepared",
        "kernels.0.weight",
        "W_UK_T",
    } <= set(before)
    assert not any(n.endswith(("weight", "bias", "buf")) and "kernels" not in n for n in before), (
        "parameters and buffers belong to tensor_addresses"
    )
    with torch.no_grad():
        heads = _heads(model)
        heads.uk.copy_(torch.ones_like(heads.uk))  # the in-place refresh a reload must do
        heads.uv.add_(1)
        model.cache["prepared"].fill_(3)
        model.kv_b_proj.weight.copy_(torch.ones(4, 4))
    model.cache["new"] = torch.zeros(1)  # built on first use after the update: allowed
    assert check_derived_addresses(model, before) == len(before) + 1


def test_other_device_type_and_cycles_are_skipped():
    from verl.workers.rollout.vllm_rollout.utils import derived_addresses

    model = _model()
    loop = SimpleNamespace()
    loop.me = loop  # a reference cycle
    loop.t = torch.zeros(1)
    model.loop = loop
    model.meta = torch.empty(3, device="meta")  # not the model's device type
    names = set(derived_addresses(model))
    assert "loop.t" in names and not any(n.startswith("meta") for n in names)
