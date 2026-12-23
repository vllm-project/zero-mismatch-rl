# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""The trainer loads and post-processes its vLLM modules under the model dtype, as vLLM's own loader does: MegaMoE
replaces fused weights with dtype-less empty tensors, whose dtype enters the load-proof digest."""

import contextlib
import sys
import types
from types import SimpleNamespace

import torch

LAYER = "model.language_model.layers.0.w.weight"


@contextlib.contextmanager
def _default_dtype(dtype):
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def test_load_and_post_load_run_under_the_model_dtype(monkeypatch):
    from megatron.lite.model.glm_loop.vllm.primitive import weights as W

    class Model(torch.nn.Module):
        def __init__(self, cfg, vllm_config):
            super().__init__()
            self.layers = torch.nn.ModuleList()
            self.loop_damp_gates = []
            self.norm = torch.nn.LayerNorm(2, bias=False)
            self.embed_tokens = torch.nn.Parameter(torch.zeros(2, 2))
            self.lm_head = torch.nn.Parameter(torch.zeros(2, 2))

    seen = {}

    def load(model, stream):
        seen["load"] = ([n for n, _ in stream], torch.empty(0).dtype)
        return set()

    def post(model, model_config, device):
        seen["post"] = torch.empty(0).dtype

    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__path__ = []
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)

    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.model_loader", "vllm.models",
                 "vllm.models.deepseek_v32", "vllm.models.deepseek_v32.nvidia", "vllm.models.glm_loop",
                 "vllm.models.glm_loop.common", "vllm.utils"):
        module(name)
    module("vllm.config", set_current_vllm_config=lambda c: contextlib.nullcontext())
    module("vllm.utils.torch_utils", set_default_torch_dtype=_default_dtype)
    module("vllm.model_executor.model_loader.utils", process_weights_after_loading=post)
    module("vllm.model_executor.model_loader.reload", record_metadata_for_reloading=lambda m: None)
    module("vllm.models.deepseek_v32.nvidia.model", DeepseekV32Model=SimpleNamespace(load_weights=load))
    module("vllm.models.glm_loop.common.mxfp8", remap_mxfp8_scales=lambda stream, quant: stream)
    top = [(W._LM_PREFIX + "embed_tokens.weight", torch.ones(2, 2)), (W._LM_PREFIX + "norm.weight", torch.ones(2)),
           ("lm_head.weight", torch.ones(2, 2))]
    monkeypatch.setattr(W, "Weights", Model)
    monkeypatch.setattr(W, "_checkpoint_tensors", lambda path, owned: iter([(LAYER, torch.ones(1)), *top]))
    cfg = SimpleNamespace(hf_path="", layout=SimpleNamespace(physical_layers=1))
    vllm_config = SimpleNamespace(quant_config=None, model_config=SimpleNamespace(dtype=torch.bfloat16))

    before = torch.get_default_dtype()
    W.load_weights(cfg, vllm_config)
    assert seen == {"load": (["layers.0.w.weight"], torch.bfloat16), "post": torch.bfloat16}
    assert torch.get_default_dtype() == before
