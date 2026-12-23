# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM LoopLM text config read from a HF checkpoint directory."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from .layout import Layout, Slot, index_pattern, resolve_layout, slot_table


@dataclass(frozen=True)
class GlmLoopConfig:
    hf_path: str
    text: SimpleNamespace = field(repr=False)
    layout: Layout
    pattern: str
    slots: tuple[Slot, ...]

    @property
    def hidden_size(self) -> int:
        return self.text.hidden_size

    @property
    def rms_norm_eps(self) -> float:
        return self.text.rms_norm_eps

    @property
    def window(self) -> int:
        return self.text.loop_swa_window

    @property
    def index_topk(self) -> int:
        return self.text.index_topk

    def is_moe(self, physical: int) -> bool:
        return physical >= self.text.first_k_dense_replace

    def has_indexer(self, physical: int) -> bool:
        return self.text.indexer_types[physical] == "full"

    @classmethod
    def from_hf(cls, hf_path: str) -> "GlmLoopConfig":
        raw = json.loads((Path(hf_path) / "config.json").read_text())
        text = raw.get("text_config", raw)
        ns = SimpleNamespace(**text)
        kinds = getattr(ns, "mlp_layer_types", None)
        if kinds is not None:  # as vLLM's GlmLoopConfig: dense layers must be a prefix
            k = next((i for i, t in enumerate(kinds) if t == "sparse"), len(kinds))
            if kinds != ["dense"] * k + ["sparse"] * (len(kinds) - k):
                raise NotImplementedError("mlp_layer_types must be dense layers followed by sparse layers")
            if getattr(ns, "first_k_dense_replace", k) != k:
                raise ValueError("first_k_dense_replace disagrees with mlp_layer_types")
            ns.first_k_dense_replace = k
        if getattr(ns, "loop_swa_sink", 0):
            raise NotImplementedError("loop_swa_sink is not supported (vLLM rejects it too)")
        layout = resolve_layout(ns)
        pattern = index_pattern(ns.indexer_types, layout)
        return cls(hf_path, ns, layout, pattern, tuple(slot_table(pattern, layout)))
