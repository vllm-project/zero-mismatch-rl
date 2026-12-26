"""Real vLLM & vLLM-Ascend Plugin for Packed FP4/FP8 Canonical XArch DeepSeek-V4.1-Flash-1017.

Registers `XArchDeepseekV41ForCausalLM` into `vllm.model_executor.models.registry.ModelRegistry`
under architecture name `"DeepseekV41ForCausalLM"` and patches `Sampler.compute_logprobs` to use
0-SFU `dsv41_xarch_ops.log_softmax_xarch`.

Works identically on:
  - NVIDIA GPU (vLLM 0.31.0, `4x NVIDIA GPUs`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`)
  - Huawei Ascend 950DT (vLLM 0.30.0 + vllm-ascend 0.30.1, `8x 950DT`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`)
"""

from __future__ import annotations

import os
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

import dsv41_xarch_ops as xo
from dsv41_xarch_model import XArchDeepSeekV41Model


_PLUGIN_CONFIG: dict[str, Any] = {
    "backend": "cuda",
    "num_devices": 4,
}
_ACTIVE_VLLM_MODEL: Any = None


def get_active_vllm_model():
    assert _ACTIVE_VLLM_MODEL is not None, "XArchDeepseekV41ForCausalLM not instantiated yet"
    return _ACTIVE_VLLM_MODEL


def get_active_xarch_model() -> XArchDeepSeekV41Model:
    return get_active_vllm_model().xarch_model


def _make_dummy_attention(vllm_config: Any, prefix: str) -> nn.Module:
    """Create a tiny 1-head Attention layer so vLLM/vLLM-Ascend KV-cache & attn_metadata init cleanly."""
    from vllm.model_executor.layers.attention import Attention
    return Attention(
        num_heads=1,
        head_size=128,
        scale=128.0 ** -0.5,
        num_kv_heads=1,
        cache_config=vllm_config.cache_config,
        quant_config=None,
        prefix=f"{prefix}.layers.0.xarch_dummy_attn" if prefix else "layers.0.xarch_dummy_attn",
    )


class XArchDeepseekV41ForCausalLM(nn.Module):
    """Real vLLM / vLLM-Ascend model wrapper around 40-layer XArchDeepSeekV41Model."""

    def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
        super().__init__()
        global _ACTIVE_VLLM_MODEL
        self.vllm_config = vllm_config
        self.config = vllm_config.model_config.hf_config
        self.hidden_size = 5120
        self.vocab_size = 129280

        # Tiny dummy Attention layer registers into static_forward_context so vLLM V1/Ascend
        # builds standard KV block tables & attn_metadata (query_start_loc, seq_lens, block_table).
        self.dummy_attn = _make_dummy_attention(vllm_config, prefix)

        backend = _PLUGIN_CONFIG["backend"]
        num_devices = int(_PLUGIN_CONFIG["num_devices"])
        if backend == "npu":
            import torch_npu  # noqa: F401
            devices = [torch.device(f"npu:{i}") for i in range(num_devices)]
        else:
            devices = [torch.device(f"cuda:{i}") for i in range(num_devices)]

        ckpt_dir = vllm_config.model_config.model
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, trust_remote_code=True)
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            with torch.device("cpu"):
                self.xarch_model = XArchDeepSeekV41Model(
                    ckpt_dir, devices, tokenizer, keep_raw_for_training=False
                )
        finally:
            torch.set_default_dtype(prev_dtype)

        # Dummy tiny parameter on device 0 so any vLLM device-inspection helper succeeds cleanly.
        self._anchor = nn.Parameter(torch.zeros(1, dtype=torch.bfloat16, device=devices[0]), requires_grad=False)

        # Per-request isolated KV / Engram states keyed by vLLM's first physical block ID.
        self._req_states: dict[int, dict[str, Any]] = {}
        self._dump_before_layer: int | None = None
        self._dumped_states: dict[tuple[int, ...], dict[str, Any]] = {}
        _ACTIVE_VLLM_MODEL = self

    def enable_layer_dump(self, layer_id: int | None) -> None:
        self._dump_before_layer = layer_id
        self._dumped_states.clear()

    def pop_dumped_states(self) -> dict[tuple[int, ...], dict[str, Any]]:
        out = dict(self._dumped_states)
        self._dumped_states.clear()
        return out

    def clear_req_states(self) -> None:
        self._req_states.clear()

    def reload_lora(self, lora_path: str | None) -> str:
        self._req_states.clear()
        return self.xarch_model.load_lora_safetensors(lora_path)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        dev0 = self.xarch_model.devices[0]
        return F.embedding(input_ids.to(dev0), self.xarch_model.embed_weight).to(input_ids.device)

    @staticmethod
    def _extract_attn_meta(fc: Any, layer_name: str) -> Any:
        am = getattr(fc, "attn_metadata", None)
        if am is None:
            return None
        if isinstance(am, dict):
            if layer_name in am:
                return am[layer_name]
            return next(iter(am.values())) if am else None
        return am

    @staticmethod
    def _parse_req_spans(
        attn_meta: Any,
        positions: torch.Tensor,
        num_tokens: int,
    ) -> list[tuple[int, int, int]]:
        """Return list of (q_start, q_end, req_key) for every real request in this step."""
        qsl = getattr(attn_meta, "query_start_loc", None)
        if qsl is None:
            qsl = getattr(attn_meta, "cu_seqlens_q", None)
        seq_lens = getattr(attn_meta, "seq_lens", None)
        if seq_lens is None:
            seq_lens = getattr(attn_meta, "seq_lens_cpu", None)
        bt = getattr(attn_meta, "block_table", None)
        if bt is None:
            bt = getattr(attn_meta, "block_tables", None)

        if qsl is not None and seq_lens is not None:
            q_list = qsl.tolist() if hasattr(qsl, "tolist") else list(qsl)
            s_list = seq_lens.tolist() if hasattr(seq_lens, "tolist") else list(seq_lens)
            n_reqs = min(len(s_list), len(q_list) - 1)
            spans = []
            for r in range(n_reqs):
                qs = int(q_list[r])
                qe = int(q_list[r + 1])
                if qe <= qs or qs >= num_tokens:
                    continue
                qe = min(qe, num_tokens)
                if bt is not None and r < bt.shape[0] and bt.shape[1] > 0:
                    rk = int(bt[r, 0].item())
                else:
                    rk = r
                spans.append((qs, qe, rk))
            if spans:
                return spans

        # Fallback: single sequence span
        return [(0, num_tokens, 0)]

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        from vllm.forward_context import get_forward_context

        num_tokens = int(input_ids.shape[0])
        out_dev = input_ids.device
        fc = get_forward_context()
        attn_meta = self._extract_attn_meta(fc, self.dummy_attn.layer_name)

        # Dummy profile_run / warmup pass (before KV cache allocation or with empty metadata)
        raw_kv = getattr(self.dummy_attn, "kv_cache", None)
        kv_uninit = (
            raw_kv is None
            or (isinstance(raw_kv, torch.Tensor) and raw_kv.numel() == 0)
            or (
                isinstance(raw_kv, (list, tuple))
                and (len(raw_kv) == 0 or (isinstance(raw_kv[0], torch.Tensor) and raw_kv[0].numel() == 0))
            )
        )
        if attn_meta is None or kv_uninit:
            return torch.zeros((num_tokens, self.hidden_size), dtype=torch.bfloat16, device=out_dev)

        spans = self._parse_req_spans(attn_meta, positions, num_tokens)
        out_hidden = torch.zeros((num_tokens, self.hidden_size), dtype=torch.bfloat16, device=out_dev)
        if not spans:
            return out_hidden

        req_ids_list: list[torch.Tensor] = []
        start_pos_list: list[int] = []
        states_list: list[dict[str, Any]] = []
        valid_spans: list[tuple[int, int, int]] = []
        any_prefill = False

        for qs, qe, req_key in spans:
            req_ids = input_ids[qs:qe]
            start_pos = int(positions[qs].item())
            if start_pos == 0:
                state = self.xarch_model.new_request_state()
                self._req_states[req_key] = state
                any_prefill = True
            else:
                state = self._req_states.get(req_key)
                if state is None:
                    raise RuntimeError(
                        f"Missing XArch request state for req_key={req_key} at start_pos={start_pos}. "
                        "Ensure enable_prefix_caching=False."
                    )
            req_ids_list.append(req_ids)
            start_pos_list.append(start_pos)
            states_list.append(state)
            valid_spans.append((qs, qe, req_key))

        dump_l = self._dump_before_layer if (self._dump_before_layer is not None and any_prefill) else None
        h_batch, info = self.xarch_model.forward_hidden_batch(
            req_ids_list,
            start_pos_list,
            states_list,
            return_layer_hashes=False,
            dump_before_layer=dump_l,
        )
        h_batch_dev = h_batch.contiguous().to(out_dev)

        off = 0
        dumped_list = info.get("dumped_per_req", [])
        for r, (qs, qe, _rk) in enumerate(valid_spans):
            ql = qe - qs
            out_hidden[qs:qe] = h_batch_dev[off : off + ql]
            off += ql
            if dump_l is not None and start_pos_list[r] == 0 and r < len(dumped_list):
                key_toks = tuple(int(x) for x in req_ids_list[r].detach().cpu().tolist())
                self._dumped_states[key_toks] = dumped_list[r]

        return out_hidden

    @torch.inference_mode()
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out_dev = hidden_states.device
        logits = self.xarch_model.compute_logits(hidden_states)
        return logits.contiguous().to(out_dev)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # All 44 Packed FP4/FP8 safetensors shards were already loaded directly in XArchDeepSeekV41Model.__init__.
        return set()


def install_vllm_xarch_dsv41_plugin(backend: str, num_devices: int) -> None:
    """Register XArchDeepseekV41ForCausalLM and patch vLLM/vLLM-Ascend V1 & V2 logprobs."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    # Ascend A5 requires V2 ModelRunner for DeepSeek V4.1; GPU works cleanly with V1 or V2
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1" if backend == "npu" else "0"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")

    _PLUGIN_CONFIG["backend"] = backend
    _PLUGIN_CONFIG["num_devices"] = int(num_devices)

    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.v1.sample.sampler import Sampler

    orig_register = ModelRegistry.register_model
    orig_register("DeepseekV41ForCausalLM", XArchDeepseekV41ForCausalLM)

    def _pinned_register(model_arch: str, model_cls: Any) -> None:
        if model_arch == "DeepseekV41ForCausalLM":
            return  # Keep XArchDeepseekV41ForCausalLM pinned against vllm_ascend lazy register_model()
        return orig_register(model_arch, model_cls)

    ModelRegistry.register_model = _pinned_register  # type: ignore[method-assign]

    @staticmethod
    def _xarch_compute_logprobs(logits: torch.Tensor) -> torch.Tensor:
        return xo.log_softmax_xarch(logits.to(torch.float32))

    Sampler.compute_logprobs = _xarch_compute_logprobs

    def _xarch_compute_token_logprobs(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        lp = xo.log_softmax_xarch(logits.to(torch.float32))
        return torch.gather(lp, dim=-1, index=token_ids.to(torch.int64))

    patched = ["Sampler.compute_logprobs"]
    try:
        from vllm.v1.worker.gpu.sample import logprob as v2_lp
        v2_lp.compute_token_logprobs = _xarch_compute_token_logprobs
        patched.append("vllm.v2.logprob.compute_token_logprobs")
    except Exception as e:
        print(f"[vLLM-XArch-DSV41] Note: vllm v2 logprob patch skipped ({e})", flush=True)

    if backend == "npu":
        try:
            from vllm_ascend.worker.v2.sample import logprob as a5_lp
            a5_lp.compute_token_logprobs = _xarch_compute_token_logprobs
            patched.append("vllm_ascend.v2.logprob.compute_token_logprobs")
        except Exception as e:
            print(f"[vLLM-XArch-DSV41] Note: vllm_ascend v2 logprob patch skipped ({e})", flush=True)

    print(
        f"[vLLM-XArch-DSV41] Installed plugin: backend={backend}, num_devices={num_devices}, "
        f"ModelRegistry['DeepseekV41ForCausalLM']=XArchDeepseekV41ForCausalLM, patched={patched}",
        flush=True,
    )
