# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""LoRA masters on the frozen FP8 linears, full-weight mode (design §1.7).

The base holds the merged, requantized weight ``P(payload)``, so the forward is the base alone (the rollout's
bytes); the backward is the STE of the merge: ``dx = dy DQ(W)``, ``dA = s (dy B)^T x``, ``dB = s dy^T (x A^T)``,
FP32 masters, no low-rank dx term. The target set is the design's full set: q_a, kv_a, q_b, kv_b, o_proj, the dense
and shared-expert MLPs, and the routed experts in the shared-outer layout (gate A, up A and down B per layer shared by
the experts; gate B, up B and down A per expert, held by the expert's EP owner). ``kv_b`` is read only through
``W_UK_T`` / ``W_UV`` (absorbed MLA), so its gradient is the two bmm weight gradients folded back into the
``kv_b`` layout (``_KvbSTE``). ``alpha / r`` must be a power of two (exact BF16 scaling).
"""
from __future__ import annotations

import math
import zlib

import torch
import torch.nn as nn


def lora_targets(text, layout, full: bool = False) -> list[tuple[int, str, int, int]]:
    """(physical layer, module path, in_features, out_features) per adapted linear. ``full``: the full-weight set
    (adds q_a, kv_a, kv_b; the routed experts are ``LoraAdapter.experts``)."""
    heads = text.num_attention_heads
    qk = text.qk_nope_head_dim + text.qk_rope_head_dim
    out = []
    for p in range(layout.physical_layers):
        if full:
            out.append((p, "self_attn.q_a_proj", text.hidden_size, text.q_lora_rank))
            out.append((p, "self_attn.kv_a_proj_with_mqa", text.hidden_size,
                        text.kv_lora_rank + text.qk_rope_head_dim))
            out.append((p, "self_attn.kv_b_proj", text.kv_lora_rank,
                        heads * (text.qk_nope_head_dim + text.v_head_dim)))
        out.append((p, "self_attn.q_b_proj", text.q_lora_rank, heads * qk))
        out.append((p, "self_attn.o_proj", heads * text.v_head_dim, text.hidden_size))
        if p < text.first_k_dense_replace:
            mlp, inter = "mlp", text.intermediate_size
        else:
            mlp, inter = "mlp.shared_experts", text.moe_intermediate_size * text.n_shared_experts
        out.append((p, f"{mlp}.gate_proj", text.hidden_size, inter))
        out.append((p, f"{mlp}.up_proj", text.hidden_size, inter))
        out.append((p, f"{mlp}.down_proj", inter, text.hidden_size))
    return out


class LoraAdapter(nn.Module):
    """FP32 LoRA masters, keyed ``"<physical>.<path>"`` (PEFT A: [r, in], B: [out, r])."""

    def __init__(self, text, layout, rank: int, alpha: int | None = None, merged: bool = False,
                 ep_rank: int = 0, ep_size: int = 1):
        super().__init__()
        self.rank = rank
        self.merged = merged
        self.alpha = rank if alpha is None else alpha
        # vLLM merges alpha / r into the BF16 lora_b at load (``lora_b *= scaling``); a power of two
        # keeps that product exact, so the trainer can use bf16(B) * scale and stay bitwise equal.
        self.scale = self.alpha / rank
        if self.scale <= 0 or 2 ** round(math.log2(self.scale)) != self.scale:
            raise ValueError("lora_alpha / r must be a power of two")
        self.layout = layout
        self.targets = {f"{p}.{path}": (fin, fout) for p, path, fin, fout in lora_targets(text, layout, merged)}
        self.params = nn.ParameterDict()
        for name, (fin, fout) in self.targets.items():
            key = name.replace(".", "|")
            self.params[key + "|A"] = nn.Parameter(torch.zeros(rank, fin, device="cuda"))
            self.params[key + "|B"] = nn.Parameter(torch.zeros(fout, rank, device="cuda"))
        # Routed experts (full-weight mode), shared-outer: per MoE layer, outer gate/up A [r, H] and down B [H, r]
        # replicated; inner gate/up B [E_local, I, r] and down A [E_local, r, I] for this EP rank's experts.
        self.experts: list[int] = []
        self.inner: set[str] = set()
        self.expert_first, self.n_local = 0, 0
        if merged:
            per = text.n_routed_experts // ep_size
            self.expert_first, self.n_local = ep_rank * per, per
            hid, inter = text.hidden_size, text.moe_intermediate_size
            for p in range(layout.physical_layers):
                if p < text.first_k_dense_replace:
                    continue
                self.experts.append(p)
                key = f"{p}|mlp|experts|"
                shapes = {"gate_proj|A": (rank, hid), "gate_proj|B": (per, inter, rank),
                          "up_proj|A": (rank, hid), "up_proj|B": (per, inter, rank),
                          "down_proj|A": (per, rank, inter), "down_proj|B": (hid, rank)}
                for k, shape in shapes.items():
                    self.params[key + k] = nn.Parameter(torch.zeros(shape, device="cuda"))
                self.inner |= {key + "gate_proj|B", key + "up_proj|B", key + "down_proj|A"}

    def weight(self, name: str, ab: str) -> nn.Parameter:
        return self.params[name.replace(".", "|") + "|" + ab]

    def factors(self, key: str):
        """``(A, B)`` of the HF tensor key ``"<physical>.<path>"`` (one expert's slice for a routed expert), or None."""
        if key in self.targets:
            return self.weight(key, "A"), self.weight(key, "B")
        parts = key.split(".")
        if len(parts) == 5 and parts[1:3] == ["mlp", "experts"] and int(parts[0]) in self.experts:
            e = int(parts[3]) - self.expert_first
            if not 0 <= e < self.n_local:
                return None
            a, b = self.weight(f"{parts[0]}.mlp.experts.{parts[4]}", "A"), self.weight(f"{parts[0]}.mlp.experts.{parts[4]}", "B")
            return (a[e], b) if parts[4] == "down_proj" else (a, b[e])
        return None

    def expert_masters(self, physical: int) -> tuple:
        """(gate A, gate B, up A, up B, down A, down B) of a MoE layer, or () if its experts are not adapted."""
        if physical not in self.experts:
            return ()
        return tuple(self.weight(f"{physical}.mlp.experts.{proj}", ab)
                     for proj in ("gate_proj", "up_proj", "down_proj") for ab in "AB")

    def inner_parameters(self) -> list[nn.Parameter]:
        """Per-expert factors: owned by one EP rank, never all-reduced (design §1.7)."""
        return [p for k, p in self.params.items() if k in self.inner]

    def named_lora(self):
        for key, p in self.params.items():
            name, ab = key.rsplit("|", 1)
            yield name.replace("|", "."), ab, p

    # -- PEFT files (keys in vLLM slot numbering, as the rollout loads them) -------------
    def _slot(self, physical: int) -> int:
        lo = self.layout
        return physical if physical < lo.first_loop_end else physical + lo.coda_shift

    def peft_key(self, name: str, ab: str) -> str:
        physical, path = name.split(".", 1)
        return f"base_model.model.model.language_model.layers.{self._slot(int(physical))}.{path}.lora_{ab}.weight"

    @torch.no_grad()
    def load_peft(self, path: str) -> None:
        import json
        import os

        from safetensors.torch import load_file

        cfg = json.load(open(os.path.join(path, "adapter_config.json")))
        if cfg["r"] != self.rank or cfg["lora_alpha"] != self.alpha:
            raise ValueError("adapter r / lora_alpha differ from the trainer's")
        tensors = load_file(os.path.join(path, "adapter_model.safetensors"))
        used = set()
        for name, ab, p in self.named_lora():
            key = self.peft_key(name, ab)
            p.copy_(tensors[key].float())
            used.add(key)
        extra = set(tensors) - used
        if extra:
            raise ValueError(f"adapter has tensors with no trainer target: {sorted(extra)[:4]}")

    @torch.no_grad()
    def init_peft(self, seed: int) -> None:
        """PEFT's default LoRA init: A ~ kaiming_uniform(a=sqrt(5)) = U(-1/sqrt(in), 1/sqrt(in)), B = 0."""
        g = torch.Generator().manual_seed(seed)
        for name, ab, p in self.named_lora():
            if ab == "B":
                p.zero_()
            elif name.replace(".", "|") + "|" + ab in self.inner:
                # per-expert inner A: one generator per (seed, name, global expert), so the init does not depend on EP
                bound = p.shape[-1] ** -0.5
                for i in range(p.shape[0]):
                    ge = torch.Generator().manual_seed(zlib.crc32(f"{seed}|{name}|{self.expert_first + i}".encode()))
                    p[i].copy_((torch.rand(p.shape[1:], generator=ge, dtype=torch.float32) * 2 - 1) * bound)
            else:
                bound = p.shape[1] ** -0.5
                p.copy_((torch.rand(p.shape, generator=g, dtype=torch.float32) * 2 - 1) * bound)

    def peft_config(self) -> dict:
        return dict(peft_type="LORA", task_type="CAUSAL_LM", r=self.rank, lora_alpha=self.alpha,
                    lora_dropout=0.0, bias="none", use_rslora=False, use_dora=False,
                    target_modules=["q_b_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    @torch.no_grad()
    def peft_tensors(self):
        """``(PEFT key, bf16(master))``: the bytes the rollout must hold."""
        for n, ab, p in self.named_lora():
            yield self.peft_key(n, ab), p.to(torch.bfloat16).contiguous()

    @torch.no_grad()
    def export_peft(self, path: str) -> None:
        """BF16 bytes the rollout must hold (write node-local, then copy)."""
        import json
        import os

        from safetensors.torch import save_file

        os.makedirs(path, exist_ok=True)
        save_file(dict(self.peft_tensors()), os.path.join(path, "adapter_model.safetensors"))
        json.dump(self.peft_config(), open(os.path.join(path, "adapter_config.json"), "w"), indent=1)


def dequantized_weight(base: nn.Module) -> torch.Tensor:
    """``W_deq`` [out, in] BF16 of a frozen MXFP8 vLLM linear, layout-free and exact.

    A shared expert fused into MegaMoE decodes the kernel's own weights (``moe.module.bind_fused_shared``).
    Otherwise the base forward on the identity: each one-hot row quantizes exactly (group scale
    2^-8, code 256) and every output is a single FP8 x UE8M0 product, which BF16
    holds exactly. Cached on the module (frozen weights) unless MLITE_GLM_DEQ_CACHE=0."""
    import os

    cache = os.environ.get("MLITE_GLM_DEQ_CACHE", "1") == "1"
    cached = getattr(base, "_glm_loop_wdeq", None)
    if cached is not None:
        return cached
    decode = getattr(base, "_glm_loop_fused_decode", None)
    if decode is not None:
        w = decode()
        if cache:
            base._glm_loop_wdeq = w
        return w
    from .dense import pin_vllm_stream

    pin_vllm_stream()  # may run on the autograd thread
    fin = base.input_size
    with torch.no_grad():
        eye = torch.eye(fin, dtype=torch.bfloat16, device="cuda")
        w_t = base(eye)[0]
        w = w_t.t().contiguous()
        del eye, w_t
    if cache:
        base._glm_loop_wdeq = w
    return w


class _LinearFn(torch.autograd.Function):
    """Frozen FP8 base (vLLM module forward); merge STE into the LoRA masters in backward."""

    @staticmethod
    def forward(ctx, x, wrapper, *masters):
        base = wrapper.base
        if hasattr(base, "_glm_loop_fused_decode"):  # MegaMoE computed the layer's output; this value feeds backward
            y = torch.mm(x, dequantized_weight(base).t())
        else:
            y = base(x)[0]
        if masters:
            ctx.slices = [m.shape[0] for m in masters[1::2]]
            ctx.save_for_backward(x, *masters)
        else:
            ctx.slices = []
            ctx.save_for_backward(x)
        ctx.wrapper = wrapper
        ctx.n = len(masters) // 2
        return y

    @staticmethod
    def backward(ctx, dy):
        saved = ctx.saved_tensors
        x = saved[0]
        w = dequantized_weight(ctx.wrapper.base)
        flat_dy = dy.reshape(-1, dy.shape[-1])
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(flat_dy.to(torch.bfloat16), w).float()
        grads = []
        if ctx.n:
            s = ctx.wrapper.adapter.scale
            xf = x.reshape(-1, x.shape[-1]).float()
            off = 0
            for i, rows in enumerate(ctx.slices):
                a, b = saved[1 + 2 * i], saved[2 + 2 * i]
                g = flat_dy[:, off : off + rows].float()
                off += rows
                grads += [s * ((g @ b).t() @ xf), s * (g.t() @ (xf @ a.t()))]
        if dx is not None:
            dx = dx.to(x.dtype).reshape(x.shape)
        return (dx, None, *grads)


class _KvbSTE(torch.autograd.Function):
    """``W_UK_T`` [H, nope, c] or ``W_UV`` [H, c, v], as derived from the served ``kv_b``, passed through unchanged;
    the backward folds the bmm weight gradient into the ``kv_b`` layout [H * (nope + v), c] (rows of head h: nope
    K rows, then v V rows) and applies the merge STE: ``dA = s B^T dW``, ``dB = s dW A^T``. The K and V calls of a
    slot, and every slot sharing the physical layer, add into the same masters."""

    @staticmethod
    def forward(ctx, w, a, b, part, adapter, nope):
        ctx.save_for_backward(a, b)
        ctx.part, ctx.adapter, ctx.nope = part, adapter, nope
        return w.view_as(w)

    @staticmethod
    def backward(ctx, dw):
        a, b = ctx.saved_tensors
        heads, c = dw.shape[0], a.shape[1]
        d = torch.zeros(heads, b.shape[0] // heads, c, dtype=b.dtype, device=dw.device)
        if ctx.part == "uk":
            d[:, : ctx.nope] = dw
        else:
            d[:, ctx.nope :] = dw.transpose(1, 2)
        d = d.view(b.shape[0], c)
        s = ctx.adapter.scale
        return None, s * (b.t() @ d), s * (d @ a.t()), None, None, None


def kv_b_weights(attn):
    """``(W_UK_T, W_UV)`` of an attention module; differentiable in the ``kv_b`` masters when ``kv_b`` is adapted."""
    lora = getattr(attn, "kv_b_lora", None)
    if lora is None:
        return attn.W_UK_T, attn.W_UV
    adapter, name = lora
    a, b = adapter.weight(name, "A"), adapter.weight(name, "B")
    nope = attn.qk_nope_head_dim
    return (_KvbSTE.apply(attn.W_UK_T, a, b, "uk", adapter, nope),
            _KvbSTE.apply(attn.W_UV, a, b, "uv", adapter, nope))


class LinearWithLoRA(nn.Module):
    """Drop-in for a frozen vLLM FP8 linear: ``forward(x) -> (y, None)``, differentiable."""

    def __init__(self, base: nn.Module, adapter: LoraAdapter | None, names: list[str] | None):
        super().__init__()
        self.base = base
        self._adapter = [adapter]
        self.names = names or []

    @property
    def adapter(self):
        return self._adapter[0]

    @property
    def weight(self):
        return self.base.weight

    @property
    def input_size(self):
        return self.base.input_size

    def masters(self):
        if self.adapter is None or not self.names:
            return ()
        out = []
        for n in self.names:
            out += [self.adapter.weight(n, "A"), self.adapter.weight(n, "B")]
        return tuple(out)

    def forward(self, x):
        return _LinearFn.apply(x, self, *self.masters()), None
