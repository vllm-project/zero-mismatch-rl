"""CPU unit tests for standalone Pure-PyTorch Full-40-Layer GRPO Trainer & canonical ops."""

from __future__ import annotations

import ast
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

import dsv41_xarch_ops as xo
from dsv41_xarch_model import (
    LORA_RANK,
    LORA_SCALE,
    LORA_TARGETS,
    XArchLayer,
    XArchPackedBF16Linear,
    XArchQuantLinear,
)
from dsv41_950_trainer import (
    DSV41Full40LayerGRPOTrainer,
    _CanonicalHeadLogprobAutograd,
    _engram_forward_diff,
    _sync_live_lora_to_layer,
)


def _u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _make_fake_fp8_linear(out_d: int, in_d: int, keep_raw: bool = True) -> XArchQuantLinear:
    assert out_d % 32 == 0 and in_d % 32 == 0
    raw = torch.randint(0, 256, (out_d, in_d), dtype=torch.uint8)
    # Mask out FP8 E4M3fn NaN encodings (0x7F and 0xFF)
    w_u8 = torch.where((raw & 0x7F) == 0x7F, torch.zeros_like(raw), raw)
    s_u8 = torch.full((out_d // 32, in_d // 32), 124, dtype=torch.uint8)  # 2^-3 scale -> well-behaved activations
    return XArchQuantLinear(w_u8, s_u8, block_size=32, keep_raw=keep_raw)


def _make_mini_layer(
    lid: int,
    compress_ratio: int,
    has_engram: bool,
    dim: int = 32,
    hc_mult: int = 2,
    n_heads: int = 2,
    head_dim: int = 32,
    rope_head_dim: int = 16,
    q_lora_rank: int = 32,
    o_groups: int = 2,
    o_lora_rank: int = 16,
    n_experts: int = 4,
    topk: int = 2,
    moe_inter: int = 32,
) -> XArchLayer:
    cfg = {
        "text_config": {
            "hidden_size": dim,
            "moe_intermediate_size": moe_inter,
            "num_attention_heads": n_heads,
            "head_dim": head_dim,
            "qk_rope_head_dim": rope_head_dim,
            "q_lora_rank": q_lora_rank,
            "o_lora_rank": o_lora_rank,
            "o_groups": o_groups,
            "sliding_window": 4,
            "rms_norm_eps": 1e-20,
            "hc_mult": hc_mult,
            "hc_sinkhorn_iters": 2,
            "hc_eps": 1e-6,
            "n_routed_experts": n_experts,
            "num_experts_per_tok": topk,
            "routed_scaling_factor": 1.0,
            "swiglu_limit": 7.0,
            "compress_ratios": [0, 2, 1],
            "kv_source_layer_ids": [1, 2],
            "index_source_layer_ids": [1, 2],
            "candidate_source_layer_id": -1,
            "index_n_heads": 2,
            "index_head_dim": 32,
            "index_topk": 4,
            "candidate_topk_blocks": 2,
            "candidate_block_size": 2,
            "engram_layer_ids": [1],
            "rope_theta": 10000.0,
            "compress_rope_theta": 10000.0,
            "rope_scaling": {
                "original_max_position_embeddings": 4096,
                "factor": 1.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
            },
        }
    }
    layer = XArchLayer(lid, cfg, torch.device("cpu"))
    assert layer.compress_ratio == compress_ratio
    assert layer.has_engram == has_engram

    layer.w["attn_norm"] = torch.ones((dim,), dtype=torch.bfloat16)
    layer.w["ffn_norm"] = torch.ones((dim,), dtype=torch.bfloat16)
    layer.w["attn.q_norm"] = torch.ones((q_lora_rank,), dtype=torch.bfloat16)
    layer.w["attn.kv_norm"] = torch.ones((head_dim,), dtype=torch.bfloat16)
    layer.w["attn.attn_sink"] = torch.zeros((n_heads,), dtype=torch.float32)

    layer.w["attn.wq_a"] = _make_fake_fp8_linear(q_lora_rank, dim)
    layer.w["attn.wq_b"] = _make_fake_fp8_linear(n_heads * head_dim, q_lora_rank)
    layer.w["attn.wkv"] = _make_fake_fp8_linear(head_dim, dim)
    wo_a_in = (n_heads * head_dim) // o_groups
    wo_a_ql = _make_fake_fp8_linear(o_groups * o_lora_rank, wo_a_in)
    layer.w["attn.wo_a"] = wo_a_ql
    wo_a_bf16 = xo.dequant_fp8_e4m3_ue8m0_to_bf16(wo_a_ql.w_u8, wo_a_ql.s_u8, 32).view(o_groups, o_lora_rank, -1)
    layer.wo_a_packed_groups = [xo.ozaki_pack_weight_chunked(wo_a_bf16[g], max_n_chunk=64) for g in range(o_groups)]
    layer.w["attn.wo_b"] = _make_fake_fp8_linear(dim, o_groups * o_lora_rank)

    if compress_ratio > 0:
        layer.w["comp.norm"] = torch.ones((head_dim,), dtype=torch.bfloat16)
        layer.w["comp.wkv_p"] = XArchPackedBF16Linear((torch.randn((head_dim, dim)) * 0.05).to(torch.bfloat16))
        if compress_ratio == 2:
            layer.w["comp.wgate_p"] = XArchPackedBF16Linear((torch.randn((1, dim)) * 0.05).to(torch.bfloat16))
        layer.w["idx.wk_p"] = XArchPackedBF16Linear((torch.randn((32, head_dim)) * 0.05).to(torch.bfloat16))
        layer.w["idx.k_norm"] = torch.ones((32,), dtype=torch.bfloat16)
        layer.w["idx.wq_b"] = _make_fake_fp8_linear(2 * 32, q_lora_rank, keep_raw=False)
        layer.w["idx.weights_proj_p"] = XArchPackedBF16Linear((torch.randn((2, dim)) * 0.05).to(torch.bfloat16))

    if has_engram:
        layer.w["engram.wkv"] = _make_fake_fp8_linear((hc_mult + 1) * dim, 64, keep_raw=False)
        layer.w["engram.q_weight"] = torch.ones((hc_mult, dim), dtype=torch.bfloat16)
        layer.w["engram.k_weight"] = torch.ones((hc_mult, dim), dtype=torch.bfloat16)

    gate_w = (torch.randn((n_experts, dim)) * 0.05).to(torch.bfloat16)
    layer.w["ffn.gate.weight"] = gate_w
    layer.w["ffn.gate_p"] = XArchPackedBF16Linear(gate_w, keep_weight=True)
    layer.w["ffn.gate.bias"] = torch.zeros((n_experts,), dtype=torch.float32)

    layer.w["ffn.shared.w1"] = _make_fake_fp8_linear(moe_inter, dim)
    layer.w["ffn.shared.w3"] = _make_fake_fp8_linear(moe_inter, dim)
    layer.w["ffn.shared.w2"] = _make_fake_fp8_linear(dim, moe_inter)

    layer.exp_w1_u8 = torch.randint(0, 255, (n_experts, moe_inter, dim // 2), dtype=torch.uint8)
    layer.exp_w1_s = torch.full((n_experts, moe_inter, dim // 32), 124, dtype=torch.uint8)
    layer.exp_w3_u8 = torch.randint(0, 255, (n_experts, moe_inter, dim // 2), dtype=torch.uint8)
    layer.exp_w3_s = torch.full((n_experts, moe_inter, dim // 32), 124, dtype=torch.uint8)
    layer.exp_w2_u8 = torch.randint(0, 255, (n_experts, dim, moe_inter // 2), dtype=torch.uint8)
    layer.exp_w2_s = torch.full((n_experts, dim, moe_inter // 32), 124, dtype=torch.uint8)

    hc_out = 2 * hc_mult + hc_mult * hc_mult
    for kind in ("attn", "ffn"):
        layer.w[f"hc_{kind}_fn"] = torch.randn((hc_out, hc_mult * dim), dtype=torch.float32) * 0.02
        layer.w[f"hc_{kind}_scale"] = torch.ones((3,), dtype=torch.float32) * 0.1
        layer.w[f"hc_{kind}_base"] = torch.zeros((hc_out,), dtype=torch.float32)

    return layer


class TestPurePyTorchFullLayerTrainer(unittest.TestCase):
    def test_pytorch_daemon_has_zero_vllm_imports(self) -> None:
        daemon_path = Path(__file__).resolve().parent / "dsv41_950_pytorch_trainer_daemon.py"
        tree = ast.parse(daemon_path.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("vllm", imported)
        self.assertNotIn("vllm_ascend", imported)

    def test_canonical_head_logprob_exact_forward_and_backward(self) -> None:
        torch.manual_seed(7)
        t_len, hc_mult, dim, vocab = 6, 4, 64, 96
        h = torch.randn((1, t_len, hc_mult, dim), dtype=torch.bfloat16, requires_grad=True)
        pre_mix = torch.softmax(torch.randn((1, t_len, hc_mult), dtype=torch.float32), dim=-1)
        pre_mix.requires_grad_(True)
        final_norm_w = torch.ones((dim,), dtype=torch.bfloat16)
        head_w = (torch.randn((vocab, dim), dtype=torch.float32) * 0.05).to(torch.bfloat16)
        head_packed = xo.ozaki_pack_weight_chunked(head_w, max_n_chunk=32)

        model_stub = SimpleNamespace(
            final_norm_weight=final_norm_w,
            norm_eps=1e-20,
            head_weight=head_w,
            head_packed=head_packed,
        )
        gen_pos = torch.tensor([1, 2, 4, 5], dtype=torch.int64)
        targets = torch.tensor([3, 17, 42, 88], dtype=torch.int64)

        with torch.no_grad():
            hf_ref = XArchLayer._hc_pre(h, pre_mix)
            hn_ref = xo.rmsnorm_xarch(hf_ref, final_norm_w, 1e-20)
            logits_ref = xo.ozaki_matmul_packed(hn_ref[0].index_select(0, gen_pos), head_packed, out_dtype=torch.float32)
            lps_ref = xo.log_softmax_xarch(logits_ref).gather(1, targets.unsqueeze(-1)).squeeze(-1)

        chosen_lp = _CanonicalHeadLogprobAutograd.apply(h, pre_mix, model_stub, gen_pos, targets)
        for a, b in zip(chosen_lp.detach().tolist(), lps_ref.tolist()):
            self.assertEqual(_u32(a), _u32(b))

        weights = torch.tensor([1.0, -0.5, 0.75, -1.25], dtype=torch.float32)
        loss = -(chosen_lp * weights).sum()
        loss.backward()
        gh_custom = h.grad.detach().float().clone()
        gpm_custom = pre_mix.grad.detach().float().clone()

        h2 = h.detach().clone().requires_grad_(True)
        pm2 = pre_mix.detach().clone().requires_grad_(True)
        h_final_2 = (pm2.unsqueeze(-1) * h2.float()).sum(dim=2).to(torch.bfloat16)
        xf = h_final_2.float()
        h_norm_2 = (final_norm_w.float() * xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-20)).to(
            torch.bfloat16
        )
        logits_2 = F.linear(h_norm_2[0].index_select(0, gen_pos), head_w).float()
        chosen_2 = F.log_softmax(logits_2, dim=-1).gather(1, targets.unsqueeze(-1)).squeeze(-1)
        (-(chosen_2 * weights).sum()).backward()

        cos_h = F.cosine_similarity(gh_custom.flatten(), h2.grad.float().flatten(), dim=0).item()
        cos_pm = F.cosine_similarity(gpm_custom.flatten(), pm2.grad.float().flatten(), dim=0).item()
        self.assertGreater(cos_h, 0.999)
        self.assertGreater(cos_pm, 0.999)
        self.assertTrue(torch.isfinite(gh_custom).all())
        self.assertTrue(torch.isfinite(gpm_custom).all())

    def test_engram_diff_matches_canonical_and_propagates_grad(self) -> None:
        torch.manual_seed(19)
        layer = _make_mini_layer(lid=1, compress_ratio=2, has_engram=True)
        h = torch.randn((1, 5, layer.hc_mult, layer.dim), dtype=torch.bfloat16, requires_grad=True)
        eng_emb = torch.randn((1, 5, 64), dtype=torch.bfloat16)

        with torch.no_grad():
            h_ref = layer._engram_forward(h.detach(), eng_emb)
        h_diff = _engram_forward_diff(layer, h, eng_emb)
        self.assertLess((h_diff.detach().float() - h_ref.float()).abs().max().item(), 5e-2)
        h_diff.float().square().mean().backward()
        self.assertIsNotNone(h.grad)
        self.assertGreater(h.grad.abs().sum().item(), 0.0)
        self.assertTrue(torch.isfinite(h.grad).all())

    def test_multilayer_pure_pytorch_trainer_two_steps_zero_bit_diff_all_layers(self) -> None:
        """Verifies full-depth (ratio=0, ratio=2+Engram, ratio=1) 2-step GRPO with 0 bit diffs & all-layer grads."""
        torch.manual_seed(23)
        dim, hc_mult, vocab = 32, 2, 48
        layers = nn.ModuleList([
            _make_mini_layer(lid=0, compress_ratio=0, has_engram=False, dim=dim, hc_mult=hc_mult),
            _make_mini_layer(lid=1, compress_ratio=2, has_engram=True, dim=dim, hc_mult=hc_mult),
            _make_mini_layer(lid=2, compress_ratio=1, has_engram=False, dim=dim, hc_mult=hc_mult),
        ])
        embed_w = (torch.randn((vocab, dim)) * 0.1).to(torch.bfloat16)
        final_norm_w = torch.ones((dim,), dtype=torch.bfloat16)
        head_w = (torch.randn((vocab, dim)) * 0.05).to(torch.bfloat16)
        head_packed = xo.ozaki_pack_weight_chunked(head_w, max_n_chunk=32)

        class _FakeEngramHash:
            def __init__(self) -> None:
                self.cache = torch.zeros((1, 64), dtype=torch.int64)

            def __call__(self, ids: torch.Tensor, sp: int, _mask) -> torch.Tensor:
                seqlen = ids.shape[1]
                return torch.arange(seqlen, dtype=torch.int64).view(1, seqlen, 1, 1).expand(1, seqlen, 1, 2)

        class _FakeEngramTable:
            def __init__(self) -> None:
                g = torch.Generator(device="cpu").manual_seed(101)
                self.table = (torch.randn((64, 64), generator=g) * 0.1).to(torch.bfloat16)

            def lookup_bf16(self, hash_ids_cpu: torch.Tensor) -> torch.Tensor:
                return self.table[hash_ids_cpu[..., 0]]

        model = SimpleNamespace(
            n_layers=3,
            dim=dim,
            hc_mult=hc_mult,
            norm_eps=1e-20,
            devices=[torch.device("cpu")],
            layers=layers,
            embed_weight=embed_w,
            final_norm_weight=final_norm_w,
            head_weight=head_w,
            head_packed=head_packed,
            engram_layout=SimpleNamespace(layer_ids=(1,)),
            engram_hash=_FakeEngramHash(),
            engram_tables={1: _FakeEngramTable()},
        )

        # Build trainer with mini dimensions matching our 3-layer mini-model
        trainer = DSV41Full40LayerGRPOTrainer.__new__(DSV41Full40LayerGRPOTrainer)
        trainer.model = model
        trainer.clip_eps = 0.2
        trainer.grad_clip = 0.5
        trainer.train_micro_batch = 2
        trainer.lora_layers = (0, 1, 2)
        trainer.lora_params = nn.ParameterDict()
        g = torch.Generator(device="cpu").manual_seed(42)
        mini_dims = {"wq_a": (32, 32), "wkv": (32, 32), "wo_b": (32, 32), "gate": (4, 32)}
        for lid in trainer.lora_layers:
            for name in LORA_TARGETS:
                out_d, in_d = mini_dims[name]
                a = torch.empty((LORA_RANK, in_d), dtype=torch.float32)
                nn.init.kaiming_uniform_(a, a=2.236, generator=g)
                b = torch.zeros((out_d, LORA_RANK), dtype=torch.float32)
                trainer.lora_params[f"l{lid}_{name}_A"] = nn.Parameter(a)
                trainer.lora_params[f"l{lid}_{name}_B"] = nn.Parameter(b)
        trainer.optimizers = [
            (torch.device("cpu"), torch.optim.AdamW(list(trainer.lora_params.parameters()), lr=1e-2))
        ]

        def _simulate_rollout_lps(prompt_ids: list[int], gen_ids: list[int]) -> tuple[list[float], list[int]]:
            """Independent reference rollout forward (simulating GPU vLLM with active LoRA)."""
            full_ids = torch.tensor(prompt_ids + gen_ids, dtype=torch.int64)
            seqlen = len(prompt_ids) + len(gen_ids)
            all_pos = torch.arange(seqlen, dtype=torch.int64)
            spans = [(0, seqlen, 0)]
            req_shareds = [{}]
            with torch.no_grad():
                h = F.embedding(full_ids, embed_w).unsqueeze(0).unsqueeze(2).repeat(1, 1, hc_mult, 1)
                pm = torch.zeros((1, seqlen, hc_mult), dtype=torch.float32)
                pm[:, :, 0] = 1.0
                for lid, lyr in enumerate(layers):
                    eng = model.engram_tables[1].lookup_bf16(model.engram_hash(full_ids.unsqueeze(0), 0, None)[:, :, 0, :]) if lyr.has_engram else None
                    h, pm = lyr.forward_batch(h, pm, all_pos, spans, [{}], req_shareds, engram_emb_bf16=eng)
                hf = XArchLayer._hc_pre(h, pm)
                hn = xo.rmsnorm_xarch(hf, final_norm_w, 1e-20)
                p_len = len(prompt_ids)
                g_pos = torch.tensor([p_len - 1 + k for k in range(len(gen_ids))], dtype=torch.int64)
                tgt = torch.tensor(gen_ids, dtype=torch.int64)
                logits = xo.ozaki_matmul_packed(hn[0].index_select(0, g_pos), head_packed, out_dtype=torch.float32)
                lps = xo.log_softmax_xarch(logits).gather(1, tgt.unsqueeze(-1)).squeeze(-1).tolist()
            return lps, [_u32(v) for v in lps]

        with tempfile.TemporaryDirectory() as td:
            for step in (0, 1):
                # Mount current LoRA onto layers before simulating GPU rollout
                for lid in trainer.lora_layers:
                    _sync_live_lora_to_layer(layers[lid], trainer._layer_lora_tuple(lid))

                trajs = []
                for idx, (p_ids, g_ids, adv) in enumerate([
                    ([1, 2, 3, 4], [5, 6, 7, 8], 1.0),
                    ([2, 3, 4], [9, 10, 11], -1.0),
                ]):
                    lps, u32s = _simulate_rollout_lps(p_ids, g_ids)
                    trajs.append({
                        "traj_idx": idx,
                        "prompt_token_ids": p_ids,
                        "gen_token_ids": g_ids,
                        "rollout_logprobs": lps,
                        "rollout_logprobs_u32": u32s,
                        "advantage": adv,
                    })

                out_lora = Path(td) / f"lora_step_{step:03d}.safetensors"
                metrics = trainer.train_grpo_step(trajs, out_lora)
                self.assertEqual(metrics["train_vs_rollout_bit_diffs"], 0)
                self.assertEqual(metrics["train_vs_rollout_logp_max_abs_diff"], 0.0)
                self.assertEqual(metrics["train_vs_rollout_ppo_kl"], 0.0)
                self.assertEqual(metrics["train_pre_update_ratio_max_abs_err"], 0.0)
                self.assertEqual(metrics["layers_with_nonzero_grad"], 3)
                self.assertEqual(metrics["layers_with_nonzero_lora_b"], 3)
                self.assertGreater(metrics["grad_norm"], 0.0)
                self.assertGreater(metrics["lora_B_l2_norm"], 0.0)


if __name__ == "__main__":
    unittest.main()
