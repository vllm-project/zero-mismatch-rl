"""Verify full 40-layer Packed FP4/FP8 XArch DeepSeek-V4.1-Flash-1017:
  1. Fidelity vs Native GPU vLLM (exact GSM8K greedy decode & logp0)
  2. Prefill == Decode (0 bit diff on logits and logprobs)
  3. Cross-Arch GPU (4x NVIDIA GPUs) == Ascend 950DT (8x 950DT) (40/40 layer hashes + logits + logprobs SHA-256)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import dsv41_xarch_ops as xo
from dsv41_xarch_model import XArchDeepSeekV41Model


def _sha_f32(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().to(torch.float32).view(torch.uint8).numpy().tobytes()).hexdigest()


def _u32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().contiguous().to(torch.float32).view(torch.uint32).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--oracle-json", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--backend", choices=["cuda", "npu"], required=True)
    ap.add_argument("--num-devices", type=int, required=True)
    ap.add_argument("--gen-steps", type=int, default=8)
    args = ap.parse_args()

    if args.backend == "npu":
        import torch_npu
        devices = [torch.device(f"npu:{i}") for i in range(args.num_devices)]
        torch.npu.set_device(devices[0])
    else:
        devices = [torch.device(f"cuda:{i}") for i in range(args.num_devices)]
        torch.cuda.set_device(devices[0])

    # Load tokenizer using AutoTokenizer (only used for Engram compressed vocab mapping & decoding)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.ckpt, trust_remote_code=True)

    oracle = json.loads(Path(args.oracle_json).read_text())
    sample0 = oracle["results"][0]
    prompt_ids = list(sample0["prompt_token_ids"])
    oracle_gen = list(sample0["gen_token_ids"])[: args.gen_steps]
    oracle_lps = list(sample0["gen_logprobs"])[: args.gen_steps]

    t_load0 = time.time()
    model = XArchDeepSeekV41Model(args.ckpt, devices, tokenizer)
    t_load = time.time() - t_load0

    # --- Test 1: Incremental greedy generation (Prefill + N decode steps) ---
    t_gen0 = time.time()
    p_tensor = torch.tensor([prompt_ids], dtype=torch.int64)
    logits_p, info_p = model.forward_logits(p_tensor, start_pos=0, return_layer_hashes=True)
    last_logits = logits_p[:, -1, :]  # [1, V] FP32
    last_lp = xo.log_softmax_xarch(last_logits)
    dec_logits_list = [last_logits.detach().cpu()]
    dec_lp_list = [last_lp.detach().cpu()]

    gen_ids: list[int] = []
    gen_lps: list[float] = []
    tok = int(last_logits[0].argmax().item())
    gen_ids.append(tok)
    gen_lps.append(float(last_lp[0, tok].item()))

    cur_pos = len(prompt_ids)
    for step in range(1, args.gen_steps):
        nxt_in = torch.tensor([[tok]], dtype=torch.int64)
        lg, _ = model.forward_logits(nxt_in, start_pos=cur_pos, return_layer_hashes=False)
        lg = lg[:, -1, :]
        lp = xo.log_softmax_xarch(lg)
        dec_logits_list.append(lg.detach().cpu())
        dec_lp_list.append(lp.detach().cpu())
        tok = int(lg[0].argmax().item())
        gen_ids.append(tok)
        gen_lps.append(float(lp[0, tok].item()))
        cur_pos += 1
    t_gen = time.time() - t_gen0

    dec_logits = torch.cat(dec_logits_list, dim=0)  # [gen_steps, V]
    dec_lps = torch.cat(dec_lp_list, dim=0)         # [gen_steps, V]
    dec_chosen_lps = torch.tensor(
        [dec_lps[i, gen_ids[i]].item() for i in range(args.gen_steps)], dtype=torch.float32
    )

    # --- Test 2: Full-sequence teacher-forced Prefill (prompt + gen[:-1]) ---
    t_tf0 = time.time()
    full_ids = prompt_ids + gen_ids[:-1]
    tf_tensor = torch.tensor([full_ids], dtype=torch.int64)
    tf_logits_all, info_tf = model.forward_logits(tf_tensor, start_pos=0, return_layer_hashes=True)
    tf_logits = tf_logits_all[0, len(prompt_ids) - 1 : len(prompt_ids) - 1 + args.gen_steps, :].detach().cpu()
    tf_lps = xo.log_softmax_xarch(tf_logits.to(devices[-1])).detach().cpu()
    tf_chosen_lps = torch.tensor(
        [tf_lps[i, gen_ids[i]].item() for i in range(args.gen_steps)], dtype=torch.float32
    )
    t_tf = time.time() - t_tf0

    pd_logit_bits = int(np.sum(_u32(dec_logits) != _u32(tf_logits)))
    pd_lp_bits = int(np.sum(_u32(dec_lps) != _u32(tf_lps)))
    pd_chosen_bits = int(np.sum(_u32(dec_chosen_lps) != _u32(tf_chosen_lps)))
    pd_max_abs = float((dec_lps - tf_lps).abs().max().item())

    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    oracle_text = tokenizer.decode(oracle_gen, skip_special_tokens=False)

    res = {
        "backend": args.backend,
        "num_devices": args.num_devices,
        "load_s": round(t_load, 2),
        "gen_s": round(t_gen, 2),
        "tf_s": round(t_tf, 2),
        "base_weights_sha256": model.base_weights_sha256,
        "prompt_len": len(prompt_ids),
        "gen_steps": args.gen_steps,
        "gen_token_ids": gen_ids,
        "oracle_gen_token_ids": oracle_gen,
        "gen_text": gen_text,
        "oracle_text": oracle_text,
        "gen_logprobs": [round(x, 6) for x in gen_lps],
        "oracle_logprobs": [round(x, 6) for x in oracle_lps],
        "gen_logprobs_u32": [int(x) for x in _u32(dec_chosen_lps).tolist()],
        "prefill_decode_logit_bit_diffs": pd_logit_bits,
        "prefill_decode_lp_bit_diffs": pd_lp_bits,
        "prefill_decode_chosen_bit_diffs": pd_chosen_bits,
        "prefill_decode_max_abs_diff": pd_max_abs,
        "prefill_layer_hashes": info_p["layer_hashes"],
        "tf_layer_hashes": info_tf["layer_hashes"],
        "dec_logits_sha256": _sha_f32(dec_logits),
        "dec_lps_sha256": _sha_f32(dec_lps),
        "tf_logits_sha256": _sha_f32(tf_logits),
        "tf_lps_sha256": _sha_f32(tf_lps),
        "chosen_lps_sha256": _sha_f32(dec_chosen_lps),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
