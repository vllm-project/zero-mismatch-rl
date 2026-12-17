"""Persistent Real-vLLM Rollout Daemon for DeepSeek-V4.1-Flash-1017 on NVIDIA GPU (4x NVIDIA GPUs).

Supports B=32+ concurrent batched rollout & max_tokens=2048 via `vllm.LLM` + `vllm_xarch_dsv41_plugin`
(pre-packed Ozaki-I dense weights + fused CUDA Triton FP4-to-Ozaki experts + vectorized 2K sparse attention).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")

import vllm
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from vllm_xarch_dsv41_plugin import get_active_vllm_model, install_vllm_xarch_dsv41_plugin


def _f32_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _build_gsm8k_prompt_ids(ckpt_dir: str, tokenizer, question: str) -> list[int]:
    enc_dir = os.path.join(ckpt_dir, "encoding")
    if os.path.isdir(enc_dir) and enc_dir not in sys.path:
        sys.path.insert(0, enc_dir)
    from encoding import encode_messages

    msgs = [
        {
            "role": "system",
            "content": "Solve the math problem concisely step by step and end with '#### <answer>'.",
        },
        {"role": "user", "content": question},
    ]
    prompt_str = encode_messages(msgs, thinking_mode="chat", add_default_bos_token=True)
    return [int(t) for t in tokenizer.encode(prompt_str, add_special_tokens=False)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gsm8k", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--num-devices", type=int, default=4)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in Path(args.gsm8k).read_text(encoding="utf-8").splitlines() if line.strip()]

    t0 = time.time()
    install_vllm_xarch_dsv41_plugin(backend="cuda", num_devices=args.num_devices)
    llm = LLM(
        model=args.ckpt,
        load_format="dummy",
        tensor_parallel_size=1,
        quantization="deepseek_v4_fp8",
        tokenizer_mode="deepseek_v41",
        trust_remote_code=True,
        enable_prefix_caching=False,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.70,
        enforce_eager=True,
        logprobs_mode="raw_logprobs",
    )
    load_s = time.time() - t0
    vllm_model = get_active_vllm_model()
    xmodel = vllm_model.xarch_model
    from transformers import AutoTokenizer
    hf_tok = AutoTokenizer.from_pretrained(args.ckpt, trust_remote_code=True)

    ready = {
        "engine": "vllm",
        "vllm_version": vllm.__version__,
        "backend": "cuda",
        "num_devices": args.num_devices,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "load_s": round(load_s, 2),
        "base_weights_sha256": xmodel.base_weights_sha256,
        "weights_sha256": xmodel.current_weights_sha256(),
    }
    _atomic_write_json(work / "gpu_ready.json", ready)
    print(f"[GPU-vLLM-Daemon] READY in {load_s:.1f}s | vllm={vllm.__version__} | w_sha={ready['weights_sha256'][:16]}", flush=True)

    stop_flag = work / "stop.flag"
    processed: set[str] = set()
    while not stop_flag.exists():
        cmds = sorted(work.glob("cmd_step_*.json"))
        did_work = False
        for cmd_path in cmds:
            if cmd_path.name in processed:
                continue
            processed.add(cmd_path.name)
            did_work = True
            cmd = json.loads(cmd_path.read_text(encoding="utf-8"))
            step = int(cmd["step"])
            lora_path = cmd.get("lora_path")
            w_sha = vllm_model.reload_lora(lora_path if lora_path else None)
            print(f"[GPU-vLLM-Daemon] Step {step}: lora={lora_path} -> w_sha={w_sha[:16]}", flush=True)

            prompt_indices = [int(i) for i in cmd["prompt_indices"]]
            group_size = int(cmd.get("group_size", 4))
            max_new_tokens = int(cmd.get("max_new_tokens", 2048))
            temperature = float(cmd.get("temperature", 0.7))
            top_p = float(cmd.get("top_p", 0.95))
            base_seed = int(cmd.get("seed", 1000 + step * 100))

            prompts_in: list[TokensPrompt] = []
            sp_list: list[SamplingParams] = []
            meta: list[dict] = []
            for p_idx in prompt_indices:
                row = rows[p_idx]
                p_ids = _build_gsm8k_prompt_ids(args.ckpt, hf_tok, row["question"])
                for g in range(group_size):
                    prompts_in.append(TokensPrompt(prompt_token_ids=list(p_ids)))
                    sp_list.append(
                        SamplingParams(
                            temperature=temperature,
                            top_p=top_p,
                            max_tokens=max_new_tokens,
                            seed=base_seed + len(prompts_in) * 7,
                            logprobs=1,
                            prompt_logprobs=None,
                        )
                    )
                    meta.append({"prompt_idx": p_idx, "group_idx": g, "question": row["question"], "answer": row["answer"]})

            print(
                f"[GPU-vLLM-Daemon] Step {step}: launching batched rollout B={len(prompts_in)} "
                f"(prompts={len(prompt_indices)} x G={group_size}), max_tokens={max_new_tokens}...",
                flush=True,
            )
            t_gen0 = time.time()
            vllm_model.clear_req_states()
            outputs = llm.generate(prompts_in, sp_list, use_tqdm=False)
            gen_s = time.time() - t_gen0

            trajs = []
            gen_lens = []
            for i, out in enumerate(outputs):
                o = out.outputs[0]
                tok_ids = [int(t) for t in o.token_ids]
                lps = [float(o.logprobs[j][tok_ids[j]].logprob) for j in range(len(tok_ids))]
                lps_u32 = [_f32_u32(v) for v in lps]
                gen_lens.append(len(tok_ids))
                trajs.append({
                    "traj_idx": i,
                    "prompt_idx": meta[i]["prompt_idx"],
                    "group_idx": meta[i]["group_idx"],
                    "question": meta[i]["question"],
                    "answer": meta[i]["answer"],
                    "prompt_token_ids": [int(t) for t in out.prompt_token_ids],
                    "gen_token_ids": tok_ids,
                    "rollout_logprobs": lps,
                    "rollout_logprobs_u32": lps_u32,
                    "text": o.text,
                    "finish_reason": str(o.finish_reason),
                })
                if i < 4 or i == len(outputs) - 1:
                    print(
                        f"  [GPU Step {step} traj {i}] p_len={len(out.prompt_token_ids)} g_len={len(tok_ids)} "
                        f"finish={o.finish_reason} lp0={lps[0]:.6f} text={o.text[:90]!r}",
                        flush=True,
                    )

            tot_gen = sum(gen_lens)
            rollout = {
                "step": step,
                "engine": "vllm",
                "vllm_version": vllm.__version__,
                "weights_sha256": w_sha,
                "lora_sha256": xmodel.lora_sha256,
                "base_weights_sha256": xmodel.base_weights_sha256,
                "batch_size": len(trajs),
                "prompt_batch_size": len(prompt_indices),
                "group_size": group_size,
                "temperature": temperature,
                "max_new_tokens": max_new_tokens,
                "gen_s": round(gen_s, 2),
                "total_gen_tokens": tot_gen,
                "min_gen_len": min(gen_lens),
                "mean_gen_len": round(tot_gen / max(1, len(gen_lens)), 1),
                "max_gen_len": max(gen_lens),
                "trajectories": trajs,
            }
            out_path = work / f"rollout_step_{step:03d}.json"
            _atomic_write_json(out_path, rollout)
            print(
                f"[GPU-vLLM-Daemon] Step {step} saved {out_path.name}: B={len(trajs)}, "
                f"gen_len min/mean/max={min(gen_lens)}/{rollout['mean_gen_len']}/{max(gen_lens)}, "
                f"total_tokens={tot_gen} in {gen_s:.1f}s ({tot_gen/max(gen_s,1e-6):.2f} tok/s)",
                flush=True,
            )

        if not did_work:
            time.sleep(1.0)

    print("[GPU-vLLM-Daemon] Received stop.flag, exiting cleanly.", flush=True)


if __name__ == "__main__":
    main()
