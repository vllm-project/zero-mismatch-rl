"""Standalone Pure-PyTorch Ascend 950DT Full-40-Layer GRPO LoRA Trainer Daemon (8x Ascend 950DT).

Runs directly on `torch` + `torch_npu` with ZERO `vLLM` or `vLLM-Ascend` runtime dependency.
Each RL step runs a single pure-PyTorch 40-layer canonical training forward pass (directly auditing
bit-for-bit parity against GPU `vLLM` rollout logprobs) followed by explicit single-NPU reverse-order
backward (`head -> Layer 39 -> ... -> Layer 0`) and FP32 AdamW update across all 40 layers (160 LoRA pairs).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch_npu  # noqa: F401
from transformers import AutoTokenizer

from dsv41_950_trainer import DSV41Full40LayerGRPOTrainer
from dsv41_xarch_model import XArchDeepSeekV41Model


def _atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _normalize_num(s: str) -> str:
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        val = float(s)
        if val.is_integer():
            return str(int(val))
        return f"{val:.6g}"
    except Exception:
        return s


def _extract_gt(answer_text: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", answer_text)
    return _normalize_num(m.group(1)) if m else ""


def _score_gsm8k(text: str, gt: str) -> dict:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", text)
    if m:
        pred = _normalize_num(m.group(1))
        ok = bool(gt) and (pred == gt)
        return {"pred": pred, "exact_acc": 1.0 if ok else 0.0, "fmt_ok": 1.0, "reward": (1.0 if ok else 0.0) + 0.1}
    m2 = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m2:
        nums = re.findall(r"[-+]?[\d,\.]+", m2[-1])
        if nums:
            pred = _normalize_num(nums[-1])
            ok = bool(gt) and (pred == gt)
            return {"pred": pred, "exact_acc": 1.0 if ok else 0.0, "fmt_ok": 0.0, "reward": 1.0 if ok else 0.0}
    return {"pred": "", "exact_acc": 0.0, "fmt_ok": 0.0, "reward": 0.0}


def _compute_grpo_advantages(rewards: list[float], gen_lens: list[int], group_size: int, eps: float = 1e-4) -> list[float]:
    advs: list[float] = []
    for i in range(0, len(rewards), group_size):
        grp = list(rewards[i : i + group_size])
        if max(grp) == min(grp):
            lens = gen_lens[i : i + group_size]
            if max(lens) != min(lens):
                grp = [r - 1e-3 * float(l) for r, l in zip(grp, lens)]
            else:
                grp = [r + 1e-3 * (1.0 if (k % 2 == 0) else -1.0) for k, r in enumerate(grp)]
        mean = sum(grp) / float(len(grp))
        var = sum((x - mean) ** 2 for x in grp) / float(len(grp))
        std = math.sqrt(var)
        advs.extend([(x - mean) / (std + eps) for x in grp])
    return advs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--num-devices", type=int, default=8)
    ap.add_argument("--train-micro-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    devices = [torch.device(f"npu:{i}") for i in range(args.num_devices)]
    torch.npu.set_device(devices[0])
    tokenizer = AutoTokenizer.from_pretrained(args.ckpt, trust_remote_code=True)
    xmodel = XArchDeepSeekV41Model(
        args.ckpt,
        devices,
        tokenizer,
        keep_raw_for_training=True,
    )
    trainer = DSV41Full40LayerGRPOTrainer(
        xmodel,
        lr=args.lr,
        train_micro_batch=args.train_micro_batch,
    )
    load_s = time.time() - t0

    ready = {
        "engine": "pure-pytorch-torch_npu",
        "vllm_used": False,
        "vllm_ascend_used": False,
        "torch_version": torch.__version__,
        "torch_npu_version": getattr(torch_npu, "__version__", "unknown"),
        "backend": "npu",
        "num_devices": args.num_devices,
        "lora_num_layers": len(trainer.lora_layers),
        "lora_num_pairs": len(trainer.lora_params) // 2,
        "lora_num_params": sum(p.numel() for p in trainer.lora_params.parameters()),
        "train_micro_batch": args.train_micro_batch,
        "load_s": round(load_s, 2),
        "base_weights_sha256": xmodel.base_weights_sha256,
        "weights_sha256": xmodel.current_weights_sha256(),
    }
    _atomic_write_json(work / "n950_ready.json", ready)
    print(
        f"[950-PyTorch-Trainer-Daemon] READY in {load_s:.1f}s | torch={torch.__version__} "
        f"torch_npu={ready['torch_npu_version']} | vllm_ascend=NONE | "
        f"lora_layers={ready['lora_num_layers']} ({ready['lora_num_pairs']} pairs) | "
        f"w_sha={ready['weights_sha256'][:16]}",
        flush=True,
    )

    stop_flag = work / "stop.flag"
    processed: set[str] = set()
    while not stop_flag.exists():
        cmds = sorted(work.glob("train_cmd_step_*.json"))
        did_work = False
        for cmd_path in cmds:
            if cmd_path.name in processed:
                continue
            processed.add(cmd_path.name)
            did_work = True
            cmd = json.loads(cmd_path.read_text(encoding="utf-8"))
            step = int(cmd["step"])
            rollout_path = Path(cmd["rollout_path"])
            rollout = json.loads(rollout_path.read_text(encoding="utf-8"))

            w_sha_before = xmodel.current_weights_sha256()
            assert w_sha_before == rollout["weights_sha256"], (
                f"Weight SHA mismatch at Step {step}: 950={w_sha_before} vs GPU={rollout['weights_sha256']}"
            )
            trajs = rollout["trajectories"]
            group_size = int(rollout["group_size"])
            if "train_micro_batch" in cmd:
                trainer.train_micro_batch = max(1, int(cmd["train_micro_batch"]))

            # Score GSM8K trajectories and compute group-relative GRPO advantages
            rewards: list[float] = []
            exact_accs: list[float] = []
            fmt_oks: list[float] = []
            gen_lens: list[int] = []
            traj_scores: list[dict] = []
            for tr in trajs:
                sc = _score_gsm8k(tr["text"], _extract_gt(tr["answer"]))
                rewards.append(sc["reward"])
                exact_accs.append(sc["exact_acc"])
                fmt_oks.append(sc["fmt_ok"])
                gen_lens.append(len(tr["gen_token_ids"]))
                traj_scores.append(sc)

            advs = _compute_grpo_advantages(rewards, gen_lens, group_size)
            for tr, adv in zip(trajs, advs):
                tr["advantage"] = adv

            # Single-pass pure-PyTorch 40-layer canonical forward + bitwise audit + reverse single-NPU backward
            lora_out = work / f"lora_step_{step:03d}.safetensors"
            train_metrics = trainer.train_grpo_step(trajs, lora_out)
            w_sha_after = xmodel.load_lora_safetensors(str(lora_out))

            per_traj_merged = []
            for sc, aud in zip(traj_scores, train_metrics.pop("per_traj_audit")):
                per_traj_merged.append({
                    **aud,
                    "reward": sc["reward"],
                    "exact_acc": sc["exact_acc"],
                    "fmt_ok": sc["fmt_ok"],
                    "pred": sc["pred"],
                })

            total_tokens = int(train_metrics["total_tokens"])
            print(
                f"[950-PyTorch Step {step} DONE] B={len(trajs)} tokens={total_tokens} "
                f"train_vs_rollout_bit_diffs={train_metrics['train_vs_rollout_bit_diffs']} "
                f"logp_max_abs_diff={train_metrics['train_vs_rollout_logp_max_abs_diff']:.3e} "
                f"ratio_max_err={train_metrics['train_pre_update_ratio_max_abs_err']:.3e} "
                f"ppo_kl={train_metrics['train_vs_rollout_ppo_kl']:.3e} | "
                f"layers_nonzero_grad={train_metrics['layers_with_nonzero_grad']}/{train_metrics['lora_num_layers']} "
                f"grad_norm={train_metrics['grad_norm']:.6f} lora_B_l2={train_metrics['lora_B_l2_norm']:.6f} | "
                f"fwd={train_metrics['fwd_s']:.1f}s bwd={train_metrics['bwd_s']:.1f}s total={train_metrics['train_s']:.1f}s | "
                f"w_sha: {w_sha_before[:16]} -> {w_sha_after[:16]}",
                flush=True,
            )

            result = {
                "step": step,
                "trainer_engine": "pure-pytorch-torch_npu",
                "vllm_used": False,
                "vllm_ascend_used": False,
                "torch_version": ready["torch_version"],
                "torch_npu_version": ready["torch_npu_version"],
                "batch_size": len(trajs),
                "weights_sha256_before": w_sha_before,
                "weights_sha256_after": w_sha_after,
                "weights_changed": w_sha_after != w_sha_before,
                "total_tokens": total_tokens,
                "min_gen_len": min(gen_lens),
                "mean_gen_len": round(total_tokens / max(1, len(gen_lens)), 1),
                "max_gen_len": max(gen_lens),
                "bit_diffs": train_metrics["train_vs_rollout_bit_diffs"],
                "logp_max_abs_diff": train_metrics["train_vs_rollout_logp_max_abs_diff"],
                "rollout_probs_diff_max": train_metrics["train_vs_rollout_rollout_probs_diff_max"],
                "ppo_kl": train_metrics["train_vs_rollout_ppo_kl"],
                "mean_reward": round(sum(rewards) / max(1, len(rewards)), 4),
                "mean_exact_acc": round(sum(exact_accs) / max(1, len(exact_accs)), 4),
                "mean_fmt_ok": round(sum(fmt_oks) / max(1, len(fmt_oks)), 4),
                "advantages": [round(a, 4) for a in advs],
                "train": train_metrics,
                "per_traj": per_traj_merged,
            }
            res_path = work / f"step_{step:03d}_result.json"
            _atomic_write_json(res_path, result)
            print(f"[950-PyTorch-Trainer-Daemon] Step {step} saved {res_path.name}", flush=True)

        if not did_work:
            time.sleep(1.0)

    print("[950-PyTorch-Trainer-Daemon] Received stop.flag, exiting cleanly.", flush=True)


if __name__ == "__main__":
    main()
