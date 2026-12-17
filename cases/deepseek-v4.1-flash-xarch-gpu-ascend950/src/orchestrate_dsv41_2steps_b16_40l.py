"""Two-Cluster Orchestrator for 2-Step GSM8K GRPO Cross-Vendor Alignment on DeepSeek-V4.1-Flash-1017:
  - Batch Size          : 16 trajectories / step (4 GSM8K prompts x group_size=4)
  - Max Gen Length      : 2048 tokens
  - Rollout Engine      : 4x NVIDIA GPUs running vLLM 0.31.0
  - Training Engine     : 8x Huawei Ascend 950DT running standalone pure PyTorch
                          (torch + torch_npu) full-40-layer LoRA GRPO trainer
                          (layers 0..39, 160 LoRA pairs, 4,935,680 FP32 params)
  - Objective           : Both Step 0 and Step 1 (after live 40-layer LoRA weight sync) achieve
                          train_vs_rollout_bit_diffs == 0, logp_max_abs_diff == 0.0,
                          rollout_probs_diff_max == 0.0, ppo_kl == 0.0, ratio_max_err == 0.0,
                          and non-zero gradients + weight updates across all 40 layers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import relay_xarch as r

GPU_CODE_FILES = [
    ("dsv41_xarch_ops.py", "dsv41_xarch_ops.py"),
    ("dsv41_xarch_model.py", "dsv41_xarch_model.py"),
    ("vllm_xarch_dsv41_plugin.py", "vllm_xarch_dsv41_plugin.py"),
    ("dsv41_gpu_vllm_daemon.py", "dsv41_gpu_vllm_daemon.py"),
    ("ref_inference/engram.py", "ref_inference/engram.py"),
]

NPU_CODE_FILES = [
    ("dsv41_xarch_ops.py", "dsv41_xarch_ops.py"),
    ("dsv41_xarch_model.py", "dsv41_xarch_model.py"),
    ("dsv41_950_trainer.py", "dsv41_950_trainer.py"),
    ("dsv41_950_pytorch_trainer_daemon.py", "dsv41_950_pytorch_trainer_daemon.py"),
    ("ref_inference/engram.py", "ref_inference/engram.py"),
]


def push_code(gpu_code_dir: str, npu_code_dir: str) -> None:
    for rel_src, rel_dst in GPU_CODE_FILES:
        src = BASE / rel_src
        if not src.exists():
            raise FileNotFoundError(f"Missing required source file: {src}")
        print(f"[push gpu] {rel_src}", flush=True)
        r.push_file("gpu", src, f"{gpu_code_dir}/{rel_dst}")
    for rel_src, rel_dst in NPU_CODE_FILES:
        src = BASE / rel_src
        if not src.exists():
            raise FileNotFoundError(f"Missing required source file: {src}")
        print(f"[push npu] {rel_src}", flush=True)
        r.push_file("npu", src, f"{npu_code_dir}/{rel_dst}")


def wait_remote_file(
    target: str,
    remote_path: str,
    label: str,
    gpu_work: str,
    npu_work: str,
    timeout_s: int = 5400,
    gpu_jid: str | None = None,
) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        out = r.ssh_exec(target, f"[ -f '{remote_path}' ] && echo YES || echo NO", retries=8, timeout=30).strip()
        if out == "YES":
            return
        if target == "gpu" and gpu_jid is not None:
            st = r.ssh_exec("gpu", f"squeue -j {gpu_jid} -h -o '%T' || true", retries=5, timeout=30).strip()
            if not st:
                log = r.ssh_exec("gpu", f"tail -n 60 {gpu_work}/gpu_daemon.log || true", retries=2, timeout=30)
                raise RuntimeError(f"GPU Slurm job {gpu_jid} exited unexpectedly while waiting for {label}!\n{log}")
        elif target == "npu":
            alive = r.docker_exec_npu(
                "npu", "pgrep -f dsv41_950_pytorch_trainer_daemon.py || echo DEAD", retries=5, timeout=30
            ).strip()
            if alive == "DEAD":
                log = r.ssh_exec("npu", f"tail -n 60 {npu_work}/n950_daemon.log || true", retries=2, timeout=30)
                raise RuntimeError(f"Ascend 950DT daemon exited unexpectedly while waiting for {label}!\n{log}")
        elapsed = int(time.time() - t0)
        print(f"  [wait {label}] {elapsed}s elapsed...", flush=True)
        time.sleep(20)
    raise TimeoutError(f"Timed out waiting {timeout_s}s for {label} ({remote_path})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(BASE / "grpo_2steps_b16_40l_run"))
    ap.add_argument("--gpu-node", default=os.environ.get("XARCH_GPU_SLURM_NODE", ""))
    ap.add_argument("--gpu-time", default="01:35:00")
    ap.add_argument("--gpu-venv", default=os.environ.get("XARCH_GPU_VENV", "$HOME/vllm-venv"))
    ap.add_argument("--gpu-code-dir", default=os.environ.get("XARCH_GPU_CODE_DIR", "/workspace/xarch_dsv41/code"))
    ap.add_argument("--gpu-work-dir", default=os.environ.get("XARCH_GPU_WORK_DIR", "/workspace/xarch_dsv41/work/grpo_2steps_b16_40l"))
    ap.add_argument("--gpu-ckpt", default=os.environ.get("XARCH_GPU_CKPT", "/models/DeepSeek-V4.1-Flash-1017"))
    ap.add_argument("--gpu-gsm8k", default=os.environ.get("XARCH_GPU_GSM8K", "/data/gsm8k/train.jsonl"))
    ap.add_argument("--npu-code-dir", default=os.environ.get("XARCH_NPU_CODE_DIR", "/workspace/xarch_dsv41/code"))
    ap.add_argument("--npu-work-dir", default=os.environ.get("XARCH_NPU_WORK_DIR", "/workspace/xarch_dsv41/work/grpo_2steps_b16_40l"))
    ap.add_argument("--npu-ckpt", default=os.environ.get("XARCH_NPU_CKPT", "/models/DeepSeek-V4.1-Flash-1017"))
    ap.add_argument("--train-micro-batch", type=int, default=8)
    cli = ap.parse_args()

    run_dir = Path(cli.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    push_code(cli.gpu_code_dir, cli.npu_code_dir)

    r.ssh_exec("gpu", f"rm -rf '{cli.gpu_work_dir}' && mkdir -p '{cli.gpu_work_dir}'")
    r.ssh_exec("npu", f"rm -rf '{cli.npu_work_dir}' && mkdir -p '{cli.npu_work_dir}'")
    r.docker_exec_npu("npu", "pkill -f dsv41_950_pytorch_trainer_daemon.py || true", retries=2, timeout=20)

    nodelist_line = f"#SBATCH --nodelist={cli.gpu_node}\n" if cli.gpu_node else ""
    sbatch = f"""#!/bin/bash
#SBATCH --job-name=dsv41_b16_40l
{nodelist_line}#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time={cli.gpu_time}
#SBATCH --output={cli.gpu_work_dir}/gpu_daemon.log
set -e
source "{cli.gpu_venv}/bin/activate"
export PYTHONPATH="{cli.gpu_code_dir}:{cli.gpu_code_dir}/ref_inference:$PYTHONPATH"
cd {cli.gpu_code_dir}
python3 -u dsv41_gpu_vllm_daemon.py \
  --ckpt "{cli.gpu_ckpt}" \
  --gsm8k "{cli.gpu_gsm8k}" \
  --work-dir "{cli.gpu_work_dir}" \
  --num-devices 4 \
  --max-model-len 4096 \
  --max-num-seqs 16
"""
    sb_local = run_dir / "gpu_daemon.sbatch"
    sb_local.write_text(sbatch, encoding="utf-8", newline="\n")
    r.push_file("gpu", sb_local, f"{cli.gpu_work_dir}/gpu_daemon.sbatch")
    gpu_jid = r.ssh_exec("gpu", f"sbatch --parsable {cli.gpu_work_dir}/gpu_daemon.sbatch").strip()
    print(f"[Orchestrator] Submitted GPU vLLM rollout daemon Slurm job {gpu_jid}", flush=True)

    launch_npu = f"""set -e
cd {cli.npu_code_dir}
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH="{cli.npu_code_dir}:{cli.npu_code_dir}/ref_inference"
nohup python3 -u dsv41_950_pytorch_trainer_daemon.py \
  --ckpt "{cli.npu_ckpt}" \
  --work-dir "{cli.npu_work_dir}" \
  --num-devices 8 \
  --train-micro-batch {cli.train_micro_batch} \
  --lr 1.5e-4 > {cli.npu_work_dir}/n950_daemon.log 2>&1 < /dev/null &
sleep 1
pgrep -f dsv41_950_pytorch_trainer_daemon.py
"""
    npu_pid = r.docker_exec_npu("npu", launch_npu, retries=2, timeout=30).strip()
    print(f"[Orchestrator] Launched Ascend 950DT pure-PyTorch 40-layer trainer PID={npu_pid}", flush=True)

    step_results: list[dict] = []
    try:
        wait_remote_file("gpu", f"{cli.gpu_work_dir}/gpu_ready.json", "GPU vLLM ready", cli.gpu_work_dir, cli.npu_work_dir, timeout_s=900, gpu_jid=gpu_jid)
        r.pull_file("gpu", f"{cli.gpu_work_dir}/gpu_ready.json", run_dir / "gpu_ready.json")
        gpu_ready = json.loads((run_dir / "gpu_ready.json").read_text())
        n950_ready: dict | None = None

        step_configs = [
            {"step": 0, "prompt_indices": list(range(0, 4)), "group_size": 4, "max_new_tokens": 2048, "temperature": 0.7, "top_p": 0.95, "seed": 1000},
            {"step": 1, "prompt_indices": list(range(4, 8)), "group_size": 4, "max_new_tokens": 2048, "temperature": 0.7, "top_p": 0.95, "seed": 2000},
        ]
        prev_lora_gpu_path: str | None = None

        for cfg in step_configs:
            step = cfg["step"]
            cmd_gpu = dict(cfg)
            cmd_gpu["lora_path"] = prev_lora_gpu_path
            cmd_local = run_dir / f"cmd_step_{step:03d}.json"
            cmd_local.write_text(json.dumps(cmd_gpu, indent=2), encoding="utf-8")
            r.push_file("gpu", cmd_local, f"{cli.gpu_work_dir}/cmd_step_{step:03d}.json")

            if n950_ready is None:
                wait_remote_file("npu", f"{cli.npu_work_dir}/n950_ready.json", "Ascend 950DT ready", cli.gpu_work_dir, cli.npu_work_dir, timeout_s=900)
                r.pull_file("npu", f"{cli.npu_work_dir}/n950_ready.json", run_dir / "n950_ready.json")
                n950_ready = json.loads((run_dir / "n950_ready.json").read_text())
                assert gpu_ready["base_weights_sha256"] == n950_ready["base_weights_sha256"]

            wait_remote_file("gpu", f"{cli.gpu_work_dir}/rollout_step_{step:03d}.json", f"GPU Step {step} rollout", cli.gpu_work_dir, cli.npu_work_dir, timeout_s=5400, gpu_jid=gpu_jid)
            rollout_local = run_dir / f"rollout_step_{step:03d}.json"
            r.pull_file("gpu", f"{cli.gpu_work_dir}/rollout_step_{step:03d}.json", rollout_local)
            if step == 1:
                r.ssh_exec("gpu", f"touch {cli.gpu_work_dir}/stop.flag || true; sleep 1; scancel {gpu_jid} || true", retries=3, timeout=30)
            r.push_file("npu", rollout_local, f"{cli.npu_work_dir}/rollout_step_{step:03d}.json")

            tcmd = {"step": step, "rollout_path": f"{cli.npu_work_dir}/rollout_step_{step:03d}.json", "train_micro_batch": cli.train_micro_batch}
            tcmd_local = run_dir / f"train_cmd_step_{step:03d}.json"
            tcmd_local.write_text(json.dumps(tcmd, indent=2), encoding="utf-8")
            r.push_file("npu", tcmd_local, f"{cli.npu_work_dir}/train_cmd_step_{step:03d}.json")

            wait_remote_file("npu", f"{cli.npu_work_dir}/step_{step:03d}_result.json", f"Ascend 950DT Step {step} train", cli.gpu_work_dir, cli.npu_work_dir, timeout_s=7200)
            res_local = run_dir / f"step_{step:03d}_result.json"
            r.pull_file("npu", f"{cli.npu_work_dir}/step_{step:03d}_result.json", res_local)
            res = json.loads(res_local.read_text())

            lora_local = run_dir / f"lora_step_{step:03d}.safetensors"
            r.pull_file("npu", f"{cli.npu_work_dir}/lora_step_{step:03d}.safetensors", lora_local)
            step_results.append(res)

            tm = res["train"]
            assert res["batch_size"] == 16
            assert res["bit_diffs"] == 0 and res["logp_max_abs_diff"] == 0.0 and res["ppo_kl"] == 0.0
            assert tm["train_vs_rollout_bit_diffs"] == 0 and tm["train_pre_update_ratio_max_abs_err"] == 0.0
            assert tm["layers_with_nonzero_grad"] == 40 and tm["layers_with_nonzero_lora_b"] == 40
            assert res["weights_changed"] is True

            if step == 0:
                gpu_lora_remote = f"{cli.gpu_work_dir}/lora_step_{step:03d}.safetensors"
                r.push_file("gpu", lora_local, gpu_lora_remote)
                prev_lora_gpu_path = gpu_lora_remote

        summary = {
            "model": "DeepSeek-V4.1-Flash-1017",
            "dataset": "GSM8K (train.jsonl)",
            "batch_size": 16,
            "prompt_batch_size": 4,
            "group_size": 4,
            "max_new_tokens": 2048,
            "lora_scope": "All 40 layers (layers 0..39, 160 LoRA pairs, 4,935,680 FP32 params)",
            "gpu_ready": gpu_ready,
            "n950_ready": n950_ready,
            "steps": step_results,
            "all_steps_zero_bit_diff": all(s["bit_diffs"] == 0 and s["train"]["layers_with_nonzero_grad"] == 40 for s in step_results),
            "step0_to_step1_weights_updated": (
                len(step_results) >= 2
                and step_results[1]["weights_sha256_before"] == step_results[0]["weights_sha256_after"]
                and step_results[1]["weights_sha256_before"] != step_results[0]["weights_sha256_before"]
            ),
        }
        (run_dir / "summary_2steps_b16_40l.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("2-STEP B=16 FULL-40-LAYER GRPO COMPLETE!", flush=True)
    finally:
        try:
            r.ssh_exec("gpu", f"touch {cli.gpu_work_dir}/stop.flag || true; sleep 2; scancel {gpu_jid} || true", retries=3, timeout=30)
        except Exception:
            pass
        try:
            r.ssh_exec("npu", f"touch {cli.npu_work_dir}/stop.flag || true", retries=3, timeout=30)
            r.docker_exec_npu("npu", "sleep 2; pkill -f dsv41_950_pytorch_trainer_daemon.py || true", retries=2, timeout=30)
        except Exception:
            pass


if __name__ == "__main__":
    main()
