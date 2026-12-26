#!/usr/bin/env python3
"""AMD multi-step RL driver: patched copy of run_mlite_full552b_rl.py (orig/, unchanged beside it).

What is still the original (verbatim functions): make_streamed_checkpoint_fn, move_engrams_to_cuda_keep_tables_cpu,
streamed_forward, build_psp, the model build and weight load. `diff -u orig/run_mlite_full552b_rl.py run_zm_rl.py`
shows the rest.

Changes from run_mlite_full552b_rl.py:
  A1. Hadamard guard bypassed (B1), TE report (B2), mm/bmm out_dtype probe + fallback (B3), RoPE tables from verified files
                                                            -> zm_rl_lib.install_amd_patches
  A2. real AdamW: FP32 master + m + v for the trainable set; dense states sharded over ranks; global-norm clip; the update runs
      AFTER the backward (gradients accumulate over micro-batches), not inside the backward hook
                                                            -> zm_rl_lib.ZmAdamW
  A3. trainable set = dense + routed experts of the last K layers (--last-k-experts, 0 = dense only); head frozen by default
      (this also turns on the chunked head replay); embed switchable                  -> zm_rl_lib.select_trainable
  A4. GRPO/PPO loss from given advantages and rollout log-probs, normalised by the GLOBAL token count (the loss was a plain NLL)
  A5. distinct sequences per rank (longest-first balance), micro-batches, dummy sequence for empty ranks; sequences capped at 8K
  A6. delta chain: every export is relative to the previous export (the original always diffed against the release)
  A7. N steps driven by files: waits for batch_step{k}.json (written by rollout_client.py), writes delta_v{k+1}/ and
      step_{k}_done.json. The first step may use a large LR only to make the weights move (--lrs).
  A8. stop rule: any logprob bit difference between trainer and rollout stops the run BEFORE the optimizer step.
Result limit to quote with every result: candidate-block pass is not implemented (both sides drop it); sequences <= 8192 tokens.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zm_rl_lib as Z  # noqa: E402


def _trim_host_mem() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


import importlib  # noqa: E402
import struct  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402


def u32h(v: float) -> str:
    return f"0x{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08x}"


def h2f32(h: str) -> float:
    return struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]


def sha256_tensor(t: torch.Tensor) -> str:
    raw = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def make_streamed_checkpoint_fn(block: torch.nn.Module, layer_idx: int, on_bwd_done, resident: bool = False):
    """Custom checkpoint_fn for KVSourceState.checkpoint: streams 1 Block CPU<->GPU (or stays resident)."""

    def _ckpt_fn(segment, _distribute_saved_activations, *args):
        class _StreamedBlockFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *in_tensors):
                from megatron.lite.model.deepseek_v41.vllm.weights import clear

                if not resident:
                    block.to("cuda", non_blocking=False)
                clear(enabled=False)
                with torch.no_grad():
                    outs = segment(*in_tensors)
                clear(enabled=False)
                if not resident:
                    block.to("cpu", non_blocking=False)
                if isinstance(outs, torch.Tensor):
                    outs = (outs,)
                ctx.save_for_backward(*in_tensors)
                ctx.num_outs = len(outs)
                # Preserve autograd connectivity through detached outputs
                return tuple(o.detach() for o in outs)

            @staticmethod
            def backward(ctx, *grad_outs):
                from megatron.lite.model.deepseek_v41.vllm.weights import clear

                saved = ctx.saved_tensors
                if not resident:
                    block.to("cuda", non_blocking=False)
                clear(enabled=True)
                re_inputs = tuple(
                    t.detach().requires_grad_(t.is_floating_point()) for t in saved
                )
                with torch.enable_grad():
                    outs = segment(*re_inputs)
                if isinstance(outs, torch.Tensor):
                    outs = (outs,)
                # Filter outputs that actually require grad and have non-None grad_out
                bwd_outs = []
                bwd_grads = []
                for o, g in zip(outs, grad_outs):
                    if o.requires_grad and g is not None:
                        bwd_outs.append(o)
                        bwd_grads.append(g)
                if bwd_outs:
                    torch.autograd.backward(bwd_outs, bwd_grads)
                input_grads = tuple(
                    t.grad if t.is_floating_point() else None for t in re_inputs
                )
                on_bwd_done(layer_idx, block)
                clear(enabled=False)
                if not resident:
                    block.to("cpu", non_blocking=False)
                torch.cuda.empty_cache()
                return input_grads

        res = _StreamedBlockFn.apply(*args)
        return res[0] if isinstance(res, tuple) and len(res) == 1 else res

    return _ckpt_fn



def collect_release_tensors(module: torch.nn.Module, prefix: str, names: set[str], export_spec, ep_group, ep_rank: int,
                            device) -> dict[str, torch.Tensor]:
    """The export half of the original exact_adamw_update_module: for the given trained parameters of one module,
    native name -> release format (MXFP4/FP8/BF16/FP32) on GPU, returned on the CPU. Experts are exported by their owner,
    dense (replicated) parameters by rank 0 only."""
    from megatron.lite.model.deepseek_v41.lite.export import to_release

    out: dict[str, torch.Tensor] = {}
    for pname, p in module.named_parameters():
        full_name = f"{prefix}.{pname}" if prefix else pname
        if full_name not in names:
            continue
        is_expert = Z.is_expert_name(full_name)
        if not (is_expert or ep_rank == 0):
            continue
        data = p.data if p.data.is_cuda else p.data.to(device)
        global_name = full_name
        if is_expert:
            local_idx = export_spec.expert_global_id(full_name)
            if local_idx is not None:
                num_local = export_spec.num_experts // (ep_group.size() if ep_group else 1)
                global_name = f"{full_name.rsplit('.weight', 1)[0]}.weight{ep_rank * num_local + local_idx}"
        for rel_key, rel_t in export_spec.native_to_hf(global_name, data):
            if "#" in rel_key:
                base_k, _ = rel_key.split("#", 1)
                mixes_attr = "attn_mixes" if "hc_attn_scale" in base_k else "ffn_mixes"
                mixes_mod = getattr(module, mixes_attr, None)
                if mixes_mod is not None:
                    out[base_k] = torch.cat([mixes_mod.alpha_pre.detach().float().cpu().reshape(1),
                                             mixes_mod.alpha_post.detach().float().cpu().reshape(1),
                                             mixes_mod.alpha_res.detach().float().cpu().reshape(1)], dim=0).contiguous()
            else:
                if rel_key.endswith(".attn.wo_a.weight") and rel_t.ndim > 2:
                    rel_t = rel_t.reshape(-1, rel_t.shape[-1]).contiguous()
                for out_k, out_t in to_release(rel_key, rel_t):
                    out[out_k] = out_t.detach().cpu().contiguous()
    return out


def move_engrams_to_cuda_keep_tables_cpu(model) -> None:
    """Keep frozen giant Engram embedding tables on CPU; move tiny projections/norms to CUDA."""
    for eng in model.engrams.values():
        for name, sub in eng.named_children():
            if name == "embed":
                continue
            sub.to("cuda")
        for pname, p in eng.named_parameters(recurse=False):
            p.data = p.data.to("cuda")
        for bname, b in eng.named_buffers(recurse=False):
            b.data = b.data.to("cuda")


def streamed_forward(
    model,
    ids: torch.Tensor,
    psp,
    *,
    labels: torch.Tensor | None = None,
    loss_mask: torch.Tensor | None = None,
    train_bwd_callback=None,
    resident_layers: set[int] | None = None,
):
    """Execute 100% unmodified mLite DeepseekV41Model forward by streaming 1 Block at a time on CUDA."""
    from megatron.lite.model.deepseek_v41.lite.components.config import validate_runtime_cp
    from megatron.lite.model.deepseek_v41.vllm.weights import clear

    res_set = resident_layers or set()
    validate_runtime_cp(model.release, model.ps.cp_group, psp)
    flat_ids = ids.reshape(-1)
    rows = flat_ids.shape[0]
    prefix = psp.cu_seqlens_q_padded if psp.cu_seqlens_q_padded is not None else psp.cu_seqlens_q

    embedding = model.embed(flat_ids).unsqueeze(1)
    hidden = embedding.unsqueeze(2).expand(-1, -1, model.hc_mult, -1).contiguous()
    pre = hidden.new_zeros(rows, 1, model.hc_mult, dtype=torch.float32)
    pre[..., 0] = 1

    hashes = None
    if model.engrams:
        hashes = model.hash(flat_ids.reshape(1, -1), cu_seqlens=prefix)
        hashes = hashes[:, model.ps.cp_rank * rows : (model.ps.cp_rank + 1) * rows].transpose(0, 1)

    is_train = train_bwd_callback is not None and torch.is_grad_enabled()
    with model.source_state.microbatch():
        for key, block in model.layers.items():
            lidx = int(key)
            is_res = lidx in res_set
            if key in model.engrams:
                eng = model.engrams[key]
                hidden = eng(hidden, hashes[:, :, eng.layer_hash_index], None)

            if is_train:
                ckpt_fn = make_streamed_checkpoint_fn(block, lidx, train_bwd_callback, resident=is_res)
                hidden, pre = model.source_state.checkpoint(
                    lambda h, p_, _b=block: _b._forward(
                        h, p_, packed_seq_params=psp, input_ids=flat_ids, source_state=model.source_state, modes=()
                    ),
                    hidden,
                    pre,
                    checkpoint_fn=ckpt_fn,
                )
            else:
                if not is_res:
                    block.to("cuda", non_blocking=False)
                clear(enabled=False)
                hidden, pre = block(
                    hidden,
                    pre,
                    packed_seq_params=psp,
                    input_ids=flat_ids,
                    source_state=model.source_state,
                    recompute=None,
                )
                clear(enabled=False)
                if not is_res:
                    block.to("cpu", non_blocking=False)

        last = model.layers[str(model.local_layer_range[1] - 1)]
        collapsed = last.ffn_mixes.aggregate(hidden.flatten(2).float(), pre.float()).to(hidden.dtype)
        collapsed = model.norm(collapsed)
        return model._head_output(collapsed, rows, labels, loss_mask, 1.0, False)


def build_psp(seq_lens: list[int], ps, device):
    from megatron.core.packed_seq_params import PackedSeqParams

    cu = [0]
    for s in seq_lens:
        cu.append(cu[-1] + s)
    cu_t = torch.tensor(cu, dtype=torch.int32, device=device)
    max_s = max(seq_lens)
    return PackedSeqParams(
        cu_seqlens_q=cu_t,
        cu_seqlens_kv=cu_t,
        cu_seqlens_q_padded=cu_t,
        cu_seqlens_kv_padded=cu_t,
        max_seqlen_q=max_s,
        max_seqlen_kv=max_s,
        qkv_format="thd",
        cp_partition_mode="contiguous",
        cp_group=ps.cp_group,
        local_cp_size=ps.cp_size,
    )




# ======================================================================================================================
# New in run_zm_rl.py: batches, gate, training step, delta export, main loop
# ======================================================================================================================
DUMMY = dict(id="__dummy__", ids=[0], labels=[0], mask=[0.0], old=[0.0], u32=[], n_prompt=1, n_gen=0, adv=0.0)


def load_batch(obj: dict[str, Any], cap: int, allow_zero_adv: bool = False) -> list[dict[str, Any]]:
    """zm_batch/1 (written by rollout_client.py) -> per-sequence training records. Same conventions as the original:
    inputs = prompt + generated[:-1], labels = prompt[1:] + generated, loss only on generated tokens."""
    assert obj.get("format") == "zm_batch/1", obj.get("format")
    seqs = []
    for s in obj["sequences"]:
        p, g = list(s["prompt_ids"]), list(s["generated_ids"])
        assert len(g) == len(s["rollout_logprobs_u32"]) and len(p) >= 1 and len(g) >= 1, s["id"]
        seqs.append(dict(
            id=s["id"], group=s.get("group", s["id"]), reward=float(s.get("reward", 0.0)),
            ids=p + g[:-1], labels=p[1:] + g, mask=[0.0] * (len(p) - 1) + [1.0] * len(g),
            old=[0.0] * (len(p) - 1) + [Z.h2f32(h) for h in s["rollout_logprobs_u32"]],
            u32=list(s["rollout_logprobs_u32"]), n_prompt=len(p), n_gen=len(g), adv=s.get("advantage")))
    if any(s["adv"] is None for s in seqs):
        adv = Z.group_advantages([s["reward"] for s in seqs], [s["group"] for s in seqs], norm_std=False)
        for s, a in zip(seqs, adv):
            s["adv"] = a if s["adv"] is None else float(s["adv"])
    Z.check_cap([len(s["ids"]) for s in seqs], cap)
    if not allow_zero_adv and all(s["adv"] == 0.0 for s in seqs):
        raise ValueError("every advantage is 0 (no prompt group has different rewards): the step would not move the weights")
    return seqs


def pack(seqs: list[dict[str, Any]], ps, device):
    ids = [t for s in seqs for t in s["ids"]]
    labels = [t for s in seqs for t in s["labels"]]
    mask = [m for s in seqs for m in s["mask"]]
    old = [o for s in seqs for o in s["old"]]
    adv = [s["adv"] for s in seqs for _ in s["ids"]]
    t = lambda x, dt: torch.tensor(x, dtype=dt, device=device)  # noqa: E731
    return (t(ids, torch.long), t(labels, torch.long), t(mask, torch.float32), t(old, torch.float32),
            t(adv, torch.float32), build_psp([len(s["ids"]) for s in seqs], ps, device))


def wait_for_batch(batch_dir: Path, step: int, rank: int, timeout: float, group=None) -> Path:
    """Rank 0 waits for batch_step{k}.json (renamed into place by the client when complete); all ranks then read it and
    check they hold the same bytes."""
    path = batch_dir / f"batch_step{step:04d}.json"
    digest = ""
    if rank == 0:
        t0 = time.time()
        while not path.exists():
            if time.time() - t0 > timeout:
                raise TimeoutError(f"no {path} after {timeout}s")
            time.sleep(2.0)
        digest = Z.file_sha256(path)
    box = [digest]
    dist.broadcast_object_list(box, src=0, group=group)
    if rank != 0 and Z.file_sha256(path) != box[0]:
        raise RuntimeError(f"rank {rank}: {path} differs from rank 0's copy")
    return path


def eval_shard(model, ps, batch, idx, device, resident) -> dict[str, Any]:
    """Gate forward (no grad) on this rank's sequences, the original path (logits -> log_softmax -> gather). Returns the
    trainer's FP32 log-prob bits per generated token and the number that differ from the rollout's bits."""
    from megatron.lite.model.deepseek_v41.vllm.head import log_softmax as mlite_log_softmax

    seqs = [batch[i] for i in idx] or [DUMMY]
    ids_t, _, _, _, _, psp = pack(seqs, ps, device)
    with torch.no_grad():
        out = streamed_forward(model, ids_t, psp, labels=None, resident_layers=resident)
    logits = out["logits"]
    res, off = {}, 0
    for s in seqs:
        if s["id"] != "__dummy__":
            start = off + s["n_prompt"] - 1
            gl = logits[start:start + s["n_gen"]].float()
            tgt = torch.tensor(s["labels"][s["n_prompt"] - 1:], dtype=torch.long, device=device).unsqueeze(-1)
            bits = [Z.u32h(v) for v in mlite_log_softmax(gl).gather(-1, tgt).squeeze(-1).cpu().tolist()]
            res[s["id"]] = {"trainer_u32": bits, "diffs": sum(a != b for a, b in zip(bits, s["u32"])), "n": s["n_gen"]}
        off += len(s["ids"])
    return res


def train_micro_batches(model, ps, batch, mbs, n_global, device, resident, cfg) -> dict[str, float]:
    """Forward with labels (grad on), GRPO loss, backward; gradients accumulate in p.grad. All ranks run the same number of
    micro-batches (empty ones use the dummy sequence with mask 0), so the EP collectives line up."""
    tot_loss, tot_tokens, bit_diffs, stats = 0.0, 0, 0, []
    for mb in mbs:
        seqs = [batch[i] for i in mb] or [DUMMY]
        ids_t, labels_t, mask_t, old_t, adv_t, psp = pack(seqs, ps, device)
        with torch.enable_grad():
            out = streamed_forward(model, ids_t, psp, labels=labels_t, loss_mask=mask_t,
                                   train_bwd_callback=lambda *a: None, resident_layers=resident)
            picked = out["log_probs"].float()
            on = mask_t > 0
            old = torch.where(on, old_t, picked.detach())          # masked positions: ratio 1, no effect (mask 0)
            loss, st = Z.grpo_loss(picked, old, adv_t, mask_t, n_global, **cfg)
            # second bit check: the training forward (grad path, labels path) against the rollout's bits
            bit_diffs += int(((picked.detach().contiguous().view(torch.int32) != old_t.contiguous().view(torch.int32)) & on).sum())
            loss.backward()
        tot_loss += float(loss.detach()); tot_tokens += int(on.sum()); stats.append(st)
    return {"loss_local": tot_loss, "tokens_local": tot_tokens, "train_fwd_bit_diffs_local": bit_diffs,
            "logp_max_abs_gap": max((s["logp_max_abs_gap"] for s in stats), default=0.0),
            "clipfrac": sum(s["clipfrac"] * s["tokens"] for s in stats) / max(sum(s["tokens"] for s in stats), 1.0)}


def export_updated(model, trained: set[str], export_spec, ps, chain, out_dir: Path, step_no: int, device, compression: str,
                   rank: int) -> dict[str, Any]:
    """Release-format export of every trained parameter after the optimizer step; patches relative to the previous export."""
    groups = [(f"layers.{int(k)}", blk, f"L{int(k):02d}") for k, blk in model.layers.items()]
    groups += [("embed", model.embed, "embed"), ("norm", model.norm, "norm"), ("head", model.head, "head")]
    groups += [(f"engrams.{k}", m, f"E{k}") for k, m in model.engrams.items()]
    info: dict[str, Any] = {"tensors": {}, "compressed_bytes": 0, "files": [], "raw_target_bytes": 0, "unchanged": 0}
    for prefix, mod, tag in groups:
        mine = {n for n in trained if n.startswith(prefix + ".")}
        if not mine:
            continue
        tensors = collect_release_tensors(mod, prefix, mine, export_spec, ps.ep_group, ps.ep_rank, device)
        if tensors:
            i = chain.export_step(tensors, out_dir, tag=f"{tag}_rank{rank}", step=step_no, compression=compression)
            info["tensors"].update(i["tensors"]); info["compressed_bytes"] += i["compressed_bytes"]
            info["files"] += i["files"]; info["raw_target_bytes"] += i["stats"]["raw_target_bytes"]
            info["unchanged"] += i["stats"]["skipped_unchanged"]
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-model", required=True, help="release snapshot dir (also the delta chain's first base)")
    ap.add_argument("--batch-dir", required=True, help="where rollout_client.py writes batch_step{k}.json")
    ap.add_argument("--out-dir", required=True, help="deltas (delta_v{k+1}/), step_{k}_done.json")
    ap.add_argument("--rope-dir", default=None, help="dir with rope_cr_*.npy + ROPE_SHA256.json (both sides must use it)")
    ap.add_argument("--ep", type=int, default=8)
    ap.add_argument("--mode", choices=["xvendor"], default="xvendor")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--start-step", type=int, default=0, help="refused unless 0 (no resume)")
    ap.add_argument("--lrs", default="1e-4,1e-5",
                    help="learning rate per step, last repeats. Step 1 uses 1e-4 ONLY to make the weights move (FP4 codes "
                         "barely change at 1e-5); it is not a learning rate.")
    ap.add_argument("--betas", default="0.9,0.95")
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--clip-ratio-low", type=float, default=0.2)
    ap.add_argument("--clip-ratio-high", type=float, default=0.28)
    ap.add_argument("--last-k-experts", type=int, default=2, help="routed experts of the last K layers are trained; 0 = dense only")
    ap.add_argument("--train-head", action="store_true", help="default: head frozen")
    ap.add_argument("--freeze-embed", action="store_true")
    ap.add_argument("--max-tokens-per-microbatch", type=int, default=8192)
    ap.add_argument("--seq-cap", type=int, default=Z.SEQ_CAP_TOKENS)
    ap.add_argument("--gpu-resident-layers", type=int, default=40)
    ap.add_argument("--low-host-mem", action="store_true",
                    help="blocks are not copied to the host at build; ranks load the release one after another, each moving its "
                         "model to the GPU and freeing the host copy before the next starts (needs --gpu-resident-layers 40)")
    ap.add_argument("--delta-compression", choices=["zstd", "zlib", "auto", "none"], default="zstd")
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--continue-on-mismatch", action="store_true", help="debug only: do NOT stop on a bit difference")
    ap.add_argument("--wait-timeout", type=float, default=7200.0)
    ap.add_argument("--allow-zero-advantages", action="store_true", help="debug only")
    ap.add_argument("--no-stale-control", action="store_true", help="skip the old-rollout-vs-updated-trainer control (saves one forward)")
    args = ap.parse_args()
    if args.low_host_mem and args.gpu_resident_layers < 40:
        ap.error("--low-host-mem needs --gpu-resident-layers 40: a streamed block would need its host copy back")
    if args.start_step != 0:
        ap.error("--start-step must be 0: there is no resume (it would reload the release weights, reset the optimizer and the "
                 "delta chain, and restart the learning-rate schedule). Restart from the release instead.")
    lrs = [float(x) for x in args.lrs.split(",")]
    beta1, beta2 = (float(x) for x in args.betas.split(","))
    out_root, batch_dir = Path(args.out_dir), Path(args.batch_dir)

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    # The default process-group timeout is 10 minutes, but between steps the trainer waits for a batch while the rollout restarts
    # (about 11 minutes) and re-samples. Long timeouts on both groups; control-plane collectives (batch wait, gathers of Python
    # objects) run on a gloo group so the GPUs do not spin in an NCCL kernel while waiting.
    _long = timedelta(seconds=args.wait_timeout + 1800)
    dist.init_process_group("nccl", rank=rank, world_size=world, timeout=_long)
    ctl = dist.new_group(backend="gloo", timeout=_long)

    if rank == 0:
        out_root.mkdir(parents=True, exist_ok=True)
    dist.barrier()


    # ---- A1 patches (after the process group exists, before the model is built)
    patch_report = Z.install_amd_patches(args.rope_dir, log=lambda m: print(m, flush=True) if rank == 0 else None)
    import zm_dense_route as DR    # VLLM_XVENDOR_DENSE=bf16 (off by default): dense MXFP8 linears on the BF16 route
    dense_info = DR.install(log=lambda m: print(m, flush=True) if rank == 0 else None)
    patch_report["dense_route"] = dense_info

    from megatron.lite.model.deepseek_v41.lite.export import DeepseekV41WeightSpec
    from megatron.lite.model.deepseek_v41.vllm import protocol as vllm_proto
    from megatron.lite.model.deepseek_v41.vllm.model import DeepseekV41Model as VllmDS41Model
    from megatron.lite.runtime.contracts import ParallelConfig

    # Move each block to CPU immediately upon construction so TEGroupedLinear's CUDA alloc
    # never spikes past ~4 GiB during 40-layer build_model() (fits easily on 127 GiB H200!).
    _orig_build_block = VllmDS41Model._build_block
    def _build_block_cpu_offload(self, config, index, attention, mlp):
        blk = _orig_build_block(self, config, index, attention, mlp)
        if not Z.offload_block_at_build(args.low_host_mem):
            return blk.to(device)                      # low-host-mem: impl_cfg device is cpu, so move each built block to this rank's GPU
        blk.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return blk
    VllmDS41Model._build_block = _build_block_cpu_offload

    t0 = time.time()
    model_cfg = vllm_proto.build_model_config(args.src_model)
    head_dtype = "float32" if args.mode == "xvendor" else "bfloat16"
    impl_cfg = vllm_proto.ImplConfig(
        parallel=ParallelConfig(ep=args.ep, cp=1, pp=1),
        device="cpu",
        dtype=torch.bfloat16,
        hf_path=args.src_model,
        initialize_weights=False,
        prefetch_weights=True,
        shard_engram=True,
        recompute="full",
        optimizer=None,
        deterministic_mode=True,
        attention_backend_override="none" if args.mode == "xvendor" else "cudnn",
        attention_deterministic_backward=False,
        attention_core="flashmla",
        head_dtype=head_dtype,
    )
    # The constructor ends with self.to(device=impl.device) (lite/model.py:128), which would pull every block back to the host.
    # With low-host-mem that one move skips `layers` (already on this rank's GPU); everything else still goes to the CPU.
    _had_to = "to" in VllmDS41Model.__dict__
    _orig_to = VllmDS41Model.to
    def _to_except_layers(self, *a, **k):
        # only a plain device move may skip `layers`: any dtype (or other) argument would leave the blocks uncast
        dev_only = (not a and set(k) == {"device"}) or (len(a) == 1 and not k and isinstance(a[0], (str, torch.device)))
        if not dev_only:
            raise RuntimeError(f"--low-host-mem: model.to({a}, {k}) is not a device-only move; refusing to skip `layers`")
        layers = self._modules["layers"]
        self._modules["layers"] = torch.nn.ModuleDict()   # same key, so the module order is unchanged
        try:
            return _orig_to(self, *a, **k)
        finally:
            self._modules["layers"] = layers
    if args.low_host_mem:
        VllmDS41Model.to = _to_except_layers
    try:
        bundle = vllm_proto.build_model(model_cfg, impl_cfg=impl_cfg)
    finally:
        if args.low_host_mem:
            if _had_to:
                VllmDS41Model.to = _orig_to
            else:
                del VllmDS41Model.to
    if args.low_host_mem:
        _trim_host_mem()
        torch.cuda.empty_cache()
        print(f"[rank {rank}] built: host RSS {Z.host_rss_gib():.1f} GiB, GPU {torch.cuda.memory_allocated()/2**30:.1f} GiB, "
              f"layer devices {sorted({str(q.device) for q in bundle.chunks[0].layers.parameters()})}", flush=True)
    model = bundle.chunks[0]
    ps = bundle.parallel_state
    resident_layers: set[int] = set()

    def _load_and_place():
        vllm_proto.load_hf_weights(model, args.src_model, model_cfg, ps)
        # Keep resident small modules (and optional first N Transformer blocks) on GPU; remaining blocks stream 1-by-1
        model.embed.to(device)
        model.norm.to(device)
        model.head.to(device)
        if getattr(model, "hash", None) is not None:
            model.hash.to(device)
        move_engrams_to_cuda_keep_tables_cpu(model)
        for lidx in range(min(args.gpu_resident_layers, len(model.layers))):
            model.layers[str(lidx)].to(device)
            resident_layers.add(lidx)
        _trim_host_mem()
        torch.cuda.empty_cache()

    if args.low_host_mem:
        probs = Z.low_mem_preload_verdict(Z.mem_available_gib(), Z.host_rss_gib())
        allp: list = [None] * world
        dist.all_gather_object(allp, probs, group=ctl)
        if any(allp):
            raise SystemExit(f"REFUSED --low-host-mem before loading: {[x for x in allp if x][:3]}")
        # load_hf_weights has no collectives (checkpoint.py / row_reader.py, READ), so ranks can take turns.
        Z.in_turn(rank, world, _load_and_place, barrier=lambda: dist.barrier(group=ctl),
                  log=lambda m: print(f"[rank {rank}] {m} host RSS {Z.host_rss_gib():.1f} GiB", flush=True))
    else:
        _load_and_place()
    dist.barrier()
    load_s = time.time() - t0
    if rank == 0:
        print(f"[mLite 552B] Loaded {len(model.layers)}L model (EP={args.ep}, mode={args.mode}, head={head_dtype}, gpu_resident_layers={len(resident_layers)}) in {load_s:.1f}s, resident GPU={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)


    # ---- A3 trainable set, A2 optimizer, A6 delta chain
    trainable = Z.select_trainable(model, Z.TrainableSpec(last_k_experts=args.last_k_experts,
                                                           freeze_head=not args.train_head, freeze_embed=args.freeze_embed))
    trained_names = set(trainable["dense"]) | set(trainable["expert"])
    named = [(n, p) for n, p in Z.iter_named_params(model) if n in trained_names]
    opt = Z.ZmAdamW(named, Z.TorchComm(), beta1=beta1, beta2=beta2, eps=args.eps, weight_decay=args.wd,
                    max_grad_norm=args.clip, state_device="cpu", compute_device=device)
    export_spec = DeepseekV41WeightSpec(model_cfg)
    chain = None if args.skip_export else Z.DeltaChain(args.src_model, rank)
    cfg = dict(clip_low=args.clip_ratio_low, clip_high=args.clip_ratio_high)
    if rank == 0:
        n_dense = sum(p.numel() for n, p in named if not Z.is_expert_name(n))
        n_exp = sum(p.numel() for n, p in named if Z.is_expert_name(n))
        print(f"[zm] trainable: {len(trainable['dense'])} dense tensors ({n_dense/1e9:.2f} B), {len(trainable['expert'])} expert "
              f"tensors ({n_exp/1e9:.2f} B per rank), frozen {len(trainable['frozen'])}; optimizer state "
              f"{opt.state_bytes()/2**30:.1f} GiB host per rank; head {'trainable' if args.train_head else 'FROZEN'}", flush=True)
        print(f"[zm] RESULT LIMITS: sequences <= {args.seq_cap} tokens; candidate-block pass NOT implemented (both sides)", flush=True)
        out_root.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    def fail(k: int, stage: str, problems: list[str], code: int = 3, extra: dict | None = None):
        """Every ranks reaches this with the same problems (they come from reduced values): write the record, stop."""
        if rank == 0:
            (out_root / f"step_{k:04d}_FAILED.json").write_text(json.dumps({"step": k, "stage": stage, "problems": problems,
                                                                           **(extra or {})}, indent=1))
            print(f"[step {k}] STOP at {stage}: " + "; ".join(problems[:3]), flush=True)
        dist.barrier()
        sys.exit(code)

    def dense_agree(k: int, when: str):
        digest = Z.dense_digest(Z.dense_named_params(model), device=device)
        allg = [None] * world
        dist.all_gather_object(allg, digest, group=ctl)
        problems = Z.digests_agree(allg)
        if problems:
            fail(k, f"dense parameters across ranks ({when})", problems, extra={"digests": allg})
        return digest

    # identity of the weights the trainer holds: release, then release + delta 1, ... (order matters)
    release_id = Z.release_id(args.src_model)
    chain_ids = [release_id]
    dense_agree(0, "start")

    for it in range(args.steps):
        k = it                                   # --start-step is refused above: no resume, the run starts from the release
        lr = lrs[min(it, len(lrs) - 1)]
        move_only = (it == 0 and lr >= 1e-4)
        t_step = time.time()
        path = wait_for_batch(batch_dir, k, rank, args.wait_timeout, ctl)
        obj = json.loads(path.read_text())
        problems = Z.check_batch_identity(obj, k, chain_ids[k]) + DR.compare_route(dense_info, obj.get("dense_route"))
        if problems:
            fail(k, "batch identity", problems, extra={"batch": str(path)})
        try:
            batch = load_batch(obj, args.seq_cap, allow_zero_adv=args.allow_zero_advantages)
        except (ValueError, AssertionError) as e:
            fail(k, "batch content", [str(e)])
        lengths = [len(s["ids"]) for s in batch]
        shards = Z.shard_sequences(lengths, world)
        assert sorted(i for s in shards for i in s) == list(range(len(batch)))
        n_global = float(sum(sum(s["mask"]) for s in batch))

        # --- gate: trainer forward vs rollout bits, sharded (different packing than the rollout's: batch invariance test)
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
        ev = eval_shard(model, ps, batch, shards[rank], device, resident_layers)
        gathered = [None] * world
        dist.all_gather_object(gathered, ev, group=ctl)
        allev = {sid: v for d in gathered for sid, v in d.items()}
        problems, gstat = Z.gate_verdict(allev, batch, n_global)
        n_tok, n_diff = gstat["checked"], gstat["diffs"]
        gate_s, gate_peak = time.time() - t0, torch.cuda.max_memory_allocated() / 2**30
        if rank == 0:
            print(f"[step {k}] GATE bit_diffs={n_diff}/{n_tok} of {int(n_global)} tokens over {len(allev)}/{len(batch)} sequences "
                  f"(eval {gate_s:.1f}s, peak {gate_peak:.1f} GiB)", flush=True)
        if problems and not args.continue_on_mismatch:
            fail(k, "gate", problems, extra={"per_sequence": {s: {"diffs": v["diffs"], "n": v["n"], "first_trainer": v["trainer_u32"][:4]}
                                                              for s, v in allev.items() if v.get("diffs")}})

        # --- train: micro-batches, GRPO loss, backward (grads accumulate)
        per_rank = Z.equalize_microbatch_count([Z.make_microbatches(s, lengths, args.max_tokens_per_microbatch) for s in shards])
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
        model.train()
        tr = train_micro_batches(model, ps, batch, per_rank[rank], n_global, device, resident_layers, cfg)
        torch.cuda.synchronize(); fb_s, fb_peak = time.time() - t0, torch.cuda.max_memory_allocated() / 2**30
        # --- checks that must pass BEFORE the optimizer step: reduced over ranks, so every rank decides the same way
        sums = torch.tensor([tr["loss_local"], tr["tokens_local"], tr["train_fwd_bit_diffs_local"]], dtype=torch.float64, device=device)
        dist.all_reduce(sums)
        problems = Z.train_verdict(float(sums[0]), float(sums[1]), float(sums[2]), n_global)
        if problems and not args.continue_on_mismatch:
            fail(k, "training forward (before the optimizer step)", problems)
        t0 = time.time()
        try:
            info = opt.step(lr)
        except Z.NonFiniteGradient as e:
            fail(k, "optimizer (before the update)", [str(e)])
        if DR.enabled():   # masters changed: drop every encoding and BF16 fold (a stale fold raises DR.StaleFold)
            importlib.import_module("megatron.lite.model.deepseek_v41.vllm.weights").clear()
            DR.new_step(k + 1)
        torch.cuda.synchronize(); opt_s = time.time() - t0
        dense_agree(k, "after the update")
        # --- export (patches relative to the previous export)
        t0 = time.time()
        exp_info = None
        if chain is not None:
            exp_info = export_updated(model, trained_names, export_spec, ps, chain, out_root / f"delta_v{k + 1:04d}", k + 1,
                                      device, args.delta_compression, rank)
        exp_s = time.time() - t0
        allx = [None] * world
        dist.all_gather_object(allx, group=ctl, obj=None if exp_info is None else {"tensors": exp_info["tensors"], "bytes": exp_info["compressed_bytes"],
                                                                     "raw": exp_info["raw_target_bytes"], "files": exp_info["files"]})
        merged = {}
        for x in allx:
            if x:
                merged.update(x["tensors"])
        manifest = Z.manifest_sha(merged)
        counts = Z.count_changes(merged)
        if chain is not None:
            problems = Z.change_verdict(counts)
            if problems:
                fail(k, "no change on the release grid", problems, code=4, extra={"counts": counts, "lr": lr,
                     "hint": "zero advantages (no group with different rewards), LR too small for the FP4/FP8 grid, or a dead optimizer"})
        # --- negative control: the OLD rollout's bits vs the UPDATED trainer on the same batch must differ
        stale = None
        if chain is not None and not args.no_stale_control:
            ev2 = eval_shard(model, ps, batch, shards[rank], device, resident_layers)
            g2 = [None] * world
            dist.all_gather_object(g2, ev2, group=ctl)
            allev2 = {sid: v for d in g2 for sid, v in d.items()}
            sd = sum(sum(a != b for a, b in zip(v["trainer_u32"], s["u32"])) for s in batch for v in [allev2[s["id"]]])
            problems = Z.stale_verdict(sd, int(n_global))
            stale = {"tokens_differing": sd, "tokens": int(n_global)}
            if problems:
                fail(k, "stale-weights control", problems, code=4, extra=stale)
        chain_ids.append(Z.chain_id(chain_ids[k], manifest))
        if rank == 0:
            done = {
                "step": k, "weights_version_before": k, "weights_id_before": chain_ids[k],
                "weights_version_after": k + 1, "weights_id_after": chain_ids[k + 1],
                "lr": lr, "lr_note": "MOVE_ONLY: 1e-4 only to make the weights move" if move_only else "",
                "gate": {"bit_diffs": n_diff, "tokens": n_tok, "sequences": len(allev), "tokens_in_batch": int(n_global)},
                "loss_global": float(sums[0]), "tokens_global": int(sums[1]), "train_fwd_bit_diffs": int(sums[2]),
                "logp_max_abs_gap_rank0": tr["logp_max_abs_gap"], "clipfrac_rank0": tr["clipfrac"],
                "grad_norm": info["grad_norm"], "clip_coef": info["clip_coef"], "micro_batches": len(per_rank[rank]),
                "delta_dir": f"delta_v{k + 1:04d}", "delta_tensors": len(merged), "manifest_sha256": manifest,
                "changed": counts, "stale_control": stale,
                "delta_compressed_bytes": sum(x["bytes"] for x in allx if x), "delta_raw_bytes": sum(x["raw"] for x in allx if x),
                "seconds": {"gate_eval": round(gate_s, 1), "fwd_bwd": round(fb_s, 1), "optimizer": round(opt_s, 1),
                            "export": round(exp_s, 1), "step_total": round(time.time() - t_step, 1)},
                "gpu_peak_gib": {"gate": round(gate_peak, 1), "fwd_bwd": round(fb_peak, 1)},
                "host_optimizer_state_gib_per_rank": round(opt.state_bytes() / 2**30, 1),
                "limits": {"seq_cap": args.seq_cap, "candidate_block_pass": "not implemented"},
                "trainable": {"dense_tensors": len(trainable["dense"]), "expert_tensors": len(trainable["expert"]), "head_frozen": not args.train_head},
                "patches": patch_report, "dense_route": dense_info, "dense_route_stats": DR.stats(),
            }
            if chain is not None:
                (out_root / f"delta_v{k + 1:04d}").mkdir(parents=True, exist_ok=True)
                (out_root / f"delta_v{k + 1:04d}" / "manifest.json").write_text(json.dumps({
                    "step": k + 1, "weights_version": k + 1, "prev_weights_id": chain_ids[k], "weights_id": chain_ids[k + 1],
                    "dense_route": dense_info, "manifest_sha256": manifest, "tensors": merged}, indent=1))
            tmp = out_root / f"step_{k:04d}_done.json.tmp"
            tmp.write_text(json.dumps(done, indent=1)); tmp.rename(out_root / f"step_{k:04d}_done.json")
            print(f"[step {k}] DONE loss={done['loss_global']:.6f} gnorm={info['grad_norm']:.4f} lr={lr:g}"
                  f"{' (MOVE_ONLY)' if move_only else ''} changed: dense {counts['dense']}, fp4 {counts['fp4_expert_codes']}, total {counts['total']}; "
                  f"stale control {stale['tokens_differing'] if stale else 'skipped'}/{int(n_global)} differ; "
                  f"{done['delta_compressed_bytes']/2**20:.1f} MiB total {done['seconds']['step_total']}s weights id {chain_ids[k + 1][:12]}", flush=True)
        dist.barrier()
        _trim_host_mem(); torch.cuda.empty_cache()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
