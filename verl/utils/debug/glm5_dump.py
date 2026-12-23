"""Env-gated evidence dumps for the GLM-5 slice consistency runs (GLM5_DUMP_DIR set).

Read-only observers: they hash/compare/save tensors and never change what verl computes.
Call sites: ray_trainer.fit (after rollout, after old_log_prob), engine_workers
(actor loss fn wrapper, weight-sync generator wrapper).
"""

import hashlib
import json
import os
import time

import torch

DIR = os.environ.get("GLM5_DUMP_DIR")
_VERSION = {"v": None}


def set_version(v):
    """The policy version the trainer's next loss forwards run at (lag 0: the version of the rollout they score)."""
    _VERSION["v"] = v


def enabled():
    return bool(DIR)


def _write(name, obj):
    print(f"GLM5_DUMP {name} " + json.dumps(obj, default=str)[:1500], flush=True)
    try:
        os.makedirs(DIR, exist_ok=True)
        path = os.path.join(DIR, name)
        tmp = f"{path}.{os.uname().nodename}.{os.getpid()}.tmp"  # pids repeat across containers
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=1, default=str)
        os.replace(tmp, path)
    except OSError as e:
        print(f"GLM5_DUMP_WRITE_FAIL {name} {e!r}", flush=True)


def bits_cmp(a, b, mask):
    w = min(a.shape[-1], b.shape[-1], mask.shape[-1])
    dtypes = [str(a.dtype), str(b.dtype)]
    a, b, m = a[..., :w].float().cpu(), b[..., :w].float().cpu(), mask[..., :w].bool().cpu()
    extra = int(mask[..., w:].bool().sum()) if mask.shape[-1] > w else 0
    av, bv = a[m].contiguous(), b[m].contiguous()
    eq = av.view(torch.int32) == bv.view(torch.int32)
    return dict(
        n_tokens=int(m.sum()),
        n_diff=int((~eq).sum()),
        n_finite=int((torch.isfinite(av) & torch.isfinite(bv)).sum()),
        dtypes=dtypes,
        bitwise_equal=bool(eq.all()) and extra == 0,
        mask_tokens_beyond_width=extra,
        max_abs=float((av - bv).abs().max()) if av.numel() else 0.0,
    )


# ----------------------------------------------------------------------------- actor worker side
class CaptureLoss:
    """Wraps verl's ppo_loss: records the grad-mode log_probs and compares them, bitwise, with the
    batch's rollout_log_probs and old_log_probs on the response mask, then calls the real loss."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def __call__(self, model_output, data, dp_group=None):
        from verl.workers.utils.padding import no_padding_2_padding

        lp = no_padding_2_padding(model_output["log_probs"], data).detach()
        keys = [k for k in ("response_mask", "old_log_probs", "rollout_log_probs") if k in data.keys()]
        sel = data.select(*keys).to_padded_tensor()
        self.calls += 1
        mask = sel["response_mask"]
        rec = dict(call=self.calls, pid=os.getpid(), version=_VERSION["v"], t=time.time(), n_seqs=int(lp.shape[0]),
                   grad_enabled=torch.is_grad_enabled(), requires_grad=bool(model_output["log_probs"].requires_grad))
        if "rollout_log_probs" in sel.keys():
            rec["grad_fwd_vs_rollout"] = bits_cmp(lp, sel["rollout_log_probs"], mask)
        ids = data["input_ids"]
        rec["seq_lens"] = ids.offsets().diff().tolist() if ids.is_nested else [int(ids.shape[-1])] * int(ids.shape[0])
        rec["grad_fwd_vs_old"] = bits_cmp(lp, sel["old_log_probs"], mask)
        tag = f"lossfwd_{os.uname().nodename}_{os.getpid()}_{self.calls}"
        if os.environ.get("GLM5_DUMP_LOSS_PT", "1") == "1":
            try:
                torch.save(dict(lp=lp.float().cpu(), **{k: sel[k].cpu() for k in sel.keys()}),
                           os.path.join(DIR, tag + ".pt"))
            except (OSError, RuntimeError) as e:
                print(f"GLM5_DUMP_WRITE_FAIL {tag}.pt {e!r}", flush=True)
        _write(tag + ".json", rec)
        return self.inner(model_output=model_output, data=data, dp_group=dp_group)


_SERVED = {}


def moved_weights(served, step, rank):
    """Per weight class, how many of the tensors the rollout serves changed since the last sync."""
    count, still = {}, []
    for name, digest in served.items():
        kind = ".".join(p for p in name.split(".")[-3:] if not p.isdigit())
        c = count.setdefault(kind, [0, 0])
        c[1] += 1
        if name in _SERVED:
            c[0] += digest != _SERVED[name]
    if _SERVED:
        print(f"GLM5_MOVED step={step} rank={rank} " + json.dumps(count), flush=True)
    _SERVED.clear()
    _SERVED.update(served)


_EXPERT = {}


def moved_expert_bytes(megas, step, rank):
    """Changed bytes of the fused expert tensors of the first, middle and last MoE layer since the last sync."""
    megas = list(megas)
    for i in sorted({0, len(megas) // 2, len(megas) - 1}):
        for name, t in megas[i].named_parameters():
            now, key = t.detach().contiguous().view(torch.uint8).cpu(), f"{megas[i].prefix}.{name}"
            if key in _EXPERT:
                print(f"GLM5_MOVED_BYTES step={step} rank={rank} {key} {int((now != _EXPERT[key]).sum())}/{now.numel()}",
                      flush=True)
            _EXPERT[key] = now


_SYNC = {"n": 0}


def hashed_weights(per_tensor_param, engine, global_steps):
    """Pass-through generator over the tensors the trainer streams to the rollout; writes the
    per-key sha256 manifest (and the trainer base checksum) when exhausted."""
    _SYNC["n"] += 1
    n = _SYNC["n"]
    manifest = {}
    t0 = time.time()
    for name, t in per_tensor_param:
        manifest[name] = hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
        yield name, t
    content_id = hashlib.sha256("".join(f"{k}={manifest[k]};" for k in sorted(manifest)).encode()).hexdigest()
    _write(f"sent_manifest_{n}.json", dict(sync=n, global_steps=global_steps, n_tensors=len(manifest),
                                            content_id=content_id, seconds=round(time.time() - t0, 2),
                                            base=base_checksum(engine) if os.environ.get("GLM5_DUMP_BASE") == "1"
                                            else None, manifest=manifest))


def base_checksum(engine):
    model = engine.handle._extras["model_chunks"][0]
    chunk = 1 << 26
    w = (torch.arange(chunk, device="cuda", dtype=torch.int64) % 65521) + 1
    acc = []
    items = [(n, t) for n, t in list(model.named_parameters()) + list(model.named_buffers()) if not n.startswith("lora.")]
    for _, t in sorted(items, key=lambda x: x[0]):
        u = t.detach().contiguous().view(-1).view(torch.uint8)
        s1 = s2 = 0
        for i in range(0, u.numel(), chunk):
            c = u[i : i + chunk].to(torch.int64)
            s1 += int(c.sum())
            s2 += int((c * w[: c.numel()]).sum())
        acc.append(f"{s1}:{s2}")
    return dict(n_tensors=len(acc), digest=hashlib.sha256("|".join(acc).encode()).hexdigest())


def prompt_sha(batch):
    """sha256 of the prompt batch the dataloader produced (token ids if present, else the raw prompts)."""
    h = hashlib.sha256()
    if batch.batch is not None and "input_ids" in batch.batch.keys():
        h.update(batch.batch["input_ids"].cpu().contiguous().numpy().tobytes())
    else:
        h.update(repr([list(map(repr, batch.non_tensor_batch.get(k, []))) for k in ("raw_prompt_ids", "raw_prompt")]).encode())
    return h.hexdigest()


def save_gen(path, gen_output, batch):
    import pickle

    tmp = path + f".{os.uname().nodename}.{os.getpid()}.tmp"
    sha = prompt_sha(batch)
    with open(tmp, "wb") as f:
        pickle.dump(dict(gen=gen_output, uid=batch.non_tensor_batch["uid"], prompt_sha=sha), f)
    os.replace(tmp, path)
    print(f"GLM5_SAVE_GEN {path} n={len(gen_output)} prompt_sha={sha}", flush=True)


def load_gen(path, batch):
    """The saved generation output; the prompt batch takes the saved uids (same prompts, data.shuffle False)."""
    import pickle

    with open(path, "rb") as f:
        d = pickle.load(f)
    if len(d["uid"]) != len(batch.non_tensor_batch["uid"]):
        raise RuntimeError(f"replay {path}: {len(d['uid'])} prompts, batch has {len(batch.non_tensor_batch['uid'])}")
    sha = prompt_sha(batch)
    if sha != d.get("prompt_sha"):
        raise RuntimeError(f"replay {path}: this run's prompt batch differs from the saved one (data cursor)")
    batch.non_tensor_batch["uid"] = d["uid"]
    print(f"GLM5_REPLAY_GEN {path} n={len(d['gen'])} prompt_sha={sha}", flush=True)
    return d["gen"]


# ----------------------------------------------------------------------------- vLLM worker side
def inspect_registered_lora(worker, keys, out_path, lora_id=123, lora_b_scale=1.0):
    """In each vLLM worker: sha256 of the adapter tensors ``add_lora`` registered (what the next request
    activates). Written per DP rank (``<out_path>.dp<r>``) on the worker's node."""
    dp = int(worker.model_runner.vllm_config.parallel_config.data_parallel_rank)
    reg = worker.model_runner.lora_manager._adapter_manager._registered_adapters
    out = {}
    model = reg.get(lora_id)
    if model is not None:
        by_tail = {m.split("layers.", 1)[-1]: w for m, w in model.loras.items()}
        for key in keys:
            body = key.split("language_model.layers.", 1)[1]
            path, ab = body.rsplit(".lora_", 1)
            ab = ab.split(".")[0]
            w, t = by_tail.get(path), None
            if w is not None:
                t = w.lora_a if ab == "A" else w.lora_b
            elif path.endswith((".gate_proj", ".up_proj")):
                packed = by_tail.get(path.rsplit(".", 1)[0] + ".gate_up_proj")
                if packed is not None:
                    t = (packed.lora_a if ab == "A" else packed.lora_b)[0 if path.endswith(".gate_proj") else 1]
            if t is not None and ab == "B" and lora_b_scale != 1.0:
                t = t / lora_b_scale  # vLLM stores alpha/r * B (exact for a power-of-two ratio)
            out[key] = None if t is None else hashlib.sha256(
                t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    rep = {"dp_rank": dp, "missing": model is None, "buffers": out, "loras": sorted(worker.list_loras()),
           "pid": os.getpid()}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(f"{out_path}.dp{dp}", "w") as f:
        json.dump(rep, f)
    return True


def inspect_lora(worker, keys, out_path):
    """In the vLLM worker: sha256 of the BF16 stacked LoRA buffers per PEFT key (C8 _inspect)."""
    lm = worker.model_runner.model.language_model.model
    out = {}
    for key in keys:
        body = key.split("language_model.layers.", 1)[1]
        slot, rest = body.split(".", 1)
        path, ab = rest.rsplit(".lora_", 1)
        ab = ab.split(".")[0]
        parent, leaf = path.rsplit(".", 1)
        packed = leaf in ("gate_proj", "up_proj")
        mod = lm.layers[int(slot)].get_submodule(parent + ".gate_up_proj" if packed else path)
        idx = (0 if leaf == "gate_proj" else 1) if packed else 0
        stacked = mod.lora_a_stacked if ab == "A" else mod.lora_b_stacked
        buf = stacked[idx][0, 0].contiguous()
        out[key] = [hashlib.sha256(buf.view(torch.uint8).cpu().numpy().tobytes()).hexdigest(), str(buf.dtype),
                    list(buf.shape), type(mod).__name__]
    rep = {"buffers": out, "loras": sorted(worker.list_loras()), "pid": os.getpid()}
    with open(out_path, "w") as f:
        json.dump(rep, f)
    return True


# ----------------------------------------------------------------------------- trainer driver side
def after_generate(trainer):
    """Before the replicas sleep: vLLM's loaded LoRA buffers vs the last manifest the actor sent."""
    import glob

    import ray
    from omegaconf import OmegaConf

    if OmegaConf.select(trainer.config, "actor_rollout_ref.actor.engine.runtime_config.impl_cfg.full_weight"):
        return  # full-weight sync: update_weights' load proof already compares the served bytes
    step = trainer.global_steps
    mans = sorted(glob.glob(os.path.join(DIR, "sent_manifest_*.json")), key=lambda p: int(p.rsplit("_", 1)[1][:-5]))
    if not mans:
        _write(f"loaded_step{step}.json", dict(step=step, error="no manifest"))
        return
    sent = json.load(open(mans[-1]))
    keys = sorted(sent["manifest"])
    if os.environ.get("GLM5_DUMP_REGISTERED") == "1":
        res = {}
        for r, replica in enumerate(trainer.checkpoint_manager.replicas):
            out = os.path.join(DIR, f"registered_step{step}_r{r}")
            mc = trainer.config.actor_rollout_ref.model
            scale = float(mc.lora_alpha) / float(mc.lora_rank)
            ray.get(replica.servers[0].collective_rpc.remote(inspect_registered_lora, args=(keys, out),
                                                             kwargs={"lora_b_scale": scale}))
            for f in sorted(glob.glob(out + ".dp*")):  # this node's DP ranks; the others stay on their node
                rep = json.load(open(f))
                mism = [k for k in keys if rep["buffers"].get(k) != sent["manifest"][k]]
                res[f"r{r}dp{rep['dp_rank']}"] = dict(n_keys=len(keys), n_mismatch=len(mism), missing=rep["missing"],
                                                    first_mismatch=mism[:3], loras=rep["loras"], pid=rep["pid"])
        _write(f"registered_step{step}.json", dict(step=step, sent_manifest=os.path.basename(mans[-1]),
                                                   sent_content_id=sent["content_id"], ranks=res))
        return
    res = {}
    for r, replica in enumerate(trainer.checkpoint_manager.replicas):
        for s, server in enumerate(replica.servers):
            out = os.path.join(DIR, f"loaded_raw_step{step}_r{r}_s{s}.json")
            ray.get(server.collective_rpc.remote(inspect_lora, args=(keys, out)))
            rep = json.load(open(out))
            loaded = {k: v[0] for k, v in rep["buffers"].items()}
            mism = [k for k in keys if loaded.get(k) != sent["manifest"][k]]
            lid = hashlib.sha256("".join(f"{k}={loaded[k]};" for k in sorted(loaded)).encode()).hexdigest()
            res[f"r{r}s{s}"] = dict(n_keys=len(keys), n_mismatch=len(mism), first_mismatch=mism[:3], loaded_content_id=lid,
                                    ids_equal=lid == sent["content_id"], loras=rep["loras"], engine_pid=rep["pid"],
                                    module_classes=sorted({v[3] for v in rep["buffers"].values()}))
    _write(f"loaded_step{step}.json", dict(step=step, sent_manifest=os.path.basename(mans[-1]),
                                           sent_content_id=sent["content_id"], replicas=res))


def after_old_log_prob(trainer, batch):
    step = trainer.global_steps
    b = batch.batch
    mask = b["response_mask"]
    rec = dict(step=step, n_seqs=int(mask.shape[0]), response_tokens=int(mask.sum()))
    if "rollout_log_probs" in b.keys():
        rec["old_log_prob_vs_rollout"] = bits_cmp(b["old_log_probs"], b["rollout_log_probs"], mask)
    lens = mask.sum(-1).tolist()
    rec["resp_len_min_max"] = [min(lens), max(lens)]
    rec["max_response_length"] = int(mask.shape[-1])
    save = {k: b[k].cpu() for k in ("responses", "response_mask", "old_log_probs", "rollout_log_probs", "prompts",
                                     "attention_mask") if k in b.keys()}
    torch.save(save, os.path.join(DIR, f"batch_step{step}.pt"))
    _write(f"oldlp_step{step}.json", rec)
