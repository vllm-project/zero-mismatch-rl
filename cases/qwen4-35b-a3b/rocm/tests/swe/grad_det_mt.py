"""Multi-turn gradient-determinism gate: full-model fwd+bwd grad determinism at multi-turn lengths with OBSERVATION-MASKED loss, one GPU,
real weights, grad ckpt. Also the trainer MEMORY probe at 32K (peak allocated/reserved per run).

Sequences: --lens (random token ids, synthetic turn structure) or --e1 <multi-turn set> (real token streams and
loss_mask from the rollout). Loss = SkyRL-style token mean over assistant tokens with non-uniform weights:
  loss = -(lp * w * mask).sum() / mask.sum()
Checks (GATE PASS needs all):
  1. run0 == run1 bitwise: loss, per-token logprobs, every grad; all grads finite.
  2. --perturb-obs: one more run with the TARGET ids at mask-0 positions replaced by random ids. Grads must be
     bitwise equal to run0 (masked tokens contribute exactly nothing, no NaN/inf leak through 0-weights), and the
     logprobs at mask-1 positions must be bitwise equal too.
Synthetic turn structure for --lens: prompt 1024 tokens (mask 0), then alternating assistant spans (--asst, mask 1)
and observation spans (--obs, mask 0), seeded.
"""
import argparse, json, time

import torch

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, help="HF model dir, e.g. /path/to/Qwen4-35B-A3B")
p.add_argument("--lens", default="32767")
p.add_argument("--e1", default="", help="multi-turn E1 set: use its seqs (prompt+response ids, loss_mask)")
p.add_argument("--e1-mbtok", type=int, default=32768, help="with --e1: take the first seqs up to this many tokens")
p.add_argument("--e1-longest", action="store_true", help="with --e1: take the longest seqs first")
p.add_argument("--asst", type=int, default=600)
p.add_argument("--obs", type=int, default=1500)
p.add_argument("--runs", type=int, default=2)
p.add_argument("--perturb-obs", action="store_true")
a = p.parse_args()

from megatron.lite.model.qwen4.config import Qwen4Config
from megatron.lite.model.qwen4.model import Qwen4ForCausalLM
from megatron.lite.model.qwen4.checkpoint import load_qwen4_from_hf

dev = torch.device("cuda")
g = torch.Generator().manual_seed(1)
fulls, masks = [], []   # full token streams; mask over TARGET positions (len = len(full) - 1)
if a.e1:
    n = 0
    _seqs = json.load(open(a.e1))["seqs"]
    if a.e1_longest:
        _seqs = sorted(_seqs, key=lambda d: -(len(d["prompt_ids"]) + len(d["response_ids"])))
    for d in _seqs:
        L = len(d["prompt_ids"]) + len(d["response_ids"]) - 1
        if fulls and n + L > a.e1_mbtok:
            break
        fulls.append(torch.tensor(d["prompt_ids"] + d["response_ids"]))
        lm = d.get("loss_mask", [1] * len(d["response_ids"]))
        masks.append(torch.tensor([0.0] * (len(d["prompt_ids"]) - 1) + [float(x) for x in lm]))
        n += L
else:
    for L in [int(x) for x in a.lens.split(",")]:
        fulls.append(torch.randint(1000, 100000, (L + 1,), generator=g))
        m, pos, asst = torch.zeros(L), min(1023, L), True
        while pos < L:
            span = int(torch.randint(a.asst // 2, a.asst * 3 // 2 + 1, (1,), generator=g)) if asst else \
                   int(torch.randint(a.obs // 4, a.obs * 2 + 1, (1,), generator=g))
            if asst:
                m[pos:pos + span] = 1.0
            pos += span; asst = not asst
        if m.sum() == 0:
            m[-1] = 1.0
        masks.append(m)
lens = [f.numel() - 1 for f in fulls]
inp = torch.cat([f[:-1] for f in fulls]).to(dev)
tgt = torch.cat([f[1:] for f in fulls]).to(dev)
pos = torch.cat([torch.arange(n) for n in lens]).to(dev)
cu = torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int32, device=dev)
mask = torch.cat(masks).to(dev)
sel = mask.bool()
print(f"T={inp.numel()} seqs={len(lens)} max_len={max(lens)} assistant={int(mask.sum())} obs={int((1-mask).sum())}",
      flush=True)

cfg = Qwen4Config.from_hf_dir(a.model)
with torch.device(dev):
    model = Qwen4ForCausalLM(cfg)
load_qwen4_from_hf(model, a.model, device=dev, shared_ple_shm=False)
model.train(); model.gradient_checkpointing_enable()
wts_base = torch.linspace(0.5, 1.5, inp.numel(), device=dev)
gp = torch.Generator(device="cpu").manual_seed(7)
perturbed = torch.where(sel.cpu(), tgt.cpu(), torch.randint(1000, 100000, tgt.shape, generator=gp)).to(dev)


def step(targets):
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    lp, _ = model(inp, pos, cu, target_ids=targets)
    loss = -(lp.float() * wts_base * mask).sum() / mask.sum()
    loss.backward()
    torch.cuda.synchronize()
    grads = {n: q.grad.detach().to("cpu", copy=True) for n, q in model.named_parameters() if q.grad is not None}
    nonfinite = [n for n, gr in grads.items() if not torch.isfinite(gr).all()]
    info = {"s": round(time.time() - t0, 1), "loss": loss.item(), "grads": len(grads), "nonfinite": len(nonfinite),
            "peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 1),
            "peak_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 1)}
    return lp.detach().float().cpu(), grads, nonfinite, info


ok = True
ref_lp, ref_g, nf, info = step(tgt)
print("run 0", json.dumps(info), flush=True); ok &= not nf
for r in range(1, a.runs):
    lp, gr, nf, info = step(tgt)
    diff = [n for n in gr if not torch.equal(gr[n], ref_g[n])]
    res = {"run": r, **info, "logprobs_bitwise": torch.equal(lp, ref_lp), "grads_differ": len(diff),
           "differ_names": diff[:10], "missing": sorted(set(gr) ^ set(ref_g))[:5]}
    print(json.dumps(res), flush=True)
    ok &= not nf and not diff and res["logprobs_bitwise"] and not res["missing"]
if a.perturb_obs:
    lp, gr, nf, info = step(perturbed)
    diff = [n for n in gr if not torch.equal(gr[n], ref_g[n])]
    res = {"perturb_obs": True, **info, "asst_logprobs_bitwise": torch.equal(lp[sel.cpu()], ref_lp[sel.cpu()]),
           "grads_differ": len(diff), "differ_names": diff[:10]}
    print(json.dumps(res), flush=True)
    ok &= not nf and not diff and res["asst_logprobs_bitwise"]
print("GATE PASS" if ok else "GATE FAIL")
