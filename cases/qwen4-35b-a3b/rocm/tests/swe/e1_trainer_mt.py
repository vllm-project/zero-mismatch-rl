"""E1 trainer side for MULTI-TURN sets (SWE agent): trainer forward on the rollout's token stream, bitwise logprob
compare on ASSISTANT tokens only (loss_mask == 1). Observation tokens (tool/user turns, loss_mask 0) are context only.

Set format (mt_e1.py / mt_replay.py views write it; single-turn sets without loss_mask also work = all response tokens compared):
  {"meta": {...}, "seqs": [{"i", "prompt_ids", "response_ids", "response_lp_bits" (int32 bits of the fp32 rollout
   logprob, one per response token; any value at obs positions), "loss_mask" (0/1 per response token), ...}]}
Packing: --mbtok N packs sequences greedily up to N tokens per forward (as SkyRL max_tokens_per_microbatch);
--pack k packs k sequences. Run two packings: under BI the trainer must be invariant to its own packing.
Usage (trainer image, 1 GPU, forward only):
  python e1_trainer_mt.py --model-dir /path/to/Qwen4-35B-A3B --e1 <set>.json --mbtok 32768 --out <out>.json
"""
import argparse, json, time

import torch


def f32bits(t):
    return t.float().contiguous().view(torch.int32)


def groups(seqs, pack, mbtok):
    if not mbtok:
        return [seqs[s:s + pack] for s in range(0, len(seqs), pack)]
    out, cur, n = [], [], 0
    for d in seqs:
        L = len(d["prompt_ids"]) + len(d["response_ids"]) - 1
        if cur and n + L > mbtok:
            out.append(cur); cur, n = [], 0
        cur.append(d); n += L
    return out + ([cur] if cur else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--e1", required=True)
    ap.add_argument("--pack", type=int, default=1)
    ap.add_argument("--mbtok", type=int, default=0, help="pack by tokens (overrides --pack)")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from megatron.lite.model.qwen4.checkpoint import load_qwen4_from_hf
    from megatron.lite.model.qwen4.config import Qwen4Config
    from megatron.lite.model.qwen4.model import Qwen4ForCausalLM

    seqs = json.load(open(a.e1))["seqs"]
    cfg = Qwen4Config.from_hf_dir(a.model_dir)
    t0 = time.time()
    with torch.device("meta"):
        model = Qwen4ForCausalLM(cfg)
    model = model.to_empty(device="cuda")
    stats = load_qwen4_from_hf(model, a.model_dir, device="cuda", pin_ngram_table=True, shared_ple_shm=True)
    model.eval()
    print(f"loaded in {time.time()-t0:.0f}s: {stats}", flush=True)
    base = torch.cuda.memory_allocated()

    tot = mm = obs = 0
    max_abs = sum_abs = 0.0
    per_seq, peak, max_fwd = [], 0, 0
    for gi, group in enumerate(groups(seqs, a.pack, a.mbtok)):
        inp, tgt, pos, cu = [], [], [], [0]
        for d in group:
            full = torch.tensor(d["prompt_ids"] + d["response_ids"], dtype=torch.long)
            inp.append(full[:-1]); tgt.append(full[1:]); pos.append(torch.arange(full.numel() - 1))
            cu.append(cu[-1] + full.numel() - 1)
        ids = torch.cat(inp).cuda(); tg = torch.cat(tgt).cuda(); ps = torch.cat(pos).cuda()
        cus = torch.tensor(cu, dtype=torch.int32, device="cuda")
        torch.cuda.reset_peak_memory_stats(); t1 = time.time()
        with torch.no_grad():
            lp, _ = model.forward_logprobs(ids, ps, cus, tg, temperature=1.0, chunk_size=a.chunk)
        torch.cuda.synchronize()
        peak = max(peak, torch.cuda.max_memory_allocated()); max_fwd = max(max_fwd, ids.numel())
        lp = lp.float()
        for j, d in enumerate(group):
            n_p, n_r = len(d["prompt_ids"]), len(d["response_ids"])
            start = cu[j] + n_p - 1                        # position predicting response token 0
            t_lp = lp[start:start + n_r]
            r_bits = torch.tensor(d["response_lp_bits"], dtype=torch.int32, device="cuda")
            m = torch.tensor(d.get("loss_mask", [1] * n_r), dtype=torch.bool, device="cuda")
            assert r_bits.numel() == n_r and m.numel() == n_r, f"seq {d['i']}: lp_bits/loss_mask length != response"
            diff = (f32bits(t_lp) != r_bits) & m
            r_lp = r_bits.view(torch.float32)
            dabs = torch.where(m, (t_lp - r_lp).abs(), torch.zeros_like(t_lp))
            c, k = int(diff.sum()), int(m.sum())
            first = int(diff.nonzero()[0]) if c else -1
            ma = float(dabs.max()) if n_r else 0.0
            per_seq.append({"i": d["i"], "len": n_p + n_r, "assistant": k, "obs": n_r - k, "mismatch": c,
                            "max_abs": ma, "first": first})
            tot += k; obs += n_r - k; mm += c; max_abs = max(max_abs, ma); sum_abs += float(dabs.sum())
        print(f"  fwd {gi}: {ids.numel()} tok {time.time()-t1:.1f}s peak {peak/2**30:.1f} GiB, running mismatch {mm}/{tot}",
              flush=True)

    summary = {"e1": a.e1.split("/")[-1], "pack": a.pack, "mbtok": a.mbtok, "assistant_tokens": tot, "obs_tokens": obs,
               "bit_mismatch": mm, "frac": round(mm / max(tot, 1), 6), "max_abs": max_abs,
               "mean_abs": sum_abs / max(tot, 1), "seqs": len(per_seq), "max_seq_len": max(p["len"] for p in per_seq),
               "max_fwd_tokens": max_fwd, "weights_GiB": round(base / 2**30, 1), "peak_GiB": round(peak / 2**30, 1),
               "seqs_with_mismatch": sum(1 for p in per_seq if p["mismatch"])}
    print(json.dumps(summary))
    for p in per_seq:
        if p["mismatch"]:
            print("   ", p)
    if a.out:
        json.dump({"summary": summary, "per_seq": per_seq}, open(a.out, "w"))
    print("GATE PASS" if mm == 0 else "GATE FAIL")


if __name__ == "__main__":
    main()
