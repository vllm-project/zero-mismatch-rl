"""mt_replay.py: rollout-side multi-turn gate on REAL SkyRL SWE trajectories (q4swe Q4SWE_TRAJ_DUMP jsonl).

Record (q4swe generator.py _q4_dump): prompt_ids, response_ids, loss_mask, rollout_logprobs (floats, len == response),
turns = [{ctx, out, stop, seed}] per engine call, session, task_id, reward, end_reason.
Turn k of a trajectory = context full[:ctx_k] and output full[ctx_k : ctx_k + out_k], with full = prompt_ids + response_ids.
Pure token level (no tokenizer, no env, no sandbox): observations are already in the ids.

  check   : schema / consistency report (turn spans, mask, logprob lengths, ctx histogram, max length)
  views   : existing E1 schema, one seq per turn (prompt = context before the turn, response = the turn's output ids,
            response_lp_bits = SkyRL's rollout logprobs as f32 bits) -> e1_trainer_mt.py --e1
  replay  : teacher-forced seeded replay of every turn on a gate engine (same context ids, same per-turn seed, production
            params, max_tokens = out_k): the engine must regenerate the SAME ids with the SAME lp bits.
            Run against a prefix-cache OFF server (every turn = full prefill) and an ON server (turns in order -> hits).
  rescore : one prefill per trajectory (prompt_logprobs=0) vs the rollout logprobs on loss_mask=1 tokens (decode==prefill)
"""
import argparse, json, os, struct, sys, time, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

SP = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0, "min_tokens": 0}


def f32bits(x):
    return struct.unpack("<i", struct.pack("<f", float(x)))[0]


def post(url, body, timeout=7200):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def load(path):
    T = [json.loads(l) for l in open(path) if l.strip()]
    for j, d in enumerate(T):
        d["_j"] = j
        d["_full"] = d["prompt_ids"] + d["response_ids"]
    return T


def turns_of(d):
    """[(k, ctx, out, stop, seed, lp_bits)] for turns whose output lies inside the recorded ids."""
    P, full, lp, res = len(d["prompt_ids"]), d["_full"], d["rollout_logprobs"], []
    for k, t in enumerate(d.get("turns") or []):
        c, o = t["ctx"], t["out"]
        if c + o > len(full) or c < P:
            continue
        res.append((k, c, o, t.get("stop"), t.get("seed"), [f32bits(x) for x in lp[c - P:c - P + o]],
                    d["loss_mask"][c - P:c - P + o]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "views", "replay", "rescore"])
    ap.add_argument("dump")
    ap.add_argument("--url", default=os.environ.get("ENGINE_URL"),
                    help="vLLM OpenAI-compatible server, e.g. http://127.0.0.1:8000 (or env ENGINE_URL)")
    ap.add_argument("--served-name", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max-trajs", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.mode in ("replay", "rescore") and not a.url:
        ap.error("--url (or ENGINE_URL) is required for replay/rescore")
    T = load(a.dump)
    if a.max_trajs:
        T = T[:a.max_trajs]

    if a.mode == "check":
        rep = Counter(); lens = []; ends = Counter(); stops = Counter()
        for d in T:
            R = len(d["response_ids"]); lens.append(len(d["_full"])); ends[d.get("end_reason")] += 1
            rep["lp_len_ok"] += int(len(d["rollout_logprobs"]) == R); rep["mask_len_ok"] += int(len(d["loss_mask"]) == R)
            tt = turns_of(d); rep["turns"] += len(d.get("turns") or []); rep["turns_in_span"] += len(tt)
            covered = sum(o for _, _, o, *_ in tt)
            rep["assistant_tokens_mask1"] += sum(d["loss_mask"]); rep["turn_tokens"] += covered
            rep["turn_tokens_with_mask0"] += sum(int(m == 0) for *_, ms in tt for m in ms)
            rep["seeded_turns"] += sum(int(s is not None) for _, _, _, _, s, _, _ in tt)
            for _, _, _, st, *_ in tt:
                stops[st] += 1
        lens.sort()
        print(json.dumps({"trajs": len(T), **rep, "end_reasons": ends, "turn_stops": stops,
                          "len_p50": lens[len(lens) // 2] if lens else 0, "len_max": lens[-1] if lens else 0,
                          "n_ge_16k": sum(int(x >= 16384) for x in lens), "n_ge_30k": sum(int(x >= 30720) for x in lens)},
                         default=dict, indent=1))
        return 0

    if a.mode == "views":
        seqs = []
        for d in T:
            for k, c, o, st, sd, bits, ms in turns_of(d):
                if not any(ms):
                    continue
                seqs.append({"i": len(seqs), "traj": d["_j"], "turn": k, "prompt_ids": d["_full"][:c],
                             "response_ids": d["_full"][c:c + o], "response_lp_bits": bits, "loss_mask": ms})
        json.dump({"meta": {"src": a.dump, "kind": "skyrl-swe-turn-views", "seqs": len(seqs)}, "seqs": seqs}, open(a.out, "w"))
        print(json.dumps({"views": len(seqs), "tokens": sum(len(s["response_ids"]) for s in seqs),
                          "max_len": max((len(s["prompt_ids"]) + len(s["response_ids"]) for s in seqs), default=0)}))
        return 0

    if a.mode == "replay":
        jobs = [(d["_j"], *t) for d in T for t in turns_of(d)]
        jobs.sort(key=lambda x: (x[0], x[1]))                    # per trajectory in turn order (cache-ON: hits)

        def one(job):
            j, k, c, o, st, sd, bits, ms = job
            b = {"model": a.served_name, "prompt": T_by[j][:c], "max_tokens": max(1, o), **SP, "seed": sd,
                 "logprobs": 0, "return_tokens_as_token_ids": True}
            r = post(a.url + "/v1/completions", b)
            ch = r["choices"][0]
            ids = [int(t.split(":", 1)[1]) for t in ch["logprobs"]["tokens"]]
            lb = [f32bits(x) for x in ch["logprobs"]["token_logprobs"]]
            ref = T_by[j][c:c + o]
            n = min(len(ids), len(ref))
            cached = ((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
            return {"traj": j, "turn": k, "ctx": c, "out": o, "ids_equal": ids == ref,
                    "first_id_diff": next((p for p in range(n) if ids[p] != ref[p]), None if len(ids) == len(ref) else n),
                    "lp_mismatch_mask1": sum(int(m == 1 and x != y) for m, x, y in zip(ms, lb, bits)),
                    "lp_compared": sum(int(m == 1) for m in ms[:n]), "cached_tokens": cached}
        T_by = {d["_j"]: d["_full"] for d in T}
        by_traj = {}
        for jb in jobs:
            by_traj.setdefault(jb[0], []).append(jb)
        t0 = time.time()
        with ThreadPoolExecutor(a.concurrency) as ex:            # trajectories in parallel, turns of one in order
            res = [r for rs in ex.map(lambda js: [one(x) for x in js], by_traj.values()) for r in rs]
        s = {"turns": len(res), "turns_ids_differ": sum(int(not r["ids_equal"]) for r in res),
             "lp_mismatch_mask1": sum(r["lp_mismatch_mask1"] for r in res), "lp_compared": sum(r["lp_compared"] for r in res),
             "turns_with_hit": sum(int((r["cached_tokens"] or 0) > 0) for r in res),
             "hits_ctx_gt_2048": sum(int((r["cached_tokens"] or 0) > 2048) for r in res),
             "cached_not_mod4": sum(int((r["cached_tokens"] or 0) % 4 != 0) for r in res), "seconds": round(time.time() - t0, 1)}
        s["identical"] = s["turns_ids_differ"] == 0 and s["lp_mismatch_mask1"] == 0
        json.dump({"summary": s, "turns": res}, open(a.out, "w"))
        print(json.dumps(s)); return 0 if s["identical"] else 1

    if a.mode == "rescore":
        def one(d):
            full = d["_full"]
            b = {"model": a.served_name, "prompt": full, "max_tokens": 1, **SP, "prompt_logprobs": 0,
                 "return_tokens_as_token_ids": True}
            pl = post(a.url + "/v1/completions", b)["choices"][0]["prompt_logprobs"]
            P, mm, n = len(d["prompt_ids"]), 0, 0
            for r, (m, x) in enumerate(zip(d["loss_mask"], d["rollout_logprobs"])):
                if m != 1:
                    continue
                ent, tid = pl[P + r], full[P + r]
                v = ent.get(str(tid)) or ent.get(f"token_id:{tid}")
                n += 1; mm += int(v is None or f32bits(v["logprob"]) != f32bits(x))
            return {"traj": d["_j"], "len": len(full), "compared": n, "mismatch": mm}
        with ThreadPoolExecutor(a.concurrency) as ex:
            res = list(ex.map(one, [d for d in T if len(d["_full"]) < 32768]))
        s = {"trajs": len(res), "compared": sum(r["compared"] for r in res), "mismatch": sum(r["mismatch"] for r in res)}
        json.dump({"summary": s, "trajs": res}, open(a.out, "w"))
        print(json.dumps(s)); return 0 if s["mismatch"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
