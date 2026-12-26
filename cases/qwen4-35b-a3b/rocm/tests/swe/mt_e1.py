"""mt_e1.py: multi-turn rollout/cache-path gate harness for Qwen4 SWE-agentic RL with batch invariance on.

Drives a running vLLM server the way SkyRL's token-in/token-out multi-turn generator does: the context is a growing list
of token ids, assistant tokens are the engine's output ids verbatim, and observations are appended as templated user
turns (loss_mask 0). It never re-tokenizes history. Each turn k is a fresh /v1/completions request whose prompt is the
whole context, so on a prefix-caching engine turn k resumes from the cached blocks of turns < k (cached_tokens logged).

Modes
  run    : roll out N trajectories (canned deterministic observations, or --obs-from a recorded trajectory JSON for a
           seeded replay with the same observations), save tokens + per-token rollout logprob bits + loss mask.
  single : one long sequence: --long-prompt-tokens P of real text + decode (ignore_eos) to --max-ctx: 32K decode==prefill.
           P=30720 -> 30.7K prefill (2 chunks of 16384) + 2K decode; P=1024 -> 31.7K tokens of decode-written KV.
  views  : convert a run JSON to the existing E1 schema (one seq per assistant turn: prompt_ids = context before the
           turn, response_ids = the turn's tokens), so e1_trainer_mt.py can compare them.
  cmp    : two run JSONs must be identical (token ids + lp bits on assistant tokens): cache ON vs OFF, c1 vs c32, ...
Every run also does --rescore by default: the final context is re-sent as ONE prefill with prompt_logprobs=0 and its
logprobs on assistant tokens must equal the per-turn decode logprobs (decode == prefill, multi-turn + 32K).

Sampling = SkyRL production: T=1 top_p=1 top_k=-1 min_p=0 rep=1 min_tokens=0, logprobs=0, processed_logprobs
server, per-request seed = seed_base + 1000*traj + turn (stable across replays). Thinking OFF (enable_thinking=False).
Prompts/observations/protocol follow the q4swe env (examples/train/qwen4_rocm_swe on the skyrl/qwen4-35b-a3b-rocm branch).
"""
import argparse, hashlib, json, os, re, struct, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

SP = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0, "min_tokens": 0}
BASH = re.compile(r"```bash[ \t]*\n(.*?)```", re.S)  # = q4swe env.BASH_RE
DONE = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def f32bits(x):
    return struct.unpack("<i", struct.pack("<f", float(x)))[0]


def post(url, body, timeout=7200):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Tmpl:
    """Token pieces exactly as SkyRLGymGenerator builds them (use_conversation_multi_turn, no custom template):
    first prompt = apply_chat_template(msgs, add_generation_prompt=True, **ctk); obs ids = apply_chat_template(
    base + [user obs], add_generation_prompt=True, **ctk)[len(base_ids cut after the last eos):] with the fixed base
    conversation (skyrl_gym_generator.py:205-224, :788-795). ctk = {enable_thinking: False}. History is never re-tokenized."""

    BASE = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "I am a user."}]

    def __init__(self, model_dir):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        self.ctk = {"enable_thinking": False}
        b = self._ids(self.BASE, False)
        eos = self.tok.eos_token_id
        if eos in b:
            b = b[:len(b) - 1 - b[::-1].index(eos) + 1]
        self.base_len = len(b)

    def _ids(self, msgs, gen):
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=gen, tokenize=True, return_dict=False, **self.ctk)
        return list(ids["input_ids"]) if isinstance(ids, dict) else list(ids)

    def first(self, msgs):
        return self._ids(msgs, True)

    def obs(self, text, last_id=None):
        return self._ids(self.BASE + [{"role": "user", "content": text}], True)[self.base_len:]


FORMAT_ERROR = ("Format error: your reply must contain exactly one ```bash code block (found {n}). "
                "Reply with a short THOUGHT and then exactly one ```bash block with the command to run. "
                f"When you are done, run `echo {DONE}` as your only command.")


def canned_obs(corpus, traj, turn, cmd, limit=4000):
    """Deterministic stand-in for sandbox.fmt(code, out, err): exit_code + stdout (a slice of real source text chosen
    by hash(traj, turn, cmd), 0.2-6K chars, cut to `limit` like Q4SWE_OUT_LIMIT)."""
    h = int(hashlib.sha256(f"{traj}/{turn}/{cmd}".encode()).hexdigest(), 16)
    n = 200 + h % 5800
    o = (h >> 16) % max(1, len(corpus) - n)
    out = corpus[o:o + n]
    if len(out) > limit:
        out = out[:limit // 2] + "\n...[output truncated]...\n" + out[-limit // 2:]
    return f"exit_code: {h % 2}\nstdout:\n{out}\n"


def rollout(a, T, i, prompt_ids, corpus, rec):
    ctx, mask, bits, turns, nobash = list(prompt_ids), [], [], [], 0
    for k in range(a.max_turns):
        room = a.max_ctx - 1 - len(ctx)  # keep 1 slot: the rescore prefill needs len+1 <= max_model_len
        if room <= 0:
            break
        b = {"model": a.served_name, "prompt": ctx, "max_tokens": min(a.max_new, room), **SP,
             "seed": a.seed_base + 1000 * i + k, "logprobs": 0, "return_tokens_as_token_ids": True}
        if a.mode == "single":
            b["ignore_eos"] = True  # decode all the way to max_ctx; ignore_eos only skips the stop check (no logit mask)
        r = post(a.url + "/v1/completions", b)
        ch = r["choices"][0]
        ids = [int(t.split(":", 1)[1]) for t in ch["logprobs"]["tokens"]]
        lps = [f32bits(x) for x in ch["logprobs"]["token_logprobs"]]
        cached = ((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        turns.append({"k": k, "ctx_len": len(ctx), "n_resp": len(ids), "cached_tokens": cached,
                      "finish": ch.get("finish_reason")})
        ctx += ids; mask += [1] * len(ids); bits += lps
        if ch.get("finish_reason") == "length" or len(ctx) >= a.max_ctx - 1:
            break
        text = T.tok.decode(ids)
        m = BASH.findall(text)
        if rec is not None:                      # seeded replay: identical observations to the recorded run
            if k >= len(rec["obs"]):
                break
            o = rec["obs"][k]
        else:                                    # q4swe env.step protocol
            if len(m) != 1:
                nobash = nobash + 1 if not m else 0
                if nobash >= 2:
                    break
                o = FORMAT_ERROR.format(n=len(m))
            else:
                nobash = 0
                if m[0].strip() == f"echo {DONE}":
                    break
                o = canned_obs(corpus, i, k, m[0])
            if k + 1 >= a.max_turns:
                break
        oid = T.obs(o)
        ctx += oid; mask += [0] * len(oid); bits += [0] * len(oid)
        turns[-1]["obs"] = o
    ctx = ctx[:a.max_ctx - 1]; n = len(ctx) - len(prompt_ids)
    return {"i": i, "prompt_ids": list(prompt_ids), "response_ids": ctx[len(prompt_ids):], "loss_mask": mask[:n],
            "response_lp_bits": bits[:n], "turns": turns}


def rescore(a, d):
    full = d["prompt_ids"] + d["response_ids"]
    b = {"model": a.served_name, "prompt": full, "max_tokens": 1, **SP, "prompt_logprobs": 0,
         "return_tokens_as_token_ids": True}
    pl = post(a.url + "/v1/completions", b)["choices"][0]["prompt_logprobs"]
    n_p, out = len(d["prompt_ids"]), []
    for pos in range(n_p, len(full)):
        ent, tid = pl[pos], full[pos]
        v = ent.get(str(tid)) or ent.get(f"token_id:{tid}")
        out.append(f32bits(v["logprob"]) if v is not None else None)
    d["rescore_lp_bits"] = out
    d["decode_vs_prefill_mismatch"] = sum(int(m == 1 and x != y) for m, x, y in
                                          zip(d["loss_mask"], d["response_lp_bits"], out))
    return d


def load_prompts(a, T):
    """Q4SWE_PROMPT=env: messages = q4swe.prompts.make_prompt(problem, workdir), problem from extra_info.task
    (normalize_task: problem_statement | raw.problem_statement | instruction). --q4swe-dir is put on sys.path."""
    import pyarrow.parquet as pq
    if not a.q4swe_dir:
        raise SystemExit("--q4swe-dir is required with --data")
    sys.path.insert(0, a.q4swe_dir)
    from prompts import make_prompt
    rows = pq.read_table(a.data).to_pylist()[a.offset:a.offset + a.n]
    out = []
    for r in rows:
        ei = r.get("extra_info") or {}
        t = ei.get("task") if isinstance(ei, dict) else None
        if t is None:                                     # row prompt as is (Q4SWE_PROMPT=row)
            p = r["prompt"]
            out.append(T.first([{"role": "user", "content": p}] if isinstance(p, str) else [dict(m) for m in p]))
            continue
        t = json.loads(t) if isinstance(t, str) else dict(t)
        raw = t.get("raw") or {}
        problem = t.get("problem_statement") or raw.get("problem_statement") or t.get("instruction")
        out.append(T.first(make_prompt(problem, t.get("workdir", "/testbed"))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "single", "views", "cmp"])
    ap.add_argument("--url", default=os.environ.get("ENGINE_URL"),
                    help="vLLM OpenAI-compatible server, e.g. http://127.0.0.1:8000 (or env ENGINE_URL)")
    ap.add_argument("--model-dir", default=os.environ.get("MODEL"),
                    help="HF model dir for the tokenizer and chat template, e.g. /path/to/Qwen4-35B-A3B (or env MODEL)")
    ap.add_argument("--served-name", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--data", help="task parquet (SWE rows: prompt = system+user messages)")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--seed-base", type=int, default=7000)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--corpus", help="any long real text file for canned observations and the long prompt; the runs used "
                                     "vllm/v1/core/sched/scheduler.py from the installed vLLM")
    ap.add_argument("--q4swe-dir", help="q4swe package dir (prompts.py), needed with --data")
    ap.add_argument("--obs-from", help="recorded run JSON: replay its observations (seeded replay)")
    ap.add_argument("--long-prompt-tokens", type=int, default=30720)
    ap.add_argument("--no-rescore", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()

    if a.mode == "views":
        src = json.load(open(a.files[0])); seqs = []
        for d in src["seqs"]:
            full, m, bits = d["prompt_ids"] + d["response_ids"], d["loss_mask"], d["response_lp_bits"]
            n_p, j = len(d["prompt_ids"]), 0
            while j < len(m):
                if m[j] != 1:
                    j += 1; continue
                e = j
                while e < len(m) and m[e] == 1:
                    e += 1
                seqs.append({"i": len(seqs), "traj": d["i"], "prompt_ids": full[:n_p + j], "response_ids": full[n_p + j:n_p + e],
                             "response_lp_bits": bits[j:e]})
                j = e
        json.dump({"meta": {**src["meta"], "views_of": a.files[0]}, "seqs": seqs}, open(a.out, "w"))
        print(json.dumps({"views": len(seqs), "tokens": sum(len(s["response_ids"]) for s in seqs),
                          "max_len": max(len(s["prompt_ids"]) + len(s["response_ids"]) for s in seqs)}))
        return 0
    if a.mode == "cmp":
        x, y = (sorted(json.load(open(p))["seqs"], key=lambda d: d["i"]) for p in a.files)
        assert len(x) == len(y)
        ids = lp = tok = 0
        for p, q in zip(x, y):
            assert p["prompt_ids"] == q["prompt_ids"], p["i"]
            ids += int(p["response_ids"] != q["response_ids"])
            for m, u, v in zip(p["loss_mask"], p["response_lp_bits"], q["response_lp_bits"]):
                if m == 1:
                    tok += 1; lp += int(u != v)
        r = {"trajs": len(x), "trajs_with_different_ids": ids, "assistant_tokens": tok, "lp_bit_mismatch": lp,
             "identical": ids == 0 and lp == 0}
        print(json.dumps(r)); return 0 if r["identical"] else 1

    for k in ("url", "model_dir", "corpus"):
        if not getattr(a, k):
            ap.error(f"--{k.replace('_', '-')} is required for mode {a.mode}")
    T = Tmpl(a.model_dir)
    corpus = open(a.corpus, errors="replace").read()
    t0 = time.time()
    if a.mode == "single":
        ids = T.tok.encode(corpus * (1 + 4 * a.long_prompt_tokens // max(1, len(corpus))), add_special_tokens=False)
        p = T.first([{"role": "user", "content": "Summarize this file.\n\n" + T.tok.decode(ids[:a.long_prompt_tokens])}])
        a.max_turns, a.max_new = 1, a.max_ctx - 1 - len(p)
        res = [rollout(a, T, 0, p, corpus, None)]
    else:
        prompts = load_prompts(a, T)
        rec = {d["i"]: {"obs": [t["obs"] for t in d["turns"] if "obs" in t]} for d in
               json.load(open(a.obs_from))["seqs"]} if a.obs_from else {}
        with ThreadPoolExecutor(a.concurrency) as ex:
            res = list(ex.map(lambda ip: rollout(a, T, ip[0], ip[1], corpus, rec.get(ip[0]) if a.obs_from else None),
                              enumerate(prompts)))
    gen_s = time.time() - t0
    if not a.no_rescore:
        with ThreadPoolExecutor(a.concurrency) as ex:
            res = list(ex.map(lambda d: rescore(a, d), res))
    tl = [t for d in res for t in d["turns"]]
    meta = {"mode": a.mode, "sampling": "skyrl-production, min_tokens=0, processed_logprobs, thinking off",
            "n": len(res), "max_ctx": a.max_ctx, "max_new": a.max_new, "max_turns": a.max_turns, "seed_base": a.seed_base,
            "concurrency": a.concurrency, "obs_from": a.obs_from, "gen_seconds": round(gen_s, 1),
            "assistant_tokens": sum(sum(d["loss_mask"]) for d in res), "turns": len(tl),
            "max_len": max(len(d["prompt_ids"]) + len(d["response_ids"]) for d in res),
            "turns_with_cache_hit": sum(int((t["cached_tokens"] or 0) > 0) for t in tl),
            "cached_not_mod4": sum(int((t["cached_tokens"] or 0) % 4 != 0) for t in tl),
            "hits_ctx_gt_2048": sum(int((t["cached_tokens"] or 0) > 2048) for t in tl),
            "decode_vs_prefill_mismatch": None if a.no_rescore else sum(d["decode_vs_prefill_mismatch"] for d in res)}
    json.dump({"meta": meta, "seqs": res}, open(a.out, "w"))
    print(json.dumps(meta))
    return 0 if not meta["decode_vs_prefill_mismatch"] and meta["cached_not_mod4"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
