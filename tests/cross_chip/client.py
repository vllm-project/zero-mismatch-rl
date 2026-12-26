#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""cross_chip client (stdlib only): tokenize, generate, replay, metrics.

  client.py tokenize --prompts prompts.jsonl --out ids.jsonl
  client.py gen      --ids ids.jsonl --out RUN.jsonl.gz --concurrency 64 [--order fixed|reverse|shuffle:SEED] [--subset N]
  client.py replay   --run RUN.jsonl.gz --out REPLAY.jsonl.gz --concurrency 16

Every request: temperature 0, ignore_eos, max_tokens from the prompt file,
logprobs 1, token ids returned as ids (return_tokens_as_token_ids). gen
streams, so TTFT and per-token arrival times are measured per request.
replay sends prompt_ids + generated ids with echo and max_tokens 1, so vLLM
computes the logprob of every recorded token as a prompt logprob (teacher
forcing). vLLM v0.33.0 sets skip_reading_prefix_cache for requests with
prompt logprobs (sampling_params.py:625-632, request.py:314-325), and the
server runs with --no-enable-prefix-caching anyway; each run also records the
server's prefix-cache counters before and after (must not grow).

Output: gzip JSONL, one line per request:
  {"id", "prompt_ids", "gen_ids", "u32", "ttft_s", "t_tokens": [...], "finish"}
plus RUN.summary.json (latency/throughput, prefix-cache counters, order).
"""
import argparse
import concurrent.futures as cf
import gzip
import json
import random
import statistics
import struct
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"
MODEL = "dsv41"


def u32h(v):
    if v is None:  # a missing log-prob is recorded as None; compare.py fails on it
        return None
    return f"0x{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08x}"


def retry(fn, *args):
    """Retry a request on connection errors (results are deterministic, so a
    repeat is safe); HTTP errors from the server are not retried."""
    for k in range(3):
        try:
            return fn(*args)
        except (ConnectionError, urllib.error.URLError) as e:
            if isinstance(e, urllib.error.HTTPError) or k == 2:
                raise
            print(f"  retry after {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            time.sleep(2 * (k + 1))


def post(path, payload, timeout=3600):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def metrics():
    """Sum of every prefix-cache counter in /metrics (name contains prefix_cache)."""
    out = {}
    try:
        with urllib.request.urlopen(BASE + "/metrics", timeout=30) as r:
            for line in r.read().decode().splitlines():
                if line.startswith("#") or "prefix_cache" not in line:
                    continue
                name = line.split("{")[0].split(" ")[0]
                try:
                    out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)
    return out


def tok_id(t):
    return int(t.split(":", 1)[1]) if isinstance(t, str) and t.startswith("token_id:") else None


def load_jsonl(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def save_jsonl(p, rows):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def cmd_tokenize(a):
    rows, short = [], []
    for p in load_jsonl(a.prompts):
        ids = post("/tokenize", {"model": MODEL, "prompt": p["text"]})["tokens"]
        if len(ids) < p["target_prompt_tokens"]:
            short.append((p["id"], len(ids), p["target_prompt_tokens"]))
        ids = ids[: p["target_prompt_tokens"]]
        rows.append({"id": p["id"], "prompt_ids": ids, "max_tokens": p["max_tokens"],
                     "alone": bool(p.get("alone"))})
    if short:
        sys.exit(f"tokenize: {len(short)} prompts shorter than their target, e.g. {short[:5]}")
    save_jsonl(a.out, rows)
    print(f"{a.out}: {len(rows)} prompts, {sum(len(r['prompt_ids']) for r in rows)} prompt tokens, "
          f"{sum(r['max_tokens'] for r in rows)} tokens to generate")


def one_gen(r):
    payload = {"model": MODEL, "prompt": r["prompt_ids"], "max_tokens": r["max_tokens"],
               "temperature": 0.0, "logprobs": 1, "ignore_eos": True, "stream": True,
               "return_tokens_as_token_ids": True}
    req = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    gen, u32, times, finish = [], [], [], None
    with urllib.request.urlopen(req, timeout=7200) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ch = json.loads(data)["choices"][0]
            lp = ch.get("logprobs") or {}
            now = time.perf_counter() - t0
            for t, v in zip(lp.get("tokens") or [], lp.get("token_logprobs") or []):
                gen.append(tok_id(t))
                u32.append(u32h(v))
                times.append(now)
            finish = ch.get("finish_reason") or finish
    return {"id": r["id"], "prompt_ids": r["prompt_ids"], "gen_ids": gen, "u32": u32,
            "ttft_s": times[0] if times else None, "t_tokens": times, "finish": finish}


def one_replay(r):
    p, g = r["prompt_ids"], r["gen_ids"]
    res = post("/v1/completions", {"model": MODEL, "prompt": p + g, "max_tokens": 1,
                                   "temperature": 0.0, "echo": True, "logprobs": 1})
    lp = res["choices"][0]["logprobs"]["token_logprobs"]
    return {"id": r["id"], "prompt_ids": p, "gen_ids": g,
            "u32": [u32h(lp[len(p) + i]) for i in range(len(g))]}


def run_pool(fn, rows, conc):
    out, lock, done = [None] * len(rows), threading.Lock(), [0]
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(conc) as ex:
        futs = {ex.submit(retry, fn, r): i for i, r in enumerate(rows)}
        for f in cf.as_completed(futs):
            out[futs[f]] = f.result()
            with lock:
                done[0] += 1
                if done[0] % 32 == 0:
                    print(f"  {done[0]}/{len(rows)} {time.perf_counter() - t0:.0f}s", flush=True)
    return out, time.perf_counter() - t0


def order_rows(rows, order, subset, alone=False):
    rows = list(rows)
    if alone:
        rows = [r for r in rows if r.get("alone")]
    if subset:
        rows = rows[:subset]
    if order == "reverse":
        rows.reverse()
    elif order.startswith("shuffle:"):
        random.Random(int(order.split(":")[1])).shuffle(rows)
    return rows


def summarize(out, wall, a, m0, m1):
    ttft = [r["ttft_s"] for r in out if r.get("ttft_s") is not None]
    tpot = [(r["t_tokens"][-1] - r["t_tokens"][0]) / (len(r["t_tokens"]) - 1)
            for r in out if len(r.get("t_tokens", [])) > 1]
    n_gen = sum(len(r["gen_ids"]) for r in out)
    n_prompt = sum(len(r["prompt_ids"]) for r in out)
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))] if xs else None  # noqa: E731
    return {"mode": a.cmd, "concurrency": a.concurrency, "order": getattr(a, "order", None),
            "subset": getattr(a, "subset", None), "alone": getattr(a, "alone", None), "requests": len(out), "wall_s": wall,
            "gen_tokens": n_gen, "prompt_tokens": n_prompt,
            "output_tok_per_s": n_gen / wall if wall else None,
            "total_tok_per_s": (n_gen + n_prompt) / wall if wall else None,
            "ttft_s": {"mean": statistics.mean(ttft) if ttft else None, "p50": q(ttft, .5), "p99": q(ttft, .99)},
            "tpot_s": {"mean": statistics.mean(tpot) if tpot else None, "p50": q(tpot, .5), "p99": q(tpot, .99)},
            "finish": {k: sum(1 for r in out if r.get("finish") == k) for k in {r.get("finish") for r in out}},
            "none_ids": sum(1 for r in out for t in r["gen_ids"] if t is None),
            "prefix_cache_before": m0, "prefix_cache_after": m1}


def main():
    global BASE, MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=BASE)
    ap.add_argument("--model", default=MODEL)
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("tokenize"); t.add_argument("--prompts", required=True); t.add_argument("--out", required=True)
    g = sp.add_parser("gen"); g.add_argument("--ids", required=True); g.add_argument("--out", required=True)
    g.add_argument("--concurrency", type=int, default=64); g.add_argument("--order", default="fixed")
    g.add_argument("--subset", type=int, default=0)
    g.add_argument("--alone", action="store_true", help="only the requests flagged alone")
    r = sp.add_parser("replay"); r.add_argument("--run", required=True); r.add_argument("--out", required=True)
    r.add_argument("--concurrency", type=int, default=16)
    a = ap.parse_args()
    BASE, MODEL = a.base_url.rstrip("/"), a.model
    if a.cmd == "tokenize":
        return cmd_tokenize(a)
    m0 = metrics()
    if a.cmd == "gen":
        rows = order_rows(load_jsonl(a.ids), a.order, a.subset, a.alone)
        out, wall = run_pool(one_gen, rows, a.concurrency)
    else:
        rows = load_jsonl(a.run)
        out, wall = run_pool(one_replay, rows, a.concurrency)
    m1 = metrics()
    out.sort(key=lambda x: x["id"])
    save_jsonl(a.out, out)
    s = summarize(out, wall, a, m0, m1)
    json.dump(s, open(a.out.replace(".jsonl.gz", "") + ".summary.json", "w"), indent=2)
    print(json.dumps({k: s[k] for k in ("requests", "wall_s", "gen_tokens", "output_tok_per_s",
                                       "ttft_s", "tpot_s", "none_ids", "prefix_cache_after")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
