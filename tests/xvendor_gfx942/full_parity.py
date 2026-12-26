#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Full-model parity: a run on one chip vs a reference trajectory file from the other chip.

  full_parity.py collect --base-url http://127.0.0.1:8000 --model NAME \
      --recorded REFERENCE.json --out RUN.json
  full_parity.py compare RUN.json REFERENCE.json

No reference file is shipped with this branch; any path is accepted.
REFERENCE.json = {"trajectories": [{"name", "prompt" (text), "prompt_ids",
"generated_ids", "generated_text", "rollout_logprobs_u32"}, ...]}, written on
the reference chip by a greedy run (FP32 log-prob of each generated token as a
u32 bit pattern, see u32h). This script reads such a file; it does not write
one: the reference run is made with the step-0 rollout recorder of the RL
driver (run_mlite_full552b_rl.py, in the mLite/Megatron branch).

collect sends, for each recorded trajectory, one request at a time:
  A. free:   the recorded request exactly (text prompt, max_tokens 16,
             temperature 0, logprobs 20) -> text, top-20, FP32 logprob bits.
  A2.        the same with return_tokens_as_token_ids -> generated token ids
             (compared with recorded generated_ids) and bits (must equal A).
  B. replay: prompt = recorded prompt_ids + generated_ids (token ids), echo,
             max_tokens 1, logprobs 1 -> logprob bits of every recorded token
             under teacher forcing, so one early divergence does not hide the
             rest. Same request form as the author's step-1 gate
             (run_mlite_full552b_rl.py:500-511).
  C. tokenize: server ids of the text prompt, to see if A saw the recorded
             prompt_ids (BOS handling).
compare prints every token, the first divergence per trajectory, and exits 0
only if A ids, A bits, text, top-20, B bits and the server's
no-special-token prompt ids all equal the recording.
Standard library only. Float -> u32 uses the same struct packing as the
recorder (u32h in run_mlite_full552b_rl.py:49).
"""
import argparse
import json
import struct
import sys
import urllib.request


def u32h(v):
    return f"0x{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08x}"


def post(base, path, payload):
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())


def collect(a):
    rec = json.load(open(a.recorded))
    out = {"base_url": a.base_url, "model": a.model, "trajectories": []}
    for tr in rec["trajectories"]:
        p_ids, g_ids = list(tr["prompt_ids"]), list(tr["generated_ids"])
        # A. free generation, the recorded request
        res = post(a.base_url, "/v1/completions", {
            "model": a.model, "prompt": tr["prompt"], "max_tokens": len(g_ids),
            "temperature": 0.0, "logprobs": 20})
        ch = res["choices"][0]
        lp = ch["logprobs"]
        # A2. the same request, tokens returned as "token_id:N" so ids can be
        # compared (vLLM extension `return_tokens_as_token_ids`).
        res2 = post(a.base_url, "/v1/completions", {
            "model": a.model, "prompt": tr["prompt"], "max_tokens": len(g_ids),
            "temperature": 0.0, "logprobs": 1, "return_tokens_as_token_ids": True})
        lp2 = res2["choices"][0]["logprobs"]
        ids2 = [int(t.split(":", 1)[1]) if t.startswith("token_id:") else None
                for t in lp2["tokens"]]
        free = {
            "ids": ids2,
            "u32_idrun": [u32h(v) for v in lp2["token_logprobs"]],
            "text": ch["text"],
            "tokens": lp["tokens"],
            "u32": [u32h(v) for v in lp["token_logprobs"]],
            "top20_step0": {k: u32h(v) for k, v in lp["top_logprobs"][0].items()},
        }
        # C. server tokenization of the text prompt (with and without specials)
        tok = post(a.base_url, "/tokenize", {"model": a.model, "prompt": tr["prompt"]})
        tok_nospecial = post(a.base_url, "/tokenize", {
            "model": a.model, "prompt": tr["prompt"], "add_special_tokens": False})
        # B. teacher-forced replay of the recorded tokens
        res = post(a.base_url, "/v1/completions", {
            "model": a.model, "prompt": p_ids + g_ids, "max_tokens": 1,
            "temperature": 0.0, "echo": True, "logprobs": 1})
        lp_all = res["choices"][0]["logprobs"]["token_logprobs"]
        replay = [u32h(lp_all[len(p_ids) + i]) for i in range(len(g_ids))]
        out["trajectories"].append({
            "name": tr["name"], "free": free, "replay_u32": replay,
            "server_prompt_ids": tok.get("tokens"),
            "server_prompt_ids_nospecial": tok_nospecial.get("tokens"),
        })
        print(f"[{tr['name']}] free={free['text']!r} lp0={free['u32'][0]} replay0={replay[0]}")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print("WROTE", a.out)


def compare(a):
    new = {t["name"]: t for t in json.load(open(a.new))["trajectories"]}
    rec = json.load(open(a.recorded))
    bad = 0
    names_rec = [t["name"] for t in rec["trajectories"]]
    for n in sorted(set(new) ^ set(names_rec)):
        print("MISSING/EXTRA trajectory", n)
        bad += 1
    for tr in rec["trajectories"]:
        n = tr["name"]
        if n not in new:
            continue
        t = new[n]
        r_u32, g_ids = tr["rollout_logprobs_u32"], tr["generated_ids"]
        print(f"== {n}  prompt_ids rec={tr['prompt_ids']}")
        print(f"   server tokenize={t['server_prompt_ids']} nospecial={t['server_prompt_ids_nospecial']}")
        print(f"   free text new={t['free']['text']!r}")
        print(f"   free text rec={tr['generated_text']!r}")
        first_free = first_rep = None
        nf = nr = 0
        for i in range(len(r_u32)):
            fu = t["free"]["u32"][i] if i < len(t["free"]["u32"]) else None
            ru = t["replay_u32"][i] if i < len(t["replay_u32"]) else None
            mf, mr = fu == r_u32[i], ru == r_u32[i]
            nf += mf
            nr += mr
            if not mf and first_free is None:
                first_free = i
            if not mr and first_rep is None:
                first_rep = i
            print(f"   t{i:02d} id={g_ids[i]:6d} rec={r_u32[i]} free={fu} {'=' if mf else 'X'}"
                  f" replay={ru} {'=' if mr else 'X'}")
        # free-generation token ids (request A2) and its bits (must equal A's)
        ids_new = t["free"].get("ids")
        ids_ok = ids_new == list(g_ids)
        idrun_ok = t["free"].get("u32_idrun") == t["free"]["u32"]
        if not ids_ok:
            fi = next((i for i, (x, y) in enumerate(zip(ids_new or [], g_ids)) if x != y), None)
            print(f"   free ids DIFFER (first at {fi}): new={ids_new} rec={g_ids}")
        if not idrun_ok:
            print("   A2 (id-returning run) bits differ from A: run-to-run nondeterminism")
        # prompt tokenization. The recorded prompt_ids were encoded with
        # add_special_tokens=False (run_mlite_full552b_rl.py:425); the server
        # tokenized the text itself. nospecial must equal them. If the server's
        # default tokenization adds special tokens (BOS), the free run (A) sees
        # a context the replay (B) does not; then A vs recorded is still the
        # right test only if the reference server did the same, which is not
        # recorded. Reported, and A/B disagreement points at it.
        p_ok = t["server_prompt_ids_nospecial"] == list(tr["prompt_ids"])
        if not p_ok:
            print("   PROMPT IDS DIFFER: server tokenizer != recorded prompt_ids (tokenizer files?)")
        if t["server_prompt_ids"] != list(tr["prompt_ids"]):
            print(f"   NOTE: server default tokenization adds specials: {t['server_prompt_ids']}."
                  " Free run (A) context = this; replay (B) = recorded ids without them.")
        text_ok = t["free"]["text"] == tr["generated_text"]
        top_new = t["free"]["top20_step0"]
        top_rec = {e["tok"]: e["u32"] for e in tr["top20_step0"]}
        top_ok = top_new == top_rec
        print(f"   free bits {nf}/{len(r_u32)} (first diff {first_free}); replay bits "
              f"{nr}/{len(r_u32)} (first diff {first_rep}); ids {'=' if ids_ok else 'X'}; "
              f"text {'=' if text_ok else 'X'}; top20@step0 {'=' if top_ok else 'X'}; "
              f"prompt ids {'=' if p_ok else 'X'}")
        bad += ((len(r_u32) - nf) + (len(r_u32) - nr) + (not text_ok) + (not top_ok)
                + (not ids_ok) + (not idrun_ok) + (not p_ok))
    print("RESULT:", "PASS" if bad == 0 else f"FAIL ({bad} problems)")
    return 0 if bad == 0 else 1


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("collect")
    c.add_argument("--base-url", default="http://127.0.0.1:8000")
    c.add_argument("--model", required=True)
    c.add_argument("--recorded", required=True)
    c.add_argument("--out", required=True)
    m = sp.add_parser("compare")
    m.add_argument("new")
    m.add_argument("recorded")
    a = p.parse_args()
    if a.cmd == "collect":
        collect(a)
        return 0
    return compare(a)


if __name__ == "__main__":
    sys.exit(main())
