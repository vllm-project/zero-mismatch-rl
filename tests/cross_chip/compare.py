#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare two cross_chip result files (gen or replay) bit-for-bit, by request id.

  compare.py A.jsonl.gz B.jsonl.gz [--expect-diff] [--subset-ok]

Checks per request: same prompt_ids, same gen_ids, same FP32 bits per token.
After the first token-id divergence in a gen-vs-gen compare the contexts
differ, so later tokens are counted separately ("after divergence") and do
not hide anything: use a replay of A's tokens on B to see every position.
--subset-ok: B may hold a subset of A's ids (the alone/subset run).
--expect-diff: negative control, exit 0 only if at least one bit differs.
Exit 0 = all equal (or, with --expect-diff, some differ). Writes nothing.
"""
import argparse
import gzip
import json
import sys


def load(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return {r["id"]: r for r in (json.loads(l) for l in f if l.strip())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--subset-ok", action="store_true")
    ap.add_argument("--show", type=int, default=20)
    ap.add_argument("--expect-tokens", type=int, required=True,
                    help="generated tokens B must hold (sum of max_tokens of its requests)")
    ap.add_argument("--expect-requests", type=int, required=True)
    x = ap.parse_args()
    A, B = load(x.a), load(x.b)
    integrity = 0
    for name, D in (("A", A), ("B", B)):
        for rid, r in D.items():
            nid = sum(1 for t in r.get("gen_ids", []) if t is None)
            nlp = sum(1 for v in r.get("u32", []) if v is None)
            if nid or nlp or len(r.get("u32", [])) != len(r.get("gen_ids", [])):
                print(f"{name} {rid}: {nid} None ids, {nlp} missing log-probs, "
                      f"{len(r.get('gen_ids', []))} ids vs {len(r.get('u32', []))} log-probs")
                integrity += 1
    nb_tok = sum(len(r.get("gen_ids", [])) for r in B.values())
    if nb_tok != x.expect_tokens or len(B) != x.expect_requests:
        print(f"B holds {len(B)} requests / {nb_tok} tokens; expected {x.expect_requests} / {x.expect_tokens}")
        integrity += 1
    missing = sorted(set(A) - set(B))
    extra = sorted(set(B) - set(A))
    problems = len(extra) + (0 if x.subset_ok else len(missing))
    tok = same = id_div = after = req_bad = 0
    shown = 0
    for rid in sorted(set(A) & set(B)):
        a, b = A[rid], B[rid]
        if a["prompt_ids"] != b["prompt_ids"]:
            print(f"{rid}: PROMPT IDS DIFFER (len {len(a['prompt_ids'])} vs {len(b['prompt_ids'])})")
            problems += 1
            req_bad += 1
            continue
        ga, gb, ua, ub = a["gen_ids"], b["gen_ids"], a["u32"], b["u32"]
        if len(ga) != len(gb) or len(ua) != len(ub):
            print(f"{rid}: LENGTH {len(ga)}/{len(ua)} vs {len(gb)}/{len(ub)}")
            problems += 1
        n = min(len(ga), len(gb), len(ua), len(ub))
        first_id = next((i for i in range(n) if ga[i] != gb[i]), None)
        lim = n if first_id is None else first_id + 1  # the diverging position still shares context
        bad_here = [i for i in range(lim) if ua[i] != ub[i]]
        tok += lim
        same += lim - len(bad_here)
        after += n - lim
        if first_id is not None:
            id_div += 1
        if bad_here or first_id is not None:
            req_bad += 1
            if shown < x.show:
                i0 = bad_here[0] if bad_here else first_id
                print(f"{rid}: first bit diff at {bad_here[0] if bad_here else None} "
                      f"({len(bad_here)}/{lim} bits differ), first id diff at {first_id}; "
                      f"t{i0}: id {ga[i0]}/{gb[i0]} bits {ua[i0]}/{ub[i0]}")
                shown += 1
    diff_bits = tok - same
    problems += diff_bits + id_div
    print(f"requests compared {len(set(A) & set(B))} (missing in B {len(missing)}, extra in B {len(extra)})")
    print(f"tokens compared {tok}: bits equal {same}, differ {diff_bits}; "
          f"requests with id divergence {id_div}; tokens after divergence (not compared) {after}; "
          f"requests with any difference {req_bad}")
    if integrity:
        print(f"RESULT: FAIL (integrity: {integrity} problems; nothing below counts)")
        return 1
    if x.expect_diff:
        ok = diff_bits + id_div > 0
        print("RESULT:", "PASS (differences found, as expected)" if ok else "FAIL (no difference: control did not fire)")
    else:
        ok = problems == 0
        print("RESULT:", "PASS" if ok else f"FAIL ({problems} problems)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
