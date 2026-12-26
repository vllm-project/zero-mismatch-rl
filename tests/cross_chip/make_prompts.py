#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic synthetic prompt set for the cross_chip check (CPU, stdlib only).

Writes prompts.jsonl: one request per line
  {"id": "r0000", "kind": ..., "text": ..., "target_prompt_tokens": T,
   "max_tokens": G}
Text is built from fixed templates and a seeded PRNG (random.Random(seed)),
so every machine gets byte-identical prompts (Python's Mersenne Twister and
`random.choice/randint` are stable across versions for the same seed and
calls; checked below with a printed sha256). The client turns text into token
ids once with the server's /tokenize and then sends ids, so prompt length is
exact and every later run (other order, other chip, replay) sends the same ids.

Mix (default 256 requests): 40% short (16-256 tokens), 30% medium (256-2048),
30% long (2048-7000); max_tokens from {128, 256, 512, 1024, 2048} limited so
prompt + max_tokens + 1 <= 8192 (max-model-len; +1 for the replay's 1 token).
All requests use ignore_eos so the generated count is fixed: >= 100k tokens.
Kinds: arithmetic word problems, code completion, prose continuation,
list/QA, and "document" prompts stitched from many paragraphs for length.
No external dataset (no download, no licence question); synthetic text is
enough for bit tests, not for quality.
"""
import argparse
import hashlib
import json
import random

NAMES = ["Ada", "Bo", "Chen", "Dara", "Eli", "Fatima", "Goran", "Hana", "Ivo", "Jun",
         "Kemal", "Lea", "Mira", "Nils", "Omar", "Pia", "Quinn", "Rosa", "Sven", "Tomas"]
THINGS = ["apples", "books", "coins", "drums", "eggs", "files", "gears", "hats", "inks",
          "jars", "keys", "lamps", "maps", "nails", "oars", "pens", "quilts", "ropes"]
TOPICS = ["river ecology", "medieval trade routes", "compiler design", "tidal energy",
          "bird migration", "the history of printing", "glacier dynamics",
          "urban planning", "number theory", "volcanic soils", "early aviation",
          "coral reefs", "railway signalling", "cryptography", "textile dyes"]
VERBS = ["shapes", "limits", "explains", "reflects", "changes", "supports", "reveals"]
ADJ = ["slow", "careful", "uneven", "steady", "hidden", "complex", "seasonal", "local"]
FUNCS = ["merge_intervals", "parse_header", "top_k", "lru_get", "flatten", "dedupe",
         "binary_search", "rolling_mean", "tokenize", "topo_sort"]


def sentence(r):
    t = r.choice(TOPICS)
    return (f"The {r.choice(ADJ)} study of {t} {r.choice(VERBS)} how "
            f"{r.choice(ADJ)} factors in {r.choice(TOPICS)} develop over {r.randint(2, 900)} years.")


def paragraph(r, n=None):
    return " ".join(sentence(r) for _ in range(n or r.randint(3, 8)))


def make(kind, r, target):
    if kind == "math":
        a, b, c = r.randint(2, 999), r.randint(2, 999), r.randint(2, 50)
        n1, n2 = r.sample(NAMES, 2)
        t = r.choice(THINGS)
        base = (f"{n1} has {a} {t}. {n2} gives {n1} {b} more, then {n1} shares them "
                f"equally among {c} friends. How many {t} does each friend get, and how many "
                f"are left over? Explain step by step.")
    elif kind == "code":
        f = r.choice(FUNCS)
        base = (f"# Python 3\n# Implement {f} with tests.\n"
                f"def {f}(xs, k={r.randint(1, 9)}):\n    \"\"\"")
    elif kind == "prose":
        base = f"Continue the essay.\n\n{paragraph(r)}\n\n"
    else:  # qa
        base = (f"List {r.randint(3, 12)} facts about {r.choice(TOPICS)} and "
                f"{r.choice(TOPICS)}, then compare them.")
    # Pad with document paragraphs to roughly reach the token target
    # (~1.3 tokens per word, G); the client trims to the exact target in ids.
    words = len(base.split())
    parts = []
    # Overshoot (>= 1.2 words per target token) so the client can always trim
    # the token ids to exactly `target`; it fails if a prompt comes out short.
    while words < 1.2 * target:
        p = paragraph(r)
        parts.append(p)
        words += len(p.split())
    if parts:
        doc = "\n\n".join(parts)
        base = f"Read the document, then answer.\n\n{doc}\n\nTask: {base}"
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--out", default="prompts.jsonl")
    a = ap.parse_args()
    r = random.Random(a.seed)
    rows, gen_total = [], 0
    for i in range(a.n):
        u = r.random()
        if u < 0.4:
            tp = r.randint(16, 256)
        elif u < 0.7:
            tp = r.randint(256, 2048)
        else:
            tp = r.randint(2048, 7000)
        mt = r.choice([128, 256, 256, 512, 512, 1024, 2048])
        mt = min(mt, 8192 - 1 - tp)
        kind = r.choice(["math", "code", "prose", "qa"])
        rows.append({"id": f"r{i:04d}", "kind": kind, "text": make(kind, r, tp),
                     "target_prompt_tokens": tp, "max_tokens": mt})
        gen_total += mt
    # Edge requests: prompt + max_tokens = 8191 exactly (max-model-len 8192,
    # minus the 1 token the replay generates).
    for j, tp in enumerate([7990, 7600, 7200, 7000]):
        kind = ["prose", "code", "qa", "math"][j]
        rows.append({"id": f"e{j:03d}", "kind": kind, "text": make(kind, r, tp),
                     "target_prompt_tokens": tp, "max_tokens": 8191 - tp})
        gen_total += 8191 - tp
    # "alone" subset (run at concurrency 1): the 4 edge requests plus 12 from
    # the main set with max_tokens <= 256, spread over the length classes.
    small = [x for x in rows if x["id"].startswith("r") and x["max_tokens"] <= 256]
    pick = {x["id"] for x in rows if x["id"].startswith("e")}
    for lo, hi, k in [(0, 256, 4), (256, 2048, 4), (2048, 8192, 4)]:
        cand = [x["id"] for x in small if lo <= x["target_prompt_tokens"] < hi]
        pick.update(r.sample(cand, min(k, len(cand))))
    for x in rows:
        x["alone"] = x["id"] in pick
    with open(a.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    h = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    al = [x for x in rows if x["alone"]]
    print(f"{a.out}: {len(rows)} requests, generated tokens {gen_total}, "
          f"prompt tokens (target) {sum(x['target_prompt_tokens'] for x in rows)}, "
          f"max prompt+gen {max(x['target_prompt_tokens'] + x['max_tokens'] for x in rows)}, "
          f"alone: {len(al)} requests, {sum(x['max_tokens'] for x in al)} gen tokens, "
          f"longest {max(x['target_prompt_tokens'] + x['max_tokens'] for x in al)}, sha256 {h}")
    assert gen_total >= 100_000, "raise --n"


if __name__ == "__main__":
    main()
