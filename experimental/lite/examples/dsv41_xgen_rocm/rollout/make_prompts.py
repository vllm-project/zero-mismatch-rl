#!/usr/bin/env python3
"""Synthetic maths prompts with exactly checkable integer answers, in 5 difficulty levels, for the proof run.

  python3 make_prompts.py --n 256 --seed 1 --out prompts.jsonl [--levels 2,3,4,5]

One JSON object per line: {"id", "level", "family", "answer" (int), "question", "prompt"}.  `prompt` is the chat string our runs use
(zmr-amd3/calib.py): "<｜begin▁of▁sentence｜><｜User｜>{question}<｜Assistant｜></think>", i.e. non-thinking chat mode; send it through the
client, which tokenizes with add_special_tokens=False. Answers come from plain integer arithmetic (checked by an independent
second implementation in the tests). Reward: reward.py (exact match of the last "Answer:" integer).

Why levels: a group of samples gives a gradient only if its rewards differ. Easy questions (answered right every time) and very hard
ones (never right) give nothing, so the set spans accuracies; `expected_mixed.py` turns per-level accuracy into the share of useful groups.
"""
import argparse
import json
import random

SUFFIX = "\nWork it out, then give the final answer on the last line in the form 'Answer: <integer>'."


def chat(q):
    return "<｜begin▁of▁sentence｜><｜User｜>" + q + SUFFIX + "<｜Assistant｜></think>"


def n_digits(rng, d):
    return rng.randint(10 ** (d - 1), 10 ** d - 1)


def fam_mul_add(rng, level):
    d = {1: (2, 2), 2: (3, 2), 3: (3, 3), 4: (4, 4), 5: (5, 5)}[level]
    a, b, c = n_digits(rng, d[0]), n_digits(rng, d[1]), n_digits(rng, d[0])
    return f"Compute {a} * {b} + {c}.", a * b + c


def fam_mod_chain(rng, level):
    d = {1: 2, 2: 3, 3: 3, 4: 4, 5: 5}[level]
    a, b, c, m = n_digits(rng, d), n_digits(rng, d), n_digits(rng, d), rng.randint(7, 10 ** max(2, d - 1))
    return f"What is the remainder when ({a} * {b} - {c}) is divided by {m}?", (a * b - c) % m


def fam_count_div(rng, level):
    n = {1: rng.randint(50, 200), 2: rng.randint(500, 2000), 3: rng.randint(5000, 20000), 4: rng.randint(10 ** 5, 10 ** 6), 5: rng.randint(10 ** 6, 10 ** 8)}[level]
    a, b = rng.randint(3, 12 + 4 * level), rng.randint(5, 20 + 6 * level)
    ans = (n // a) + (n // b) - 2 * (n // _lcm(a, b))          # divisible by exactly one of a, b
    return f"How many integers n with 1 <= n <= {n} are divisible by exactly one of {a} and {b}?", ans


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def _lcm(a, b):
    return a * b // _gcd(a, b)


def fam_linear(rng, level):
    r = 10 ** (level + 1)
    x, a = rng.randint(2, r), rng.randint(2, 9 + 10 * level)
    b = rng.randint(1, r)
    k = a * x + b
    return f"Find the integer x such that {a}x + {b} = {k}.", x


def fam_digit_sum_pow(rng, level):
    k = {1: rng.randint(5, 12), 2: rng.randint(15, 25), 3: rng.randint(30, 50), 4: rng.randint(60, 90), 5: rng.randint(100, 160)}[level]
    base = rng.choice([2, 3, 7])
    return f"What is the sum of the decimal digits of {base}^{k}?", sum(int(ch) for ch in str(base ** k))


FAMILIES = {"mul_add": fam_mul_add, "mod_chain": fam_mod_chain, "count_div": fam_count_div, "linear": fam_linear, "digit_sum_pow": fam_digit_sum_pow}
# linear is only meaningful at the lowest levels (it is a sanity family); the rest scale with the level
WEIGHTS = {1: ["linear", "mul_add", "digit_sum_pow"], 2: ["mul_add", "mod_chain", "count_div", "digit_sum_pow"]}


def make(n, seed, levels):
    rng = random.Random(seed)
    out, seen = [], set()
    i = 0
    while len(out) < n:
        level = levels[i % len(levels)]; i += 1
        fam = rng.choice(WEIGHTS.get(level, ["mul_add", "mod_chain", "count_div", "digit_sum_pow"]))
        q, ans = FAMILIES[fam](rng, level)
        if q in seen:
            continue
        seen.add(q)
        out.append({"id": f"m{seed}_{len(out):04d}", "level": level, "family": fam, "answer": int(ans), "question": q, "prompt": chat(q)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--levels", default="1,2,3,4,5")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = make(a.n, a.seed, [int(x) for x in a.levels.split(",")])
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} prompts to {a.out}")


if __name__ == "__main__":
    main()
