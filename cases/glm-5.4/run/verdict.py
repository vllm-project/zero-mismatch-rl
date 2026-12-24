#!/usr/bin/env python3
"""verdict.py --logs DIR --steps N --ranks R --batch B --out JSON: did the run show rollout = trainer, bit for bit?

DIR holds P.log and dump/lossfwd_*.json (main.sh). Exit 0 only if every gate holds:
  recipe / steps        RECIPE_RC=0 and the metrics of steps 1..N
  tokens_equal          every trainer grad forward: n_tokens > 0, 0 tokens whose logprob bits differ from the rollout's
  tokens_all_checked    per step: dumps from R trainer ranks, B sequences, and exactly response_length/mean x B tokens
  tokens_no_extra       no dump of a policy version outside 0..N-1
  grad_finite           grad_norm is finite and positive at every step
  tokens_finite         every compared logprob is finite, FP32 on both sides, and carries a gradient
  long_sequences        per step at least one sequence longer than --min-long (sparse top-k really selects)
  experts_move / targets_move
                        between syncs, routed expert bytes changed on every rank; every trained weight class changed
  load_proof            syncs 0..N, R ranks: rank_ok, all_ok, nonexpert_equal, no duplicate, one positive served count
  nonexpert_same_bytes  one digest of the replicated weights across ranks, per sync
  payload_moves         every rank's payload differs from the one of the sync before
  commits               every rank committed every version
  receiver              every rollout rank finished every sync with its MegaMoE weights checked and no tensor moved
  rollout_bi / rollout_graphs / rollout_mega_moe
                        what each rollout rank ran between two syncs (GLM5_ROLLOUT_PATH): BI on; not eager, graphs
                        captured, FULL graph steps, at most --max-eager of the steps outside graphs; MegaMoE experts
  no_nccl_workaround    NCCL_{GRAPH_REGISTER,LOCAL_REGISTER,NVLS_ENABLE} not set to 0 on any node"""
import argparse
import collections
import glob
import json
import os
import re
import sys


def fields(text):
    return dict(i.split("=", 1) for i in text.split() if "=" in i)


def number(text):
    return float(re.sub(r"np\.\w+\((.*)\)", r"\1", text))


def judge(logs, steps, ranks, batch, max_eager=0.2, min_long=0, first=0):
    with open(os.path.join(logs, "P.log"), errors="replace") as f:
        text = f.read().splitlines()
    gates, info = {}, {}
    want, syncs, every = range(first + 1, steps + 1), range(first, steps + 1), set(range(ranks))

    # ---- the recipe
    codes = [m[1] for m in (re.search(r"RECIPE_RC=(\d+)", x) for x in text) if m]
    gates["recipe"] = codes == ["0"]
    if first:  # every rank loaded the state of step ``first``, and its first sync rebuilt the saved payload
        gates["resumed"] = any(f"Setting global step to {first}" in x for x in text)
    metrics = {}
    for x in text:
        m = re.search(r"\bstep:(\d+) - (.*)$", x)
        if m:
            metrics[int(m[1])] = dict(i.strip().partition(":")[::2] for i in m[2].split(" - ") if ":" in i)
    gates["steps"] = all(s in metrics for s in want)
    shown = ("actor/grad_norm", "critic/score/mean", "response_length/mean", "timing_s/step", "timing_s/gen",
             "timing_s/update_actor", "timing_s/update_weights")
    info["per_step"] = {s: {k: number(metrics[s][k]) for k in shown if k in metrics[s]} for s in want if s in metrics}

    norms = [number(metrics.get(s, {}).get("actor/grad_norm", "nan")) for s in want]
    gates["grad_finite"] = all(0 < g < float("inf") for g in norms)

    # ---- tokens
    weak, longs, longest = [], collections.Counter(), 0
    tokens, seqs, actors, bad, differing = (collections.Counter(), collections.Counter(),
                                            collections.defaultdict(set), [], 0)
    for path in sorted(glob.glob(os.path.join(logs, "dump", "lossfwd_*.json"))):
        with open(path) as f:
            r = json.load(f)
        g, name = r.get("grad_fwd_vs_rollout") or {}, os.path.basename(path)
        if g.get("n_diff") != 0 or not g.get("n_tokens") or g.get("bitwise_equal") is not True \
                or r.get("grad_enabled") is not True:
            bad.append({"file": name, "version": r.get("version"), **g})
        if g.get("n_finite") != g.get("n_tokens") or r.get("requires_grad") is not True \
                or g.get("dtypes") != ["torch.float32"] * 2:
            weak.append(name)
        longs[r["version"]] += sum(n - 1 > min_long for n in r.get("seq_lens", []))  # the last token is scored from n - 1
        longest = max([longest, *r.get("seq_lens", [])])
        differing += int(g.get("n_diff", 0))
        tokens[r["version"]] += int(g.get("n_tokens", 0))
        seqs[r["version"]] += int(r.get("n_seqs", 0))
        actors[r["version"]].add((name.split("_")[1], r["pid"]))
    gates["tokens_finite"] = bool(tokens) and not weak
    gates["long_sequences"] = min_long == 0 or all(longs[s - 1] > 0 for s in want)
    info["long"] = {"min_long": min_long, "sequences": dict(longs), "longest": longest}
    cover = {}
    for s in want:
        mean = metrics.get(s, {}).get("response_length/mean")
        cover[s] = {"version": s - 1, "ranks": len(actors[s - 1]), "sequences": seqs[s - 1], "checked": tokens[s - 1],
                    "response_tokens": round(number(mean) * batch) if mean else None}
    gates["tokens_equal"] = bool(tokens) and not bad
    gates["tokens_all_checked"] = all(c["ranks"] == ranks and c["sequences"] == batch
                                      and c["checked"] == c["response_tokens"] for c in cover.values())
    gates["tokens_no_extra"] = set(tokens) == {s - 1 for s in want}
    info["tokens"] = {"per_step": cover, "checked": sum(tokens.values()), "differing": differing, "bad": bad[:20]}

    # ---- weight syncs
    proofs, repeated, commits = {}, [], collections.defaultdict(set)
    receivers, paths = {}, {}
    for x in text:
        m = re.search(r"GLM5_LOAD_PROOF step=(\d+) rank=(\d+) (.*)$", x)
        if m:
            key = (int(m[1]), int(m[2]))
            repeated += [key] if key in proofs else []
            proofs[key] = fields(m[3])
        m = re.search(r"GLM5_VERSION_COMMIT step=(\d+) rank=(\d+)", x)
        if m:
            commits[int(m[1])].add(int(m[2]))
        m = re.search(r"GLM5_RECEIVER sync=(\d+) (.*)$", x)
        if m:  # counts finished syncs from 1
            receivers.setdefault(first + int(m[1]) - 1, []).append(fields(m[2]))
        m = re.search(r"GLM5_ROLLOUT_PATH sync=(\d+) rank=(\d+) (.*)$", x)
        if m:  # printed when sync s starts: what ran since sync s - 1
            paths[(first + int(m[1]), int(m[2]))] = fields(m[3])
    have = all((s, r) in proofs for s in syncs for r in every)
    served = {p.get("served", "") for p in proofs.values()}
    gates["load_proof"] = have and not repeated and len(served) == 1 and served.pop().lstrip("0").isdigit() and all(
        (p.get("rank_ok"), p.get("all_ok"), p.get("nonexpert_equal")) == ("True",) * 3 for p in proofs.values())
    gates["nonexpert_same_bytes"] = have and all(
        len({proofs[(s, r)].get("nonexpert") for r in every}) == 1 for s in syncs)
    gates["payload_moves"] = have and all(
        proofs[(s, r)].get("payload") not in (None, "None", proofs[(s - 1, r)].get("payload"))
        for s in want for r in every)
    gates["commits"] = all(commits[s] == every for s in syncs)
    gates["receiver"] = all(
        len(receivers.get(s, [])) == ranks and all(int(p.get("mega_modules", 0)) > 0 and p.get("moved") == "0"
                                                   for p in receivers[s]) for s in syncs)
    if have:
        info["sync_s"] = {s: max(float(proofs[(s, r)].get("sync_s", 0)) for r in every) for s in syncs}

    # ---- which weights changed
    moved, byte_moves = {}, collections.defaultdict(lambda: [0, 0])
    for x in text:
        m = re.search(r"GLM5_MOVED step=(\d+) rank=(\d+) (\{.*\})", x)
        if m:
            moved[(int(m[1]), int(m[2]))] = json.loads(m[3])
        m = re.search(r"GLM5_MOVED_BYTES step=(\d+) rank=(\d+) \S+\.(w13|w2)_weight (\d+)/(\d+)", x)
        if m:
            c = byte_moves[(int(m[1]), int(m[2]), m[3])]
            c[0], c[1] = c[0] + int(m[4]), c[1] + int(m[5])
    gates["experts_move"] = all(byte_moves[(s, r, w)][0] > 0 for s in want for r in every for w in ("w13", "w2"))
    # the LoRA targets' served names; scales are kept and the emptied placeholders hold no bytes
    classes = ("self_attn.fused_qkv_a_proj.weight", "self_attn.q_b_proj.weight", "self_attn.kv_b_proj.weight",
               "self_attn.o_proj.weight", "mlp.gate_up_proj.weight", "mlp.down_proj.weight", *(f"mlp.mega_experts.{x}_weight" for x in ("w13", "w2", "shared_l1", "shared_l2")))
    gates["targets_move"] = all(moved.get((s, r), {}).get(k, [0])[0] > 0 for s in want for r in every for k in classes)
    # a small update can round back to the same bytes, so whole-tensor stillness is reported, not gated
    info["still"] = {s: {k: {"ranks": len(n), "unchanged": sum(n), "worst": max(n)} for k in classes if (n := [
        c[1] - c[0] for r in every if (c := moved.get((s, r), {}).get(k)) and c[0] != c[1]])} for s in want}
    info["moved"] = {s: moved.get((s, 0)) for s in want}
    info["expert_bytes_moved"] = {s: [sum(byte_moves[(s, r, w)][i] for r in every for w in ("w13", "w2")) for i in (0, 1)] for s in want}

    # ---- what the rollout ran for each step's responses
    ran = [paths.get((s, r)) for s in want for r in every]
    count = lambda p, *keys: sum(int(p.get(k, 0)) for k in keys)  # noqa: E731
    gates["rollout_bi"] = all(p and p.get("bi") == "1" and p.get("kv") == "fp8_ds_mla" for p in ran)
    gates["rollout_graphs"] = all(
        p and p.get("eager") == "0" and count(p, "captured") > 0 and count(p, "full") > 0
        and count(p, "none") <= max_eager * count(p, "full", "piecewise", "none") for p in ran)
    gates["rollout_mega_moe"] = all(
        p and p.get("moe") == "deep_gemm_mega_moe" and count(p, "mega_modules") > 0 and p.get("ep") == "1"
        and p.get("dp") == str(ranks) for p in ran)
    info["rollout_steps"] = {s: {k: sum(count(paths.get((s, r), {}), k) for r in every)
                                 for k in ("full", "piecewise", "none")} for s in want}
    env = [m.groups() for m in (re.search(r"RUN_ENV node=(\d+) (NCCL_\w+)=(\S+)", x) for x in text) if m]
    off = [e for e in env if e[1] in ("NCCL_GRAPH_REGISTER", "NCCL_LOCAL_REGISTER", "NCCL_NVLS_ENABLE") and e[2] == "0"]
    gates["no_nccl_workaround"] = bool(env) and not off
    info["nccl_env"] = sorted({f"{k}={v}" for _, k, v in env})
    return {"pass": all(gates.values()), "gates": gates, "info": info}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--ranks", type=int, required=True)
    ap.add_argument("--batch", type=int, required=True, help="sequences per step")
    ap.add_argument("--max-eager", type=float, default=0.2, help="largest share of real steps outside CUDA graphs")
    ap.add_argument("--min-long", type=int, default=0, help="each step needs a sequence longer than this")
    ap.add_argument("--first", type=int, default=0, help="the step this run resumed from")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    result = judge(a.logs, a.steps, a.ranks, a.batch, a.max_eager, a.min_long, a.first)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)
    for gate, ok in result["gates"].items():
        print("PASS" if ok else "FAIL", gate)
    print(json.dumps(result["info"]["tokens"]))
    print(json.dumps(result["info"]["rollout_steps"]))
    for k in ("long", "still", "moved", "expert_bytes_moved"):
        print(k, json.dumps(result["info"][k]))
    print("VERDICT", "PASS" if result["pass"] else "FAIL")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
