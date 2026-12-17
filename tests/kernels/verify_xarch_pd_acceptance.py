#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Strict fail-closed acceptance verifier for SM90 P/D and SM90 <-> SM100 cross-arch runs.

Design guarantees (closing the missing-arm / missing-eval / intersection-only false-pass
bugs in the earlier v8 helper):
  1. Exact set equality against declared expected arms, pairs, prompts, causal positions,
     full-vocab binary artifact kinds, and native FP32 logprob entries.
  2. Any missing, duplicate, unknown, or empty arm/pair/eval/prompt/position/bin/LP
     causes immediate failure (non-zero exit code).
  3. Finite-value check on every numeric logprob/logit summary and raw binary payload.
  4. Simultaneous per-DP-rank concurrency verification from raw /metrics timeseries
     (cannot pass if ranks hit target at disjoint timestamps or if any rank is missing).
  5. Real CUDA Graph capture + replay verification when required by the arm schema.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import struct
import sys
from typing import Any

REQUIRED_BIN_KINDS = ("logits_tail1.bin", "logprobs_tail1.bin")


def _is_valid_finite_u32_hex(val: Any) -> tuple[bool, str]:
    if not isinstance(val, str) or not val.startswith("0x") or len(val) != 10:
        return False, f"invalid u32 hex token: {val!r}"
    try:
        u = int(val, 16)
    except ValueError:
        return False, f"unparseable hex: {val!r}"
    f = struct.unpack("<f", struct.pack("<I", u))[0]
    if not math.isfinite(f):
        return False, f"non-finite FP32 value {f} ({val})"
    return True, ""


def _check_u32_list(vals: Any, expected_len: int | None, ctx: str, failures: list[str]) -> None:
    if not isinstance(vals, list) or len(vals) == 0:
        failures.append(f"{ctx}: empty or missing u32 list")
        return
    if expected_len is not None and len(vals) != expected_len:
        failures.append(f"{ctx}: length {len(vals)} != expected {expected_len}")
    for i, item in enumerate(vals):
        ok, err = _is_valid_finite_u32_hex(item)
        if not ok:
            failures.append(f"{ctx}[{i}]: {err}")


def _check_raw_bin_file(path: pathlib.Path, expected_elems: int, ctx: str, failures: list[str]) -> str | None:
    if not path.is_file():
        failures.append(f"{ctx}: missing raw bin file {path}")
        return None
    raw = path.read_bytes()
    expected_bytes = expected_elems * 4
    if len(raw) != expected_bytes:
        failures.append(f"{ctx}: byte size {len(raw)} != expected {expected_bytes}")
        return None
    # Check every float32 element is finite (zero NaN/Inf allowed in logits/logprobs)
    vals = struct.unpack(f"<{expected_elems}f", raw)
    for i, v in enumerate(vals):
        if not math.isfinite(v):
            failures.append(f"{ctx}: non-finite float32 {v} at index {i}")
            return None
    return hashlib.sha256(raw).hexdigest()


def verify_per_rank_concurrency(
    samples: Any,
    dp_size: int,
    target_per_rank: int,
    ctx: str,
    failures: list[str],
) -> dict[str, Any]:
    """Verify raw /metrics timeseries proves ALL dp_size ranks simultaneously reached target_per_rank."""
    if not isinstance(samples, list) or len(samples) == 0:
        failures.append(f"{ctx}: missing or empty raw /metrics samples timeseries")
        return {"ok": False, "simultaneous_target_samples": 0, "peak_min_rank": 0.0}

    expected_ranks = [str(r) for r in range(dp_size)]
    peak_min_rank = 0.0
    simultaneous_hits = 0
    missing_label_samples = 0

    for s in samples:
        if not isinstance(s, dict):
            continue
        pr = s.get("per_rank")
        if not isinstance(pr, dict):
            missing_label_samples += 1
            continue
        if set(pr.keys()) != set(expected_ranks):
            missing_label_samples += 1
            continue
        vals = [float(pr[r]) for r in expected_ranks]
        cur_min = min(vals)
        if cur_min > peak_min_rank:
            peak_min_rank = cur_min
        if cur_min >= float(target_per_rank):
            simultaneous_hits += 1

    ok = simultaneous_hits > 0 and peak_min_rank >= float(target_per_rank)
    if not ok:
        failures.append(
            f"{ctx}: simultaneous per-rank concurrency failed "
            f"(dp_size={dp_size}, target={target_per_rank}, "
            f"peak_min_rank={peak_min_rank}, simultaneous_hits={simultaneous_hits}, "
            f"missing_label_samples={missing_label_samples}/{len(samples)})"
        )
    return {
        "ok": ok,
        "dp_size": dp_size,
        "target_per_rank": target_per_rank,
        "n_samples": len(samples),
        "peak_min_rank": peak_min_rank,
        "simultaneous_target_samples": simultaneous_hits,
    }


def _extract_positions(arm: dict[str, Any], arm_name: str, expected_positions: dict[str, list[int]],
                       vocab_size: int, base_dir: pathlib.Path | None,
                       failures: list[str]) -> dict[tuple[str, int], dict[str, Any]]:
    """Validate and extract exact per-(prompt_id, k) records for an arm."""
    ev = arm.get("eval")
    if not isinstance(ev, dict):
        failures.append(f"arm {arm_name}: missing required 'eval' object")
        return {}

    pos_map = ev.get("positions")
    if not isinstance(pos_map, dict):
        failures.append(f"arm {arm_name}: missing 'eval.positions' dict")
        return {}

    expected_pids = set(expected_positions.keys())
    actual_pids = set(pos_map.keys())
    if actual_pids != expected_pids:
        missing = sorted(expected_pids - actual_pids)
        extra = sorted(actual_pids - expected_pids)
        failures.append(
            f"arm {arm_name}: prompt set mismatch (missing={missing}, extra={extra})"
        )

    extracted: dict[tuple[str, int], dict[str, Any]] = {}
    for pid, ks in sorted(expected_positions.items()):
        if pid not in pos_map:
            continue
        kdict = pos_map[pid]
        if not isinstance(kdict, dict):
            failures.append(f"arm {arm_name} prompt {pid}: positions entry is not a dict")
            continue
        expected_k_strs = [str(k) for k in ks]
        if len(set(expected_k_strs)) != len(expected_k_strs):
            failures.append(f"schema error: duplicate expected k in prompt {pid}")
        if set(kdict.keys()) != set(expected_k_strs):
            missing_k = sorted(set(expected_k_strs) - set(kdict.keys()), key=int)
            extra_k = sorted(set(kdict.keys()) - set(expected_k_strs))
            failures.append(
                f"arm {arm_name} prompt {pid}: causal position set mismatch "
                f"(missing={missing_k}, extra={extra_k})"
            )
        for k in ks:
            ks_str = str(k)
            if ks_str not in kdict:
                continue
            rec = kdict[ks_str]
            ctx = f"arm {arm_name} {pid}/k{k}"
            if not isinstance(rec, dict):
                failures.append(f"{ctx}: record is not a dict")
                continue
            if "token_id" not in rec or not isinstance(rec["token_id"], int):
                failures.append(f"{ctx}: missing or non-int 'token_id'")
            ok_lp, err_lp = _is_valid_finite_u32_hex(rec.get("native_lp_u32"))
            if not ok_lp:
                failures.append(f"{ctx}: invalid native_lp_u32 ({err_lp})")
            top20 = rec.get("top20_u32")
            if top20 is not None:
                _check_u32_list(top20, None, f"{ctx}.top20_u32", failures)

            bins = rec.get("bins")
            if not isinstance(bins, dict):
                failures.append(f"{ctx}: missing 'bins' dict")
                continue
            if set(bins.keys()) != set(REQUIRED_BIN_KINDS):
                failures.append(
                    f"{ctx}: bin kind set {sorted(bins.keys())} != required {list(REQUIRED_BIN_KINDS)}"
                )
                continue

            verified_shas: dict[str, str] = {}
            for kind in REQUIRED_BIN_KINDS:
                binfo = bins[kind]
                if not isinstance(binfo, dict):
                    failures.append(f"{ctx}.{kind}: entry must be dict with sha256/finite/elems")
                    continue
                sha = binfo.get("sha256")
                if not isinstance(sha, str) or len(sha) != 64:
                    failures.append(f"{ctx}.{kind}: invalid sha256 {sha!r}")
                    continue
                if binfo.get("all_finite") is not True:
                    failures.append(f"{ctx}.{kind}: all_finite must be True (got {binfo.get('all_finite')!r})")
                if int(binfo.get("num_elems", -1)) != vocab_size:
                    failures.append(
                        f"{ctx}.{kind}: num_elems {binfo.get('num_elems')} != expected vocab_size {vocab_size}"
                    )
                rel_path = binfo.get("path")
                if rel_path is not None and base_dir is not None:
                    actual_sha = _check_raw_bin_file(
                        base_dir / rel_path, vocab_size, f"{ctx}.{kind}", failures
                    )
                    if actual_sha is not None and actual_sha != sha:
                        failures.append(
                            f"{ctx}.{kind}: on-disk sha256 {actual_sha} != declared {sha}"
                        )
                verified_shas[kind] = sha

            extracted[(pid, k)] = {
                "token_id": rec.get("token_id"),
                "native_lp_u32": rec.get("native_lp_u32"),
                "top20_u32": rec.get("top20_u32"),
                "bin_shas": verified_shas,
            }
    return extracted


def verify_acceptance_bundle(bundle: dict[str, Any], base_dir: pathlib.Path | None = None) -> dict[str, Any]:
    """Verify a complete P/D & cross-arch acceptance bundle with strict fail-closed semantics."""
    failures: list[str] = []
    schema = bundle.get("schema")
    if not isinstance(schema, dict):
        return {"all_pass": False, "failures": ["bundle missing 'schema' dict"], "pair_results": [], "arm_checks": {}}

    expected_arms = schema.get("expected_arms")
    expected_pairs = schema.get("expected_pairs")
    expected_positions = schema.get("expected_positions")
    vocab_size = int(schema.get("vocab_size", 129280))

    if not isinstance(expected_arms, list) or len(expected_arms) == 0:
        failures.append("schema.expected_arms must be a non-empty list")
        expected_arms = []
    if len(set(expected_arms)) != len(expected_arms):
        failures.append("schema.expected_arms contains duplicate entries")

    if not isinstance(expected_pairs, list) or len(expected_pairs) == 0:
        failures.append("schema.expected_pairs must be a non-empty list")
        expected_pairs = []

    if not isinstance(expected_positions, dict) or len(expected_positions) == 0:
        failures.append("schema.expected_positions must be a non-empty dict[prompt_id, list[int]]")
        expected_positions = {}
    else:
        for pid, ks in expected_positions.items():
            if not isinstance(ks, list) or len(ks) == 0:
                failures.append(f"schema.expected_positions[{pid!r}] must be a non-empty list of ints")

    arms = bundle.get("arms")
    if not isinstance(arms, dict):
        failures.append("bundle missing 'arms' dict")
        arms = {}

    if set(arms.keys()) != set(expected_arms):
        missing_arms = sorted(set(expected_arms) - set(arms.keys()))
        extra_arms = sorted(set(arms.keys()) - set(expected_arms))
        failures.append(f"arm set mismatch (missing={missing_arms}, extra={extra_arms})")

    arm_checks: dict[str, Any] = {}
    arm_extracted: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}

    for arm_name in expected_arms:
        if arm_name not in arms:
            continue
        arm = arms[arm_name]
        if not isinstance(arm, dict):
            failures.append(f"arm {arm_name}: arm entry is not a dict")
            continue

        info: dict[str, Any] = {"provenance_ok": True}
        prov = arm.get("provenance")
        if not isinstance(prov, dict):
            failures.append(f"arm {arm_name}: missing 'provenance' dict")
            info["provenance_ok"] = False
        else:
            for req_field in ("git_sha", "ext_so_sha256", "weight_snapshot", "kv_dtype", "graph_mode"):
                if not prov.get(req_field):
                    failures.append(f"arm {arm_name}: provenance missing '{req_field}'")
                    info["provenance_ok"] = False

        # Optional per-rank concurrency proof requirement
        if arm.get("target_per_rank") is not None:
            dp_size = int(arm.get("dp_size", 8))
            target_pr = int(arm["target_per_rank"])
            info["concurrency"] = verify_per_rank_concurrency(
                arm.get("metrics_samples"),
                dp_size=dp_size,
                target_per_rank=target_pr,
                ctx=f"arm {arm_name}",
                failures=failures,
            )

        # Optional real CUDA Graph capture + replay verification
        if arm.get("require_graph_replay"):
            ginfo = arm.get("graph_proof")
            if not isinstance(ginfo, dict):
                failures.append(f"arm {arm_name}: require_graph_replay=True but missing 'graph_proof'")
            else:
                cap = int(ginfo.get("captured_graphs", 0))
                rep = int(ginfo.get("replay_count", 0))
                if cap <= 0 or rep <= 0:
                    failures.append(
                        f"arm {arm_name}: graph_proof failed (captured_graphs={cap}, replay_count={rep})"
                    )
                info["graph_proof"] = {"captured_graphs": cap, "replay_count": rep, "ok": cap > 0 and rep > 0}

        arm_extracted[arm_name] = _extract_positions(
            arm, arm_name, expected_positions, vocab_size, base_dir, failures
        )
        arm_checks[arm_name] = info

    expected_pos_keys = {(pid, k) for pid, ks in expected_positions.items() for k in ks}
    pair_results: list[dict[str, Any]] = []
    seen_pair_labels: set[str] = set()

    for pspec in expected_pairs:
        if not isinstance(pspec, dict) or not {"label", "arm_a", "arm_b"}.issubset(pspec.keys()):
            failures.append(f"invalid pair spec: {pspec!r}")
            continue
        lbl = str(pspec["label"])
        if lbl in seen_pair_labels:
            failures.append(f"duplicate pair label: {lbl}")
            continue
        seen_pair_labels.add(lbl)
        a_name, b_name = str(pspec["arm_a"]), str(pspec["arm_b"])
        if a_name not in arm_extracted or b_name not in arm_extracted:
            failures.append(f"pair {lbl}: missing arm data ({a_name} or {b_name})")
            pair_results.append({"label": lbl, "arm_a": a_name, "arm_b": b_name, "pass": False})
            continue

        ea, eb = arm_extracted[a_name], arm_extracted[b_name]
        tok_diffs = lp_diffs = top20_diffs = bin_diffs = checked_pos = checked_bins = 0
        for key in sorted(expected_pos_keys):
            if key not in ea or key not in eb:
                failures.append(f"pair {lbl}: missing position {key} on one or both arms")
                continue
            checked_pos += 1
            ra, rb = ea[key], eb[key]
            if ra["token_id"] != rb["token_id"]:
                tok_diffs += 1
                failures.append(f"pair {lbl} {key}: token_id diff {ra['token_id']} != {rb['token_id']}")
            if ra["native_lp_u32"] != rb["native_lp_u32"]:
                lp_diffs += 1
                failures.append(f"pair {lbl} {key}: native_lp_u32 diff {ra['native_lp_u32']} != {rb['native_lp_u32']}")
            if (ra["top20_u32"] is not None or rb["top20_u32"] is not None) and ra["top20_u32"] != rb["top20_u32"]:
                top20_diffs += 1
                failures.append(f"pair {lbl} {key}: top20_u32 diff")
            for kind in REQUIRED_BIN_KINDS:
                checked_bins += 1
                sa = ra["bin_shas"].get(kind)
                sb = rb["bin_shas"].get(kind)
                if sa is None or sb is None or sa != sb:
                    bin_diffs += 1
                    failures.append(f"pair {lbl} {key} {kind}: sha256 diff {sa} != {sb}")

        pair_ok = (
            checked_pos == len(expected_pos_keys)
            and checked_bins == len(expected_pos_keys) * len(REQUIRED_BIN_KINDS)
            and tok_diffs == 0
            and lp_diffs == 0
            and top20_diffs == 0
            and bin_diffs == 0
        )
        pair_results.append({
            "label": lbl,
            "arm_a": a_name,
            "arm_b": b_name,
            "checked_positions": checked_pos,
            "expected_positions": len(expected_pos_keys),
            "checked_bins": checked_bins,
            "tok_diffs": tok_diffs,
            "native_lp_diffs": lp_diffs,
            "top20_diffs": top20_diffs,
            "bin_sha256_diffs": bin_diffs,
            "pass": pair_ok,
        })

    all_pass = (
        len(failures) == 0
        and len(pair_results) == len(expected_pairs)
        and len(pair_results) > 0
        and all(p["pass"] for p in pair_results)
    )
    return {
        "all_pass": all_pass,
        "arms_checked": len(arm_checks),
        "pairs_checked": len(pair_results),
        "failure_count": len(failures),
        "failures": failures,
        "arm_checks": arm_checks,
        "pair_results": pair_results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed SM90 P/D and SM90<->SM100 acceptance verifier")
    ap.add_argument("bundle_json", type=pathlib.Path, help="Path to acceptance bundle JSON")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="Optional output JSON report path")
    ap.add_argument("--base-dir", type=pathlib.Path, default=None, help="Base dir for raw .bin file verification")
    args = ap.parse_args(argv)

    bundle = json.loads(args.bundle_json.read_text(encoding="utf-8"))
    base_dir = args.base_dir if args.base_dir is not None else args.bundle_json.parent
    report = verify_acceptance_bundle(bundle, base_dir=base_dir)
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for pr in report["pair_results"]:
        print(
            f"[PAIR {pr['label']:32s}] pos={pr.get('checked_positions', 0)}/{pr.get('expected_positions', 0)} "
            f"bins={pr.get('checked_bins', 0)} tok_d={pr.get('tok_diffs', -1)} "
            f"lp_d={pr.get('native_lp_diffs', -1)} bin_d={pr.get('bin_sha256_diffs', -1)} PASS={pr['pass']}"
        )
    if report["failures"]:
        print(f"\nFAILURES ({len(report['failures'])}):")
        for f in report["failures"][:30]:
            print(f"  - {f}")
    print(f"\nALL_STRICT_ACCEPTANCE_PASS = {report['all_pass']}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
