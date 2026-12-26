"""Tests for the seven per-step checks. Each has a planted fault."""
import ast, json, math, os, subprocess, sys, tempfile
from pathlib import Path
import pytest, torch
import torch.multiprocessing as mp
import zm_rl_lib as Z
import _workers

PROOF = Path(__file__).resolve().parents[1]


def seq(i, n=3, bits=None, ok=True):
    u32 = bits or [Z.u32h(-0.1 * (j + 1 + i)) for j in range(n)]
    return {"id": f"s{i}", "n_gen": n, "u32": u32}


def ev_for(batch, flip=None, drop=None, short=None, wrong_report=None):
    out = {}
    for s in batch:
        tu = list(s["u32"])
        if flip == s["id"]:
            tu[0] = Z.u32h(0.5)
        if short == s["id"]:
            tu = tu[:-1]
        d = sum(a != b for a, b in zip(tu, s["u32"]))
        out[s["id"]] = {"trainer_u32": tu, "diffs": d if wrong_report != s["id"] else 0, "n": len(tu)}
    if drop:
        out.pop(drop)
    return out


# ---- 2. gate completeness ---------------------------------------------------------------------------------------
def test_gate_passes_only_when_everything_is_checked():
    batch = [seq(i) for i in range(4)]
    problems, st = Z.gate_verdict(ev_for(batch), batch, 12)
    assert problems == [] and st == {"checked": 12, "diffs": 0}


@pytest.mark.parametrize("fault", ["flip", "drop", "short", "wrong_report", "extra", "n_global", "duplicate"])
def test_planted_gate_faults_are_detected(fault):
    batch = [seq(i) for i in range(4)]
    n_global = 12
    kw = {"flip": dict(flip="s1"), "drop": dict(drop="s2"), "short": dict(short="s0"),
          "wrong_report": dict(flip="s3", wrong_report="s3")}.get(fault, {})
    ev = ev_for(batch, **kw)
    if fault == "extra":
        ev["ghost"] = {"trainer_u32": [], "diffs": 0, "n": 0}
    if fault == "n_global":
        n_global = 13
    if fault == "duplicate":
        batch = batch + [dict(batch[0])]
    problems, _ = Z.gate_verdict(ev, batch, n_global)
    assert problems, fault
    if fault == "wrong_report":
        assert any("recount" in p for p in problems)     # a sequence that claims 0 differences while its bits differ


# ---- 1. training-forward bit check before the optimizer step ----------------------------------------------------
def test_train_verdict_stops_on_bit_diffs_tokens_and_nan():
    assert Z.train_verdict(1.5, 100, 0, 100) == []
    assert Z.train_verdict(1.5, 100, 2, 100)                      # bit differences
    assert Z.train_verdict(1.5, 99, 0, 100)                       # not every token trained
    assert Z.train_verdict(float("nan"), 100, 0, 100)             # NaN loss
    assert Z.train_verdict(float("inf"), 100, 0, 100)


def _main_calls(src=None):
    src = src or (PROOF / "run_zm_rl.py").read_text()
    main = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = {}
    for n in ast.walk(main):
        if isinstance(n, ast.Call):
            f = n.func
            name = (f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None))
            full = f"{f.value.id}.{f.attr}" if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) else name
            calls.setdefault(full, []).append(n.lineno)
    return calls


def order_problems(src=None):
    c = _main_calls(src)
    step = min(c["opt.step"])
    bad = [m for m in ("Z.check_batch_identity", "Z.gate_verdict", "Z.train_verdict") if min(c[m]) > step]
    bad += [m for m in ("Z.change_verdict", "Z.stale_verdict", "Z.chain_id") if min(c[m]) < step]
    if not (len(c["dense_agree"]) >= 2 and min(c["dense_agree"]) < step < max(c["dense_agree"])):
        bad.append("dense_agree before and after the update")
    if "Z.release_id" not in c:
        bad.append("Z.release_id")
    return bad


def test_driver_calls_the_checks_in_the_right_order():
    assert order_problems() == []


def test_planted_reordering_is_caught():
    """move the optimizer step in front of the gate: the order rule must flag it (so the test above is not vacuous)"""
    src = (PROOF / "run_zm_rl.py").read_text()
    assert "            info = opt.step(lr)\n" in src
    bad = src.replace("            info = opt.step(lr)\n", "            info = None\n", 1)
    bad = bad.replace("        n_global = float(sum(sum(s[\"mask\"]) for s in batch))\n",
                      "        n_global = float(sum(sum(s[\"mask\"]) for s in batch))\n        info = opt.step(lr)\n", 1)
    assert "info = opt.step(lr)\n        #" in bad or "        info = opt.step(lr)\n" in bad
    assert order_problems(bad)


# ---- 3. no resume --------------------------------------------------------------------------------------------------
def test_start_step_above_zero_is_refused():
    r = subprocess.run([sys.executable, str(PROOF / "run_zm_rl.py"), "--src-model", "x", "--batch-dir", "y", "--out-dir", "z",
                        "--start-step", "1"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and "no resume" in r.stderr


def test_start_step_zero_passes_argument_parsing_and_fails_later():
    r = subprocess.run([sys.executable, str(PROOF / "run_zm_rl.py"), "--src-model", "x", "--batch-dir", "y", "--out-dir", "z"],
                       capture_output=True, text=True, timeout=120)
    assert "no resume" not in r.stderr       # it gets past the check (and then needs RANK/CUDA, which is not here)


# ---- 4. non-finite gradient norm -----------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_gradient_stops_before_the_update(bad):
    p = torch.nn.Parameter(torch.randn(8)); q = torch.nn.Parameter(torch.randn(4))
    before = (p.detach().clone(), q.detach().clone())
    opt = Z.ZmAdamW([("dense.p", p), ("layers.1.ffn.experts.q", q)], max_grad_norm=1.0)
    p.grad = torch.randn(8); q.grad = torch.full((4,), bad)
    with pytest.raises(Z.NonFiniteGradient):
        opt.step(1e-2)
    assert torch.equal(p, before[0]) and torch.equal(q, before[1]) and opt.step_count == 0


def test_planted_unguarded_step_would_poison_the_weights(monkeypatch):
    """without the guard a NaN norm gives clip coef NaN-free compare: show what happens (weights become NaN)"""
    p = torch.nn.Parameter(torch.randn(8))
    opt = Z.ZmAdamW([("dense.p", p)], max_grad_norm=None)       # no clipping => no norm test: the old behaviour
    p.grad = torch.full((8,), float("nan"))
    monkeypatch.setattr(Z.math, "isfinite", lambda x: True)     # remove the new guard
    opt.step(1e-2)
    assert torch.isnan(p).any()


# ---- 5. nothing changed / zero advantages ------------------------------------------------------------------------------
def test_zero_advantage_batch_is_refused_and_zero_gradient_changes_nothing():
    import run_zm_rl as D
    obj = {"format": "zm_batch/1", "sequences": [
        {"id": f"s{i}", "group": "g", "prompt_ids": [1, 2], "generated_ids": [3, 4], "rollout_logprobs_u32": [Z.u32h(-1.0)] * 2, "reward": 1.0}
        for i in range(3)]}
    with pytest.raises(ValueError, match="every advantage is 0"):
        D.load_batch(obj, 8192)
    D.load_batch(obj, 8192, allow_zero_adv=True)
    p = torch.nn.Parameter(torch.randn(16).bfloat16()); before = p.detach().clone()
    o = Z.ZmAdamW([("dense.p", p)], max_grad_norm=1.0)
    for _ in range(3):
        p.grad = torch.zeros(16, dtype=torch.bfloat16); o.step(1e-4)
    assert torch.equal(p, before)


def test_change_verdict_and_counts(tmp_path):
    from sparse_delta import tensor_sha256  # noqa: F401
    import test_delta_chain as T
    (tmp_path / "release").mkdir(); rel = T.make_release(tmp_path / "release")
    chain = Z.DeltaChain(tmp_path / "release")
    same = {k: v.clone() for k, v in rel.items()}                  # an "update" that changed nothing
    info = chain.export_step(same, tmp_path / "d1")
    c = Z.count_changes(info["tensors"])
    assert c["total"] == 0 and Z.change_verdict(c)                  # fails as a proof
    new = T.mutate(rel, 1)
    info = chain.export_step(new, tmp_path / "d2")
    c = Z.count_changes(info["tensors"])
    assert c["fp4_expert_codes"] == 1 and c["dense"] == 2 and c["total"] == 3 and Z.change_verdict(c) == []


def test_stale_control_end_to_end_on_a_tiny_model():
    torch.manual_seed(0)
    lin = torch.nn.Linear(6, 5, bias=False); x = torch.randn(7, 6); y = torch.randint(0, 5, (7,))
    bits = lambda: torch.log_softmax(lin(x), -1).gather(1, y[:, None]).squeeze(1).detach().contiguous().view(torch.int32)  # noqa: E731
    opt = Z.ZmAdamW([("dense.w", lin.weight)], max_grad_norm=None)
    for lr, expect_pass in ((1e-2, True), (0.0, False)):           # a real update vs an update that does nothing
        old = bits()                                                # "the old rollout's bits" = the weights before this update
        lin.weight.grad = torch.randn_like(lin.weight)
        opt.step(lr)
        diffs = int((bits() != old).sum())
        assert (Z.stale_verdict(diffs, 7) == []) == expect_pass


# ---- 6. dense parameters identical across ranks ----------------------------------------------------------------------
def test_digest_detects_changed_and_swapped_elements_and_matches_otherwise():
    a = [("w", torch.randn(1000)), ("b", torch.randn(10).bfloat16())]
    same = [(n, t.clone()) for n, t in a]
    assert Z.digests_agree([Z.dense_digest(a), Z.dense_digest(same)]) == []
    ch = [(n, t.clone()) for n, t in a]; ch[0][1][3] += 1e-3
    assert Z.digests_agree([Z.dense_digest(a), Z.dense_digest(ch)])
    sw = [(n, t.clone()) for n, t in a]; sw[0][1][[4, 9]] = sw[0][1][[9, 4]]     # same multiset of values, different order
    assert Z.digests_agree([Z.dense_digest(a), Z.dense_digest(sw)])
    ch2 = [(n, t.clone()) for n, t in a]; ch2[1][1][2] = (ch2[1][1][2].float() + 1).bfloat16()
    assert Z.digests_agree([Z.dense_digest(a), Z.dense_digest(ch2)])


def test_two_process_gloo_digest_agree_and_diverged():
    for mode, expect in (("same", 0), ("diverged", 1)):
        d = tempfile.mkdtemp()
        mp.spawn(_workers.digest_worker, args=(2, os.path.join(d, "store"), d, mode), nprocs=2)
        assert len(torch.load(os.path.join(d, f"digest_{mode}.pt"))["problems"]) == expect


def test_dense_named_params_excludes_experts_and_engram_table():
    from test_driver_glue import Tiny
    names = [n for n, _ in Z.dense_named_params(Tiny())]
    assert not any(".ffn.experts." in n for n in names) and "engrams.1.embed.weight" not in names
    assert "head.weight" in names and "engrams.1.wkv.weight" in names                 # frozen dense params still compared


# ---- 7. weights identity in the batch -------------------------------------------------------------------------------------
def test_batch_identity_and_chain_id(tmp_path):
    (tmp_path / "config.json").write_text("{}"); (tmp_path / "model.safetensors.index.json").write_text('{"weight_map":{}}')
    r0 = Z.release_id(tmp_path)
    assert Z.check_batch_identity({"weights_version": 0, "weights_id": r0}, 0, r0) == []
    assert Z.check_batch_identity({"weights_version": 1, "weights_id": r0}, 0, r0)               # wrong version
    assert Z.check_batch_identity({"weights_version": 0, "weights_id": "x"}, 0, r0)              # wrong id
    assert Z.check_batch_identity({"weights_version": 0}, 0, r0)                                 # field missing
    a = Z.chain_id(Z.chain_id(r0, "m1"), "m2"); b = Z.chain_id(Z.chain_id(r0, "m2"), "m1")
    assert a != b and a != Z.chain_id(r0, "m2")                                                  # order and length matter
    (tmp_path / "config.json").write_text('{"x":1}')
    assert Z.release_id(tmp_path) != r0                                                          # another snapshot


def test_control_collectives_use_the_gloo_group_and_the_pg_timeout_is_long():
    """between steps the trainer waits for a batch while the rollout restarts (>10 min): object collectives go through `ctl` (gloo)
    and init_process_group gets a timeout"""
    src = (PROOF / "run_zm_rl.py").read_text()
    tree = ast.parse(src)
    objs = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr in ("all_gather_object", "broadcast_object_list")]
    assert objs and all(any(k.arg == "group" for k in n.keywords) for n in objs)
    init = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "init_process_group"]
    assert init and any(k.arg == "timeout" for k in init[0].keywords)
    assert 'backend="gloo"' in src
