"""Low-host-mem load: ranks load one at a time; arithmetic of the peak; driver wiring."""
import ast, json, os, tempfile
import pytest
import torch.multiprocessing as mp
import zm_rl_lib as Z
import _workers

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(mode, world=4):
    d = tempfile.mkdtemp()
    mp.spawn(_workers.in_turn_worker, args=(world, os.path.join(d, "store"), d, mode), nprocs=world)
    return [json.load(open(os.path.join(d, f"turn_{r}.json"))) for r in range(world)]


def _overlaps(logs):
    iv = sorted((l[0][1], l[1][1], r) for r, l in enumerate(logs))
    return [(a[2], b[2]) for a, b in zip(iv, iv[1:]) if b[0] < a[1]], [r for _, _, r in iv]


def test_in_turn_one_rank_at_a_time_in_rank_order():
    logs = _run("ok")
    assert all(len(l) == 2 for l in logs)
    ov, order = _overlaps(logs)
    assert ov == [] and order == [0, 1, 2, 3]


def test_planted_no_barrier_is_caught():
    ov, _ = _overlaps(_run("no_barrier"))
    assert ov, "without the barrier the loads overlap; the check must see it"


def test_in_turn_barrier_count_and_error():
    calls = []
    Z.in_turn(2, 5, lambda: calls.append("fn"), barrier=lambda: calls.append("b"))
    assert calls == ["b", "b", "fn", "b", "b", "b"]
    with pytest.raises(RuntimeError):
        Z.in_turn(0, 2, lambda: (_ for _ in ()).throw(RuntimeError("load failed")), barrier=lambda: None)


def test_peak_arithmetic():
    o = Z.host_peak_gib("original"); t = Z.host_peak_gib("in_turn"); g = Z.host_peak_gib("gpu_direct")
    assert round(o["load"], 1) == round(8 * (142.1 + 189.1 / 8), 1) == 1325.9
    assert round(t["load"], 1) == round(142.1 + 189.1, 1) == 331.2
    assert round(g["load"], 1) == 189.1
    assert round(t["steady"], 1) == round(189.1 + 8 * 49.5 + 23, 1) == 608.1
    assert o["peak"] > 1300 and t["peak"] == t["steady"] < 650 and g["peak"] == t["peak"]


def test_offload_flag():
    assert Z.offload_block_at_build(False) is True and Z.offload_block_at_build(True) is False


def test_driver_wiring():
    src = open(os.path.join(HERE, "run_zm_rl.py")).read()
    tree = ast.parse(src)
    calls = {getattr(n.func, "attr", None) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert {"in_turn", "offload_block_at_build"} <= calls
    assert "--low-host-mem" in src and "needs --gpu-resident-layers 40" in src
    # the in-turn barrier must be on the gloo control group (GPUs must not spin in NCCL while waiting)
    assert "barrier=lambda: dist.barrier(group=ctl)" in src
    # load_hf_weights is called only inside the placed function, so both modes go through the same code
    assert src.count("vllm_proto.load_hf_weights(") == 1


def test_preload_verdict():
    assert Z.low_mem_preload_verdict(1700, 8) == []
    assert "already in host RAM" in Z.low_mem_preload_verdict(1700, 140)[0]      # planted: build committed the blocks
    assert "needed for one load turn" in Z.low_mem_preload_verdict(150, 8)[0]
    assert Z.mem_available_gib() > 0
    src = open(os.path.join(HERE, "run_zm_rl.py")).read()
    assert src.index("low_mem_preload_verdict") < src.index("Z.in_turn(")


def test_classify_zero_grads():
    routed = {3: [5, 0, 2]}
    names = [f"layers.3.ffn.experts.linear_fc{k}.weight{e}" for k in (1, 2) for e in range(3)] + ["layers.3.attn.wq.weight"]
    zero = ["layers.3.ffn.experts.linear_fc1.weight1", "layers.3.ffn.experts.linear_fc2.weight1"]
    exp, bad = Z.classify_zero_grads(zero, names, routed)
    assert len(exp) == 2 and bad == []
    _, bad = Z.classify_zero_grads(zero + ["layers.3.attn.wq.weight"], names, routed)          # planted: dense zero
    assert [n for n, _ in bad] == ["layers.3.attn.wq.weight"]
    _, bad = Z.classify_zero_grads(["layers.3.ffn.experts.linear_fc1.weight0"], names, routed)  # routed but zero
    assert "received 5 tokens" in bad[0][1]
    _, bad = Z.classify_zero_grads([], names, routed)                                           # unrouted but non-zero
    assert {n for n, _ in bad} == set(zero)
    _, bad = Z.classify_zero_grads(zero, names, None)                                           # counts missing: fail safe
    assert len(bad) == 2


def test_driver_labels_per_document(monkeypatch):
    import run_zm_rl as D
    monkeypatch.setattr(D, "build_psp", lambda lens, ps, dev: lens)
    obj = {"format": "zm_batch/1", "sequences": [
        {"id": "a", "prompt_ids": [1, 2, 3], "generated_ids": [4, 5], "rollout_logprobs_u32": ["3f800000"] * 2, "advantage": 1.0},
        {"id": "b", "prompt_ids": [7, 8], "generated_ids": [9, 10, 11], "rollout_logprobs_u32": ["3f800000"] * 3, "advantage": -1.0}]}
    seqs = D.load_batch(obj, 8192)
    ids, labels, mask, _, _, lens = D.pack(seqs, None, "cpu")
    assert lens == [4, 4]
    assert ids.tolist() == [1, 2, 3, 4, 7, 8, 9, 10]
    assert labels.tolist() == [2, 3, 4, 5, 8, 9, 10, 11]     # doc a ends with its own 5, never b's first token
    assert mask.tolist() == [0, 0, 1, 1, 0, 1, 1, 1]


def test_to_except_layers_refuses_non_device_moves():
    """PR-only hardening (not in the code that ran): the build-time `model.to` override skips `layers` only for a plain
    device move. The function is nested in main(); this test runs its source on a stand-in model."""
    import textwrap, torch
    src = open(os.path.join(HERE, "run_zm_rl.py")).read()
    body = src[src.index("    def _to_except_layers("):src.index("    if args.low_host_mem:\n        VllmDS41Model.to")]
    ns = {"torch": torch}
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.layers = torch.nn.ModuleDict({"0": torch.nn.Linear(2, 2)}); self.head = torch.nn.Linear(2, 2)
    ns["_orig_to"] = torch.nn.Module.to
    exec(textwrap.dedent(body), ns)
    f = ns["_to_except_layers"]
    m = M(); f(m, device="cpu"); assert "0" in m.layers                       # device-only: allowed, layers restored
    f(m, "cpu")
    for bad in ((), {"dtype": torch.float64}), ((torch.float64,), {}), ((), {"device": "cpu", "dtype": torch.float64}):
        with pytest.raises(RuntimeError, match="not a device-only move"):
            f(m, *bad[0], **bad[1])
    assert m.head.weight.dtype == torch.float32
