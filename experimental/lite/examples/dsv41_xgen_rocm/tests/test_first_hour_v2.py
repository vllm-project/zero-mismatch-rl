"""c6 v2 helpers (routing recorder, fc1/fc2 sets) and the waiting GPU idle check. CPU only."""
import os, subprocess, tempfile, textwrap
import torch
import zm_rl_lib as Z

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_routing_recorder_counts_and_layer_rule():
    rec = Z.RoutingRecorder()
    f = rec.wrap(lambda x, w, ids, w13, *rest: "out")
    w13 = torch.zeros(4, 1)
    for ids in ([[0, 1], [1, -1]], [[3, 3], [3, 3]]):             # forward: 2 MoE layers (-1 = unused slot)
        assert f(None, None, torch.tensor(ids), w13) == "out"
    assert rec.calls == [[1, 2, 0, 0], [0, 0, 0, 4]]
    r, p = rec.by_layer([2, 3]); assert p == [] and r == {2: [1, 2, 0, 0], 3: [0, 0, 0, 4]}
    for ids in ([[3, 3], [3, 3]], [[0, 1], [1, -1]]):             # recompute replays, reverse order: accepted
        f(None, None, torch.tensor(ids), w13)
    assert rec.by_layer([2, 3])[1] == []
    f(None, None, torch.tensor([[0, 0]]), w13)                     # one call too many
    assert "5 routing calls" in rec.by_layer([2, 3])[1][0]
    empty = Z.RoutingRecorder()
    assert "0 routing calls" in empty.by_layer([0, 1, 2, 3])[1][0]   # the 4-layer failure: wrapper never fired
    bad = Z.RoutingRecorder(); g = bad.wrap(lambda *a: None)
    for ids in ([[0]], [[1]], [[0]], [[2]]):
        g(None, None, torch.tensor(ids), w13)
    assert "recompute routing differs" in bad.by_layer([0, 1])[1][0]


def test_expert_sets_match():
    n = lambda k, e: f"layers.3.ffn.experts.linear_fc{k}.weight{e}"  # noqa: E731
    assert Z.expert_sets_match([n(1, 2), n(2, 2), n(1, 7), n(2, 7)]) == []
    assert "only fc1 [7]" in Z.expert_sets_match([n(1, 2), n(2, 2), n(1, 7)])[0]


def test_c6_structure():
    src = open(os.path.join(HERE, "first_hour_checks.py")).read()
    c6 = src[src.index("def c6_block"):src.index("def c7_dense_bf16")]
    assert "xd_mod.xv_moe_forward_exact = rec.wrap(orig)" in c6 and "dispatch_rows" not in c6
    assert c6.index('subcheck(f"{tag}: doc alone == packed first"') < c6.index('subcheck("training: zero-gradient rule"')
    assert "frozen, NOT checked" in c6 and "text_docs(a.src_model" in c6
    assert c6.index("failed = [n for n, ok, _ in sub if not ok]") > c6.index('subcheck("training: zero-gradient rule"')


def test_classify_no_grad():
    exp, bad = Z.classify_no_grad(["layers.2.self_attention.indexer.linear_wq_b.linear.weight",
                                   "layers.25.self_attention.core.index_q.linear.weight",
                                   "layers.2.self_attention.linear_proj.weight"])
    assert len(exp) == 2 and bad == ["layers.2.self_attention.linear_proj.weight"]
