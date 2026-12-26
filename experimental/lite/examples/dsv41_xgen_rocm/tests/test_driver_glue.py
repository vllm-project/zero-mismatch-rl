import json, os, threading, time
import pytest, torch
import torch.distributed as dist
import zm_rl_lib as Z
import run_zm_rl as D


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = torch.nn.Linear(4, 4, bias=False)
        self.ffn = torch.nn.Module(); self.ffn.experts = torch.nn.Module()
        self.ffn.experts.weight0 = torch.nn.Parameter(torch.randn(3, 4)); self.ffn.experts.weight1 = torch.nn.Parameter(torch.randn(3, 4))


class Tiny(torch.nn.Module):
    def __init__(self, n=5):
        super().__init__()
        self.layers = torch.nn.ModuleDict({str(i): Block() for i in range(n)})
        self.embed = torch.nn.Embedding(10, 4); self.norm = torch.nn.LayerNorm(4); self.head = torch.nn.Linear(4, 10, bias=False)
        self.engrams = {"1": torch.nn.Module()}
        self.engrams["1"].wkv = torch.nn.Linear(4, 4, bias=False); self.engrams["1"].embed = torch.nn.Embedding(8, 4)


def test_select_trainable_default_spec():
    m = Tiny(); names = Z.select_trainable(m, Z.TrainableSpec(last_k_experts=2))
    exp = set(names["expert"])
    assert exp == {f"layers.{i}.ffn.experts.weight{j}" for i in (3, 4) for j in (0, 1)}
    assert "head.weight" in names["frozen"] and not m.head.weight.requires_grad
    assert "embed.weight" in names["dense"] and "engrams.1.wkv.weight" in names["dense"]
    assert "engrams.1.embed.weight" in names["frozen"]                       # frozen table
    assert all(f"layers.{i}.ffn.experts.weight0" in names["frozen"] for i in (0, 1, 2))


def test_dense_only_and_train_head_switches():
    m = Tiny(); n0 = Z.select_trainable(m, Z.TrainableSpec(last_k_experts=0, freeze_head=False, freeze_embed=True))
    assert not n0["expert"] and "head.weight" in n0["dense"] and "embed.weight" in n0["frozen"]


def test_optimizer_on_selected_set_updates_only_trainable_and_only_when_grad():
    m = Tiny(); torch.manual_seed(0)
    names = Z.select_trainable(m, Z.TrainableSpec(last_k_experts=1))
    train = {n for n in names["dense"] + names["expert"]}
    named = [(n, p) for n, p in Z.iter_named_params(m) if n in train]
    before = {n: p.detach().clone() for n, p in Z.iter_named_params(m)}
    opt = Z.ZmAdamW(named, max_grad_norm=1.0)
    for n, p in named:
        p.grad = torch.randn_like(p)
    opt.step(1e-2)
    for n, p in Z.iter_named_params(m):
        assert (not torch.equal(p, before[n])) == (n in train), n
    assert all(p.grad is None for _, p in named)


def batch_obj(n=3, plen=4, glen=3):
    seqs = []
    for i in range(n):
        seqs.append({"id": f"s{i}", "group": "g0", "prompt_ids": list(range(10, 10 + plen)), "generated_ids": list(range(50, 50 + glen)),
                     "rollout_logprobs_u32": [Z.u32h(-0.5 * (j + 1)) for j in range(glen)], "reward": float(i % 2)})
    return {"format": "zm_batch/1", "sequences": seqs}


def test_load_batch_conventions():
    b = D.load_batch(batch_obj(), 8192)
    s = b[0]
    assert s["ids"] == [10, 11, 12, 13, 50, 51] and s["labels"] == [11, 12, 13, 50, 51, 52]
    assert s["mask"] == [0, 0, 0, 1, 1, 1] and s["old"][3:] == [-0.5, -1.0, -1.5] and s["old"][:3] == [0, 0, 0]
    assert [x["adv"] for x in b] == pytest.approx([-1 / 3, 2 / 3, -1 / 3])  # group mean of rewards [0,1,0]


def test_load_batch_refuses_over_cap_and_bad_shapes():
    o = batch_obj(); o["sequences"][0]["prompt_ids"] = list(range(8191)); o["sequences"][0]["generated_ids"] = [1, 2, 3]
    with pytest.raises(ValueError, match="cap"):
        D.load_batch(o, 8192)
    o = batch_obj(); o["sequences"][0]["rollout_logprobs_u32"] = o["sequences"][0]["rollout_logprobs_u32"][:-1]
    with pytest.raises(AssertionError):
        D.load_batch(o, 8192)
    o = batch_obj(); o["format"] = "other"
    with pytest.raises(AssertionError):
        D.load_batch(o, 8192)


def test_explicit_advantage_is_kept():
    o = batch_obj(2); o["sequences"][0]["advantage"] = 7.0
    b = D.load_batch(o, 8192)
    assert b[0]["adv"] == 7.0 and b[1]["adv"] == pytest.approx(0.5)


def test_wait_for_batch_single_rank(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/s", rank=0, world_size=1)
    try:
        def writer():
            time.sleep(0.3); (tmp_path / "x.tmp").write_text("{}"); (tmp_path / "x.tmp").rename(tmp_path / "batch_step0003.json")
        threading.Thread(target=writer).start()
        p = D.wait_for_batch(tmp_path, 3, 0, 10)
        assert p.name == "batch_step0003.json"
        with pytest.raises(TimeoutError):
            D.wait_for_batch(tmp_path, 4, 0, 0.5)
    finally:
        dist.destroy_process_group()
