import math, os, tempfile
import pytest, torch
import torch.multiprocessing as mp
import zm_rl_lib as Z
import _workers


def ref_token_loss(lp, old, a, lo=0.2, hi=0.28, c=10.0):
    """Independent scalar reference of verl's 'vanilla' PPO loss with dual clip."""
    r = math.exp(lp - old)
    pg1 = -a * r
    pg2 = -a * min(max(r, 1 - lo), 1 + hi)
    cl = max(pg1, pg2)
    return min(cl, -a * c) if a < 0 else cl


def test_token_loss_matches_scalar_reference_all_regions():
    g = torch.Generator().manual_seed(0)
    lp = torch.randn(400, generator=g, dtype=torch.float64) * 0.5
    old = torch.randn(400, generator=g, dtype=torch.float64) * 0.5
    adv = torch.randn(400, generator=g, dtype=torch.float64) * 3
    got = Z.grpo_token_loss(lp, old, adv)
    want = torch.tensor([ref_token_loss(*map(float, t)) for t in zip(lp, old, adv)], dtype=torch.float64)
    assert torch.allclose(got, want, rtol=1e-12, atol=1e-12)
    # regions really exercised
    r = torch.exp(lp - old)
    assert ((r > 1.28) & (adv > 0)).any() and ((r < 0.8) & (adv < 0)).any() and ((adv < 0) & (-adv * r < -adv * 10)).any()


def test_on_policy_ratio_is_exactly_one_and_stats():
    lp = torch.randn(10); loss, st = Z.grpo_loss(lp, lp.clone(), torch.ones(10), torch.ones(10), 10.0)
    assert st["logp_max_abs_gap"] == 0.0 and st["ratio_max_abs_dev"] == 0.0 and st["clipfrac"] == 0.0


def test_planted_clip_direction_fault_is_detected(monkeypatch):
    lp = torch.tensor([0.5, -0.5]); old = torch.zeros(2); adv = torch.tensor([1.0, -1.0])
    good = Z.grpo_token_loss(lp, old, adv)
    def bad(logp, old_logp, a, **kw):
        ratio = torch.exp(logp - old_logp)
        return torch.minimum(-a * ratio, -a * torch.clamp(ratio, 0.8, 1.28))  # min instead of max
    assert not torch.allclose(good, bad(lp, old, adv))


def _data(n=7, seed=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 2, generator=g)
    old = torch.randn(n, generator=g) * 0.2
    adv = torch.randn(n, generator=g)
    mask = (torch.rand(n, generator=g) > 0.2).float()
    return x, old, adv, mask


def _single_process(x, old, adv, mask):
    w = torch.nn.Parameter(torch.tensor([0.3, -0.2]))
    loss, _ = Z.grpo_loss((x * w).sum(-1), old, adv, mask, float(mask.sum()))
    loss.backward()
    return loss.detach(), w.grad.clone()


@pytest.mark.parametrize("split", [[[0, 1, 2], [3, 4, 5, 6]], [[0], [1, 2, 3, 4, 5], [6]]])
def test_global_token_mean_is_independent_of_the_split(split):
    x, old, adv, mask = _data()
    want_loss, want_grad = _single_process(x, old, adv, mask)
    n_glob = float(mask.sum())
    tot, gsum = 0.0, torch.zeros(2)
    for idx in split:
        w = torch.nn.Parameter(torch.tensor([0.3, -0.2]))
        loss, _ = Z.grpo_loss((x[idx] * w).sum(-1), old[idx], adv[idx], mask[idx], n_glob)
        loss.backward(); tot += float(loss); gsum += w.grad
    assert abs(tot - float(want_loss)) < 1e-6 and torch.allclose(gsum, want_grad, atol=1e-6)


def test_planted_local_mean_fault_is_detected():
    x, old, adv, mask = _data()
    want_loss, want_grad = _single_process(x, old, adv, mask)
    split = [[0, 1, 2], [3, 4, 5, 6]]
    gsum = torch.zeros(2)
    for idx in split:
        w = torch.nn.Parameter(torch.tensor([0.3, -0.2]))
        loss, _ = Z.grpo_loss((x[idx] * w).sum(-1), old[idx], adv[idx], mask[idx], float(mask[idx].sum()))  # per-rank mean
        loss.backward(); gsum += w.grad
    assert not torch.allclose(gsum, want_grad, atol=1e-6)


def _dist(mode, world=2):
    x, old, adv, mask = _data(9)
    shards = Z.shard_sequences([int(l) for l in torch.randint(5, 50, (9,), generator=torch.Generator().manual_seed(1))], world)
    d = tempfile.mkdtemp()
    torch.save({"x": x, "old": old, "adv": adv, "mask": mask, "shards": shards}, os.path.join(d, "data.pt"))
    mp.spawn(_workers.loss_worker, args=(world, os.path.join(d, "store"), d, mode), nprocs=world)
    return torch.load(os.path.join(d, f"loss_r0_{mode}.pt")), _single_process(x, old, adv, mask)


def test_two_process_gloo_loss_and_dense_grad_sum_equal_single_process():
    got, (loss, grad) = _dist("ok")
    assert abs(float(got["loss"]) - float(loss)) < 1e-6 and torch.allclose(got["grad"], grad, atol=1e-6)


def test_two_process_planted_local_mean_is_detected():
    got, (loss, grad) = _dist("local_mean")
    assert not torch.allclose(got["grad"], grad, atol=1e-6)


def test_group_advantages():
    adv = Z.group_advantages([1.0, 0.0, 0.0, 1.0, 1.0, 0.5], ["a", "a", "a", "a", "b", "c"])
    assert adv[0:4] == pytest.approx([0.5, -0.5, -0.5, 0.5]) and adv[4] == 0.0 and adv[5] == 0.0   # singleton groups: 0
    a2 = Z.group_advantages([1.0, 0.0], ["a", "a"], norm_std=True)
    assert a2 == pytest.approx([0.7071067, -0.7071067], rel=1e-5)
