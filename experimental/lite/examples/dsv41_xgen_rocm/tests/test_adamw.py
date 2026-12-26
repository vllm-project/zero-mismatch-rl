import os, tempfile, copy
import pytest, torch
import torch.multiprocessing as mp
import zm_rl_lib as Z
import _workers

_ORIG_ADAMW = Z.adamw_update_


def ref_adamw(params, grads_per_step, lr, wd, betas=(0.9, 0.95), eps=1e-8):
    ps = [p.clone().requires_grad_() for p in params]
    opt = torch.optim.AdamW(ps, lr=lr, betas=betas, eps=eps, weight_decay=wd, foreach=False)
    for gs in grads_per_step:
        for p, g in zip(ps, gs):
            p.grad = g.clone()
        opt.step()
    return [p.detach() for p in ps]


def mine(params, grads_per_step, lr, wd, **kw):
    ps = [torch.nn.Parameter(p.clone()) for p in params]
    named = [(f"dense.p{i}", p) for i, p in enumerate(ps)]
    o = Z.ZmAdamW(named, max_grad_norm=None, weight_decay=wd, bucket_elems=1 << 30, **kw)
    for gs in grads_per_step:
        for p, g in zip(ps, gs):
            p.grad = g.clone()
        o.step(lr)
    return [p.detach() for p in ps]


def make(seed=0):
    g = torch.Generator().manual_seed(seed)
    params = [torch.randn(13, 7, generator=g), torch.randn(5, generator=g)]
    steps = [[torch.randn(p.shape, generator=g) * 0.1 for p in params] for _ in range(5)]
    return params, steps


def test_adamw_matches_torch_bitwise_fp32():
    params, steps = make()
    a, b = ref_adamw(params, steps, 1e-3, 0.01), mine(params, steps, 1e-3, 0.01, chunk_elems=16)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_adamw_bf16_working_copy_is_master_rounded_and_master_accumulates():
    params, steps = make(1)
    bf = [p.bfloat16() for p in params]
    ps = [torch.nn.Parameter(p.clone()) for p in bf]
    o = Z.ZmAdamW([(f"dense.p{i}", p) for i, p in enumerate(ps)], max_grad_norm=None, bucket_elems=1 << 30)
    master_ref = [p.float().clone().requires_grad_() for p in bf]
    ropt = torch.optim.AdamW(master_ref, lr=1e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, foreach=False)
    for gs in steps:
        for p, q, g in zip(ps, master_ref, gs):
            p.grad = g.bfloat16().clone(); q.grad = g.bfloat16().float()
        o.step(1e-5); ropt.step()
    for p, q in zip(ps, master_ref):
        assert torch.equal(p.data, q.detach().bfloat16())
    # tiny LR: BF16 steps are smaller than the BF16 grid for most weights but the master still moved
    assert any(not torch.equal(m.detach(), b.float()) for m, b in zip(master_ref, bf))


# ---- planted faults: each variant must differ from torch's AdamW, i.e. the test above would catch it
def _variant(kind):
    def f(master, m, v, grad, step, *, lr, beta1, beta2, eps, weight_decay):
        if kind == "no_bias_correction":
            master.mul_(1 - lr * weight_decay); m.lerp_(grad, 1 - beta1); v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            master.addcdiv_(m, v.sqrt().add_(eps), value=-lr)
        elif kind == "coupled_wd":
            grad = grad + weight_decay * master
            m.lerp_(grad, 1 - beta1); v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            bc1, bc2 = 1 - beta1 ** step, 1 - beta2 ** step
            master.addcdiv_(m, (v.sqrt() / bc2 ** 0.5).add_(eps), value=-lr / bc1)
        elif kind == "eps_inside_sqrt":
            master.mul_(1 - lr * weight_decay); m.lerp_(grad, 1 - beta1); v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            bc1, bc2 = 1 - beta1 ** step, 1 - beta2 ** step
            master.addcdiv_(m, ((v + eps) / bc2).sqrt(), value=-lr / bc1)
        elif kind == "betas_swapped":
            _ORIG_ADAMW(master, m, v, grad, step, lr=lr, beta1=beta2, beta2=beta1, eps=eps, weight_decay=weight_decay)
    return f


@pytest.mark.parametrize("kind", ["no_bias_correction", "coupled_wd", "eps_inside_sqrt", "betas_swapped"])
def test_planted_adamw_fault_is_detected(kind, monkeypatch):
    params, steps = make()
    good = ref_adamw(params, steps, 1e-3, 0.1)
    monkeypatch.setattr(Z, "adamw_update_", _variant(kind))
    bad = mine(params, steps, 1e-3, 0.1)
    assert any(not torch.equal(x, y) for x, y in zip(good, bad)), kind


def test_global_norm_clip_matches_torch():
    params, steps = make(2)
    steps = [[g * 100 for g in s] for s in steps[:1]]
    ps = [torch.nn.Parameter(p.clone()) for p in params]
    o = Z.ZmAdamW([(f"dense.p{i}", p) for i, p in enumerate(ps)], max_grad_norm=1.0, bucket_elems=1 << 30)
    rp = [p.clone().requires_grad_() for p in params]
    for p, q, g in zip(ps, rp, steps[0]):
        p.grad = g.clone(); q.grad = g.clone()
    tn = torch.nn.utils.clip_grad_norm_(rp, 1.0)
    info = o.step(1e-3)
    assert abs(info["grad_norm"] - float(tn)) < 1e-4 * float(tn)
    ropt = torch.optim.AdamW(rp, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, foreach=False); ropt.step()
    for p, q in zip(ps, rp):
        assert torch.allclose(p.data, q.detach(), rtol=1e-5, atol=1e-8)


def test_planted_no_clip_is_detected():
    params, steps = make(2)
    g0 = [g * 100 for g in steps[0]]
    out = []
    for clip in (1.0, None):
        ps = [torch.nn.Parameter(p.clone()) for p in params]
        o = Z.ZmAdamW([(f"dense.p{i}", p) for i, p in enumerate(ps)], max_grad_norm=clip, bucket_elems=1 << 30)
        for p, g in zip(ps, g0):
            p.grad = g.clone()
        o.step(1e-3); out.append([p.detach() for p in ps])
    # first Adam step is sign-like so clipping barely changes it; use two steps to expose the difference
    ps = [torch.nn.Parameter(p.clone()) for p in params]
    res = []
    for clip in (1.0, None):
        ps = [torch.nn.Parameter(p.clone()) for p in params]
        o = Z.ZmAdamW([(f"dense.p{i}", p) for i, p in enumerate(ps)], max_grad_norm=clip, bucket_elems=1 << 30)
        for s, scale in enumerate((100.0, 1.0)):
            for p, g in zip(ps, steps[s]):
                p.grad = g * scale
            o.step(1e-3)
        res.append([p.detach().clone() for p in ps])
    assert any(not torch.equal(a, b) for a, b in zip(*res))


def _run(world, mode):
    d = tempfile.mkdtemp(); store = os.path.join(d, "store")
    mp.spawn(_workers.adamw_worker, args=(world, store, d, mode), nprocs=world)
    return [torch.load(os.path.join(d, f"r{r}_{mode}.pt")) for r in range(world)]


def _single_process_reference(world):
    """The same math without sharding: dense grads summed over ranks, experts separate per rank."""
    torch.manual_seed(0)
    w1 = torch.randn(7, 5); w2 = torch.randn(11)
    es = []
    for r in range(world):
        torch.manual_seed(0); torch.randn(7, 5); torch.randn(11)
        es.append(torch.randn(3, 4) + r)
    # note: rank r draws its expert after w1, w2 with the same seed; reproduce
    dense = [torch.nn.Parameter(w1.clone()), torch.nn.Parameter(w2.clone())]
    experts = [torch.nn.Parameter(e.clone()) for e in es]
    named = [(f"dense.w{i}", p) for i, p in enumerate(dense)]
    # emulate: dense grads = sum over ranks; expert grads per rank; global norm over everything
    allp = named + [(f"layers.9.ffn.experts.weight{r}", e) for r, e in enumerate(experts)]
    o = Z.ZmAdamW(allp, max_grad_norm=1.0, weight_decay=0.01, bucket_elems=1 << 30)
    for step in range(3):
        gsum = [torch.zeros_like(p) for p in dense]
        for r in range(world):
            g = torch.Generator().manual_seed(100 + step * 10 + r)
            gs = [torch.randn(p.shape, generator=g) for p in (dense[0], dense[1], experts[r])]
            gsum[0] += gs[0]; gsum[1] += gs[1]; experts[r].grad = gs[2]
        dense[0].grad, dense[1].grad = gsum
        o.step(1e-2)
    return dense, experts


def test_sharded_adamw_2_ranks_equals_unsharded_reference():
    outs = _run(2, "ok")
    dense, experts = _single_process_reference(2)
    for r in range(2):
        assert torch.allclose(outs[r]["w1"], dense[0].detach(), rtol=1e-6, atol=1e-7)
        assert torch.allclose(outs[r]["w2"], dense[1].detach(), rtol=1e-6, atol=1e-7)
        assert torch.allclose(outs[r]["e"], experts[r].detach(), rtol=1e-6, atol=1e-7)
    assert torch.equal(outs[0]["w1"], outs[1]["w1"])  # dense params identical on all ranks after the step
    # state per rank: buckets [w1 35 -> padded 36 -> 18], [w2 11 -> padded 12 -> 6] + expert 12 elements, 12 B each
    assert outs[0]["state_bytes"] == (18 + 6 + 12) * 12


def test_planted_avg_instead_of_sum_is_detected():
    outs = _run(2, "avg_instead_of_sum")
    dense, _ = _single_process_reference(2)
    assert not torch.allclose(outs[0]["w1"], dense[0].detach(), rtol=1e-6, atol=1e-7)


def test_state_bytes_accounting():
    ps = [("dense.a", torch.nn.Parameter(torch.zeros(10))), ("layers.1.ffn.experts.w", torch.nn.Parameter(torch.zeros(6)))]
    o = Z.ZmAdamW(ps, bucket_elems=1 << 30)
    assert o.state_bytes() == (10 + 6) * 12
