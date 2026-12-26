"""Top-level worker functions for torch.multiprocessing.spawn (gloo, CPU)."""
import os, sys, torch, torch.distributed as dist
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import zm_rl_lib as Z


def _init(rank, world, store):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)


def adamw_worker(rank, world, store, out_dir, mode):
    """mode: 'ok' | 'avg_instead_of_sum' (planted fault in the gradient reduction)"""
    _init(rank, world, store)
    torch.manual_seed(0)
    # two dense params (replicated, different per-rank grads) and one expert param (rank-local values)
    w1 = torch.nn.Parameter(torch.randn(7, 5)); w2 = torch.nn.Parameter(torch.randn(11))
    e = torch.nn.Parameter(torch.randn(3, 4) + rank)
    names = [("dense.w1", w1), ("dense.w2", w2), ("layers.9.ffn.experts.weight0", e)]
    comm = Z.TorchComm()
    if mode == "avg_instead_of_sum":
        base = comm.reduce_scatter_sum
        comm.reduce_scatter_sum = lambda flat: base(flat) / world
    opt = Z.ZmAdamW(names, comm, weight_decay=0.01, max_grad_norm=1.0, bucket_elems=20, chunk_elems=8)
    for step in range(3):
        g = torch.Generator().manual_seed(100 + step * 10 + rank)
        for _, p in names:
            p.grad = torch.randn(p.shape, generator=g)
        opt.step(lr=1e-2)
    torch.save({"w1": w1.detach(), "w2": w2.detach(), "e": e.detach(), "state_bytes": opt.state_bytes()},
               os.path.join(out_dir, f"r{rank}_{mode}.pt"))
    dist.destroy_process_group()


def loss_worker(rank, world, store, out_dir, mode):
    """Tiny model y = w * x (per token logp = w*x). Data differs per rank. mode: 'ok' | 'local_mean'"""
    _init(rank, world, store)
    torch.manual_seed(1)
    w = torch.nn.Parameter(torch.tensor([0.3, -0.2]))
    data = torch.load(os.path.join(out_dir, "data.pt"))
    mine = data["shards"][rank]
    x, old, adv, mask = (data[k][mine] for k in ("x", "old", "adv", "mask"))
    n_local = mask.sum()
    n_glob = n_local.clone()
    dist.all_reduce(n_glob)
    logp = (x * w).sum(-1)
    denom = n_local if mode == "local_mean" else n_glob
    loss, _ = Z.grpo_loss(logp, old, adv, mask, float(denom))
    loss.backward()
    g = w.grad.clone()
    dist.all_reduce(g)          # SUM, as ZmAdamW does for dense params
    ltot = loss.detach().clone(); dist.all_reduce(ltot)
    torch.save({"grad": g, "loss": ltot}, os.path.join(out_dir, f"loss_r{rank}_{mode}.pt"))
    dist.destroy_process_group()


def digest_worker(rank, world, store, out_dir, mode):
    _init(rank, world, store)
    torch.manual_seed(5)
    ps = [("a.w", torch.randn(100, 7)), ("b.w", torch.randn(33).bfloat16())]
    if mode == "diverged" and rank == 1:
        ps[1][1][17] += 1          # one element differs on rank 1
    d = Z.dense_digest(ps)
    allg = [None] * world
    dist.all_gather_object(allg, d)
    if rank == 0:
        torch.save({"problems": Z.digests_agree(allg)}, os.path.join(out_dir, f"digest_{mode}.pt"))
    dist.destroy_process_group()


def in_turn_worker(rank, world, store, out_dir, mode):
    """mode: 'ok' | 'no_barrier' (planted fault: ranks do not wait for each other)"""
    import json, time
    _init(rank, world, store)
    log = []
    def fn():
        log.append(("start", time.monotonic()))
        a = bytearray(64 * 1048576)              # the 'host copy' of this rank's model
        time.sleep(0.3)
        del a
        log.append(("end", time.monotonic()))
    barrier = dist.barrier if mode == "ok" else (lambda: None)
    Z.in_turn(rank, world, fn, barrier=barrier)
    dist.barrier()
    with open(os.path.join(out_dir, f"turn_{rank}.json"), "w") as f:
        json.dump(log, f)
    dist.destroy_process_group()
