# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""EP process groups and collectives of the MoE backward.

NCCL's all-reduce / reduce-scatter pick the summation order (ring, tree or NVLS in-switch
reduction) from the topology and message size, so the bytes are not guaranteed to repeat across
runs. The ``deterministic_*`` helpers move the partial sums with all-to-all / all-gather (pure data
movement) and add them locally in a fixed order, rank 0 first, in fp32: every rank gets the same
bytes, every run.
"""
from __future__ import annotations

import os

import torch
import torch.distributed as dist

# Run-to-run determinism of the EP MoE dX / routing-weight partial sums (fixed rank order instead of
# NCCL). Backward run-to-run determinism is not required: default off.
DETERMINISTIC_REDUCE = os.environ.get("MLITE_GLM_DETERMINISTIC_REDUCE", "0") == "1"

_UNPINNED: dict = {}


def unpinned_group(ranks):
    """NCCL group over ``ranks`` created without vLLM's batch-invariance NCCL pins.

    The pins (1 channel, 1 thread, Simple protocol) fix the reduction order of forward
    collectives; they also apply to every torch group the trainer creates afterwards, which
    made the backward's EP token movement and partial-sum reductions run on one NCCL channel.
    The backward need not be run-to-run deterministic, so its
    collectives use this group. All ranks of the default group must reach the first call
    (it creates the group); the trainer's EP group is the whole world."""
    key = tuple(ranks)
    g = _UNPINNED.get(key)
    if g is None:
        import torch.distributed as dist
        from vllm.utils.nccl import unpinned_nccl_env

        with unpinned_nccl_env():
            g = dist.new_group(ranks=list(ranks), backend="nccl")
            t = torch.zeros(1, device="cuda")
            dist.all_reduce(t, group=g)  # communicator created here, with the unpinned env
            torch.cuda.synchronize()
        _UNPINNED[key] = g
    return g


def _ep_device_group():
    import torch.distributed as dist
    from vllm.distributed import parallel_state as ps

    ep = ps.get_ep_group()
    world, n = dist.get_world_size(), ep.world_size
    if world == n:
        return unpinned_group(ep.ranks)
    groups = [tuple(range(k * n, (k + 1) * n)) for k in range(world // n)]
    if tuple(ep.ranks) not in groups:
        raise RuntimeError(f"EP group {ep.ranks} is not a block of {n} consecutive ranks")
    return _unpinned_groups(groups, tuple(ep.ranks))


def _unpinned_groups(groups, mine):
    """Unpinned NCCL groups for disjoint rank blocks: every rank creates all of them in the same
    order (new_group is collective over the default group), then warms up its own."""
    g = _UNPINNED.get(mine)
    if g is not None:
        return g
    import torch.distributed as dist
    from vllm.utils.nccl import unpinned_nccl_env

    with unpinned_nccl_env():
        made = {key: dist.new_group(ranks=list(key), backend="nccl") for key in groups}
        t = torch.zeros(1, device="cuda")
        dist.all_reduce(t, group=made[mine])
        torch.cuda.synchronize()
    _UNPINNED[mine] = made[mine]
    return made[mine]


def _ep_rank() -> int:
    from vllm.distributed import parallel_state as ps

    return ps.get_ep_group().rank_in_group


def _ep_gather(tensors):
    """All-gather row tensors (same row count per rank within the list) over the EP group,
    rank-major; returns (rows per rank, gathered tensors)."""
    from vllm.distributed import parallel_state as ps

    g = ps.get_ep_group()
    group = _ep_device_group()
    n = torch.tensor([tensors[0].shape[0]], dtype=torch.int64, device=tensors[0].device)
    ns = [torch.zeros_like(n) for _ in range(g.world_size)]
    torch.distributed.all_gather(ns, n, group=group)
    sizes = [int(v) for v in ns]
    m = max(sizes)
    out = []
    for t in tensors:
        pad = torch.zeros((m,) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device)
        pad[: t.shape[0]] = t
        parts = [torch.empty_like(pad) for _ in range(g.world_size)]
        torch.distributed.all_gather(parts, pad.contiguous(), group=group)
        out.append(torch.cat([p[:k] for p, k in zip(parts, sizes)]))
    return sizes, out


def _reduce_scatter_rows(x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
    """``x`` [sum(sizes), D] fp32 partial sums (rank-major rows) -> this rank's rows of the sum."""
    group = _ep_device_group()
    world, rank = len(sizes), _ep_rank()
    m = max(sizes)
    pad = x.new_zeros((world * m, x.shape[1]))
    off = 0
    for r, k in enumerate(sizes):
        pad[r * m : r * m + k] = x[off : off + k]
        off += k
    out = x.new_empty((m, x.shape[1]))
    torch.distributed.reduce_scatter_tensor(out, pad, group=group)
    return out[: sizes[rank]]


def _ordered_sum(parts: torch.Tensor) -> torch.Tensor:
    """``parts`` [world, ...] -> sum over dim 0 in rank order, fp32."""
    acc = parts[0].float().clone()
    for i in range(1, parts.shape[0]):
        acc += parts[i].float()
    return acc


def deterministic_allreduce_(tensors: list[torch.Tensor], group=None) -> None:
    """In-place sum over ``group`` of every tensor in ``tensors`` (same shapes on all ranks).

    Flattens into one fp32 buffer, reduce-scatters it by all-to-all of equal chunks
    plus a fixed-order local sum, then all-gathers the reduced chunks."""
    if not tensors:
        return
    world = dist.get_world_size(group)
    if world == 1:
        return
    dev = tensors[0].device
    flat = torch.cat([t.detach().reshape(-1).float() for t in tensors])
    n = flat.numel()
    chunk = (n + world - 1) // world
    buf = torch.zeros(chunk * world, dtype=torch.float32, device=dev)
    buf[:n] = flat
    recv = torch.empty_like(buf)
    dist.all_to_all_single(recv, buf, group=group)
    mine = _ordered_sum(recv.view(world, chunk))
    out = torch.empty_like(buf)
    dist.all_gather_into_tensor(out, mine, group=group)
    off = 0
    for t in tensors:
        k = t.numel()
        t.copy_(out[off : off + k].view_as(t))
        off += k


def deterministic_reduce_scatter_rows(x: torch.Tensor, sizes: list[int], group=None) -> torch.Tensor:
    """``x`` [sum(sizes), ...] partial sums on every rank -> this rank's rows
    ``[sizes[rank], ...]`` of the sum over ranks, fp32, fixed rank order."""
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    if world == 1:
        return x.float()
    tail = tuple(x.shape[1:])
    send = x.float().contiguous()
    mine = sizes[rank]
    recv = torch.empty((world * mine,) + tail, dtype=torch.float32, device=x.device)
    dist.all_to_all_single(recv, send, output_split_sizes=[mine] * world, input_split_sizes=list(sizes),
                           group=group)
    return _ordered_sum(recv.view((world, mine) + tail))
