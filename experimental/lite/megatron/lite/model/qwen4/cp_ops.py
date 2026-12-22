"""Minimal 0-ULP Context Parallel (CP) communication primitives for Qwen4-35B-A3B."""
from __future__ import annotations

import torch
import torch.distributed as dist


class _CPAllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, group: dist.ProcessGroup, x: torch.Tensor) -> torch.Tensor:
        ctx.group = group
        world = dist.get_world_size(group)
        out = torch.empty((x.shape[0] * world, *x.shape[1:]), dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(out, x.contiguous(), group=group)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        world = dist.get_world_size(ctx.group)
        grad_in = torch.empty(
            (grad_out.shape[0] // world, *grad_out.shape[1:]),
            dtype=grad_out.dtype, device=grad_out.device,
        )
        dist.reduce_scatter_tensor(grad_in, grad_out.contiguous(), op=dist.ReduceOp.SUM, group=ctx.group)
        return None, grad_in


def cp_all_gather(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    return _CPAllGather.apply(group, x)


def _all_to_all_impl(x: torch.Tensor, group: dist.ProcessGroup, scatter_dim: int, gather_dim: int) -> torch.Tensor:
    world = dist.get_world_size(group)
    if world == 1:
        return x
    assert x.shape[scatter_dim] % world == 0, f"scatter_dim {scatter_dim} size {x.shape[scatter_dim]} not div by CP={world}"
    # Move scatter_dim to 0, split into [world, chunk, ...], all_to_all, move world before gather_dim and merge.
    x_m = x.movedim(scatter_dim, 0).contiguous()
    chunk = x_m.shape[0] // world
    send = x_m.reshape(world, chunk, *x_m.shape[1:]).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    # Restore original dim order (excluding scatter_dim which is at 1, and world is at 0)
    # After movedim(scatter_dim, 0), original dim d maps to: d+1 if d < scatter_dim else d (for d != scatter_dim)
    # With world inserted at 0, original dim d maps to: d+2 if d < scatter_dim else d+1 (for d != scatter_dim), scatter_dim -> 1
    y = recv.movedim(1, scatter_dim + 1)
    # Now dims are [world, orig_0, orig_1, ..., orig_scatter(chunk), ..., orig_k]
    target_g = gather_dim + 1
    y = y.movedim(0, target_g - 1).contiguous()
    new_shape = list(y.shape)
    merged = new_shape[target_g - 1] * new_shape[target_g]
    out_shape = new_shape[:target_g - 1] + [merged] + new_shape[target_g + 1:]
    return y.reshape(out_shape)


class _CPAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, group: dist.ProcessGroup, x: torch.Tensor, scatter_dim: int, gather_dim: int) -> torch.Tensor:
        ctx.group, ctx.scatter_dim, ctx.gather_dim = group, scatter_dim, gather_dim
        return _all_to_all_impl(x, group, scatter_dim, gather_dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_in = _all_to_all_impl(grad_out, ctx.group, ctx.gather_dim, ctx.scatter_dim)
        return None, grad_in, None, None


def cp_all_to_all(x: torch.Tensor, group: dist.ProcessGroup, *, scatter_dim: int, gather_dim: int) -> torch.Tensor:
    return _CPAllToAll.apply(group, x, scatter_dim, gather_dim)


class _CPHaloPrepend(torch.autograd.Function):
    """Prepend `halo` rows from cp_rank - 1 onto dim 0 via collective all_gather (zero P2P deadlock)."""

    @staticmethod
    def forward(ctx, group: dist.ProcessGroup, x: torch.Tensor, halo: int) -> torch.Tensor:
        ctx.group, ctx.halo = group, halo
        if halo <= 0:
            return x
        rank, world = dist.get_rank(group), dist.get_world_size(group)
        tail = x[-halo:].contiguous()
        all_tails = torch.empty((world, halo, *x.shape[1:]), dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(all_tails, tail, group=group)
        prefix = all_tails[rank - 1] if rank > 0 else torch.zeros((halo, *x.shape[1:]), dtype=x.dtype, device=x.device)
        return torch.cat([prefix, x], dim=0).contiguous()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        halo = ctx.halo
        if halo <= 0:
            return None, grad_out, None
        rank, world = dist.get_rank(ctx.group), dist.get_world_size(ctx.group)
        grad_in = grad_out[halo:].clone()
        head_grad = grad_out[:halo].contiguous()
        all_heads = torch.empty((world, halo, *grad_in.shape[1:]), dtype=grad_in.dtype, device=grad_in.device)
        dist.all_gather_into_tensor(all_heads, head_grad, group=ctx.group)
        if rank < world - 1:
            grad_in[-halo:] = grad_in[-halo:] + all_heads[rank + 1]
        return None, grad_in, None


def cp_halo_prepend(x: torch.Tensor, group: dist.ProcessGroup, halo: int) -> torch.Tensor:
    return _CPHaloPrepend.apply(group, x, halo)


@torch.no_grad()
def cp_exchange_ngram_context(
    input_ids: torch.Tensor, positions: torch.Tensor, group: dist.ProcessGroup, context_len: int, eos_token_id: int,
) -> torch.Tensor:
    """Return [context_len] preceding token IDs from cp_rank - 1 (masked to eos_token_id across packed boundaries)."""
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    dev = input_ids.device
    if context_len <= 0 or world == 1:
        return torch.full((max(context_len, 0),), eos_token_id, dtype=torch.int64, device=dev)
    ids_tail = input_ids[-context_len:].to(torch.int64).contiguous()
    pos_tail = positions[-context_len:].to(torch.int64).contiguous()
    all_ids = torch.empty((world, context_len), dtype=torch.int64, device=dev)
    all_pos = torch.empty((world, context_len), dtype=torch.int64, device=dev)
    dist.all_gather_into_tensor(all_ids, ids_tail, group=group)
    dist.all_gather_into_tensor(all_pos, pos_tail, group=group)
    if rank == 0 or int(positions[0].item()) == 0:
        return torch.full((context_len,), eos_token_id, dtype=torch.int64, device=dev)
    prev_ids, prev_pos = all_ids[rank - 1].clone(), all_pos[rank - 1]
    # Mask tokens belonging to an earlier packed sequence inside prev rank's tail
    expected_last = int(positions[0].item()) - 1
    for i in range(context_len):
        if int(prev_pos[i].item()) != expected_last - (context_len - 1 - i):
            prev_ids[i] = eos_token_id
    return prev_ids


@torch.no_grad()
def cp_build_meta(positions: torch.Tensor, cp_group: dist.ProcessGroup) -> dict[str, torch.Tensor]:
    """Build full_pos, full_cu, and halo_cu for CP-sharded sequences (single or packed)."""
    rank, world = dist.get_rank(cp_group), dist.get_world_size(cp_group)
    t_l, dev = positions.shape[0], positions.device
    full_pos = torch.empty(t_l * world, dtype=positions.dtype, device=dev)
    dist.all_gather_into_tensor(full_pos, positions.contiguous(), group=cp_group)
    starts = torch.nonzero(full_pos == 0, as_tuple=False).flatten().to(torch.int32)
    if starts.numel() == 0 or int(starts[0].item()) != 0:
        starts = torch.cat([torch.zeros(1, dtype=torch.int32, device=dev), starts])
    full_cu = torch.cat([starts, torch.tensor([t_l * world], dtype=torch.int32, device=dev)]).contiguous()

    def _halo_cu(halo: int) -> torch.Tensor:
        if halo <= 0:
            loc_s = torch.nonzero(positions == 0, as_tuple=False).flatten().to(torch.int32)
            if loc_s.numel() == 0 or int(loc_s[0].item()) != 0:
                loc_s = torch.cat([torch.zeros(1, dtype=torch.int32, device=dev), loc_s])
            return torch.cat([loc_s, torch.tensor([t_l], dtype=torch.int32, device=dev)]).contiguous()
        if rank == 0:
            # Dummy zero halo at [0:halo], real local sequence starts at halo
            loc_s = torch.nonzero(positions == 0, as_tuple=False).flatten().to(torch.int32) + halo
            if loc_s.numel() == 0 or int(loc_s[0].item()) != halo:
                loc_s = torch.cat([torch.tensor([halo], dtype=torch.int32, device=dev), loc_s])
            bnds = torch.cat([torch.zeros(1, dtype=torch.int32, device=dev), loc_s])
        else:
            prev_pos = full_pos[rank * t_l - halo : rank * t_l]
            cat_pos = torch.cat([prev_pos, positions], dim=0)
            bnds = torch.nonzero(cat_pos == 0, as_tuple=False).flatten().to(torch.int32)
            if bnds.numel() == 0 or int(bnds[0].item()) != 0:
                bnds = torch.cat([torch.zeros(1, dtype=torch.int32, device=dev), bnds])
        return torch.cat([bnds, torch.tensor([halo + t_l], dtype=torch.int32, device=dev)]).contiguous()

    return {
        "full_pos": full_pos,
        "full_cu": full_cu,
        "local_cu": _halo_cu(0),
        "halo3_cu": _halo_cu(3),
        "halo_fn": _halo_cu,
    }
