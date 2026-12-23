# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Routed-expert MoE autograd: forward = vLLM's MegaMoE layer (bitwise), backward = dequantized expert VJP over
an EP all-gather / reduce-scatter.
"""
from __future__ import annotations

import contextlib

import torch

from ..dense import pin_vllm_stream
from . import communication
from .communication import _ep_device_group, _ep_gather

# vLLM's grouped top-k switches kernels above 1024 rows (256 experts): one kernel for every row count
ROUTER_ROWS = 1024

_ROUTING_MISMATCH: list = []  # (tokens, max abs) per MoE backward whose router weights deviate (see _MoE)


# -- MoE ----------------------------------------------------------------------------------
def _mega(mlp):
    return mlp._glm_loop_ep_mega.mega


def refill_mega_in_place(mlp) -> None:
    """A weight sync refills the first load's MegaMoE (vLLM's builder would register the layer a second time)."""
    holder = mlp._glm_loop_ep_mega
    mega = holder.mega
    holder._new_mega = lambda *args: mega


def bind_fused_shared(mlp) -> None:
    """MegaMoE empties the shared MLP's linears when it fuses them: give the LoRA wrappers its copy."""
    holder = mlp._glm_loop_ep_mega
    if not holder.fuse_shared:
        return
    for linear, name in ((mlp.shared_experts.gate_up_proj, "shared_l1"), (mlp.shared_experts.down_proj, "shared_l2")):
        linear._glm_loop_fused_decode = lambda name=name: decode_mega(
            getattr(holder.mega, f"{name}_weight")[None], getattr(holder.mega, f"{name}_weight_scale")[None],
            gate_up=name == "shared_l1")[0]


def decode_mega(weight: torch.Tensor, scale: torch.Tensor, gate_up: bool) -> torch.Tensor:
    """MegaMoE-layout MXFP8 (``DeepGemmMegaMoEExperts._kernel_layout_shard``) -> exact BF16 ``[E, N, K]`` in
    checkpoint row order: ``weight [E, N, K]`` e4m3, ``scale [E, N, K / 128]`` int32 (4 UE8M0 bytes along K).
    ``gate_up``: gate rows then up rows, which the kernel interleaves by 8."""
    E, N, K = weight.shape
    k = scale.shape[-1]
    if gate_up:
        weight = weight.reshape(E, -1, 2, 8, K).transpose(1, 2)
        # stored [128-row block, q, half, m, j] -> half, then row 64 * block + 16 * j + 8 * q + m
        scale = scale.reshape(E, -1, 2, 2, 8, 4, k).permute(0, 3, 1, 5, 2, 4, 6)
    else:
        scale = scale.reshape(E, -1, 32, 4, k).transpose(2, 3)
    codes = weight.reshape(E, N, k * 4, 32).to(torch.bfloat16)
    exponents = scale.reshape(E, N, k).contiguous().view(torch.uint8)
    values = exponents.view(torch.float8_e8m0fnu).to(torch.bfloat16)
    return codes.mul_(values.unsqueeze(-1)).reshape(E, N, K)


_ACT_KERNELS: dict = {}


def _act_kernels():
    if not _ACT_KERNELS:
        import triton
        import triton.language as tl

        @triton.jit
        def act_fwd(gu_ptr, h_ptr, n, I, BR: tl.constexpr, BC: tl.constexpr):
            r = tl.program_id(0) * BR + tl.arange(0, BR)
            c = tl.program_id(1) * BC + tl.arange(0, BC)
            m = (r[:, None] < n) & (c[None, :] < I)
            base = r[:, None].to(tl.int64) * (2 * I) + c[None, :]
            g = tl.load(gu_ptr + base, mask=m, other=0.0).to(tl.float32)
            u = tl.load(gu_ptr + base + I, mask=m, other=0.0).to(tl.float32)
            sg = 1.0 / (1.0 + tl.exp(-g))
            tl.store(h_ptr + r[:, None].to(tl.int64) * I + c[None, :], (g * sg * u).to(tl.bfloat16), mask=m)

        @triton.jit
        def act_bwd(gu_ptr, gh_ptr, d_ptr, n, I, BR: tl.constexpr, BC: tl.constexpr):
            r = tl.program_id(0) * BR + tl.arange(0, BR)
            c = tl.program_id(1) * BC + tl.arange(0, BC)
            m = (r[:, None] < n) & (c[None, :] < I)
            base = r[:, None].to(tl.int64) * (2 * I) + c[None, :]
            g = tl.load(gu_ptr + base, mask=m, other=0.0).to(tl.float32)
            u = tl.load(gu_ptr + base + I, mask=m, other=0.0).to(tl.float32)
            gh = tl.load(gh_ptr + r[:, None].to(tl.int64) * I + c[None, :], mask=m, other=0.0).to(tl.float32)
            sg = 1.0 / (1.0 + tl.exp(-g))
            tl.store(d_ptr + base, (gh * u * sg * (1 + g * (1 - sg))).to(tl.bfloat16), mask=m)
            tl.store(d_ptr + base + I, (gh * g * sg).to(tl.bfloat16), mask=m)

        @triton.jit
        def dot_scale(dy_ptr, y_ptr, w_ptr, dw_ptr, out_ptr, n, H, BH: tl.constexpr):
            r = tl.program_id(0)
            w = tl.load(w_ptr + r)
            acc = tl.zeros((BH,), dtype=tl.float32)
            for h0 in range(0, H, BH):
                c = h0 + tl.arange(0, BH)
                m = c < H
                dy = tl.load(dy_ptr + r.to(tl.int64) * H + c, mask=m, other=0.0).to(tl.float32)
                y = tl.load(y_ptr + r.to(tl.int64) * H + c, mask=m, other=0.0).to(tl.float32)
                acc += dy * y
                tl.store(out_ptr + r.to(tl.int64) * H + c, (dy * w).to(tl.bfloat16), mask=m)
            tl.store(dw_ptr + r, tl.sum(acc, 0))

        _ACT_KERNELS.update(act_fwd=act_fwd, act_bwd=act_bwd, dot_scale=dot_scale, cdiv=triton.cdiv)
    return _ACT_KERNELS


def _expert_bwd(xs, dys, ws, a, b, dws, dxs):
    """One expert's backward on contiguous rows: dws <- rowdot(dy, y_e), dxs <- dX (BF16). Returns the gradients at
    the expert's two GEMM outputs and the down-proj input: (d gate_up [n, 2I], act [n, I], d y_e [n, H])."""
    k = _act_kernels()
    n, inter = xs.shape[0], b.shape[1]
    H = dys.shape[1]
    gu = torch.mm(xs, a.t())
    h = torch.empty((n, inter), dtype=torch.bfloat16, device=xs.device)
    grid = (k["cdiv"](n, 32), k["cdiv"](inter, 128))
    k["act_fwd"][grid](gu, h, n, inter, BR=32, BC=128)
    y_e = torch.mm(h, b.t())
    gy = torch.empty_like(dys)
    k["dot_scale"][(n,)](dys, y_e, ws, dws, gy, n, H, BH=1024)
    gh = torch.mm(gy, b)
    dgu = torch.empty_like(gu)
    k["act_bwd"][grid](gu, gh, dgu, n, inter, BR=32, BC=128)
    torch.mm(dgu, a, out=dxs)
    return dgu, h, gy


def _expert_map(mlp):
    """vLLM's global -> local expert id map of this EP rank (``None`` without EP)."""
    for m in mlp.experts.modules():
        if hasattr(type(m), "expert_map"):
            return m.expert_map
    return None


def routing(mlp, x):
    """The rollout's router on ``x`` (``install_ep_mega_moe``'s forward): logits, (weights, ids)."""
    from vllm import _custom_ops as ops

    logits, _ = mlp.gate(x)
    routed = mlp.experts.routed_experts
    parts = [ops.grouped_topk(rows, 1, 1, routed.top_k, True, mlp.routed_scaling_factor,
                              mlp.gate.e_score_correction_bias, 1, None)
             for rows in logits.float().split(ROUTER_ROWS)]
    weights, ids = (torch.cat(p) for p in zip(*parts))
    return logits, weights, ids


@contextlib.contextmanager
def forced_routing(mlp, ids: torch.Tensor):
    """R3 replay: within the context vLLM's ``grouped_topk``, which the MegaMoE forward and ``routing`` both call,
    returns the expert ids ``ids`` [rows, top_k], with the weights recomputed on them from the live logits
    (``c * s / S``, s = sigmoid(z) on the given experts, ``gather_replayed_router_scores``). MegaMoE dispatches inside
    its kernel, so a rank routes only its own rows, also under EP. A row whose given experts equal the live selection
    as a set keeps the router's own ids and weights (bitwise the rollout's when nothing changed); a negative id row
    keeps the live routing (a dropped call's placeholder row). A pass over the rows may come in several calls
    (``ROUTER_ROWS``). Yields ``calls``: the full passes served; zero after the forward means replay did not happen."""
    from vllm import _custom_ops as ops

    from megatron.lite.primitive.modules.router_replay import gather_replayed_router_scores

    c = float(mlp.routed_scaling_factor)
    native = ops.grouped_topk
    calls, row, nested = [0], 0, False

    def grouped_topk(scores, *args, **kw):
        nonlocal row, nested
        if nested:  # vLLM splits long inputs by calling itself through the module attribute
            return native(scores, *args, **kw)
        nested = True
        try:
            weights, live = native(scores, *args, **kw)
        finally:
            nested = False
        table = ids[row : row + live.shape[0]]
        if table.shape != live.shape:
            raise RuntimeError(f"R3 replay: the router routes {tuple(live.shape)} at row {row}; the replay holds "
                               f"{tuple(ids.shape)}")
        row += live.shape[0]
        if row == ids.shape[0]:
            row = 0
            calls[0] += 1
        table = table.to(device=live.device, dtype=torch.long)
        given = torch.where(table < 0, live.long(), table)
        same = (given.sort(-1).values == live.long().sort(-1).values).all(-1, keepdim=True)
        w = gather_replayed_router_scores(scores, given, score_function="sigmoid", scaling_factor=c)
        return torch.where(same, weights, w.to(weights.dtype)), torch.where(same, live, given.to(live.dtype))

    ops.grouped_topk = grouped_topk
    try:
        yield calls
    finally:
        ops.grouped_topk = native


class _MoE(torch.autograd.Function):
    """vLLM ``DeepseekV2MoE`` forward (routed + shared, the rollout's bytes). Gradient:
    ``dy`` to the separately computed shared-expert output, routed dX by per-expert
    dequant GEMMs, and dX through the sigmoid-renorm routing weights and the fp32 gate.

    Full-weight mode passes the layer's shared-outer expert factors (``LoraAdapter.expert_masters``): the
    merge STE per local expert e, with ``dW13_e = dgu_e^T x_e`` and ``dW2_e = gy_e^T h_e`` never formed:
    gate/up ``dA += s (dgu B_e)^T x``, ``dB_e = s dgu^T (x A^T)``; down ``dB += s gy^T (h A_e^T)``,
    ``dA_e = s (gy B)^T h``. Under EP the owner sees every rank's tokens of its experts, so the inner grads are
    complete and the outer grads are this rank's partial sums (all-reduced with the replicated factors)."""

    @staticmethod
    def forward(ctx, x, shared_out, mlp, run, capture, adapter=None, *masters):
        y, weights, ids, logits = run(x.clone())
        if capture is not None:
            capture["ids"] = ids.clone()
        ctx.save_for_backward(x, weights, ids, logits, *masters)
        ctx.mlp = mlp
        ctx.adapter = adapter
        return y

    @staticmethod
    def backward(ctx, dy):
        pin_vllm_stream()
        x_own, weights_own, ids_own, logits_own, *masters = ctx.saved_tensors
        mlp = ctx.mlp
        mega = _mega(mlp)
        w13, s13, w2, s2 = mega.w13_weight, mega.w13_weight_scale, mega.w2_weight, mega.w2_weight_scale
        emap = _expert_map(mlp)
        T_own = ids_own.shape[0]
        if emap is None:
            x, weights, ids, dy_all, sizes = x_own, weights_own, ids_own, dy, None
        else:  # EP: every rank computes its own experts' share for all ranks' tokens
            sizes, (x, weights, ids, dy_all) = _ep_gather([x_own, weights_own, ids_own, dy])
        T, K = ids.shape
        inter = w2.shape[-1]
        flat = ids.reshape(-1).long()
        if emap is not None:
            flat = emap.to(flat.device)[flat].long()  # global -> local id, -1 elsewhere
        n_local = w13.shape[0]
        keep = flat >= 0
        order = torch.argsort(torch.where(keep, flat, n_local), stable=True)
        counts = torch.bincount(flat[keep], minlength=n_local).tolist()
        H = x.shape[1]
        n_keep = sum(counts)
        sel = order[:n_keep]  # assignment ids (token * K + k) grouped by local expert
        tok_s = sel // K
        xs = x[tok_s]
        dys = dy_all[tok_s]
        ws = weights.reshape(-1).float()[sel]
        dxs = torch.empty((n_keep, H), dtype=torch.bfloat16, device=x.device)
        dws = torch.empty(n_keep, dtype=torch.float32, device=x.device)
        del dy_all
        x = None  # gathered rows no longer needed (xs / dys hold the expert-sorted copies)
        start = 0
        G = 8  # experts dequantized per group (bounds the BF16 copies to ~0.6 GB)
        d_masters = [torch.zeros_like(m) for m in masters]
        for g0 in range(0, n_local, G):
            a_all = decode_mega(w13[g0 : g0 + G], s13[g0 : g0 + G], gate_up=True)
            b_all = decode_mega(w2[g0 : g0 + G], s2[g0 : g0 + G], gate_up=False)
            for e in range(g0, min(g0 + G, n_local)):
                n = counts[e]
                if n == 0:
                    continue
                sl = slice(start, start + n)
                start += n
                dgu, h, gy = _expert_bwd(xs[sl], dys[sl], ws[sl], a_all[e - g0], b_all[e - g0], dws[sl], dxs[sl])
                if masters:
                    _expert_factor_grads(e, xs[sl], dgu, h, gy, masters, d_masters, ctx.adapter.scale)
            del a_all, b_all
        del xs, dys
        if sizes is not None and not communication.DETERMINISTIC_REDUCE:
            # straight into the padded [world * m, H + K] reduce-scatter buffer (rank r's rows at r * m)
            world, m = len(sizes), max(sizes)
            pad_row = torch.cat([torch.arange(k, device=dxs.device) + r * m for r, k in enumerate(sizes)])
            buf = torch.zeros((world * m, H + K), dtype=torch.float32, device=dxs.device)
            rows = pad_row[tok_s]
            buf[:, :H].index_add_(0, rows, dxs.float())
            buf[rows, H + sel % K] = dws
            del dxs
            out = buf.new_empty((m, H + K))
            torch.distributed.reduce_scatter_tensor(out, buf, group=_ep_device_group())
            del buf
            out = out[: T_own]
            dw = out[:, H:].reshape(-1)
            dx = out[:, :H]
            T = T_own
        else:
            dx = torch.zeros((T, H), dtype=torch.float32, device=dxs.device)
            dx.index_add_(0, tok_s, dxs.float())
            dw = torch.zeros(T * K, dtype=torch.float32, device=dxs.device)
            dw[sel] = dws
            del dxs
            if sizes is not None:  # fixed-order sum of the per-rank shares, own rows
                from .communication import deterministic_reduce_scatter_rows

                dx = deterministic_reduce_scatter_rows(dx, sizes, _ep_device_group())
                dw = deterministic_reduce_scatter_rows(dw.view(T, K), sizes, _ep_device_group()).reshape(-1)
                T = T_own
        x, weights, ids, dy = x_own, weights_own, ids_own, dy
        # routing weights: w_k = c * s_k / S, s = sigmoid(z) on the selected experts
        gate_w = mlp.gate.weight.float()
        # the router's own logits (the BI gate GEMM's bytes), not an fp32 re-derivation: the fused
        # router computed the weights from these, so c*sigmoid(z)/S reproduces them
        z = logits_own.float()
        c = float(mlp.routed_scaling_factor)
        w_mine, s, S, d, bad, live = routing_weight_check(z, ids, weights, c)
        if bool(bad.any()):
            import os

            n_live = int((bad & live).sum())
            d_live = float(d[live].max()) if bool(live.any()) else 0.0
            path = f"/tmp/glm-moe-mismatch-r{torch.distributed.get_rank() if torch.distributed.is_initialized() else 0}.pt"
            if n_live and not os.path.exists(path):
                torch.save(dict(x=x.detach().cpu(), weights=weights.cpu(), ids=ids.cpu(), w_mine=w_mine.cpu(),
                                logits=z.cpu(), c=c), path)
            _ROUTING_MISMATCH.append((int(bad.sum()), float(d.max()), n_live, d_live))
            if n_live and (os.environ.get("MLITE_GLM_STRICT_ROUTING_VJP", "0") == "1" or d_live > 1e-2):
                raise RuntimeError(f"routing-weight VJP formula does not reproduce vLLM's weights on live tokens: "
                                   f"max {d_live:.3e}, {n_live}/{bad.numel()} tokens, dump {path}")
        g = dw.view(T, K)
        ds = (c / S) * (g - (g * s).sum(-1, keepdim=True) / S)
        dz = torch.zeros_like(z).scatter_(1, ids.long(), ds * s * (1 - s))
        dx += dz @ gate_w
        return (dx.to(x.dtype), dy, None, None, None, None, *d_masters)


def routing_weight_check(z, ids, weights, c: float):
    """The routing-VJP guard's quantities: the closed form ``w = c * s / S`` (s = sigmoid(z) on the selected
    experts, S their sum) against the fused router's weights. Returns (w, s, S, d = |w - weights|, bad tokens,
    live tokens). Guard on the closed-form routing VJP (not on the forward). Tokens whose selected experts all have
    sigmoid scores ~0 (bias-only selection, z ~ -12) get weights from the fused router's fast-math sigmoid that
    deviate by up to ~2% relative from fp32 sigmoid; their routing-weight gradient is scaled by s(1-s) ~ 1e-6, i.e.
    irrelevant, so only live tokens (max selected s >= 1e-3) are checked."""
    s = torch.sigmoid(z).gather(1, ids.long())
    S = s.sum(-1, keepdim=True)
    w_mine = c * s / S
    d = (w_mine - weights.float()).abs()
    bad = (d > 1e-4 + 1e-2 * weights.float().abs()).any(-1)
    live = s.max(-1).values >= 1e-3
    return w_mine, s, S, d, bad, live


def _expert_factor_grads(e, xs, dgu, h, gy, masters, d, s):
    """Merge-STE factor grads of local expert ``e`` (see ``_MoE``), in the masters' dtype, into ``d`` (same order as
    ``masters``)."""
    a_g, b_g, a_u, b_u, a_d, b_d = masters
    x, dgu, h, gy = (t.to(a_g.dtype) for t in (xs, dgu, h, gy))
    inter = h.shape[1]
    for i, (a, b, g) in enumerate(((a_g, b_g, dgu[:, :inter]), (a_u, b_u, dgu[:, inter:]))):
        d[2 * i] += s * ((g @ b[e]).t() @ x)
        d[2 * i + 1][e] = s * (g.t() @ (x @ a.t()))
    d[4][e] = s * ((gy @ b_d).t() @ h)
    d[5] += s * (gy.t() @ (h @ a_d[e].t()))


def moe(mlp, x, run, capture=None, adapter=None, masters=()):
    """MoE block output; ``mlp.shared_experts`` must be the differentiable wrapper."""
    shared = mlp.shared_experts(x)
    return _MoE.apply(x, shared, mlp, run, capture, adapter, *masters)
