# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Token logprobs as the rollout reports them (fused ``compute_token_logprobs``), and the metrics
entropy."""
from __future__ import annotations

import os

import torch

from .dense import pin_vllm_stream


class _TokenLogprob(torch.autograd.Function):
    """BI lm_head GEMM (BF16 logits) + the rollout's fused ``compute_token_logprobs``."""

    @staticmethod
    def forward(ctx, hidden, head, targets, chunk, vocab=None):
        from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
        from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

        out = torch.empty(targets.shape[0], dtype=torch.float32, device=hidden.device)
        for s in range(0, targets.shape[0], chunk):
            logits = linear_batch_invariant(hidden[s : s + chunk], head)
            if vocab is not None:
                logits[:, vocab:] = float("-inf")
            out[s : s + chunk] = compute_token_logprobs(logits, targets[s : s + chunk, None].long()).squeeze(-1)
        ctx.save_for_backward(hidden, head, targets)
        ctx.chunk = chunk
        ctx.vocab = vocab
        return out

    @staticmethod
    def backward(ctx, g):
        from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

        pin_vllm_stream()
        hidden, head, targets = ctx.saved_tensors
        dh = torch.empty(hidden.shape, dtype=torch.float32, device=hidden.device)
        # backward only (fp32 [rows, vocab] temporaries); rows are independent
        ck = min(ctx.chunk, int(os.environ.get("MLITE_GLM_HEAD_BWD_CHUNK", "1024")))
        for s in range(0, targets.shape[0], ck):
            logits = linear_batch_invariant(hidden[s : s + ck], head).float()
            if ctx.vocab is not None:
                logits[:, ctx.vocab:] = float("-inf")
            p = torch.softmax(logits, -1)
            del logits
            d = -p * g[s : s + ck, None]
            del p
            d.scatter_add_(1, targets[s : s + ck, None].long(), g[s : s + ck, None].float())
            dh[s : s + ck] = (d.to(torch.bfloat16) @ head).float()
        return dh.to(hidden.dtype), None, None, None, None


def token_logprobs(hidden, head, targets, chunk=2048, vocab=None):
    return _TokenLogprob.apply(hidden, head, targets, chunk, vocab)


def entropy(hidden, head, vocab=None, chunk=2048):
    """Entropy of softmax(BI BF16 logits) in fp32, metrics only (no gradient, not part of the loss)."""
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    out = []
    for s in range(0, hidden.shape[0], chunk):
        logits = linear_batch_invariant(hidden[s : s + chunk], head).float()
        if vocab is not None:
            logits = logits[:, :vocab]
        logp = torch.log_softmax(logits, dim=-1)
        out.append(-(logp.exp() * logp).sum(-1))
    return torch.cat(out)
