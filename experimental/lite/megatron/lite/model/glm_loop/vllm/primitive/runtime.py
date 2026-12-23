# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""vLLM runtime state the trainer forward needs, without an engine.

The trainer calls the rollout's own kernels and module forwards, so the process
must be in the same batch-invariant state as the rollout worker
(``init_batch_invariance``: cuBLAS without split-K, Triton aten overrides for
bmm / log_softmax / mean, DeepGEMM deterministic mode) and must hold a
``VllmConfig`` with the rollout's consistency settings, under which vLLM picks
the same linear, MoE and custom-op implementations.
"""
from __future__ import annotations

import contextlib
import os
import socket

import torch

# The rollout consistency recipe: every module on one batch-invariant path.
ROLLOUT_KWARGS = dict(
    kv_cache_dtype="fp8_ds_mla",
    attention_config={"sparse_mla_force_mqa": True},
    kernel_config={"moe_backend": "deep_gemm_mega_moe"},
)

_STATE: dict = {}


def init_batch_invariance() -> None:
    """Must run before the first cuBLAS call of the process."""
    if _STATE.get("bi"):
        return
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    from vllm.model_executor.determinism.batch_invariant import init_batch_invariance as init

    init()
    _STATE["bi"] = True


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def build_vllm_config(hf_path: str, *, max_model_len: int, ep_size: int = 1):
    """The rollout's ``VllmConfig`` (eager, TP1, consistency recipe).

    ``ep_size > 1`` mirrors a DP=EP=``ep_size`` rollout (``--data-parallel-size ep_size
    --enable-expert-parallel``): every rank holds the replicated non-expert weights and
    1/ep_size of the routed experts (vLLM's linear placement), and the MoE layers run
    MegaMoE over the EP group. The ranks come from an external
    launcher (torchrun), one rank per DP rank of the rollout."""
    from vllm.engine.arg_utils import EngineArgs

    extra = {}
    if ep_size > 1:
        extra = dict(
            data_parallel_size=ep_size,
            enable_expert_parallel=True,
            distributed_executor_backend="external_launcher",
        )
    rank_env = os.environ.get("RANK")
    if ep_size > 1 and rank_env is not None:
        # several EP groups (one per colocated rollout replica): the external launcher sets
        # data_parallel_rank = RANK, which must be the rank inside this rank's EP group
        os.environ["RANK"] = str(int(rank_env) % ep_size)
    try:
        return _engine_config(hf_path, max_model_len=max_model_len, extra=extra)
    finally:
        if rank_env is not None:
            os.environ["RANK"] = rank_env


def _engine_config(hf_path: str, *, max_model_len: int, extra: dict):
    from vllm.engine.arg_utils import EngineArgs

    from ..model import MOE_CHUNK_TOKENS

    args = EngineArgs(
        model=hf_path,
        trust_remote_code=True,
        tensor_parallel_size=1,
        max_model_len=max_model_len,
        enforce_eager=True,
        max_num_batched_tokens=MOE_CHUNK_TOKENS,  # sizes MegaMoE's exchange buffer; the trainer calls it in chunks
        max_num_seqs=1,
        seed=0,
        **ROLLOUT_KWARGS,
        **extra,
    )
    return args.create_engine_config()


def init_runtime(hf_path: str, *, max_model_len: int, ep_size: int = 1):
    """Batch invariance, a VllmConfig and the vLLM process groups (world = ep_size)."""
    init_batch_invariance()
    if "vllm_config" in _STATE:
        return _STATE["vllm_config"]
    from vllm.config import set_current_vllm_config
    from vllm.distributed import parallel_state as ps

    if ep_size > 1:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    vllm_config = build_vllm_config(hf_path, max_model_len=max_model_len, ep_size=ep_size)
    with set_current_vllm_config(vllm_config):
        if ep_size > 1:
            world = int(os.environ["WORLD_SIZE"])
            if world % ep_size:
                raise ValueError(f"EP{ep_size} trainer needs a multiple of {ep_size} ranks, got {world}")
            if ps._WORLD is None:
                ps.init_distributed_environment(
                    world_size=world,
                    rank=int(os.environ["RANK"]),
                    distributed_init_method="env://",
                    local_rank=int(os.environ.get("LOCAL_RANK", "0")),
                    backend="nccl",
                )
        elif not torch.distributed.is_initialized():
            ps.init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"tcp://127.0.0.1:{_free_port()}",
                local_rank=0,
                backend="nccl",
            )
        elif ps._WORLD is None:  # process group owned by the training framework
            if torch.distributed.get_world_size() != 1:
                raise NotImplementedError("glm_loop with ep_size=1 runs on one rank")
            ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="nccl")
        if not ps.model_parallel_is_initialized():
            ps.ensure_model_parallel_initialized(1, 1)
    from vllm.v1.worker import workspace

    if not workspace.is_workspace_manager_initialized():
        workspace.init_workspace_manager(torch.device("cuda"))
    _STATE["vllm_config"] = vllm_config
    return vllm_config


def release_scratch() -> None:
    """Drop vLLM's shared kernel scratch, sized by the largest training micro batch, so it does
    not stay resident through the weight sync and the next rollout. The next forward allocates it
    again; keyed persistent resources are kept."""
    from vllm.v1.worker import workspace

    if not workspace.is_workspace_manager_initialized():
        return
    manager = workspace.current_workspace_manager()
    if manager.is_locked():
        return
    manager._current_workspaces = [None] * len(manager._current_workspaces)
    manager._retained = [None] * len(manager._retained)


@contextlib.contextmanager
def module_build_context(vllm_config):
    """What vLLM's model loader sets while constructing modules."""
    from vllm.config import set_current_vllm_config
    from vllm.utils.torch_utils import set_default_torch_dtype

    with set_current_vllm_config(vllm_config), set_default_torch_dtype(
        torch.bfloat16
    ), torch.device("cuda"):
        yield


def tokens_across_dp(vllm_config, num_tokens: int) -> torch.Tensor | None:
    """Per-DP-rank token counts of this forward (CPU int32), as the rollout's DP
    coordination hands to the MoE layers; ``None`` without DP."""
    if vllm_config.parallel_config.data_parallel_size <= 1:
        return None
    from vllm.distributed import parallel_state as ps

    group = ps.get_dp_group()
    mine = torch.tensor([num_tokens], dtype=torch.int32)
    out = [torch.zeros(1, dtype=torch.int32) for _ in range(group.world_size)]
    torch.distributed.all_gather(out, mine, group=group.cpu_group)
    return torch.cat(out)


@contextlib.contextmanager
def forward_context(vllm_config, num_tokens: int | None = None,
                    num_tokens_across_dp: torch.Tensor | None = None):
    """A forward context without attention metadata (MoE custom-op lookup; under DP
    also the per-rank token counts the EP all-gather / reduce-scatter use)."""
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    kw = {}
    if num_tokens_across_dp is not None:
        kw = dict(num_tokens=num_tokens, num_tokens_across_dp=num_tokens_across_dp)
    with set_current_vllm_config(vllm_config), set_forward_context(None, vllm_config, **kw):
        yield
