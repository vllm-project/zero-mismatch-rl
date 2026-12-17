# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for node-local PCP/DP Engram CPU shared-memory groups."""

from __future__ import annotations

import glob
import hashlib
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.engram import EngramConfig
from vllm.config.parallel import ParallelConfig
from vllm.config.scheduler import SchedulerConfig
from vllm.distributed import cleanup_dist_env_and_memory, parallel_state
from vllm.models.deepseek_v41.common import engram as engram_ops
from vllm.utils.network_utils import get_open_port
from vllm.utils.system_utils import update_environment_variables


def _make_same_node_fn(node_ids: list[int]):
    calls: list[int] = []

    def same_node(anchor: int) -> list[bool]:
        calls.append(anchor)
        target = node_ids[anchor]
        return [nid == target for nid in node_ids]

    return same_node, calls


@pytest.mark.parametrize(
    "shape,node_ids,expected_groups,expected_anchors",
    [
        # Target topology: 2 nodes x 8 GPUs, TP1/DP2/PCP8/PP1
        (
            (1, 2, 1, 8, 1),
            [0] * 8 + [1] * 8,
            [list(range(8)), list(range(8, 16))],
            [0, 8],
        ),
        # Single node x 8 GPUs, TP1/DP1/PCP8
        (
            (1, 1, 1, 8, 1),
            None,
            [list(range(8))],
            [],
        ),
        # TP2/DP1/PCP4 on 1 node: never mix TP shards
        (
            (1, 1, 1, 4, 2),
            None,
            [[0, 2, 4, 6], [1, 3, 5, 7]],
            [],
        ),
        # PP2/TP1/DP1/PCP4 on 1 node: never mix PP shards
        (
            (1, 1, 2, 4, 1),
            None,
            [[0, 1, 2, 3], [4, 5, 6, 7]],
            [],
        ),
        # TP1/DP2/PCP4 on 1 node: combine co-located DP and PCP ranks
        (
            (1, 2, 1, 4, 1),
            None,
            [list(range(8))],
            [],
        ),
        # 2 nodes x 8 GPUs, TP1/DP1/PCP16: respect node boundary
        (
            (1, 1, 1, 16, 1),
            [0] * 8 + [1] * 8,
            [list(range(8)), list(range(8, 16))],
            [0, 8],
        ),
        # Interleaved non-contiguous node placement: TP1/DP4/PCP2 across 2 nodes
        (
            (1, 4, 1, 2, 1),
            [0, 1, 0, 1, 0, 1, 0, 1],
            [[0, 2, 4, 6], [1, 3, 5, 7]],
            [0, 1],
        ),
        # ExternalDP=2: never mix independent external DP replicas
        (
            (2, 1, 1, 4, 1),
            None,
            [[0, 1, 2, 3], [4, 5, 6, 7]],
            [],
        ),
        # 8 nodes x 1 GPU, TP1/DP1/PCP8: singleton groups only
        (
            (1, 1, 1, 8, 1),
            list(range(8)),
            [[i] for i in range(8)],
            list(range(8)),
        ),
    ],
)
def test_engram_shm_group_ranks_topologies(
    shape, node_ids, expected_groups, expected_anchors
):
    world_size = 1
    for d in shape:
        world_size *= d
    all_ranks = torch.arange(world_size).reshape(*shape)
    if node_ids is None:
        same_node_fn, calls = None, []
    else:
        same_node_fn, calls = _make_same_node_fn(node_ids)

    groups = parallel_state._engram_shm_group_ranks(all_ranks, same_node_fn)
    assert groups == expected_groups
    assert calls == expected_anchors
    # Every rank belongs to exactly one group and groups are strictly sorted.
    flat = [r for g in groups for r in g]
    assert sorted(flat) == list(range(world_size))
    assert all(g == sorted(g) for g in groups)


def test_engram_shm_preflight_succeeds_and_fails_closed_for_pcp_only(monkeypatch):
    class _FakeGroup:
        def __init__(self, ranks: list[int], rank_in_group: int = 0):
            self.ranks = ranks
            self.world_size = len(ranks)
            self.rank_in_group = rank_in_group

        def broadcast_object(self, obj):
            return obj

    layout = SimpleNamespace(
        num_embeddings=(384006168, 384006168),
        row_bytes=256,
        head_dim=256,
    )
    pcp_group = _FakeGroup(list(range(8)), rank_in_group=0)
    monkeypatch.setattr(engram_ops, "get_engram_shm_group", lambda: pcp_group)
    monkeypatch.setattr(engram_ops, "get_engram_dp_group", lambda: None)
    monkeypatch.setattr(engram_ops, "get_engram_dp_size", lambda: 1)

    # Sufficient /dev/shm and RAM -> sharing enabled without widening _ENGRAM_DP.
    monkeypatch.setattr(engram_ops, "_shm_shortfall", lambda _n: None)
    assert engram_ops.can_share_engram_tables(layout) is True

    # Insufficient /dev/shm with no DP-sharding fallback -> fail closed!
    monkeypatch.setattr(
        engram_ops,
        "_shm_shortfall",
        lambda n: f"only 64.0 GiB free in /dev/shm, need {n / 2**30:.1f} GiB",
    )
    with pytest.raises(RuntimeError, match="Refusing to silently fall back to 8 private"):
        engram_ops.can_share_engram_tables(layout)


def test_engram_shm_preflight_allows_dp_shard_fallback_when_dp_group_exists(
    monkeypatch,
):
    class _FakeGroup:
        def __init__(self, ranks: list[int]):
            self.ranks = ranks
            self.world_size = len(ranks)
            self.rank_in_group = 0

        def broadcast_object(self, obj):
            return obj

    layout = SimpleNamespace(num_embeddings=(1024,), row_bytes=128, head_dim=128)
    monkeypatch.setattr(
        engram_ops, "get_engram_shm_group", lambda: _FakeGroup(list(range(8)))
    )
    monkeypatch.setattr(
        engram_ops, "get_engram_dp_group", lambda: _FakeGroup([0, 2, 4, 6])
    )
    monkeypatch.setattr(engram_ops, "get_engram_dp_size", lambda: 4)
    monkeypatch.setattr(engram_ops, "_shm_shortfall", lambda _n: "/dev/shm too small")

    assert engram_ops.can_share_engram_tables(layout) is False


def test_engram_shm_does_not_affect_gather_engram_hashes(monkeypatch):
    """Widened _ENGRAM_SHM must never cause gather_engram_hashes to all-gather."""
    fake_shm = SimpleNamespace(ranks=list(range(8)), world_size=8, rank_in_group=0)
    monkeypatch.setattr(engram_ops, "get_engram_shm_group", lambda: fake_shm)
    monkeypatch.setattr(engram_ops, "get_engram_dp_group", lambda: None)
    hashes = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
    out = engram_ops.gather_engram_hashes(hashes, dp_shared_memory=True)
    assert out is hashes
    out_false = engram_ops.gather_engram_hashes(hashes, dp_shared_memory=False)
    assert out_false is hashes


def test_engram_config_pcp_shared_memory_resolution():
    ds41_model = SimpleNamespace(architecture="DeepseekV41ForCausalLM")
    qwen_model = SimpleNamespace(architecture="Qwen4ExpForCausalLM")

    p_dp1_pcp8 = SimpleNamespace(
        tensor_parallel_size=1,
        data_parallel_size=1,
        prefill_context_parallel_size=8,
        enable_elastic_ep=False,
    )
    cfg = EngramConfig(cpu_offload=True, dp_shared_memory=None)
    cfg.resolve_dp_shared_memory(p_dp1_pcp8, ds41_model)
    assert cfg.dp_shared_memory is True
    cfg.verify_parallel_config(p_dp1_pcp8, ds41_model)

    # Non-DS4.1 keeps DP-only default and rejects explicit DP=1, PCP>1 sharing.
    cfg_other = EngramConfig(cpu_offload=True, dp_shared_memory=None)
    cfg_other.resolve_dp_shared_memory(p_dp1_pcp8, qwen_model)
    assert cfg_other.dp_shared_memory is False
    cfg_other_explicit = EngramConfig(cpu_offload=True, dp_shared_memory=True)
    with pytest.raises(
        ValueError, match="dp_shared_memory requires data_parallel_size > 1"
    ):
        cfg_other_explicit.verify_parallel_config(p_dp1_pcp8, qwen_model)

    # DP=1, PCP=1 still rejected
    p_single = SimpleNamespace(
        tensor_parallel_size=1,
        data_parallel_size=1,
        prefill_context_parallel_size=1,
        enable_elastic_ep=False,
    )
    cfg_bad = EngramConfig(cpu_offload=True, dp_shared_memory=True)
    with pytest.raises(
        ValueError, match="dp_shared_memory requires data_parallel_size > 1"
    ):
        cfg_bad.verify_parallel_config(p_single, ds41_model)


def test_engram_shm_group_ranks_handles_failed_same_node_probe():
    """If in_the_same_node_as fails even for anchor, fall back to singletons."""
    all_ranks = torch.arange(4).reshape(1, 1, 1, 4, 1)
    groups = parallel_state._engram_shm_group_ranks(
        all_ranks, lambda _anchor: [False] * 4
    )
    assert groups == [[0], [1], [2], [3]]


@pytest.mark.parametrize(
    "rank,dp_size,pcp_size,world_size,node_ids,engram_kwargs,expected_shm,expected_edp",
    [
        # 2x8 TP1/DP2/PCP8: node-local PCP sharing without widening _ENGRAM_DP.
        (
            0,
            2,
            8,
            16,
            [0] * 8 + [1] * 8,
            {"cpu_offload": True, "dp_shared_memory": True},
            list(range(8)),
            None,
        ),
        (
            8,
            2,
            8,
            16,
            [0] * 8 + [1] * 8,
            {"cpu_offload": True, "dp_shared_memory": True},
            list(range(8, 16)),
            None,
        ),
        # PCP=1 leaves _ENGRAM_SHM unset and preserves existing _ENGRAM_DP.
        (
            0,
            4,
            1,
            4,
            [0] * 4,
            {"cpu_offload": True, "dp_shared_memory": True},
            None,
            [0, 1, 2, 3],
        ),
        # GPU embedding path (cpu_offload=False) never creates _ENGRAM_SHM.
        (
            0,
            2,
            4,
            8,
            [0] * 4 + [1] * 4,
            {"cpu_offload": False, "dp_shared_memory": False},
            None,
            None,
        ),
        # Explicitly disabled dp_shared_memory leaves _ENGRAM_SHM unset.
        (
            0,
            2,
            4,
            8,
            [0] * 4 + [1] * 4,
            {"cpu_offload": True, "dp_shared_memory": False},
            None,
            None,
        ),
        # embedding_across_dp leaves _ENGRAM_SHM unset.
        (
            0,
            2,
            4,
            8,
            [0] * 4 + [1] * 4,
            {
                "cpu_offload": True,
                "dp_shared_memory": True,
                "embedding_across_dp": True,
            },
            None,
            None,
        ),
    ],
)
def test_initialize_model_parallel_engram_shm_isolation(
    monkeypatch,
    rank,
    dp_size,
    pcp_size,
    world_size,
    node_ids,
    engram_kwargs,
    expected_shm,
    expected_edp,
):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="DeepseekV41ForCausalLM", is_moe=False
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=dp_size,
            prefill_context_parallel_size=pcp_size,
            enable_elastic_ep=False,
            use_all2all=False,
            distributed_executor_backend="mp",
        ),
        engram_config=EngramConfig(**engram_kwargs),
    )
    for name in (
        "_TP",
        "_ETP",
        "_ENGRAM_DP",
        "_ENGRAM_SHM",
        "_DCP",
        "_PCP",
        "_PP",
        "_PP_SINGLE_STAGE",
        "_DP",
        "_EP",
        "_EPLB",
    ):
        monkeypatch.setattr(parallel_state, name, None)
    monkeypatch.setattr(
        parallel_state,
        "_WORLD",
        SimpleNamespace(local_rank=rank % 8, cpu_group=None),
    )
    monkeypatch.setattr(parallel_state, "get_node_count", lambda: len(set(node_ids)))
    monkeypatch.setattr(
        parallel_state,
        "in_the_same_node_as",
        lambda _pg, anchor: [nid == node_ids[anchor] for nid in node_ids],
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)

    def make_group(group_ranks, *args, **kwargs):
        ranks = next(r for r in group_ranks if rank in r)
        return SimpleNamespace(
            ranks=ranks, rank_in_group=ranks.index(rank), world_size=len(ranks)
        )

    monkeypatch.setattr(parallel_state, "init_model_parallel_group", make_group)
    with set_current_vllm_config(config):
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            prefill_context_model_parallel_size=pcp_size,
            backend="nccl",
        )
    shm_group = parallel_state.get_engram_shm_group()
    edp_group = parallel_state.get_engram_dp_group()
    assert (shm_group.ranks if shm_group is not None else None) == expected_shm
    assert (edp_group.ranks if edp_group is not None else None) == expected_edp
    if expected_edp is None:
        assert parallel_state.get_engram_dp_size() == 1


def _pcp_shm_mp_worker(rank: int, port: int, result_queue) -> None:
    try:
        torch.cuda.set_device(rank)
        update_environment_variables(
            {
                "RANK": str(rank),
                "LOCAL_RANK": str(rank),
                "WORLD_SIZE": "2",
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": str(port),
                "GLOO_SOCKET_IFNAME": "lo",
                "NCCL_SOCKET_IFNAME": "lo",
            }
        )
        engram_cfg = EngramConfig(cpu_offload=True, dp_shared_memory=True)
        vllm_config = VllmConfig(
            parallel_config=ParallelConfig(
                tensor_parallel_size=1,
                data_parallel_size=1,
                prefill_context_parallel_size=2,
            ),
            scheduler_config=SchedulerConfig(
                max_model_len=16,
                is_encoder_decoder=False,
                max_num_batched_tokens=16,
                max_num_seqs=4,
            ),
        )
        vllm_config.engram_config = engram_cfg
        vllm_config.model_config = SimpleNamespace(
            architecture="DeepseekV41ForCausalLM",
            is_moe=False,
            sleep_mode_offload_cudagraph=False,
        )
        with set_current_vllm_config(vllm_config):
            parallel_state.init_distributed_environment(
                world_size=2,
                rank=rank,
                distributed_init_method=f"tcp://127.0.0.1:{port}",
                local_rank=rank,
            )
            parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                prefill_context_model_parallel_size=2,
            )
            shm_group = parallel_state.get_engram_shm_group()
            assert shm_group is not None and shm_group.ranks == [0, 1]
            assert parallel_state.get_engram_dp_group() is None
            assert parallel_state.get_engram_dp_size() == 1

            head_sizes = (97, 101, 103, 107)
            num_rows = sum(head_sizes)
            dim = 64
            layout = SimpleNamespace(
                num_embeddings=(num_rows,), row_bytes=dim, head_dim=dim
            )
            assert engram_ops.can_share_engram_tables(layout) is True

            emb = engram_ops.ParallelEngramEmbedding(
                num_rows,
                dim,
                head_sizes,
                cpu_offload=True,
                dp_shared_memory=True,
            )
            assert emb._shared_memory is not None
            backend = "cuMem" if emb._shared_memory.huge_pages else "/dev/shm"
            # File must already be unlinked on /dev/shm immediately after init.
            shm_files_after_init = sorted(glob.glob("/dev/shm/vllm_engram_*"))

            if rank == 0:
                torch.manual_seed(42)
                w = (torch.randn(num_rows, dim) * 2).to(torch.float8_e4m3fn)
                s = torch.randint(120, 134, (num_rows, dim // 32), dtype=torch.uint8)
            else:
                w = None
                s = None
            emb.weight.weight_loader(emb.weight, w)
            emb.weight_scale_inv.weight_loader(emb.weight_scale_inv, s)

            w_sha = hashlib.sha256(
                emb.weight.detach().view(torch.uint8).numpy().tobytes()
            ).hexdigest()
            s_sha = hashlib.sha256(
                emb.weight_scale_inv.detach().numpy().tobytes()
            ).hexdigest()

            # Verify leader load_weight failure propagates cleanly to rank 1.
            bad_w = torch.zeros((1, 1), dtype=torch.float8_e4m3fn) if rank == 0 else None
            propagated_error = None
            try:
                emb.weight.weight_loader(emb.weight, bad_w)
            except RuntimeError as exc:
                propagated_error = str(exc)

            result_queue.put(
                {
                    "rank": rank,
                    "shm_ranks": shm_group.ranks,
                    "backend": backend,
                    "rows": (emb.vocab_start_idx, emb.vocab_end_idx),
                    "w_sha": w_sha,
                    "s_sha": s_sha,
                    "shm_files_after_init": shm_files_after_init,
                    "propagated_error": propagated_error,
                }
            )
            del emb
    finally:
        cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    sys.platform != "linux" or not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires Linux with >= 2 CUDA GPUs",
)
def test_engram_pcp_shm_multiprocess_share_and_cleanup():
    before = set(glob.glob("/dev/shm/vllm_engram_*"))
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = get_open_port()
    mp.spawn(_pcp_shm_mp_worker, args=(port, q), nprocs=2, join=True)
    results = sorted([q.get(timeout=30), q.get(timeout=30)], key=lambda x: x["rank"])
    after = set(glob.glob("/dev/shm/vllm_engram_*"))

    assert results[0]["shm_ranks"] == [0, 1]
    assert results[1]["shm_ranks"] == [0, 1]
    assert results[0]["backend"] == results[1]["backend"]
    assert results[0]["rows"] == results[1]["rows"]
    assert results[0]["w_sha"] == results[1]["w_sha"]
    assert results[0]["s_sha"] == results[1]["s_sha"]
    # Zero new orphan files either immediately after init or after exit.
    assert set(results[0]["shm_files_after_init"]) <= before
    assert after <= before
    assert (
        results[0]["propagated_error"] is not None
        and "leader rank 0" in results[0]["propagated_error"]
    )
    assert (
        results[1]["propagated_error"] is not None
        and "leader rank 0" in results[1]["propagated_error"]
    )
