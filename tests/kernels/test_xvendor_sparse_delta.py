# SPDX-License-Identifier: Apache-2.0
"""Unit and fail-closed negative tests for `vllm.model_executor.xvendor_dsv41.sparse_delta`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "vllm" / "model_executor"))

from xvendor_dsv41.sparse_delta import (  # noqa: E402
    CODEC_ZLIB,
    CODEC_ZSTD,
    COMPRESSED_MAGIC,
    encode_sparse_delta_iter,
    has_zstd,
    iter_reconstructed_sparse_delta_dir,
    save_sparse_delta_file,
    tensor_sha256,
)


def _make_base_and_step1(tmp_path: Path):
    torch.manual_seed(42)
    base = {
        # Dense-update 1-byte MXFP8-like tensor (>40% dirty -> auto dense XOR fallback)
        "layers.0.attn.wo_b.weight": torch.randint(0, 256, (64, 128), dtype=torch.uint8),
        # Sparse-update BF16 tensor (<2% dirty -> indexed sparse XOR)
        "layers.0.attn_norm.weight": torch.randn(512, dtype=torch.bfloat16),
        # FP32 mHC scale (small dense update)
        "layers.0.hc_attn_scale": torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32),
        # Unchanged tensor (must be omitted!)
        "layers.0.unchanged.weight": torch.randint(0, 256, (32, 64), dtype=torch.uint8),
        # Frozen Engram table (must be skipped!)
        "layers.1.engram.embed.weight": torch.randint(0, 256, (64, 64), dtype=torch.uint8),
        # Trainable Engram projection (must NOT be skipped!)
        "layers.1.engram.wkv.weight": torch.randint(0, 256, (32, 64), dtype=torch.uint8),
        # Local expert weights (for key_filter test)
        "layers.0.ffn.experts.0.w1.weight": torch.randint(0, 256, (32, 64), dtype=torch.uint8),
        "layers.0.ffn.experts.48.w1.weight": torch.randint(0, 256, (32, 64), dtype=torch.uint8),
    }
    step1 = {k: v.clone() for k, v in base.items()}
    # Flip 50% of bytes with low-bit perturbations on wo_b
    mask = torch.rand(64, 128) < 0.5
    step1["layers.0.attn.wo_b.weight"] = torch.where(
        mask, base["layers.0.attn.wo_b.weight"] ^ 0x01, base["layers.0.attn.wo_b.weight"]
    )
    # Perturb only 4 elements in attn_norm
    step1["layers.0.attn_norm.weight"][0:4] += 0.01
    step1["layers.0.hc_attn_scale"][1] = 0.25
    # Even if engram.embed changed, frozen_prefixes must skip it; trainable engram.wkv must be kept!
    step1["layers.1.engram.embed.weight"][0, 0] ^= 0xFF
    step1["layers.1.engram.wkv.weight"] ^= 0x05
    step1["layers.0.ffn.experts.0.w1.weight"] ^= 0x03
    step1["layers.0.ffn.experts.48.w1.weight"] ^= 0x07

    model_dir = tmp_path / "base_model"
    model_dir.mkdir()
    save_file(base, str(model_dir / "model-00001-of-00001.safetensors"))
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in base}}),
        encoding="utf-8",
    )
    return base, step1, model_dir


@pytest.mark.parametrize("compression", ["zstd", "zlib", "none"])
def test_roundtrip_dense_and_sparse_xor(tmp_path: Path, compression: str):
    if compression == "zstd" and not has_zstd():
        pytest.skip("zstandard not installed")
    base, step1, model_dir = _make_base_and_step1(tmp_path)
    patches, b_shas, t_shas, enc_stats = encode_sparse_delta_iter(
        [(k, base[k], step1[k]) for k in base],
        mode="xor",
        block_bytes=32,
        frozen_prefixes=("engram.embed",),
        dense_fallback=True,
    )
    assert enc_stats["skipped_frozen"] == 1
    assert enc_stats["skipped_unchanged"] == 1
    assert enc_stats["dense_xor_count"] == 4  # wo_b, engram.wkv, experts 0 & 48
    assert enc_stats["sparse_xor_count"] == 2  # attn_norm, hc_attn_scale (1/3 changed)

    delta_dir = tmp_path / f"delta_{compression}"
    out_file = delta_dir / "patch_L00_rank0.sdz"
    save_info = save_sparse_delta_file(
        patches,
        out_file,
        mode="xor",
        compression=compression,
        base_sha256=b_shas,
        target_sha256=t_shas,
    )
    raw_head = out_file.read_bytes()[:5]
    if compression == "zstd":
        assert raw_head == COMPRESSED_MAGIC + bytes([CODEC_ZSTD])
        assert save_info["compressed_disk_bytes"] < enc_stats["raw_target_bytes"]
    elif compression == "zlib":
        assert raw_head == COMPRESSED_MAGIC + bytes([CODEC_ZLIB])

    recon_stats: dict = {}
    reconstructed = {
        k: t
        for k, t, _ in iter_reconstructed_sparse_delta_dir(
            delta_dir, model_dir, verify_sha256=True, stats_out=recon_stats
        )
    }
    assert set(reconstructed.keys()) == set(t_shas.keys())
    assert "layers.1.engram.embed.weight" not in reconstructed
    assert "layers.1.engram.wkv.weight" in reconstructed
    assert "layers.0.unchanged.weight" not in reconstructed
    for k, t in reconstructed.items():
        assert tensor_sha256(t) == tensor_sha256(step1[k])
    assert recon_stats["base_sha_verified"] == len(t_shas)
    assert recon_stats["target_sha_verified"] == len(t_shas)


def test_fail_closed_base_sha_mismatch(tmp_path: Path):
    base, step1, model_dir = _make_base_and_step1(tmp_path)
    patches, b_shas, t_shas, _ = encode_sparse_delta_iter(
        [("layers.0.attn.wo_b.weight", base["layers.0.attn.wo_b.weight"], step1["layers.0.attn.wo_b.weight"])],
        mode="xor",
    )
    delta_dir = tmp_path / "delta_bad_base"
    b_shas["layers.0.attn.wo_b.weight"] = "0" * 64
    save_sparse_delta_file(
        patches, delta_dir / "patch_L00_rank0.sdz",
        mode="xor", compression="zlib", base_sha256=b_shas, target_sha256=t_shas,
    )
    with pytest.raises(ValueError, match="Base SHA-256 mismatch"):
        list(iter_reconstructed_sparse_delta_dir(delta_dir, model_dir, verify_sha256=True))


def test_fail_closed_target_sha_mismatch(tmp_path: Path):
    base, step1, model_dir = _make_base_and_step1(tmp_path)
    patches, b_shas, t_shas, _ = encode_sparse_delta_iter(
        [("layers.0.attn.wo_b.weight", base["layers.0.attn.wo_b.weight"], step1["layers.0.attn.wo_b.weight"])],
        mode="xor",
    )
    delta_dir = tmp_path / "delta_bad_target"
    t_shas["layers.0.attn.wo_b.weight"] = "f" * 64
    save_sparse_delta_file(
        patches, delta_dir / "patch_L00_rank0.sdz",
        mode="xor", compression="zlib", base_sha256=b_shas, target_sha256=t_shas,
    )
    with pytest.raises(ValueError, match="Target SHA-256 mismatch"):
        list(iter_reconstructed_sparse_delta_dir(delta_dir, model_dir, verify_sha256=True))


def test_fail_closed_missing_sha(tmp_path: Path):
    base, step1, model_dir = _make_base_and_step1(tmp_path)
    patches, _, _, _ = encode_sparse_delta_iter(
        [("layers.0.attn.wo_b.weight", base["layers.0.attn.wo_b.weight"], step1["layers.0.attn.wo_b.weight"])],
        mode="xor",
    )
    delta_dir = tmp_path / "delta_unsigned"
    save_sparse_delta_file(
        patches, delta_dir / "patch_L00_rank0.sdz",
        mode="xor", compression="zlib", base_sha256=None, target_sha256=None,
    )
    with pytest.raises(ValueError, match="missing base_sha256 or target_sha256"):
        list(iter_reconstructed_sparse_delta_dir(delta_dir, model_dir, verify_sha256=True))


def test_key_filter_ep_rank_isolation(tmp_path: Path):
    base, step1, model_dir = _make_base_and_step1(tmp_path)
    patches, b_shas, t_shas, _ = encode_sparse_delta_iter(
        [(k, base[k], step1[k]) for k in base], mode="xor",
    )
    delta_dir = tmp_path / "delta_ep"
    save_sparse_delta_file(
        patches, delta_dir / "patch_L00_rank0.sdz",
        mode="xor", compression="zlib", base_sha256=b_shas, target_sha256=t_shas,
    )
    # Keep only rank 0 local experts [0..47] + replicated tensors
    from xvendor_dsv41.sparse_delta import extract_expert_id

    def _rank0_filter(k: str) -> bool:
        eid = extract_expert_id(k)
        return eid is None or (0 <= eid < 48)

    got = {
        k: t
        for k, t, _ in iter_reconstructed_sparse_delta_dir(
            delta_dir, model_dir, verify_sha256=True, key_filter=_rank0_filter
        )
    }
    assert "layers.0.ffn.experts.0.w1.weight" in got
    assert "layers.0.ffn.experts.48.w1.weight" not in got
    assert "layers.0.attn.wo_b.weight" in got
