# SPDX-License-Identifier: Apache-2.0
import sys, types
from pathlib import Path
import numpy as np, pytest, torch
import zm_rl_lib as Z

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rollout")); sys.path.insert(0, str(ROOT))
import rope_rollout as R
import rope_cr

pytestmark = pytest.mark.skipif(not (ROOT / "rope" / "ROPE_SHA256.json").exists(), reason="tables not generated")
N = 8192


def rotary(base, scaling, max_pos, rows=N):
    return types.SimpleNamespace(rotary_dim=64, base=base, scaling_factor=scaling, max_position_embeddings=max_pos,
                                 beta_fast=32.0, beta_slow=1.0, mscale=1.0, cos_sin_cache=torch.zeros(rows, 64))


def numpy_original(rotary_emb, device):
    """the overlay's numpy builder (loader.py:217-290), via the verbatim copy in tools/rope_cr.py"""
    inv = rope_cr.inv_freq_numpy(rotary_emb.base, rotary_emb.scaling_factor)
    return torch.from_numpy(rope_cr.numpy_rows(inv, 0, rotary_emb.cos_sin_cache.shape[0])).to(device)


@pytest.fixture
def fake_pkg(monkeypatch):
    pkg = types.ModuleType("xvendor_dsv41"); pkg.__path__ = []
    loader = types.ModuleType("xvendor_dsv41.loader"); loader.build_exact_dsv4_cos_sin_cache = numpy_original
    patch = types.ModuleType("xvendor_dsv41.patch"); patch.build_exact_dsv4_cos_sin_cache = numpy_original   # imported by name
    for n, m in (("xvendor_dsv41", pkg), ("xvendor_dsv41.loader", loader), ("xvendor_dsv41.patch", patch)):
        monkeypatch.setitem(sys.modules, n, m)
    return loader, patch


def test_install_replaces_both_names_and_returns_the_file_rows(fake_pkg):
    loader, patch = fake_pkg
    assert R.install(ROOT / "rope", log=lambda m: None) == 1
    assert loader.build_exact_dsv4_cos_sin_cache is patch.build_exact_dsv4_cos_sin_cache is not numpy_original
    tables = Z.load_rope_tables(ROOT / "rope")
    for base, sc, kind in ((10000.0, 1.0, "plain"), (160000.0, 16.0, "yarn")):
        out = patch.build_exact_dsv4_cos_sin_cache(rotary(base, sc, 65536), torch.device("cpu"))
        assert out.dtype == torch.float32 and out.shape == (N, 64) and np.array_equal(out.numpy(), np.asarray(tables[kind][:N]))


def test_install_twice_keeps_the_first_original(fake_pkg):
    loader, patch = fake_pkg
    R.install(ROOT / "rope", log=lambda m: None); R.install(ROOT / "rope", log=lambda m: None)
    assert loader._zm_orig_build is numpy_original


def test_planted_flipped_table_byte_is_refused(fake_pkg, tmp_path):
    import shutil
    for f in list(R.Z.ROPE_FILES.values()) + ["ROPE_SHA256.json"]:
        (tmp_path / f).symlink_to(ROOT / "rope" / f) if f.endswith(".json") else None
    # copy the small way: a 16-row fake table pair with a matching hash file, then flip one byte
    import json
    exp = {}
    for f in R.Z.ROPE_FILES.values():
        p = tmp_path / f
        if p.is_symlink() or p.exists():
            p.unlink()
        np.save(p, np.zeros((16, 64), np.float32)); exp[f] = Z.file_sha256(p)
    (tmp_path / "ROPE_SHA256.json").unlink(); (tmp_path / "ROPE_SHA256.json").write_text(json.dumps(exp))
    b = bytearray((tmp_path / R.Z.ROPE_FILES["yarn"]).read_bytes()); b[-1] ^= 1; (tmp_path / R.Z.ROPE_FILES["yarn"]).write_bytes(bytes(b))
    with pytest.raises(ValueError, match="sha256"):
        R.install(tmp_path, log=lambda m: None)


def test_planted_other_yarn_parameter_fails_the_self_check(fake_pkg):
    """rollout rotary_emb says max_position_embeddings=1,048,576 (not 65,536): the original builder (our copy uses 65,536) and the
    file agree, so emulate the real risk: an original that uses another correction range"""
    loader, patch = fake_pkg
    orig_orig = rope_cr.ORIG
    def other_range(rotary_emb, device):
        rope_cr.ORIG = 1048576
        try:
            return numpy_original(rotary_emb, device)
        finally:
            rope_cr.ORIG = orig_orig
    loader.build_exact_dsv4_cos_sin_cache = other_range; patch.build_exact_dsv4_cos_sin_cache = other_range
    R.install(ROOT / "rope", log=lambda m: None)
    with pytest.raises(RuntimeError, match="differ"):
        patch.build_exact_dsv4_cos_sin_cache(rotary(160000.0, 16.0, 1048576), torch.device("cpu"))


def test_unknown_parameters_and_too_long_caches_are_refused(fake_pkg):
    loader, patch = fake_pkg
    R.install(ROOT / "rope", log=lambda m: None)
    with pytest.raises(RuntimeError, match="no shared table"):
        patch.build_exact_dsv4_cos_sin_cache(rotary(500000.0, 1.0, 65536), torch.device("cpu"))
    with pytest.raises(RuntimeError, match="longer than the table"):
        patch.build_exact_dsv4_cos_sin_cache(rotary(10000.0, 1.0, 65536, rows=2 ** 20 + 1), torch.device("cpu"))
    e = rotary(10000.0, 1.0, 65536); e.mscale = 1.277
    with pytest.raises(RuntimeError, match="mscale"):
        patch.build_exact_dsv4_cos_sin_cache(e, torch.device("cpu"))


def test_hook_points_exist_in_the_overlay_source_text():
    """text only (the overlay is not executed): patch.py imports the builder by name and uses it for rotary_emb and indexer_rotary_emb"""
    ov = ROOT.parents[1] / "vllm" / "model_executor" / "xvendor_dsv41"
    if not ov.exists():
        pytest.skip("xvendor_dsv41 overlay not present")
    p, l = (ov / "patch.py").read_text(), (ov / "loader.py").read_text()
    assert "    build_exact_dsv4_cos_sin_cache,\n" in p.split("from .runtime")[0]
    assert "cs = build_exact_dsv4_cos_sin_cache(attn.rotary_emb, target_device)" in p
    assert "build_exact_dsv4_cos_sin_cache(\n                    attn.indexer_rotary_emb, target_device" in p
    assert "def build_exact_dsv4_cos_sin_cache(\n    rotary_emb: torch.nn.Module,\n    device: torch.device,\n)" in l
