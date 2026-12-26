# SPDX-License-Identifier: Apache-2.0
"""rollout/apply_chain.py: verify, cumulative (the overlay's start-time route), checkpoint (fallback)."""
import json, os, sys
from pathlib import Path
import pytest, torch
from safetensors import safe_open
from safetensors.torch import save_file
import zm_rl_lib as Z
from sparse_delta import iter_reconstructed_sparse_delta_dir, tensor_sha256
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rollout"))
import apply_chain as A
import test_delta_chain as T


def make_release2(d: Path):
    g = torch.Generator().manual_seed(0)
    full = {
        "layers.9.ffn.experts.0.w1.weight": torch.randint(-128, 127, (64, 32), dtype=torch.int8, generator=g),
        "layers.9.ffn.experts.0.w1.scale": torch.randint(100, 130, (64, 2), dtype=torch.uint8, generator=g).view(torch.float8_e8m0fnu),
        "layers.3.attn.wq_a.weight": torch.randn(32, 64, generator=g).to(torch.float8_e4m3fn),
        "layers.3.attn.attn_sink": torch.randn(64, generator=g),
        "layers.3.attn_norm.weight": torch.randn(128, generator=g).bfloat16(),
        "layers.4.attn_norm.weight": torch.randn(128, generator=g).bfloat16(),
        "layers.5.attn_norm.weight": torch.randn(128, generator=g).bfloat16(),   # in a shard nothing touches
    }
    shards = {"model-00001-of-00003.safetensors": ["layers.9.ffn.experts.0.w1.weight", "layers.9.ffn.experts.0.w1.scale"],
              "model-00002-of-00003.safetensors": ["layers.3.attn.wq_a.weight", "layers.3.attn.attn_sink", "layers.3.attn_norm.weight", "layers.4.attn_norm.weight"],
              "model-00003-of-00003.safetensors": ["layers.5.attn_norm.weight"]}
    wm = {}
    for f, names in shards.items():
        save_file({n: full[n] for n in names}, str(d / f), metadata={"format": "pt"})
        wm.update({n: f for n in names})
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    (d / "config.json").write_text('{"model_type":"deepseek_v41"}')
    return full


def make_trainer_chain(tmp, rel, steps=3):
    """what run_zm_rl.py writes: delta_v000k/ with patches and manifest.json"""
    chain = Z.DeltaChain(tmp / "release")
    cur = {k: v.clone() for k, v in rel.items()}
    prev = Z.release_id(tmp / "release"); dirs, truth = [], []
    for s in range(1, steps + 1):
        new = T.mutate(cur, s)
        d = tmp / f"delta_v{s:04d}"
        info = chain.export_step(new, d)
        man = Z.manifest_sha(info["tensors"]); wid = Z.chain_id(prev, man)
        (d / "manifest.json").write_text(json.dumps({"step": s, "weights_version": s, "prev_weights_id": prev, "weights_id": wid,
                                                     "manifest_sha256": man, "tensors": info["tensors"]}))
        prev = wid; cur.update(new); dirs.append(d); truth.append({k: v.clone() for k, v in cur.items()})
    return dirs, truth, prev


@pytest.fixture
def env(tmp_path):
    (tmp_path / "release").mkdir()
    rel = make_release2(tmp_path / "release")
    return tmp_path, rel


def run(*argv):
    sys.argv = ["apply_chain.py", *map(str, argv)]
    return A.main()


def test_verify_accepts_the_real_chain_and_reports_the_final_id(env, capsys):
    tmp, rel = env
    dirs, truth, final = make_trainer_chain(tmp, rel)
    assert run("verify", "--release", tmp / "release", "--deltas", *dirs) == 0
    assert final in capsys.readouterr().out


def test_cumulative_is_what_the_overlay_applies_at_start(env):
    """the overlay calls iter_reconstructed_sparse_delta_dir(dir, release) with the RELEASE as base: our cumulative delta must work with it"""
    tmp, rel = env
    dirs, truth, final = make_trainer_chain(tmp, rel)
    assert run("cumulative", "--release", tmp / "release", "--deltas", *dirs, "--out", tmp / "cum") == 0
    got = {k: t for k, t, _ in iter_reconstructed_sparse_delta_dir(tmp / "cum", tmp / "release", verify_sha256=True)}
    assert set(got) == {k for k in truth[-1] if tensor_sha256(truth[-1][k]) != tensor_sha256(rel[k])}
    for k, t in got.items():
        assert tensor_sha256(t) == tensor_sha256(truth[-1][k])
    assert json.loads((tmp / "cum" / "ZM_VERSION.json").read_text())["weights_id"] == final


def test_checkpoint_rewrites_only_touched_shards_and_reads_back(env):
    tmp, rel = env
    dirs, truth, final = make_trainer_chain(tmp, rel)
    assert run("checkpoint", "--release", tmp / "release", "--deltas", *dirs, "--out", tmp / "ckpt") == 0
    out = tmp / "ckpt"
    assert (out / "model-00003-of-00003.safetensors").is_symlink()                       # untouched shard: linked
    assert not (out / "model-00001-of-00003.safetensors").is_symlink()                   # touched: rewritten
    wm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    for k, f in wm.items():
        with safe_open(str(out / f), framework="pt", device="cpu") as sf:
            assert tensor_sha256(sf.get_tensor(k)) == tensor_sha256(truth[-1][k]), k
    assert json.loads((out / "ZM_VERSION.json").read_text())["weights_version"] == 3


def test_planted_swapped_and_missing_steps_are_refused(env):
    tmp, rel = env
    dirs, truth, final = make_trainer_chain(tmp, rel)
    assert run("verify", "--release", tmp / "release", "--deltas", dirs[1], dirs[0], dirs[2]) == 2
    assert run("verify", "--release", tmp / "release", "--deltas", dirs[0], dirs[2]) == 2
    assert run("verify", "--release", tmp / "release", "--deltas", dirs[1]) == 2


def test_planted_manifest_faults_are_refused(env):
    tmp, rel = env
    dirs, truth, final = make_trainer_chain(tmp, rel)
    mp = dirs[1] / "manifest.json"; good = json.loads(mp.read_text())
    cases = {}
    m = json.loads(json.dumps(good)); m["weights_id"] = "0" * 64; cases["weights_id"] = m
    m = json.loads(json.dumps(good)); m["prev_weights_id"] = "1" * 64; cases["prev_id"] = m
    m = json.loads(json.dumps(good)); m["tensors"].pop("layers.3.attn.attn_sink"); cases["tensor_dropped"] = m       # manifest sha no longer matches
    m = json.loads(json.dumps(good)); m["tensors"]["layers.5.attn_norm.weight"] = {"sha256": "ab" * 32, "base_sha256": "cd" * 32}
    m["manifest_sha256"] = Z.manifest_sha(m["tensors"]); m["weights_id"] = Z.chain_id(good["prev_weights_id"], m["manifest_sha256"]); cases["extra_tensor"] = m
    for name, m in cases.items():
        mp.write_text(json.dumps(m))
        assert run("verify", "--release", tmp / "release", "--deltas", *dirs) == 2, name
    mp.write_text(json.dumps(good))
    assert run("verify", "--release", tmp / "release", "--deltas", *dirs) == 0


def test_planted_corrupt_patch_and_wrong_release_are_refused(env, tmp_path_factory):
    tmp, rel = env
    dirs, truth, final = make_trainer_chain(tmp, rel)
    other = tmp_path_factory.mktemp("rel2"); rel2 = make_release2(other)
    save_file({"layers.5.attn_norm.weight": rel2["layers.5.attn_norm.weight"]}, str(other / "model-00003-of-00003.safetensors"))
    (other / "config.json").write_text('{"model_type":"other"}')                                    # a different snapshot id
    assert run("verify", "--release", other, "--deltas", *dirs) == 2
    f = next(dirs[2].glob("*.sdz")); raw = bytearray(f.read_bytes()); raw[len(raw) // 2] ^= 0xFF; f.write_bytes(bytes(raw))
    assert run("verify", "--release", tmp / "release", "--deltas", *dirs) == 2        # target SHA of the patched tensor fails
