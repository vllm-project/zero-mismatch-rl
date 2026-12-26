# SPDX-License-Identifier: Apache-2.0
"""Export -> rebuild over 3 steps with SHA checks. Release is a fake safetensors dir with the dtypes of the real release."""
import json, shutil
from pathlib import Path
import pytest, torch
from safetensors.torch import save_file
import zm_rl_lib as Z
from sparse_delta import tensor_sha256


def make_release(d: Path):
    g = torch.Generator().manual_seed(0)
    t = {
        "layers.9.ffn.experts.0.w1.weight": torch.randint(-128, 127, (64, 32), dtype=torch.int8, generator=g),   # fp4 codes
        "layers.9.ffn.experts.0.w1.scale": torch.randint(100, 130, (64, 2), dtype=torch.uint8, generator=g).view(torch.float8_e8m0fnu),
        "layers.3.attn.wq_a.weight": torch.randn(32, 64, generator=g).to(torch.float8_e4m3fn),
        "layers.3.attn.attn_sink": torch.randn(64, generator=g),
        "layers.3.attn_norm.weight": torch.randn(128, generator=g).bfloat16(),
        "layers.4.attn_norm.weight": torch.randn(128, generator=g).bfloat16(),   # never changes
    }
    save_file(t, str(d / "model.safetensors"))
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in t}}))
    return t


def mutate(cur, step):
    """what a trainer step changes on the release grid: a few FP4 code bytes, a norm, the sink (never layers.4)"""
    new = {}
    e = cur["layers.9.ffn.experts.0.w1.weight"].clone().view(-1)
    e[step * 5: step * 5 + 3] ^= 0x11
    new["layers.9.ffn.experts.0.w1.weight"] = e.view(cur["layers.9.ffn.experts.0.w1.weight"].shape)
    n = cur["layers.3.attn_norm.weight"].clone(); n[step] = (n[step].float() + 0.5).bfloat16()
    new["layers.3.attn_norm.weight"] = n
    s = cur["layers.3.attn.attn_sink"].clone(); s += 0.01 * (step + 1)
    new["layers.3.attn.attn_sink"] = s
    new["layers.4.attn_norm.weight"] = cur["layers.4.attn_norm.weight"].clone()   # unchanged: must be skipped
    return new


def run_trainer(tmp, rel, steps=3):
    chain = Z.DeltaChain(tmp / "release")
    cur = {k: v.clone() for k, v in rel.items()}
    dirs, truth, infos = [], [], []
    for s in range(1, steps + 1):
        new = mutate(cur, s)
        info = chain.export_step(new, tmp / f"step{s}")
        dirs.append(tmp / f"step{s}"); infos.append(info)
        cur.update({k: v for k, v in new.items()})
        truth.append({k: v.clone() for k, v in cur.items()})
    return chain, dirs, truth, infos


@pytest.fixture
def env(tmp_path):
    (tmp_path / "release").mkdir()
    rel = make_release(tmp_path / "release")
    return tmp_path, rel


def test_three_step_chain_rebuilds_bitwise_with_sha_checks(env):
    tmp, rel = env
    chain, dirs, truth, infos = run_trainer(tmp, rel)
    for s in (1, 2, 3):
        state = Z.replay_chain(tmp / "release", dirs[:s])        # fresh rollout host replays steps 1..s
        for k, v in state.items():
            assert tensor_sha256(v) == tensor_sha256(truth[s - 1][k]), (s, k)
    assert "layers.4.attn_norm.weight" not in state                # unchanged tensor never shipped
    assert infos[1]["tensors"]["layers.3.attn.attn_sink"]["base_sha256"] == infos[0]["tensors"]["layers.3.attn.attn_sink"]["sha256"]
    assert Z.manifest_sha(infos[2]["tensors"]) != Z.manifest_sha(infos[1]["tensors"])


def test_incremental_rollout_applies_each_step_on_its_current_copy(env):
    tmp, rel = env
    chain, dirs, truth, infos = run_trainer(tmp, rel)
    state = {}
    for s, d in enumerate(dirs, 1):
        Z.replay_chain(tmp / "release", [d], state)
        for k, v in state.items():
            assert tensor_sha256(v) == tensor_sha256(truth[s - 1][k])


def test_planted_base_is_always_the_release_fault_is_detected(env, monkeypatch):
    """The original driver's behaviour (delta always against the release) breaks a rollout that is already at step 1."""
    tmp, rel = env
    monkeypatch.setattr(Z.DeltaChain, "base", lambda self, name: self.reader.get_tensor(name))
    chain, dirs, truth, infos = run_trainer(tmp, rel)
    state = {}
    Z.replay_chain(tmp / "release", [dirs[0]], state)
    with pytest.raises(ValueError, match="Base SHA-256 mismatch"):
        Z.replay_chain(tmp / "release", [dirs[1]], state)


def test_planted_skipped_step_is_detected(env):
    tmp, rel = env
    chain, dirs, truth, infos = run_trainer(tmp, rel)
    with pytest.raises(ValueError, match="Base SHA-256 mismatch"):
        Z.replay_chain(tmp / "release", [dirs[0], dirs[2]])


def test_planted_corrupt_patch_is_detected(env):
    tmp, rel = env
    chain, dirs, truth, infos = run_trainer(tmp, rel)
    f = next(dirs[1].glob("*.sdz"))
    raw = bytearray(f.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    f.write_bytes(bytes(raw))
    with pytest.raises(Exception):
        Z.replay_chain(tmp / "release", dirs[:2])


def test_planted_wrong_release_on_rollout_is_detected(env, tmp_path_factory):
    tmp, rel = env
    chain, dirs, truth, infos = run_trainer(tmp, rel)
    other = tmp_path_factory.mktemp("other_release")
    bad = {k: v.clone() for k, v in rel.items()}
    bad["layers.3.attn.attn_sink"] = bad["layers.3.attn.attn_sink"] + 1e-3
    save_file(bad, str(other / "model.safetensors"))
    (other / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in bad}}))
    with pytest.raises(ValueError, match="Base SHA-256 mismatch"):
        Z.replay_chain(other, dirs[:1])
