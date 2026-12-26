#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rollout side of the weight chain (CPU only; torch + safetensors + zstandard; uses ../sparse_delta.py and ../zm_rl_lib.py).

The trainer writes delta_v0001/, delta_v0002/, ... (each with manifest.json). Each delta is relative to the previous export, and
each manifest carries the weights id (chain hash). This tool verifies the whole chain and prepares what the server needs:

  verify      release + deltas -> checks every patch (base and target SHA-256, in order), the manifests (version, previous id,
              manifest sha, chain id, target sha of every listed tensor, exactly the listed tensors changed), prints the weights id
  cumulative  verify, then write ONE delta of (release -> current) as vllm#373 sparse_disk/2 files. This is what the overlay already
              applies at server start (VLLM_XVENDOR_SPARSE_DELTA_DIR + VLLM_XVENDOR_BASE_MODEL_DIR=release). Small: only changed tensors.
  checkpoint  verify, then write a full checkpoint directory: shards that contain a changed tensor are rewritten with the new bytes,
              the other shards are symlinks to the release. Larger (see RUN notes) and slower; the fallback if the overlay route fails.

Both outputs get ZM_VERSION.json {weights_version, weights_id}; the rollout client must be given that weights_id (the trainer refuses a
batch sampled with another id). Nothing here talks to a GPU or a server.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import torch  # noqa: E402
import zm_rl_lib as Z  # noqa: E402
from sparse_delta import (HFShardReader, encode_sparse_delta_iter, save_sparse_delta_file, tensor_sha256)  # noqa: E402


class ChainError(ValueError):
    pass


def verify_chain(release: Path, deltas: list[Path]) -> tuple[dict[str, torch.Tensor], list[dict]]:
    """Replay delta 1..k on the release, step by step, and check everything the manifests promise. Returns the changed tensors
    (name -> current value) and one record per step."""
    cur_id = Z.release_id(release)
    state: dict[str, torch.Tensor] = {}
    sha: dict[str, str] = {}
    records = []
    for i, d in enumerate(deltas, 1):
        mpath = Path(d) / "manifest.json"
        if not mpath.is_file():
            raise ChainError(f"{d}: no manifest.json")
        m = json.loads(mpath.read_text())
        if m.get("weights_version") != i:
            raise ChainError(f"{d}: weights_version {m.get('weights_version')} but it is delta number {i} (a step is missing or out of order)")
        if m.get("prev_weights_id") != cur_id:
            raise ChainError(f"{d}: prev_weights_id {str(m.get('prev_weights_id'))[:12]} != id of the weights built so far {cur_id[:12]}")
        if Z.manifest_sha(m["tensors"]) != m.get("manifest_sha256"):
            raise ChainError(f"{d}: manifest_sha256 does not match its tensor list")
        new_id = Z.chain_id(cur_id, m["manifest_sha256"])
        if m.get("weights_id") != new_id:
            raise ChainError(f"{d}: weights_id does not equal chain_id(prev, manifest)")
        try:
            Z.replay_chain(release, [d], state)          # fail-closed base and target SHA checks inside
        except ValueError as e:
            raise ChainError(f"{d}: {e}") from e
        touched = {k for k, v in state.items() if sha.get(k) != tensor_sha256(v)}
        want = set(m["tensors"])
        if touched != want:
            raise ChainError(f"{d}: patches changed {sorted(touched ^ want)[:3]} differently from the manifest")
        for k in want:
            got = tensor_sha256(state[k])
            if got != m["tensors"][k]["sha256"]:
                raise ChainError(f"{d}: {k} rebuilt sha {got[:12]} != manifest {m['tensors'][k]['sha256'][:12]}")
            sha[k] = got
        records.append({"version": i, "delta": str(d), "tensors": len(want), "weights_id": new_id})
        cur_id = new_id
    return state, records


def write_version(out: Path, records: list[dict], release: Path):
    ver = {"weights_version": len(records), "weights_id": records[-1]["weights_id"] if records else Z.release_id(release),
           "release": str(release), "deltas": [r["delta"] for r in records]}
    (out / "ZM_VERSION.json").write_text(json.dumps(ver, indent=1))
    return ver


def cmd_cumulative(a):
    release, deltas, out = Path(a.release), [Path(x) for x in a.deltas], Path(a.out)
    state, recs = verify_chain(release, deltas)
    out.mkdir(parents=True, exist_ok=True)
    with HFShardReader(release) as rd:
        pairs = ((k, rd.get_tensor(k), v) for k, v in sorted(state.items()))
        patches, b_sha, t_sha, st = encode_sparse_delta_iter(pairs, mode="xor", block_bytes=32, frozen_prefixes=("engram.embed",))
    info = save_sparse_delta_file(patches, out / "patch_cum_0000.sdz", mode="xor", compression=a.compression, compress_level=3,
                                  base_sha256=b_sha, target_sha256=t_sha)
    ver = write_version(out, recs, release)
    print(f"cumulative delta: {len(t_sha)} tensors, {info['compressed_disk_bytes'] / 2**20:.1f} MiB -> {out}")
    print(f"weights_version={ver['weights_version']} weights_id={ver['weights_id']}")
    print("start the server with:\n"
          f"  VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_XVENDOR_BI=1 VLLM_XVENDOR_SPARSE_DELTA_DIR={out} VLLM_XVENDOR_BASE_MODEL_DIR={release} \\\n"
          f"  VLLM_XVENDOR_RELOAD_PROOF_JSON={out}/reload_proof.json  <usual command, --model {release}>")
    return 0


def cmd_checkpoint(a):
    from safetensors import safe_open
    from safetensors.torch import save_file
    release, deltas, out = Path(a.release), [Path(x) for x in a.deltas], Path(a.out)
    state, recs = verify_chain(release, deltas)
    index = json.loads((release / "model.safetensors.index.json").read_text())
    wm = index["weight_map"]
    missing = [k for k in state if k not in wm]
    if missing:
        raise ChainError(f"delta tensors not in the release index: {missing[:3]}")
    touched = sorted({wm[k] for k in state})
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(release.iterdir()):
        dst = out / p.name
        if p.name in touched or dst.exists() or dst.is_symlink():
            continue
        os.symlink(p.resolve(), dst)                   # untouched shards, tokenizer, config: links to the release
    nbytes = 0
    for shard in touched:
        tensors = {}
        with safe_open(str(release / shard), framework="pt", device="cpu") as f:
            meta = f.metadata()
            for k in f.keys():
                tensors[k] = state[k] if k in state else f.get_tensor(k)
        tmp = out / (shard + ".tmp")
        save_file(tensors, str(tmp), metadata=meta or {"format": "pt"})
        tmp.rename(out / shard)
        nbytes += (out / shard).stat().st_size
    ver = write_version(out, recs, release)
    # read back: every changed tensor must have exactly the expected bytes, every other tensor of a rewritten shard the release bytes
    bad = 0
    for shard in touched:
        with safe_open(str(out / shard), framework="pt", device="cpu") as f, safe_open(str(release / shard), framework="pt", device="cpu") as r:
            for k in f.keys():
                want = state[k] if k in state else r.get_tensor(k)
                bad += tensor_sha256(f.get_tensor(k)) != tensor_sha256(want)
    if bad:
        raise ChainError(f"read-back found {bad} tensors with wrong bytes")
    print(f"checkpoint {out}: {len(touched)} shards rewritten ({nbytes / 2**30:.2f} GiB), {len(state)} tensors replaced, rest linked")
    print(f"weights_version={ver['weights_version']} weights_id={ver['weights_id']}")
    return 0


def cmd_verify(a):
    state, recs = verify_chain(Path(a.release), [Path(x) for x in a.deltas])
    for r in recs:
        print(f"v{r['version']}: {r['tensors']} tensors ok, weights_id {r['weights_id'][:16]}")
    print("weights_id", recs[-1]["weights_id"] if recs else Z.release_id(Path(a.release)))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("verify", "cumulative", "checkpoint"):
        s = sp.add_parser(name)
        s.add_argument("--release", required=True)
        s.add_argument("--deltas", nargs="+", required=True, help="delta_v0001 delta_v0002 ... in order")
        if name != "verify":
            s.add_argument("--out", required=True)
        if name == "cumulative":
            s.add_argument("--compression", default="zstd", choices=["zstd", "zlib", "none"])
    a = ap.parse_args()
    try:
        return {"verify": cmd_verify, "cumulative": cmd_cumulative, "checkpoint": cmd_checkpoint}[a.cmd](a)
    except ChainError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
