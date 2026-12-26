# SPDX-License-Identifier: Apache-2.0
"""Self-contained vllm#373 `sparse_disk/2` bitwise-XOR compressed delta codec.

Wire-compatible with `vllm/distributed/weight_transfer/sparse_disk_engine.py`
(`aoshen02/vllm#373` @ `64ec1d88`):
  - Format: `sparse_disk/2` safetensors payload wrapped in `SDZ1` + codec byte
    (1 = zstd, 2 = zlib) with streaming bounded-RAM compression/decompression.
  - Auto zero-index dense XOR fallback (`dense: True`) whenever indexed sparse
    `(indices, values)` would be at least as large as a dense tensor
    (`dirty_elems * (index_bytes + elem_size) >= n_elems * elem_size`).
  - `frozen_prefixes` (default `("engram",)`) skips immutable tables.
  - Host-shared POSIX `flock` decompression cache (`VLLM_SPARSE_DISK_CACHE_DIR`)
    so 8 co-located DP/EP workers decompress each shard once and mmap concurrently.
  - Fail-closed `base_sha256` and `target_sha256` verification before and after
    bitwise XOR reconstruction (raises `ValueError` on missing or mismatched SHA).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import tempfile
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors import safe_open
from safetensors.torch import save as st_save

FORMAT_V1 = "sparse_disk/1"
FORMAT_V2 = "sparse_disk/2"
COMPRESSED_MAGIC = b"SDZ1"
CODEC_ZSTD = 1
CODEC_ZLIB = 2
_INT_VIEWS: dict[int, torch.dtype] = {
    1: torch.int8,
    2: torch.int16,
    4: torch.int32,
    8: torch.int64,
}
_STREAM_CHUNK = 8 << 20
_EXPERT_ID_RE = re.compile(r"\.experts\.(\d+)\.")

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None  # type: ignore[assignment]

try:
    import zstandard as _zstd  # type: ignore[import-not-found]
except ImportError:
    _zstd = None


def has_zstd() -> bool:
    return _zstd is not None


def tensor_sha256(t: torch.Tensor) -> str:
    """Exact raw-bytes SHA-256 of any PyTorch tensor (BF16/FP8/MXFP4/FP32/u8)."""
    flat = t.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
    return hashlib.sha256(flat.numpy().tobytes()).hexdigest()


def is_frozen_tensor(name: str, frozen_prefixes: tuple[str, ...]) -> bool:
    return bool(frozen_prefixes) and any(p in name for p in frozen_prefixes)


def extract_expert_id(name: str) -> int | None:
    m = _EXPERT_ID_RE.search(name)
    return int(m.group(1)) if m else None


@dataclass
class SparseDeltaEntry:
    name: str
    indices: torch.Tensor
    values: torch.Tensor
    full_shape: tuple[int, ...]


class HFShardReader:
    """Bounded-memory random tensor reader over a HuggingFace safetensors directory."""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            self.weight_map: dict[str, str] = dict(data["weight_map"])
        else:
            single = self.model_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(
                    f"Neither model.safetensors.index.json nor model.safetensors in {self.model_dir}"
                )
            with safe_open(str(single), framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._cur_file: str | None = None
        self._cur_handle: Any | None = None

    def has_tensor(self, name: str) -> bool:
        return name in self.weight_map

    def get_tensor(self, name: str) -> torch.Tensor:
        shard = self.weight_map.get(name)
        if shard is None:
            raise KeyError(f"Base checkpoint tensor {name!r} not found in {self.model_dir}")
        if self._cur_file != shard:
            self.close()
            self._cur_file = shard
            self._cur_handle = safe_open(
                str(self.model_dir / shard), framework="pt", device="cpu"
            )
        return self._cur_handle.get_tensor(name)

    def close(self) -> None:
        self._cur_handle = None
        self._cur_file = None

    def __enter__(self) -> HFShardReader:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _write_payload(dst: Any, raw: bytes, compression: str, level: int = 3) -> str:
    if compression == "none":
        dst.write(raw)
        return "none"
    if compression == "auto":
        compression = "zstd" if _zstd is not None else "zlib"
    if compression == "zstd":
        if _zstd is None:
            raise RuntimeError("compression='zstd' requires `zstandard`.")
        dst.write(COMPRESSED_MAGIC + bytes([CODEC_ZSTD]))
        cctx = _zstd.ZstdCompressor(level=level)
        view = memoryview(raw)
        with cctx.stream_writer(dst, closefd=False) as writer:
            for off in range(0, len(view), _STREAM_CHUNK):
                writer.write(view[off : off + _STREAM_CHUNK])
        return "zstd"
    if compression == "zlib":
        dst.write(COMPRESSED_MAGIC + bytes([CODEC_ZLIB]))
        comp = zlib.compressobj(level=min(level, 6))
        view = memoryview(raw)
        for off in range(0, len(view), _STREAM_CHUNK):
            chunk = comp.compress(view[off : off + _STREAM_CHUNK])
            if chunk:
                dst.write(chunk)
        tail = comp.flush()
        if tail:
            dst.write(tail)
        return "zlib"
    raise ValueError(f"Unsupported compression {compression!r}")


def _stream_decompress_to_file(src_path: Path, codec: int, dst_path: Path) -> None:
    with open(src_path, "rb") as src_f, open(dst_path, "wb") as dst_f:
        src_f.seek(5)
        if codec == CODEC_ZSTD:
            if _zstd is None:
                raise RuntimeError(f"{src_path}: zstd payload requires `zstandard`.")
            _zstd.ZstdDecompressor().copy_stream(
                src_f, dst_f, read_size=_STREAM_CHUNK, write_size=_STREAM_CHUNK
            )
        elif codec == CODEC_ZLIB:
            decomp = zlib.decompressobj()
            while chunk := src_f.read(_STREAM_CHUNK):
                out = decomp.decompress(chunk)
                if out:
                    dst_f.write(out)
            tail = decomp.flush()
            if tail:
                dst_f.write(tail)
            if not decomp.eof:
                raise zlib.error("truncated zlib stream")
        else:
            raise ValueError(f"{src_path}: unknown codec {codec}")


def _patch_cache_key(path: Path) -> tuple[str, str]:
    resolved = path.resolve()
    st = resolved.stat()
    h = hashlib.sha256()
    h.update(f"{resolved}|{st.st_ino}|{st.st_size}|{st.st_mtime_ns}|".encode())
    with open(resolved, "rb") as f:
        h.update(f.read(4096))
        if st.st_size > 4096:
            f.seek(max(0, st.st_size - 4096))
            h.update(f.read(4096))
    dir_hash = hashlib.sha256(str(resolved.parent).encode()).hexdigest()[:16]
    return dir_hash, f"{dir_hash}_{h.hexdigest()[:24]}"


@contextlib.contextmanager
def open_sparse_delta_file(path: str | Path) -> Iterator[Any]:
    """Open raw safetensors or `SDZ1` compressed patch file with host-shared cache."""
    p = Path(path)
    with open(p, "rb") as f:
        magic = f.read(5)
    if len(magic) == 5 and magic[:4] == COMPRESSED_MAGIC:
        codec = magic[4]
        if _fcntl is not None:
            uid = os.getuid() if hasattr(os, "getuid") else 0
            base_dir = os.environ.get("VLLM_SPARSE_DISK_CACHE_DIR") or tempfile.gettempdir()
            cache_root = Path(base_dir) / f"vllm_sparse_disk_{uid}"
            cache_root.mkdir(parents=True, exist_ok=True)
            dir_hash, key = _patch_cache_key(p)
            cached = cache_root / f"{key}.safetensors"
            lock_path = cache_root / f"{key}.lock"
            with open(lock_path, "a+b") as lock_f:
                _fcntl.flock(lock_f.fileno(), _fcntl.LOCK_EX)
                try:
                    if not cached.exists():
                        tmp = cache_root / f"{key}.{os.getpid()}.tmp"
                        try:
                            _stream_decompress_to_file(p, codec, tmp)
                            os.replace(tmp, cached)
                        except BaseException:
                            with contextlib.suppress(OSError):
                                tmp.unlink()
                            raise
                    _fcntl.flock(lock_f.fileno(), _fcntl.LOCK_SH)
                    with safe_open(str(cached), framework="pt", device="cpu") as sf:
                        yield sf
                finally:
                    _fcntl.flock(lock_f.fileno(), _fcntl.LOCK_UN)
            return
        with tempfile.TemporaryDirectory(prefix="vllm_sdz1_") as tmpdir:
            dst = Path(tmpdir) / "patch.safetensors"
            _stream_decompress_to_file(p, codec, dst)
            with safe_open(str(dst), framework="pt", device="cpu") as sf:
                yield sf
        return
    with safe_open(str(p), framework="pt", device="cpu") as sf:
        yield sf


def encode_sparse_delta_iter(
    pairs: Iterable[tuple[str, torch.Tensor, torch.Tensor]],
    *,
    mode: Literal["replace", "xor"] = "xor",
    block_bytes: int = 32,
    frozen_prefixes: tuple[str, ...] = ("engram.embed",),
    dense_fallback: bool = True,
) -> tuple[list[SparseDeltaEntry], dict[str, str], dict[str, str], dict[str, int]]:
    """Stream `(name, base_tensor, new_tensor)` pairs into `sparse_disk/2` entries."""
    if mode not in ("replace", "xor"):
        raise ValueError(f"Unsupported mode {mode!r}")
    patches: list[SparseDeltaEntry] = []
    base_digests: dict[str, str] = {}
    target_digests: dict[str, str] = {}
    seen: set[str] = set()
    stats = {
        "total_seen": 0,
        "skipped_frozen": 0,
        "skipped_unchanged": 0,
        "dense_xor_count": 0,
        "sparse_xor_count": 0,
        "raw_target_bytes": 0,
    }

    for name, base_t, new_t in pairs:
        stats["total_seen"] += 1
        if is_frozen_tensor(name, frozen_prefixes):
            stats["skipped_frozen"] += 1
            continue
        if name in seen:
            raise ValueError(f"Duplicate tensor {name!r} in delta pairs")
        seen.add(name)
        if base_t.shape != new_t.shape or base_t.dtype != new_t.dtype:
            raise ValueError(
                f"Tensor {name!r} mismatch: base=({tuple(base_t.shape)}, {base_t.dtype}) "
                f"vs new=({tuple(new_t.shape)}, {new_t.dtype})"
            )
        elem_size = new_t.element_size()
        if elem_size not in _INT_VIEWS:
            raise ValueError(f"Unsupported element size {elem_size} for {name!r}")
        int_dt = _INT_VIEWS[elem_size]
        b_flat = base_t.detach().contiguous().reshape(-1).view(int_dt)
        n_flat = new_t.detach().contiguous().reshape(-1).view(int_dt)
        xor_flat = torch.bitwise_xor(b_flat, n_flat)
        if not bool((xor_flat != 0).any()):
            stats["skipped_unchanged"] += 1
            continue

        stats["raw_target_bytes"] += int(n_flat.numel()) * elem_size
        base_digests[name] = tensor_sha256(base_t)
        target_digests[name] = tensor_sha256(new_t)

        n_elems = int(n_flat.numel())
        index_dtype = torch.int64 if n_elems >= 2**31 else torch.int32
        index_bytes = 8 if index_dtype == torch.int64 else 4
        elems_per_block = block_bytes // elem_size
        use_blocks = (
            elems_per_block > 1
            and block_bytes % elem_size == 0
            and n_elems % elems_per_block == 0
        )
        if use_blocks:
            dirty_blocks = (xor_flat.view(-1, elems_per_block) != 0).any(dim=1)
            dirty_elems = int(dirty_blocks.sum().item()) * elems_per_block
        else:
            dirty_mask = xor_flat != 0
            dirty_elems = int(dirty_mask.sum().item())

        if (
            dense_fallback
            and n_elems > 0
            and dirty_elems * (index_bytes + elem_size) >= n_elems * elem_size
        ):
            dense_vals = xor_flat if mode == "xor" else n_flat
            patches.append(
                SparseDeltaEntry(
                    name=name,
                    indices=torch.empty(0, dtype=index_dtype),
                    values=dense_vals.view(new_t.dtype).reshape(new_t.shape).cpu(),
                    full_shape=tuple(new_t.shape),
                )
            )
            stats["dense_xor_count"] += 1
            continue

        if use_blocks:
            dirty_block_idx = torch.nonzero(dirty_blocks, as_tuple=False).squeeze(1)
            offsets = torch.arange(
                elems_per_block, device=dirty_block_idx.device, dtype=torch.int64
            )
            indices = (
                dirty_block_idx.to(torch.int64).unsqueeze(1) * elems_per_block
                + offsets.unsqueeze(0)
            ).reshape(-1)
        else:
            indices = torch.nonzero(dirty_mask, as_tuple=False).squeeze(1)

        idx_out = indices.to(index_dtype)
        vals_int = xor_flat[indices] if mode == "xor" else n_flat[indices]
        patches.append(
            SparseDeltaEntry(
                name=name,
                indices=idx_out.cpu(),
                values=vals_int.view(new_t.dtype).cpu(),
                full_shape=tuple(new_t.shape),
            )
        )
        stats["sparse_xor_count"] += 1

    return patches, base_digests, target_digests, stats


def save_sparse_delta_file(
    patches: Iterable[SparseDeltaEntry],
    out_path: str | Path,
    *,
    mode: Literal["replace", "xor"] = "xor",
    compression: Literal["none", "auto", "zstd", "zlib"] = "auto",
    compress_level: int = 3,
    base_sha256: Mapping[str, str] | None = None,
    target_sha256: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Write a single `sparse_disk/2` (`SDZ1`) patch shard to `out_path`."""
    groups: dict[torch.dtype, list[SparseDeltaEntry]] = {}
    dense_patches: list[SparseDeltaEntry] = []
    names: set[str] = set()
    for p in patches:
        if p.name in names:
            raise ValueError(f"Duplicate patch entry {p.name!r}")
        names.add(p.name)
        full_numel = math.prod(p.full_shape)
        if p.indices.ndim == 1 and p.indices.numel() == 0 and p.values.numel() == full_numel:
            dense_patches.append(p)
        else:
            groups.setdefault(p.values.dtype, []).append(p)

    tensors: dict[str, torch.Tensor] = {}
    entries: list[dict[str, Any]] = []
    for i, group in enumerate(groups.values()):
        wide = any(math.prod(p.full_shape) >= 2**31 for p in group)
        index_dtype = torch.int64 if wide else torch.int32
        tensors[f"{i}.indices"] = torch.cat(
            [p.indices.detach().cpu().to(index_dtype) for p in group]
        )
        tensors[f"{i}.values"] = torch.cat([p.values.detach().cpu() for p in group])
        entries.extend(
            {
                "name": p.name,
                "shape": list(p.full_shape),
                "group": i,
                "count": int(p.indices.numel()),
            }
            for p in group
        )
    for j, p in enumerate(dense_patches):
        key = f"d.{j}"
        tensors[key] = p.values.detach().cpu().contiguous().reshape(p.full_shape)
        entries.append(
            {
                "name": p.name,
                "shape": list(p.full_shape),
                "dense": True,
                "key": key,
            }
        )

    metadata: dict[str, str] = {
        "format": FORMAT_V2,
        "mode": mode,
        "patches": json.dumps(entries),
    }
    if base_sha256:
        metadata["base_sha256"] = json.dumps(dict(base_sha256))
    if target_sha256:
        metadata["target_sha256"] = json.dumps(dict(target_sha256))

    raw = st_save(tensors, metadata)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + f".{os.getpid()}.tmp")
    try:
        with open(tmp_p, "wb") as dst:
            codec_used = _write_payload(dst, raw, compression=compression, level=compress_level)
        os.replace(tmp_p, out_p)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_p.unlink()
        raise

    return {
        "path": str(out_p),
        "format": FORMAT_V2,
        "mode": mode,
        "codec": codec_used,
        "num_entries": len(entries),
        "num_dense": len(dense_patches),
        "num_sparse": len(entries) - len(dense_patches),
        "uncompressed_safetensors_bytes": len(raw),
        "compressed_disk_bytes": out_p.stat().st_size,
    }


def apply_patch_entry(
    name: str,
    base_t: torch.Tensor,
    entry: Mapping[str, Any],
    sf: Any,
    group_offset: int,
    *,
    mode: str,
    expected_base_sha: str | None,
    expected_target_sha: str | None,
    verify_sha256: bool = True,
) -> torch.Tensor:
    """Reconstruct exact Step-1 tensor from base checkpoint tensor + `sparse_disk/2` entry."""
    if verify_sha256:
        if not expected_base_sha or not expected_target_sha:
            raise ValueError(
                f"[sparse_disk/2] Fail-closed: tensor {name!r} missing base_sha256 or target_sha256"
            )
        got_base = tensor_sha256(base_t)
        if got_base != expected_base_sha:
            raise ValueError(
                f"[sparse_disk/2] Base SHA-256 mismatch for {name!r}: "
                f"expected={expected_base_sha} got={got_base}"
            )

    exp_shape = tuple(entry["shape"])
    if tuple(base_t.shape) != exp_shape:
        raise ValueError(
            f"[sparse_disk/2] Shape mismatch for {name!r}: base={tuple(base_t.shape)} patch={exp_shape}"
        )

    elem_size = base_t.element_size()
    int_dt = _INT_VIEWS[elem_size]
    out_t = base_t.detach().contiguous().clone()

    if entry.get("dense", False):
        delta_t = sf.get_tensor(entry["key"]).contiguous()
        if delta_t.dtype != out_t.dtype or tuple(delta_t.shape) != exp_shape:
            raise ValueError(
                f"[sparse_disk/2] Dense patch mismatch for {name!r}: "
                f"delta=({tuple(delta_t.shape)}, {delta_t.dtype}) vs base=({exp_shape}, {out_t.dtype})"
            )
        if mode == "xor":
            out_t.view(-1).view(int_dt).bitwise_xor_(delta_t.view(-1).view(int_dt))
        else:
            out_t.copy_(delta_t)
    else:
        g = int(entry["group"])
        cnt = int(entry["count"])
        idx_slice = sf.get_slice(f"{g}.indices")[group_offset : group_offset + cnt].to(torch.int64)
        val_slice = sf.get_slice(f"{g}.values")[group_offset : group_offset + cnt].contiguous()
        out_flat = out_t.view(-1).view(int_dt)
        val_int = val_slice.view(-1).view(int_dt)
        if mode == "xor":
            out_flat[idx_slice] = torch.bitwise_xor(out_flat[idx_slice], val_int)
        else:
            out_flat[idx_slice] = val_int

    if verify_sha256:
        got_target = tensor_sha256(out_t)
        if got_target != expected_target_sha:
            raise ValueError(
                f"[sparse_disk/2] Target SHA-256 mismatch for {name!r}: "
                f"expected={expected_target_sha} got={got_target}"
            )
    return out_t


def list_sparse_delta_files(delta_dir: str | Path) -> list[Path]:
    d = Path(delta_dir)
    files = sorted(d.glob("patch_*.sdz"))
    if not files:
        files = sorted(d.glob("patch-*.safetensors"))
    return files


def iter_reconstructed_sparse_delta_dir(
    delta_dir: str | Path,
    base_model_dir: str | Path,
    *,
    verify_sha256: bool = True,
    key_filter: Callable[[str], bool] | None = None,
    stats_out: dict[str, Any] | None = None,
) -> Iterator[tuple[str, torch.Tensor, str]]:
    """Stream `(name, reconstructed_tensor, target_sha256)` from a directory of `sparse_disk/2` shards.

    Each shard is decoded on demand via `open_sparse_delta_file` (host-shared cache),
    verified against `base_sha256` and `target_sha256` fail-closed, and yielded.
    """
    files = list_sparse_delta_files(delta_dir)
    if not files:
        raise FileNotFoundError(f"No sparse_disk/2 patch files found in {delta_dir}")

    st: dict[str, Any] = {
        "num_files": len(files),
        "entries_total": 0,
        "entries_filtered_out": 0,
        "entries_reconstructed": 0,
        "dense_entries": 0,
        "sparse_entries": 0,
        "base_sha_verified": 0,
        "target_sha_verified": 0,
        "compressed_disk_bytes": sum(fp.stat().st_size for fp in files),
    }

    with HFShardReader(base_model_dir) as base_reader:
        for fp in files:
            with open_sparse_delta_file(fp) as sf:
                meta = sf.metadata() or {}
                fmt = meta.get("format", "")
                if fmt not in (FORMAT_V1, FORMAT_V2):
                    raise ValueError(f"{fp}: unsupported sparse_disk format {fmt!r}")
                mode = meta.get("mode", "replace")
                if mode not in ("replace", "xor"):
                    raise ValueError(f"{fp}: unsupported mode {mode!r}")
                entries = json.loads(meta.get("patches", "[]"))
                base_shas = json.loads(meta.get("base_sha256", "{}"))
                target_shas = json.loads(meta.get("target_sha256", "{}"))

                group_offsets: dict[int, int] = {}
                for entry in entries:
                    st["entries_total"] += 1
                    name = entry["name"]
                    is_dense = bool(entry.get("dense", False))
                    g_off = 0
                    if not is_dense:
                        g = int(entry["group"])
                        g_off = group_offsets.get(g, 0)
                        group_offsets[g] = g_off + int(entry["count"])

                    if key_filter is not None and not key_filter(name):
                        st["entries_filtered_out"] += 1
                        continue

                    base_t = base_reader.get_tensor(name)
                    exp_b = base_shas.get(name)
                    exp_t = target_shas.get(name)
                    recon_t = apply_patch_entry(
                        name,
                        base_t,
                        entry,
                        sf,
                        g_off,
                        mode=mode,
                        expected_base_sha=exp_b,
                        expected_target_sha=exp_t,
                        verify_sha256=verify_sha256,
                    )
                    st["entries_reconstructed"] += 1
                    if is_dense:
                        st["dense_entries"] += 1
                    else:
                        st["sparse_entries"] += 1
                    if verify_sha256:
                        st["base_sha_verified"] += 1
                        st["target_sha_verified"] += 1
                    yield name, recon_t, (exp_t or tensor_sha256(recon_t))

    if stats_out is not None:
        stats_out.update(st)
