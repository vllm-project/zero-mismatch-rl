# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse disk weight transfer engine.

The trainer publishes each version's sparse patches as one file on storage that
every inference host can read, while the engine serves. Each worker keeps its
part of the checkpoint in host memory, as its load plan writes it; in the update
it applies the new files there and copies that whole part into the model.
"""

import bisect
import contextlib
import hashlib
import json
import math
import struct
import time
import zlib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load as safetensors_load
from safetensors.torch import save

from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.weight_transfer.base import (
    ParamMeta,
    TrainerInitInfo,
    TrainerWeightTransferEngine,
    VLLMWeightSyncClient,
    WeightSource,
    WeightTransferEngine,
    WeightTransferInitInfo,
    WeightTransferUpdateInfo,
)
from vllm.distributed.weight_transfer.sparse_nccl_engine import SparseWeightPatch
from vllm.logger import init_logger
from vllm.utils.torch_utils import set_default_torch_num_threads

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.model_loader.reload.plan import Box

logger = init_logger(__name__)

__all__ = [
    "SparseDiskTrainerInitInfo",
    "SparseDiskTrainerWeightTransferEngine",
    "SparseDiskWeightTransferEngine",
    "SparseDiskWeightTransferInitInfo",
    "SparseDiskWeightTransferUpdateInfo",
    "diff_sparse_patches",
    "patch_file",
    "save_sparse_patches",
]

_FORMAT = "sparse_disk/1"
_FORMAT_V2 = "sparse_disk/2"
_COMPRESSED_MAGIC = b"SDZ1"
_CODEC_ZSTD = 1
_CODEC_ZLIB = 2
# Same-size integer views, so patches are copied/XORed bit for bit whatever the dtype.
_INT_VIEWS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
# Most patch elements mapped to the host copy at a time.
_APPLY_CHUNK = 1 << 24

try:
    import zstandard as _zstd  # type: ignore[import-not-found]
except ImportError:
    _zstd = None


def _compress_payload(
    raw: bytes, compression: str, level: int = 3
) -> bytes:
    if compression == "none":
        return raw
    if compression == "auto":
        compression = "zstd" if _zstd is not None else "zlib"
    if compression == "zstd":
        if _zstd is None:
            raise RuntimeError(
                "compression='zstd' requires the `zstandard` package."
            )
        body = _zstd.ZstdCompressor(level=level).compress(raw)
        return _COMPRESSED_MAGIC + bytes([_CODEC_ZSTD]) + body
    if compression == "zlib":
        body = zlib.compress(raw, level=min(level, 6))
        return _COMPRESSED_MAGIC + bytes([_CODEC_ZLIB]) + body
    raise ValueError(
        f"Unsupported sparse_disk compression {compression!r}; "
        "expected 'none', 'auto', 'zstd', or 'zlib'"
    )


class _InMemoryPatchReader:
    """Safetensors reader matching `safe_open`'s `.metadata()` / `.get_tensor()`
    interface for compressed patch files decompressed in memory."""

    def __init__(self, raw: bytes) -> None:
        if len(raw) < 8:
            raise ValueError("truncated safetensors payload")
        header_len = struct.unpack("<Q", raw[:8])[0]
        if 8 + header_len > len(raw):
            raise ValueError("corrupt safetensors header length")
        header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
        self._metadata: dict[str, str] = header.get("__metadata__") or {}
        self._tensors = safetensors_load(raw)

    def metadata(self) -> dict[str, str]:
        return self._metadata

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._tensors[name]


@contextlib.contextmanager
def _open_patch_file(path: Path) -> Iterator[Any]:
    """Open either a raw safetensors patch file (zero-copy `safe_open`) or a
    compressed `SDZ1` patch file (decompressed in memory)."""
    with open(path, "rb") as f:
        magic = f.read(5)
    if len(magic) == 5 and magic[:4] == _COMPRESSED_MAGIC:
        codec = magic[4]
        compressed = path.read_bytes()[5:]
        if codec == _CODEC_ZSTD:
            if _zstd is None:
                raise RuntimeError(
                    f"{path}: zstd-compressed patch requires `zstandard`."
                )
            raw = _zstd.ZstdDecompressor().decompress(compressed)
        elif codec == _CODEC_ZLIB:
            raw = zlib.decompress(compressed)
        else:
            raise ValueError(f"{path}: unknown compression codec {codec}")
        yield _InMemoryPatchReader(raw)
        return
    with safe_open(path, framework="pt") as f:
        yield f


def _tensor_sha256(t: torch.Tensor) -> str:
    flat = t.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
    return hashlib.sha256(flat.numpy().tobytes()).hexdigest()


def diff_sparse_patches(
    base_state: Mapping[str, torch.Tensor],
    new_state: Mapping[str, torch.Tensor],
    *,
    mode: Literal["replace", "xor"] = "xor",
    block_bytes: int = 32,
    frozen_prefixes: tuple[str, ...] = (),
) -> tuple[list[SparseWeightPatch], dict[str, str], dict[str, str]]:
    """Compute checkpoint-coordinate `SparseWeightPatch` entries between
    `base_state` and `new_state` in raw bit space.

    When `mode="xor"`, patch values store `old_bits ^ new_bits` (reinterpreted
    in the tensor's dtype) so low-bit-flip RL weight updates compress far more
    compactly under Zstd/zlib while remaining strictly bit-exact.

    When `block_bytes` is a multiple of a tensor's element size (e.g. `32`
    bytes for K=32 MXFP8/MXFP4 blocks), dirty elements are coalesced to
    block boundaries; tensors whose names contain any prefix in
    `frozen_prefixes` are skipped.

    Returns `(patches, base_sha256, target_sha256)`.
    """
    if mode not in ("replace", "xor"):
        raise ValueError(f"Unsupported diff mode {mode!r}; expected 'replace' or 'xor'")
    if block_bytes <= 0:
        raise ValueError(f"block_bytes must be positive, got {block_bytes}")

    patches: list[SparseWeightPatch] = []
    base_digests: dict[str, str] = {}
    target_digests: dict[str, str] = {}

    for name, new_t in new_state.items():
        if any(prefix in name for prefix in frozen_prefixes):
            continue
        if name not in base_state:
            raise KeyError(f"Tensor {name!r} missing from base_state")
        base_t = base_state[name]
        if base_t.shape != new_t.shape or base_t.dtype != new_t.dtype:
            raise ValueError(
                f"Tensor {name!r} mismatch: "
                f"base=({tuple(base_t.shape)}, {base_t.dtype}) "
                f"vs new=({tuple(new_t.shape)}, {new_t.dtype})"
            )
        elem_size = new_t.element_size()
        if elem_size not in _INT_VIEWS:
            raise ValueError(f"Unsupported element size {elem_size} for {name!r}")

        int_dt = _INT_VIEWS[elem_size]
        b_flat = base_t.detach().contiguous().view(-1).view(int_dt)
        n_flat = new_t.detach().contiguous().view(-1).view(int_dt)
        xor_flat = torch.bitwise_xor(b_flat, n_flat)
        if not bool((xor_flat != 0).any()):
            continue

        base_digests[name] = _tensor_sha256(base_t)
        target_digests[name] = _tensor_sha256(new_t)

        n_elems = int(n_flat.numel())
        elems_per_block = block_bytes // elem_size
        if (
            elems_per_block > 1
            and block_bytes % elem_size == 0
            and n_elems % elems_per_block == 0
        ):
            dirty_blocks = (xor_flat.view(-1, elems_per_block) != 0).any(dim=1)
            dirty_block_idx = torch.nonzero(dirty_blocks, as_tuple=False).squeeze(1)
            offsets = torch.arange(
                elems_per_block, device=dirty_block_idx.device, dtype=torch.int64
            )
            indices = (
                dirty_block_idx.to(torch.int64).unsqueeze(1) * elems_per_block
                + offsets.unsqueeze(0)
            ).reshape(-1)
        else:
            indices = torch.nonzero(xor_flat != 0, as_tuple=False).squeeze(1)

        index_dtype = torch.int64 if n_elems > 2**31 else torch.int32
        idx_out = indices.to(index_dtype)
        vals_int = xor_flat[indices] if mode == "xor" else n_flat[indices]
        patches.append(
            SparseWeightPatch(
                name=name,
                indices=idx_out.cpu(),
                values=vals_int.view(new_t.dtype).cpu(),
                full_shape=tuple(new_t.shape),
            )
        )
    return patches, base_digests, target_digests


def _numel(box: "Box") -> int:
    return math.prod(b - a for a, b in box)


def patch_file(patch_dir: str | Path, version: int) -> Path:
    """The file that holds `version`'s patches."""
    return Path(patch_dir) / f"patch-{version:012d}.safetensors"


def save_sparse_patches(
    patches: Iterable[SparseWeightPatch],
    patch_dir: str | Path,
    version: int,
    *,
    mode: Literal["replace", "xor"] = "replace",
    compression: Literal["none", "auto", "zstd", "zlib"] = "none",
    compress_level: int = 3,
    base_sha256: Mapping[str, str] | None = None,
    target_sha256: Mapping[str, str] | None = None,
) -> Path:
    """Write `version`'s patches, the changes from `version - 1`, to `patch_dir`.

    By default (`mode="replace"`, `compression="none"`, no digests), writes a
    `sparse_disk/1` safetensors file where patch values overwrite checkpoint
    values at strictly increasing flat indices.

    With `mode="xor"`, patch values store `old_bits ^ new_bits` and are applied
    by bitwise XOR on the worker; combined with `compression="auto"` / `"zstd"`
    / `"zlib"`, low-bit-flip RL deltas compress substantially smaller. Optional
    `base_sha256` and `target_sha256` maps enable fail-closed verification on
    workers initialized with `verify_sha256=True`.
    """
    if mode not in ("replace", "xor"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'replace' or 'xor'")
    groups: dict[torch.dtype, list[SparseWeightPatch]] = {}
    names: set[str] = set()
    for patch in patches:
        indices = patch.indices
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"indices of {patch.name} must be int32 or int64")
        if indices.ndim != 1 or indices.shape != patch.values.shape:
            raise ValueError(
                f"indices and values of {patch.name} must be 1-D and the same length"
            )
        if indices.numel() and not (
            bool((indices[1:] > indices[:-1]).all())
            and int(indices[0]) >= 0
            and int(indices[-1]) < math.prod(patch.full_shape)
        ):
            raise ValueError(
                f"indices of {patch.name} must be strictly increasing and in range"
            )
        if patch.name in names:
            raise ValueError(f"{patch.name} is patched twice")
        names.add(patch.name)
        groups.setdefault(patch.values.dtype, []).append(patch)
    tensors: dict[str, torch.Tensor] = {}
    entries = []
    for i, group in enumerate(groups.values()):
        wide = any(math.prod(p.full_shape) > 2**31 for p in group)
        index_dtype = torch.int64 if wide else torch.int32
        tensors[f"{i}.indices"] = torch.cat(
            [p.indices.detach().cpu().to(index_dtype) for p in group]
        )
        tensors[f"{i}.values"] = torch.cat([p.values.detach().cpu() for p in group])
        entries += [
            {
                "name": p.name,
                "shape": list(p.full_shape),
                "group": i,
                "count": p.indices.numel(),
            }
            for p in group
        ]
    use_v2 = mode != "replace" or bool(base_sha256) or bool(target_sha256)
    metadata: dict[str, str] = {
        "format": _FORMAT_V2 if use_v2 else _FORMAT,
        "patches": json.dumps(entries),
    }
    if use_v2:
        metadata["mode"] = mode
    if base_sha256:
        metadata["base_sha256"] = json.dumps(dict(base_sha256))
    if target_sha256:
        metadata["target_sha256"] = json.dumps(dict(target_sha256))
    data = save(tensors, metadata)
    data = _compress_payload(data, compression=compression, level=compress_level)
    # Created exclusively and written in place, as `save_file` may rename a
    # temporary file, which object-store mounts cannot do; opened outside the
    # try, so a published version is never removed. A version is applied only
    # after this returns, and a file cut short by a crash fails to open.
    path = patch_file(patch_dir, version)
    f = open(path, "xb")  # noqa: SIM115
    try:
        with f:
            f.write(data)
    except BaseException:
        with contextlib.suppress(OSError):
            path.unlink()
        raise
    return path


@dataclass
class SparseDiskWeightTransferInitInfo(WeightTransferInitInfo):
    """Worker-side init info for the sparse disk backend."""

    patch_dir: str
    """Directory the trainer publishes patch files to, at the same path on every
    inference host."""
    base_version: int = 0
    """Version of the checkpoint the inference servers started from."""
    verify_sha256: bool = False
    """Verify per-tensor `base_sha256` and `target_sha256` digests (when present
    in patch metadata) fail-closed before and after applying each file."""


@dataclass
class SparseDiskWeightTransferUpdateInfo(WeightTransferUpdateInfo):
    """Update info for the sparse disk backend."""

    version: int
    stage_only: bool = False
    """If True, read, decompress, validate, and apply patch files up to
    `version` into the worker's host copy without copying into the live model
    (safe while the engine continues serving). A subsequent call with
    `stage_only=False` commits the already-staged host copy during the pause."""


class SparseDiskWeightTransferEngine(
    WeightTransferEngine[
        SparseDiskWeightTransferInitInfo, SparseDiskWeightTransferUpdateInfo
    ]
):
    """Applies published patch files to this worker's host copy of its part of
    the checkpoint, then loads that whole part into the model.

    The first update builds the copy from the startup checkpoint, at
    `base_version`, and replays the files after it; a restarted server does the
    same. The copy holds what the load plan writes on this worker, in pinned
    memory where available.
    """

    init_info_cls = SparseDiskWeightTransferInitInfo
    update_info_cls = SparseDiskWeightTransferUpdateInfo
    supports_draft_weight_update = False

    def __init__(
        self,
        config: WeightTransferConfig,
        vllm_config: "VllmConfig",
        device: torch.device,
        model: torch.nn.Module,
    ) -> None:
        super().__init__(config, vllm_config, device, model)
        self._init_info: SparseDiskWeightTransferInitInfo | None = None
        self._copy: _HostCopy | None = None
        # The version the model holds; it outlives the copy.
        self._loaded = 0

    def init_transfer_engine(self, init_info: SparseDiskWeightTransferInitInfo) -> None:
        """Check that the model can load through a load plan from its startup
        checkpoint files."""
        from vllm.model_executor.model_loader import get_model_loader
        from vllm.model_executor.model_loader.default_loader import (
            DefaultModelLoader,
        )
        from vllm.model_executor.model_loader.reload import check_plannable

        load_format = self.vllm_config.load_config.load_format
        loader = get_model_loader(self.vllm_config.load_config)
        if type(loader) is not DefaultModelLoader or load_format in (
            "fastsafetensors",
            "instanttensor",
        ):
            raise ValueError(
                "sparse_disk builds its copy from the checkpoint files on the host "
                f"and needs the default loader, not load_format={load_format!r}"
            )
        if self._init_info is None:
            self._loaded = init_info.base_version
        elif init_info.base_version != self._init_info.base_version:
            raise ValueError(
                f"this server started from version {self._init_info.base_version}, "
                f"not {init_info.base_version}; restart it from that checkpoint"
            )
        if getattr(self.model, "secondary_weights", ()):
            raise ValueError("sparse_disk does not support secondary weight sources")
        check_plannable(self.model)
        self.shutdown()
        self._init_info = init_info

    def start_weight_update(self) -> None:
        from vllm.model_executor.model_loader.reload import start_reload

        start_reload(self.model)

    def finish_weight_update(self) -> None:
        from vllm.model_executor.model_loader.reload import finish_reload

        finish_reload(self.model, self.model_config, self.device)

    def receive_weights(self, update_info: SparseDiskWeightTransferUpdateInfo) -> None:
        """Bring the host copy to the version, then load it into the model."""
        init_info = self._init_info
        if init_info is None:
            raise RuntimeError(
                "Sparse disk weight transfer engine not initialized. "
                "Call init_transfer_engine() first."
            )
        newest = max(self._loaded, self._copy.version if self._copy else 0)
        if update_info.version < newest:
            raise RuntimeError(
                f"this server has applied version {newest}, newer than "
                f"{update_info.version}; versions only move forward"
            )
        if self._copy is None:
            if update_info.stage_only:
                raise RuntimeError(
                    "Sparse disk host copy is not built yet; run an initial "
                    "send_weights() at base_version before calling stage_weights()."
                )
            self._copy = _HostCopy(self, init_info.base_version)
        copy = self._copy
        with set_default_torch_num_threads():
            while copy.version < update_info.version:
                path = patch_file(init_info.patch_dir, copy.version + 1)
                started = time.perf_counter()
                try:
                    with _open_patch_file(path) as f:
                        mode, writes, target_sha256 = copy.map(
                            f, verify_sha256=init_info.verify_sha256
                        )
                except (ValueError, SafetensorError, zlib.error) as e:
                    raise ValueError(f"{path}: {e}") from e
                try:
                    for dtype, positions, values in writes:  # bit for bit
                        buf_view = copy.buffers[dtype].view(values.dtype)
                        if mode == "xor":
                            buf_view[positions] ^= values
                        else:
                            buf_view[positions] = values
                    if init_info.verify_sha256 and target_sha256:
                        copy.verify_digests(target_sha256, stage="target")
                except BaseException:
                    self.shutdown()  # partly written: rebuilt at the next update
                    raise
                del writes  # before the next file is mapped
                copy.version += 1
                logger.info(
                    "Applied %s (mode=%s) in %.2f s",
                    path,
                    mode,
                    time.perf_counter() - started,
                )
        if self.device.type != "cpu":
            torch.accelerator.empty_cache()  # the mapping's temporaries
        if update_info.stage_only:
            return
        copy.load(self.model)
        self._loaded = copy.version

    def shutdown(self) -> None:
        from vllm.v1.kv_offload.cpu.host_register import host_unregister

        for ptr in self._copy.registered if self._copy else ():
            host_unregister(ptr)
        self._copy = None


class _HostCopy:
    """A worker's part of the checkpoint at `version`, as its load plan writes
    it: per checkpoint dtype, one host buffer of every box this worker loads.
    A name the plan leaves to `load_weights` holds its whole tensor there."""

    def __init__(self, engine: SparseDiskWeightTransferEngine, version: int) -> None:
        from vllm.model_executor.model_loader import get_model_loader
        from vllm.model_executor.model_loader.reload import plan_loads
        from vllm.utils.platform_utils import is_pin_memory_available
        from vllm.v1.kv_offload.cpu.host_register import host_register

        started = time.perf_counter()
        self.version = version
        self.device = device = engine.device
        model, model_config = engine.model, engine.model_config
        loader = get_model_loader(engine.vllm_config.load_config)
        # what the default loader feeds the model, as at the cold start
        meta = [
            ParamMeta(n, t.dtype, tuple(t.shape))
            for n, t in loader.get_all_weights(model_config, model)
        ]
        # every one of them, to check patch files against
        self.catalog = {m.name: (m.shape, m.dtype) for m in meta}
        self.plan = plan_loads(model, meta)
        # name -> [(box, offset into its dtype's buffer)]
        self.parts: dict[str, list[tuple[Box, int]]] = {}
        sizes: dict[torch.dtype, int] = {}
        for m in meta:
            for box in self.plan.get_boxes(m.name) or ():
                offset = sizes.get(m.dtype, 0)
                self.parts.setdefault(m.name, []).append((box, offset))
                sizes[m.dtype] = offset + _numel(box)
        self.fallbacks = [m.name for m in meta if self.plan.get_dest(m.name) is None]
        self.buffers = {d: torch.empty(n, dtype=d) for d, n in sizes.items()}
        with set_default_torch_num_threads():
            for name, t in loader.get_all_weights(model_config, model):
                for box, flat in self._views(name):
                    part = t[tuple(slice(a, b) for a, b in box)]
                    flat.view(part.shape).copy_(part)
        self.pairs = [
            (dst, dict(self._views(name))[box].view(dst.shape))
            for name in self.parts
            for box, dst in self.plan.get_dest(name) or ()
        ]
        self._index_geometry()
        # last, so that a failure above leaves no registration behind
        pin = device.type != "cpu" and is_pin_memory_available()
        self.registered = [
            b.data_ptr()
            for b in self.buffers.values()
            if pin and host_register(b.data_ptr(), b.nbytes)
        ]
        logger.info(
            "Built the host copy of %d tensors (%.2f GiB, %s) in %.1f s",
            len(meta),
            sum(b.nbytes for b in self.buffers.values()) / 2**30,
            "pinned" if self.registered else "pageable",
            time.perf_counter() - started,
        )

    def _views(self, name: str) -> list[tuple["Box", torch.Tensor]]:
        parts = self.parts.get(name, ())
        flat = self.buffers[self.catalog[name][1]] if parts else None
        return [(box, flat[o : o + _numel(box)]) for box, o in parts]  # type: ignore[index]

    def _index_geometry(self) -> None:
        """Device tensors to map patch elements in bulk: per checkpoint name,
        its shape and, per slot, one of its boxes on this worker with its copy
        offset; slots past its last box are empty."""
        self.ids = {name: i for i, name in enumerate(self.catalog)}
        ndim = max([1, *(len(shape) for shape, _ in self.catalog.values())])
        slots = max([1, *map(len, self.parts.values())])
        shapes, boxes, bases = [], [], []
        for name, (shape, _) in self.catalog.items():
            parts = [
                ([(0, 1)] * (ndim - len(box)) + list(box), offset)
                for box, offset in self.parts.get(name, ())
            ]
            parts += [([(0, 0)] * ndim, 0)] * (slots - len(parts))
            shapes.append([1] * (ndim - len(shape)) + list(shape))
            boxes.append([box for box, _ in parts])
            bases.append([offset for _, offset in parts])
        box = torch.tensor(boxes, dtype=torch.long, device=self.device)
        self.geometry = (
            torch.tensor(shapes, dtype=torch.long, device=self.device).T,
            box[..., 0].permute(1, 2, 0),
            box[..., 1].permute(1, 2, 0),
            torch.tensor(bases, dtype=torch.long, device=self.device).T,
        )

    def verify_digests(
        self, expected: Mapping[str, str], *, stage: str
    ) -> None:
        """Fail-closed SHA-256 check on every tensor this worker holds whole."""
        for name, expected_sha in expected.items():
            if name not in self.catalog:
                continue
            parts = self._views(name)
            if len(parts) != 1:
                continue
            box, flat = parts[0]
            shape, _ = self.catalog[name]
            if _numel(box) != math.prod(shape):
                continue
            actual_sha = _tensor_sha256(flat)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Fail-closed {stage} SHA256 mismatch on {name!r}: "
                    f"got={actual_sha[:16]} expected={expected_sha[:16]}"
                )

    def map(
        self, f: Any, *, verify_sha256: bool = False
    ) -> tuple[
        str,
        list[tuple[torch.dtype, torch.Tensor, torch.Tensor]],
        dict[str, str],
    ]:
        """Check every patch of the open file `f` against the checkpoint and
        find where its values land in this copy, without touching it:
        `(mode, [(buffer dtype, positions, values as same-size integers)],
        target_sha256)`."""
        metadata = f.metadata() or {}
        fmt = metadata.get("format")
        if fmt not in (_FORMAT, _FORMAT_V2):
            raise ValueError(f"not a {_FORMAT} or {_FORMAT_V2} patch file")
        mode = metadata.get("mode", "replace")
        if mode not in ("replace", "xor"):
            raise ValueError(f"unsupported patch mode {mode!r}")
        base_sha256: dict[str, str] = (
            json.loads(metadata["base_sha256"]) if "base_sha256" in metadata else {}
        )
        target_sha256: dict[str, str] = (
            json.loads(metadata["target_sha256"])
            if "target_sha256" in metadata
            else {}
        )
        if verify_sha256 and base_sha256:
            self.verify_digests(base_sha256, stage="base")
        entries = json.loads(metadata["patches"])
        if len({e["name"] for e in entries}) != len(entries):
            raise ValueError("a tensor is patched twice")
        writes = []
        for i in sorted({e["group"] for e in entries}):
            group = [e for e in entries if e["group"] == i]
            indices = f.get_tensor(f"{i}.indices")
            values = f.get_tensor(f"{i}.values")
            for e in group:
                if e["name"] not in self.catalog:
                    raise ValueError(f"{e['name']} is not in the checkpoint")
                if (tuple(e["shape"]), values.dtype) != self.catalog[e["name"]]:
                    raise ValueError(
                        f"{e['name']} is {e['shape']} {values.dtype}, "
                        f"the checkpoint {self.catalog[e['name']]}"
                    )
            counts = torch.tensor([e["count"] for e in group])
            if (
                counts.dtype != torch.int64
                or indices.dtype not in (torch.int32, torch.int64)
                or (counts < 0).any()
                or not indices.shape == values.shape == (int(counts.sum()),)
            ):
                raise ValueError(f"bad group {i}")
            names = [e["name"] for e in group]
            values = values.view(_INT_VIEWS[values.element_size()])
            for positions, src in self._map_bulk(names, counts, indices, values):
                writes.append((self.catalog[names[0]][1], positions, src))
        return mode, writes, target_sha256

    def _map_bulk(
        self,
        names: list[str],
        counts: torch.Tensor,
        indices: torch.Tensor,
        values: torch.Tensor,
    ) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
        """Check and map every element, a chunk at a time on the worker's
        device, and yield the copy offset and value of each one in a box."""
        ids = torch.tensor([self.ids[n] for n in names], device=self.device)
        size, start, stop, base = (t[..., ids] for t in self.geometry)
        numel = size.prod(0)
        slots = [len(self.parts.get(n, ())) for n in names]
        boxes = torch.tensor(slots, device=self.device)
        ends = counts.cumsum(0)
        ends_list = ends.tolist()
        chunk = _chunk_elements(self.device)
        for lo in range(0, indices.numel(), chunk):
            hi = min(lo + chunk, indices.numel())
            first = max(lo - 1, 0)  # with the last element before, for the order
            a = bisect.bisect_right(ends_list, first)
            b = bisect.bisect_left(ends_list, hi) + 1
            span = ends[a:b].clamp(max=hi) - (ends[a:b] - counts[a:b]).clamp(min=first)
            k = torch.repeat_interleave(
                torch.arange(a, b, device=self.device),
                span.to(self.device),
                output_size=hi - first,
            )
            index = indices[first:hi].to(self.device).long()
            falling = (k[1:] == k[:-1]) & (index[1:] <= index[:-1])
            bad = torch.cat([k[1:][falling], k[(index < 0) | (index >= numel[k])]])
            if bad.numel():
                raise ValueError(f"bad indices for {names[int(bad.min())]}")
            k, index = k[lo - first :], index[lo - first :]
            src = values[lo:hi].to(self.device)
            for s in range(max(slots)):
                if s:  # only the names with a box in this slot
                    more = (boxes[k] > s).nonzero().view(-1)
                    k, index, src = k[more], index[more], src[more]
                rest = index
                selected = torch.ones_like(index, dtype=torch.bool)
                position = base[s, k]
                stride = torch.ones_like(index)
                for d in reversed(range(size.shape[0])):
                    extent = size[d, k]
                    coord = rest % extent
                    rest = rest // extent
                    a_d, b_d = start[s, d, k], stop[s, d, k]
                    selected &= (coord >= a_d) & (coord < b_d)
                    position += (coord - a_d) * stride
                    stride *= b_d - a_d
                chosen = selected.nonzero().view(-1)
                yield position[chosen].cpu(), src[chosen].cpu()

    def load(self, model: torch.nn.Module) -> None:
        """Copy the whole part into the model and report it loaded."""
        from vllm.model_executor.model_loader.reload.direct import mark_loaded

        for dst, src in self.pairs:
            dst.copy_(src, non_blocking=src.dtype == dst.dtype)
        for name in self.parts:
            for w in self.plan.entries[name].writes or ():
                mark_loaded(model, f"{w.module}.{w.tensor}" if w.module else w.tensor)
        if self.fallbacks:
            model.load_weights(
                [
                    (n, self._views(n)[0][1].view(self.catalog[n][0]).clone())
                    for n in self.fallbacks
                ]
            )


def _chunk_elements(device: torch.device) -> int:
    """Patch elements to map at once: about 200 bytes each of free device
    memory, within bounds."""
    from vllm.platforms import current_platform

    if device.type == "cpu":
        return _APPLY_CHUNK
    free = current_platform.free_device_memory(device)
    free += torch.accelerator.memory_reserved(device)
    free -= torch.accelerator.memory_allocated(device)
    return max(1 << 20, min(_APPLY_CHUNK, free // 200))


@dataclass
class SparseDiskTrainerInitInfo(TrainerInitInfo):
    """Trainer-side init info for the sparse disk backend; the sender ships the
    worker-side fields at the handshake."""

    backend: ClassVar[str] = "sparse_disk"

    patch_dir: str
    """Directory to publish patch files to; every inference host must read it at
    the same path."""
    base_version: int = 0
    """Version of the checkpoint the inference servers started from; the first
    `publish` writes the next one."""
    mode: Literal["replace", "xor"] = "replace"
    """Patch encoding: `'replace'` overwrites values directly (`sparse_disk/1`),
    `'xor'` writes bitwise-XOR deltas (`sparse_disk/2`) for higher compression."""
    compression: Literal["none", "auto", "zstd", "zlib"] = "none"
    """Payload compression for published patch files."""
    compress_level: int = 3
    """Compression level passed to Zstd/zlib when `compression != 'none'`."""
    verify_sha256: bool = False
    """Propagated to workers: verify base/target SHA-256 fail-closed."""


class SparseDiskTrainerWeightTransferEngine(
    TrainerWeightTransferEngine[SparseDiskTrainerInitInfo]
):
    """Trainer-side sparse disk weight transfer engine.

    `publish(patches)` or `publish_diff(base_state, new_state)` writes the next
    version while the engine serves; optional `stage_weights()` pre-applies it
    to the workers' host copies while serving continues; `send_weights()`,
    called in the pause, loads it into the inference models.
    """

    init_info_cls = SparseDiskTrainerInitInfo

    def __init__(
        self,
        *,
        client: VLLMWeightSyncClient,
        patch_dir: str,
        version: int,
        mode: Literal["replace", "xor"] = "replace",
        compression: Literal["none", "auto", "zstd", "zlib"] = "none",
        compress_level: int = 3,
        verify_sha256: bool = False,
        source: WeightSource | None = None,
        is_sender: bool = True,
    ) -> None:
        if source is not None:
            raise ValueError(
                "Sparse disk weight transfer takes no WeightSource; pass each "
                "round's patches to publish(patches) instead."
            )
        super().__init__(client=client, source=source, is_sender=is_sender)
        self.patch_dir = patch_dir
        self.mode: Literal["replace", "xor"] = mode
        self.compression: Literal["none", "auto", "zstd", "zlib"] = compression
        self.compress_level = compress_level
        self.verify_sha256 = verify_sha256
        # The last version published.
        self.version = version

    @classmethod
    def trainer_init(
        cls,
        init_info: SparseDiskTrainerInitInfo,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource | None = None,
    ) -> Self:
        engine = cls(
            client=client,
            patch_dir=init_info.patch_dir,
            version=init_info.base_version,
            mode=init_info.mode,
            compression=init_info.compression,
            compress_level=init_info.compress_level,
            verify_sha256=init_info.verify_sha256,
            source=source,
            is_sender=init_info.is_sender,
        )
        if engine.is_sender:
            payload: dict[str, Any] = {
                "patch_dir": engine.patch_dir,
                "base_version": engine.version,
            }
            if engine.verify_sha256:
                payload["verify_sha256"] = True
            client.init_weight_transfer_engine(payload)
        return engine

    def publish(
        self,
        patches: Iterable[SparseWeightPatch],
        *,
        base_sha256: Mapping[str, str] | None = None,
        target_sha256: Mapping[str, str] | None = None,
    ) -> None:
        """Write the next version's patches."""
        if self.is_sender:
            save_sparse_patches(
                patches,
                self.patch_dir,
                self.version + 1,
                mode=self.mode,
                compression=self.compression,
                compress_level=self.compress_level,
                base_sha256=base_sha256,
                target_sha256=target_sha256,
            )
            self.version += 1

    def publish_diff(
        self,
        base_state: Mapping[str, torch.Tensor],
        new_state: Mapping[str, torch.Tensor],
        *,
        block_bytes: int = 32,
        frozen_prefixes: tuple[str, ...] = (),
    ) -> Path | None:
        """Diff `new_state` against `base_state` in raw bit space and publish
        the next version with optional XOR encoding, compression, and SHA-256
        digests."""
        if not self.is_sender:
            return None
        patches, base_digests, target_digests = diff_sparse_patches(
            base_state,
            new_state,
            mode=self.mode,
            block_bytes=block_bytes,
            frozen_prefixes=frozen_prefixes,
        )
        path = save_sparse_patches(
            patches,
            self.patch_dir,
            self.version + 1,
            mode=self.mode,
            compression=self.compression,
            compress_level=self.compress_level,
            base_sha256=base_digests if self.verify_sha256 else None,
            target_sha256=target_digests if self.verify_sha256 else None,
        )
        self.version += 1
        return path

    def stage_weights(self) -> None:
        """Stage the last published version into each worker's host copy while
        the engine continues serving (Stage 1 of two-stage decoupled updates)."""
        if not self.is_sender:
            return
        self.client.update_weights({"version": self.version, "stage_only": True})

    def send_weights(self) -> None:
        """Update the inference side to the last published version."""
        if not self.is_sender:
            return
        self.client.start_weight_update()
        self.client.update_weights({"version": self.version})
        self.client.finish_weight_update()
