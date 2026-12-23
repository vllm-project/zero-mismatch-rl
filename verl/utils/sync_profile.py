# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Profiling of one weight sync with Nsight Systems; annotation only.

``VERL_SYNC_PROFILE=k`` (unset: everything here is a no-op):

- ``nvtx(name)`` brackets a sync phase with an NVTX range (host-only; no device synchronisation).
- ``Capture`` calls ``torch.cuda.profiler.start()`` / ``stop()`` once per owner process, around sync ``k``
  (0-based), for nsys ``--capture-range=cudaProfilerApi``. Only a process that already holds a CUDA context may own a
  capture: starting one never creates a context. ``VERL_SYNC_PROFILE_RANKS`` (comma list; unset: every rank) limits
  the owners.
- ``nsight_options(ranks)`` returns the Ray ``nsight`` runtime-env options (JSON in ``VERL_SYNC_PROFILE_NSYS``) for
  an actor that hosts one of the selected ranks, else ``None``.

Nothing here touches tensors, streams, buffers or the order of any operation of the sync.
"""

import contextlib
import json
import os

import torch


def target() -> int | None:
    v = os.environ.get("VERL_SYNC_PROFILE", "").strip()
    return int(v) if v else None


def selected(rank) -> bool:
    v = os.environ.get("VERL_SYNC_PROFILE_RANKS", "").strip()
    if not v:
        return True
    return rank is not None and int(rank) in {int(x) for x in v.split(",") if x.strip()}


@contextlib.contextmanager
def nvtx(name: str):
    if target() is None:
        yield
        return
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


def nsight_options(ranks) -> dict | None:
    """nsys options for a Ray actor hosting ``ranks``, if profiling is on and one of them is selected."""
    opts = os.environ.get("VERL_SYNC_PROFILE_NSYS", "").strip()
    if target() is None or not opts or not any(selected(r) for r in ranks):
        return None
    return json.loads(opts)


class Capture:
    """One cudaProfilerApi range per owner process, around sync ``k``."""

    def __init__(self, role: str, rank=None):
        self.role, self.rank = role, rank
        self.active = False
        self.done = False

    def begin(self, sync: int) -> bool:
        k = target()
        if k is None or self.done or self.active or sync != k or not selected(self.rank):
            return False
        if not torch.cuda.is_initialized():
            raise RuntimeError(
                f"VERL_SYNC_PROFILE: the {self.role} process has no CUDA context; a capture owner must already hold one"
            )
        torch.cuda.profiler.start()
        torch.cuda.nvtx.mark(f"capture_pad {self.role} sync={sync}")
        self.active = True
        print(f"VERL_SYNC_PROFILE start role={self.role} rank={self.rank} sync={sync}", flush=True)
        return True

    def end(self, ok: bool) -> None:
        if not self.active:
            return
        torch.cuda.profiler.stop()
        self.active, self.done = False, True
        print(
            f"VERL_SYNC_PROFILE stop role={self.role} rank={self.rank} ok={ok}"
            f"{'' if ok else ' (the sync failed: this trace is invalid)'}",
            flush=True,
        )
