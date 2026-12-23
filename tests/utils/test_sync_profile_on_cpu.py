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
"""VERL_SYNC_PROFILE: off means no NVTX/profiler call; on means one capture of sync k per selected owner."""

import pytest
import torch

from verl.utils import sync_profile


@pytest.fixture
def calls(monkeypatch):
    log = []
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda name: log.append(("push", name)))
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: log.append(("pop",)))
    monkeypatch.setattr(torch.cuda.nvtx, "mark", lambda name: log.append(("mark", name)))
    monkeypatch.setattr(torch.cuda.profiler, "start", lambda: log.append(("start",)))
    monkeypatch.setattr(torch.cuda.profiler, "stop", lambda: log.append(("stop",)))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    for v in ("VERL_SYNC_PROFILE", "VERL_SYNC_PROFILE_RANKS", "VERL_SYNC_PROFILE_NSYS"):
        monkeypatch.delenv(v, raising=False)
    return log


def run_syncs(capture, n, fail_at=None):
    for sync in range(n):
        capture.begin(sync)
        with sync_profile.nvtx("phase"):
            pass
        capture.end(sync != fail_at)


class TestOff:
    def test_no_call_when_unset(self, calls):
        run_syncs(sync_profile.Capture("engine", 0), 8)
        assert calls == []
        assert sync_profile.nsight_options([0]) is None


class TestCapture:
    @pytest.mark.parametrize(
        "k,ranks,rank,starts",
        [
            ("5", "", 0, 1),
            ("5", "0,3", 3, 1),
            ("5", "0,3", 1, 0),
            ("5", "1", None, 0),
            ("9", "", 0, 0),
        ],
        ids=["all-ranks", "selected", "not-selected", "unknown-rank", "k-beyond-run"],
    )
    def test_one_capture_of_sync_k(self, calls, monkeypatch, k, ranks, rank, starts):
        monkeypatch.setenv("VERL_SYNC_PROFILE", k)
        monkeypatch.setenv("VERL_SYNC_PROFILE_RANKS", ranks)
        run_syncs(sync_profile.Capture("trainer", rank), 8)
        assert calls.count(("start",)) == starts
        assert calls.count(("stop",)) == starts
        if starts:  # the capture brackets exactly sync k's ranges
            i, j = calls.index(("start",)), calls.index(("stop",))
            assert [c for c in calls[i:j] if c[0] == "push"] == [("push", "phase")]
        assert calls.count(("push", "phase")) == calls.count(("pop",)) == 8

    def test_failed_sync_still_stops_once(self, calls, monkeypatch):
        monkeypatch.setenv("VERL_SYNC_PROFILE", "2")
        cap = sync_profile.Capture("engine", 0)
        run_syncs(cap, 6, fail_at=2)
        assert calls.count(("start",)) == calls.count(("stop",)) == 1
        assert cap.done and not cap.active

    def test_never_creates_a_cuda_context(self, calls, monkeypatch):
        monkeypatch.setenv("VERL_SYNC_PROFILE", "0")
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
        with pytest.raises(RuntimeError, match="no CUDA context"):
            sync_profile.Capture("driver", 0).begin(0)
        assert ("start",) not in calls


class TestNsightOptions:
    @pytest.mark.parametrize(
        "ranks_env,actor_ranks,expected",
        [
            ("", [4, 5, 6, 7], {"t": "cuda,nvtx"}),
            ("5", [4, 5, 6, 7], {"t": "cuda,nvtx"}),
            ("5", [0, 1, 2, 3], None),
        ],
        ids=["all", "node-holds-selected", "node-without-selected"],
    )
    def test_only_selected_actors_run_under_nsys(self, calls, monkeypatch, ranks_env, actor_ranks, expected):
        monkeypatch.setenv("VERL_SYNC_PROFILE", "5")
        monkeypatch.setenv("VERL_SYNC_PROFILE_RANKS", ranks_env)
        monkeypatch.setenv("VERL_SYNC_PROFILE_NSYS", '{"t": "cuda,nvtx"}')
        assert sync_profile.nsight_options(actor_ranks) == expected
