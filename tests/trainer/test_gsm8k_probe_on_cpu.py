import json
import sys

import pytest

from verl.trainer.ppo.ray_trainer import RayPPOTrainer

FAKE = """
import json, sys
a = sys.argv[1:]
out = a[a.index("--out") + 1]
json.dump({"argv": a}, open(out, "w"))
sys.exit(int(__import__("os").environ.get("FAKE_RC", "0")))
"""


class _Replica:
    def __init__(self, addr):
        self.server_address = addr


class _Manager:
    def __init__(self, addrs):
        self._r = [_Replica(a) for a in addrs]

    def get_replicas(self):
        return self._r


def _trainer(addrs):
    t = RayPPOTrainer.__new__(RayPPOTrainer)
    t.llm_server_manager = _Manager(addrs)
    return t


class TestGsm8kProbe:
    @pytest.mark.parametrize(
        "at,when,addrs,expected",
        [
            ("init:2,4:1", "init", ["10.0.0.1:8000"], ["gsm8k-init-r0.json", "gsm8k-init-r1.json"]),
            ("init:2,4:1", "4", ["10.0.0.1:8000"], ["gsm8k-4-r0.json"]),
            ("init:2,4:1", "3", ["10.0.0.1:8000"], []),
            ("4:1", "4", ["a:1", "b:2"], ["gsm8k-4-r0-p0.json", "gsm8k-4-r0-p1.json"]),
        ],
        ids=["init-twice", "after-step-4", "unlisted-step", "two-replicas"],
    )
    def test_runs_listed_probes(self, tmp_path, monkeypatch, at, when, addrs, expected):
        fake = tmp_path / "fake.py"
        fake.write_text(FAKE)
        out = tmp_path / "out"
        monkeypatch.setenv("VERL_GSM8K_PROBE_CMD", f"{sys.executable} {fake}")
        monkeypatch.setenv("VERL_GSM8K_PROBE_AT", at)
        monkeypatch.setenv("VERL_GSM8K_PROBE_OUT", str(out))
        _trainer(addrs)._gsm8k_probe(when)
        got = sorted(p.name for p in out.glob("*.json")) if out.exists() else []
        assert got == expected
        for name in got:
            argv = json.loads((out / name).read_text())["argv"]
            assert argv[argv.index("--server") + 1] in addrs

    def test_off_without_cmd(self, tmp_path, monkeypatch):
        monkeypatch.delenv("VERL_GSM8K_PROBE_CMD", raising=False)
        monkeypatch.setenv("VERL_GSM8K_PROBE_AT", "init:1")
        monkeypatch.setenv("VERL_GSM8K_PROBE_OUT", str(tmp_path / "out"))
        _trainer(["a:1"])._gsm8k_probe("init")
        assert not (tmp_path / "out").exists()

    @pytest.mark.parametrize(
        "cmd_kind,expected_reason",
        [("exit2", "exit 2"), ("missing", "FileNotFoundError")],
        ids=["probe-exits-nonzero", "probe-cannot-run"],
    )
    def test_failing_probe_is_recorded_and_training_continues(
        self, tmp_path, monkeypatch, capsys, cmd_kind, expected_reason
    ):
        fake = tmp_path / "fake.py"
        fake.write_text(FAKE)
        cmd = f"{sys.executable} {fake}" if cmd_kind == "exit2" else str(tmp_path / "no-such-probe")
        out = tmp_path / "out"
        monkeypatch.setenv("VERL_GSM8K_PROBE_CMD", cmd)
        monkeypatch.setenv("VERL_GSM8K_PROBE_AT", "init:2")
        monkeypatch.setenv("VERL_GSM8K_PROBE_OUT", str(out))
        monkeypatch.setenv("FAKE_RC", "2")
        _trainer(["a:1"])._gsm8k_probe("init")  # no exception
        for k in range(2):  # every repeat still runs
            assert expected_reason in (out / f"gsm8k-init-r{k}.FAILED").read_text()
        assert capsys.readouterr().out.count("GSM8K_PROBE_FAILED init-r") == 2
