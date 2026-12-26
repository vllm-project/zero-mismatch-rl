# SPDX-License-Identifier: Apache-2.0
import os, subprocess, sys, textwrap
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "rope" / "ROPE_SHA256.json").exists(), reason="tables not generated")


def run(tmp_path, env_extra, expect_ok):
    ov = tmp_path / "ov"; (ov / "xvendor_dsv41").mkdir(parents=True)
    (ov / "xvendor_dsv41" / "__init__.py").write_text("")
    (ov / "xvendor_dsv41" / "loader.py").write_text("def build_exact_dsv4_cos_sin_cache(r, d):\n    raise SystemExit('original used')\n")
    (ov / "xvendor_dsv41" / "patch.py").write_text("from .loader import build_exact_dsv4_cos_sin_cache\n")
    (ov / "sitecustomize.py").write_text("import xvendor_dsv41.patch\nprint('overlay hook ran')\n")
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'rollout'}{os.pathsep}{ov}", "VLLM_XVENDOR_BI": "1",
           "ZM_OVERLAY_SITECUSTOMIZE": str(ov / "sitecustomize.py"), "ZM_ROPE_DIR": str(ROOT / "rope"), **env_extra}
    code = ("import xvendor_dsv41.loader as l, xvendor_dsv41.patch as p; "
            "print('same', l.build_exact_dsv4_cos_sin_cache is p.build_exact_dsv4_cos_sin_cache, "
            "l.build_exact_dsv4_cos_sin_cache.__name__)")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert (r.returncode == 0) == expect_ok, r.stderr[-600:]
    return r


def test_overlay_runs_first_then_both_names_are_replaced(tmp_path):
    r = run(tmp_path, {}, True)
    assert "overlay hook ran" in r.stdout and "same True build" in r.stdout


def test_planted_missing_or_wrong_rope_dir_stops_the_process(tmp_path):
    run(tmp_path, {"ZM_ROPE_DIR": str(tmp_path / "nope")}, False)
