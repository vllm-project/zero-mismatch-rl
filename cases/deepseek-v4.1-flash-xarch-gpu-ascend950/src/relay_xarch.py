"""SHA-256 verified SSH file relay between a GPU rollout cluster and an Ascend 950DT training cluster.

All endpoints and container names are configured via environment variables:
  - XARCH_GPU_SSH_HOST   : SSH host alias or user@host for the GPU rollout cluster
  - XARCH_NPU_SSH_HOST   : SSH host alias or user@host for the Ascend 950DT training host
  - XARCH_NPU_CONTAINER  : Docker container name on the Ascend 950DT training host
"""

from __future__ import annotations

import base64
import hashlib
import os
import subprocess
import time
from pathlib import Path
from typing import Callable


def _gpu_ssh_host() -> str:
    host = os.environ.get("XARCH_GPU_SSH_HOST", "").strip()
    if not host:
        raise RuntimeError("Set XARCH_GPU_SSH_HOST to your GPU rollout SSH target.")
    return host


def _npu_ssh_host() -> str:
    host = os.environ.get("XARCH_NPU_SSH_HOST", "").strip()
    if not host:
        raise RuntimeError("Set XARCH_NPU_SSH_HOST to your Ascend 950DT training SSH target.")
    return host


def _npu_container() -> str:
    return os.environ.get("XARCH_NPU_CONTAINER", "xarch_950_trainer").strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _ssh_base(target: str) -> list[str]:
    if target == "gpu":
        return [
            "ssh",
            "-o", "ConnectTimeout=20",
            "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=60",
            _gpu_ssh_host(),
        ]
    if target == "npu":
        return [
            "ssh",
            "-o", "ClearAllForwardings=yes",
            "-o", "ConnectTimeout=15",
            "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=60",
            _npu_ssh_host(),
        ]
    raise ValueError(f"Unknown target: {target!r} (expected 'gpu' or 'npu')")


def _run_with_retry(
    build_cmd: Callable[[], list[str]],
    retries: int = 80,
    **kwargs,
) -> subprocess.CompletedProcess:
    last_err = None
    for attempt in range(1, retries + 1):
        cmd = build_cmd()
        try:
            res = subprocess.run(cmd, **kwargs)
            if res.returncode == 0:
                return res
            last_err = res
        except subprocess.TimeoutExpired as exc:
            last_err = exc
        if attempt < retries:
            sleep_s = 5 if attempt <= 3 else 20
            print(f"[relay_xarch retry {attempt}/{retries}] failed, sleeping {sleep_s}s...", flush=True)
            time.sleep(sleep_s)
    raise RuntimeError(f"Command failed after {retries} attempts: {last_err}")


def ssh_exec(target: str, script: str, retries: int = 80, timeout: int = 600) -> str:
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    remote_cmd = f"echo {b64} | base64 -d | bash -s"
    res = _run_with_retry(
        lambda: _ssh_base(target) + [remote_cmd],
        retries=retries,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return res.stdout


def docker_exec_npu(
    target: str,
    script: str,
    container: str | None = None,
    retries: int = 20,
    timeout: int = 600,
) -> str:
    ctr = container or _npu_container()
    wrapped = (
        "for s in /usr/local/Ascend/ascend-toolkit/set_env.sh "
        "/usr/local/Ascend/nnal/atb/set_env.sh "
        "/usr/local/Ascend/cann/set_env.sh; do "
        '[ -f "$s" ] && source "$s" || true; done\n'
        + script
    )
    b64 = base64.b64encode(wrapped.encode("utf-8")).decode("ascii")
    outer = f"docker exec {ctr} bash -lc 'echo {b64} | base64 -d | bash -s'"
    return ssh_exec(target, outer, retries=retries, timeout=timeout)


def push_file(target: str, local_path: Path, remote_path: str, retries: int = 80) -> str:
    local_path = Path(local_path)
    expected = sha256_file(local_path)
    data = local_path.read_bytes()
    remote_dir = remote_path.rsplit("/", 1)[0]
    tmp_path = f"{remote_path}.tmp.{int(time.time() * 1000)}"

    script = (
        f"set -e; mkdir -p '{remote_dir}'; cat > '{tmp_path}'; "
        f"actual=$(sha256sum '{tmp_path}' | awk '{{print $1}}'); "
        f'if [ "$actual" != \'{expected}\' ]; then rm -f \'{tmp_path}\'; echo "SHA_MISMATCH $actual" >&2; exit 42; fi; '
        f"mv -f '{tmp_path}' '{remote_path}'"
    )
    _run_with_retry(
        lambda: _ssh_base(target) + [script],
        retries=retries,
        input=data,
        capture_output=True,
        timeout=600,
    )
    return expected


def pull_file(target: str, remote_path: str, local_path: Path, retries: int = 80) -> str:
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    expected = ssh_exec(target, f"sha256sum '{remote_path}' | awk '{{print $1}}'", retries=retries).strip()
    assert len(expected) == 64, f"Unexpected remote sha256: {expected!r}"
    res = _run_with_retry(
        lambda: _ssh_base(target) + [f"cat '{remote_path}'"],
        retries=retries,
        capture_output=True,
        timeout=600,
    )
    tmp = local_path.with_suffix(local_path.suffix + ".tmp")
    tmp.write_bytes(res.stdout)
    actual = sha256_file(tmp)
    assert actual == expected, f"Pull SHA256 mismatch for {remote_path}: {actual} != {expected}"
    tmp.replace(local_path)
    return actual
