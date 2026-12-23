"""Shell test of deploy.sh with fake cf, npm, curl and python commands.

No Cloud Foundry call is made: the repository files deploy.sh needs are
copied to a temporary directory and the CLIs are replaced by small scripts
that record their arguments.

Run (from the repository root):
    python -m pytest tests/test_deploy_script.py -v
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

FAKE_CF = """#!/usr/bin/env bash
echo "cf $*" >> "$CALL_LOG"
exit 0
"""
FAKE_NPM = """#!/usr/bin/env bash
echo "npm $* VITE_DEPLOY_TARGET=${VITE_DEPLOY_TARGET:-} VITE_API_BASE_URL=[${VITE_API_BASE_URL-unset}]" >> "$CALL_LOG"
if [[ "$*" == "run build" ]]; then mkdir -p dist && echo "<html></html>" > dist/index.html; fi
exit 0
"""
FAKE_CURL = """#!/usr/bin/env bash
echo "curl $*" >> "$CALL_LOG"
if [[ "$*" == *"-w"* ]]; then printf '403'; else printf '{"user_id":"public"}'; fi
"""
FAKE_PYTHON_WRAPPER = """#!/usr/bin/env bash
if [[ "$1" == *setup_local_bindings.py ]]; then echo "python $*" >> "$CALL_LOG"; exit 0; fi
exec "{real_python}" "$@"
"""


def _write_executable(path: Path, content: str) -> None:
    """Write a script and make it executable."""
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


@pytest.fixture()
def sandbox(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Copy the deployment files and install fake CLIs on PATH."""
    for name in ("deploy.sh", "services.json", "xs-security.json", "manifest.yaml", "manifest-public.yaml"):
        shutil.copy(REPO_ROOT / name, tmp_path / name)
    (tmp_path / "ui").mkdir()
    (tmp_path / "approuter").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "setup_local_bindings.py").write_text("")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "cf", FAKE_CF)
    _write_executable(bin_dir / "npm", FAKE_NPM)
    _write_executable(bin_dir / "curl", FAKE_CURL)
    real_python = shutil.which("python3")
    _write_executable(bin_dir / "python3", FAKE_PYTHON_WRAPPER.replace("{real_python}", real_python))
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "CALL_LOG": str(tmp_path / "calls.log"),
        "PYTHON_BIN": str(bin_dir / "python3"),
    }
    return tmp_path, env


def _run(sandbox_dir: Path, env: dict[str, str], *args: str) -> tuple[subprocess.CompletedProcess, list[str]]:
    """Run deploy.sh in the sandbox and return the result and recorded calls."""
    result = subprocess.run(
        ["bash", str(sandbox_dir / "deploy.sh"), *args],
        cwd=sandbox_dir,
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    log = sandbox_dir / "calls.log"
    calls = log.read_text().splitlines() if log.exists() else []
    return result, calls


def test_private_deploy_syncs_xsuaa_builds_same_origin_ui_and_pushes_private_manifest(sandbox) -> None:
    sandbox_dir, env = sandbox
    result, calls = _run(sandbox_dir, env)
    assert result.returncode == 0, result.stderr
    assert any(call.startswith("cf update-service section-232-agent-xsuaa -c") for call in calls)
    assert any("run build VITE_DEPLOY_TARGET=private VITE_API_BASE_URL=[]" in call for call in calls)
    assert f"cf push -f {sandbox_dir}/manifest.yaml --redact-env" in calls
    assert not [call for call in calls if "set-env" in call or "--var" in call]
    assert (sandbox_dir / "approuter" / "resources" / "index.html").exists()
    assert "section-232-agent_User" in result.stdout


def test_public_deploy_requires_confirmation_without_terminal(sandbox) -> None:
    sandbox_dir, env = sandbox
    result, calls = _run(sandbox_dir, env, "public")
    assert result.returncode != 0
    assert "WITHOUT sign-in" in result.stderr
    if any(call.startswith("cf push") for call in calls):
        raise AssertionError("public deployment pushed without confirmation")


def test_public_deploy_creates_proxy_credential_and_verifies_403(sandbox) -> None:
    sandbox_dir, env = sandbox
    result, calls = _run(sandbox_dir, env, "public", "--yes")
    assert result.returncode == 0, result.stderr
    assert any("setup_local_bindings.py public-proxy" in call for call in calls)
    assert not [call for call in calls if "section-232-agent-xsuaa" in call and "service" in call]
    assert any("run build VITE_DEPLOY_TARGET=public VITE_API_BASE_URL=[]" in call for call in calls)
    assert f"cf push -f {sandbox_dir}/manifest-public.yaml --redact-env" in calls
    assert any("https://section-232-agent-backend.cfapps.eu10-005.hana.ondemand.com/api/me" in call for call in calls)


def test_unknown_argument_is_rejected(sandbox) -> None:
    sandbox_dir, env = sandbox
    result, _calls = _run(sandbox_dir, env, "staging")
    assert result.returncode == 2
