"""Exit codes and logging of scripts/cls_gem_eval.sh with a stub interpreter."""
import fcntl
import os
import shutil
import subprocess
from pathlib import Path

import pytest

STUB = """#!/usr/bin/env bash
if [ "$1" = "-c" ]; then printf 'A\\nB\\n'; exit 0; fi
echo "stub $* gpu=$CUDA_VISIBLE_DEVICES"
case "$*" in
  *--preflight*) exit "${PRE_CODE:-0}" ;;
  *"--runs A"*) exit "${A_CODE:-0}" ;;
esac
"""


@pytest.fixture
def repo(tmp_path):
    """Return a fake repository holding the launcher and a stub environment."""
    root = tmp_path.resolve()
    (root / "scripts").mkdir()
    (root / "env" / "bin").mkdir(parents=True)
    shutil.copy("scripts/cls_gem_eval.sh", root / "scripts")
    (root / "env/bin/activate").write_text(f'PATH="{root}/env/bin:$PATH"\n')
    stub = root / "env/bin/python"
    stub.write_text(STUB)
    stub.chmod(0o755)
    return root


def _launch(root: Path, *args, **env):
    """Run the launcher and return the completed process."""
    clean = {k: v for k, v in os.environ.items() if k != "DRY_RUN"}
    return subprocess.run(
        ["bash", str(root / "scripts/cls_gem_eval.sh"), *(args or ("3",))],
        env={**clean, **env}, capture_output=True, text=True, timeout=30,
    )


def _code(root: Path) -> str:
    """Return the recorded exit code."""
    return (root / "logs/cls_gem/exit_code").read_text().strip()


def test_success_writes_logs_and_zero(repo):
    """Each run gets its own appended log and the summary records both."""
    assert _launch(repo).returncode == 0 and _code(repo) == "0"
    assert _launch(repo).returncode == 0
    logs = repo / "logs/cls_gem"
    assert (logs / "A.log").read_text().count("--runs A gpu=3") == 2
    assert "end B (exit 0)" in (logs / "summary.log").read_text()


def test_failed_run_continues_and_fails_the_launcher(repo):
    """A later run still executes, and the failure reaches the caller."""
    result = _launch(repo, A_CODE="5")
    assert result.returncode == 1 and _code(repo) == "1"
    assert (repo / "logs/cls_gem/B.log").exists()
    assert "Failed: A" in result.stdout


def test_failed_preflight_keeps_its_code_and_stops(repo):
    """No run starts after a failed preflight."""
    assert _launch(repo, PRE_CODE="7").returncode == 7 and _code(repo) == "7"
    assert not (repo / "logs/cls_gem/A.log").exists()


def test_missing_environment_fails(repo):
    """The launcher stops when the environment cannot be activated."""
    (repo / "env/bin/activate").unlink()
    result = _launch(repo)
    assert result.returncode == 1 and "Cannot activate" in result.stdout


def test_dry_run_bad_usage_and_lock(repo):
    """Dry runs write nothing, and a second launcher is refused."""
    result = _launch(repo, DRY_RUN="1")
    assert result.returncode == 0 and "--runs B" in result.stdout
    assert not (repo / "logs").exists()
    assert _launch(repo, "x").returncode == 2
    logs = repo / "logs/cls_gem"
    logs.mkdir(parents=True)
    (logs / "exit_code").write_text("0\n")
    with open(logs / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert _launch(repo).returncode == 1
    assert _code(repo) == "0"
