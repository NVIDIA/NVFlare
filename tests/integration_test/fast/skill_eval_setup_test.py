# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Exercise the shared eval bootstrap through its real shell and pip boundaries."""

import os
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

from tests.process_test_utils import run_owned_process

SETUP = Path(__file__).resolve().parents[3] / "ci/skill-evals/nvflare-eval-runtime/scripts/setup.sh"
pytestmark = pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None, reason="Requires Bash and POSIX launchers"
)


def _wheel(directory):
    wheel = directory / "nvflare_eval_probe-1.0-py3-none-any.whl"
    metadata = "nvflare_eval_probe-1.0.dist-info"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("nvflare_eval_probe.py", "VALUE = 42\n")
        archive.writestr(f"{metadata}/METADATA", "Metadata-Version: 2.1\nName: nvflare-eval-probe\nVersion: 1.0\n")
        archive.writestr(
            f"{metadata}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        )
        archive.writestr(f"{metadata}/RECORD", "")
    return wheel


def _host_python(tmp_path, name="host"):
    # The host venv has pip while its base interpreter does not. Delegate the
    # actual venv creation and pip installation to the test interpreter.
    base = tmp_path / f"{name}-base-python"
    base.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "if sys.argv[1:3] == ['-m', 'pip']:\n"
        "    sys.exit('No module named pip in base interpreter')\n"
        f"os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])\n"
    )
    host = tmp_path / f"{name}-bin"
    host.mkdir()
    python = host / "python3"
    python.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "if sys.argv[1:2] == ['-c'] and 'sys._base_executable' in sys.argv[2]:\n"
        f"    print({str(base)!r})\n"
        "else:\n"
        f"    os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])\n"
    )
    base.chmod(0o755)
    python.chmod(0o755)
    return host


@pytest.mark.parametrize("profile", [".profile", ".bash_profile", ".bash_login"])
def test_setup_uses_host_pip_and_can_repeat_from_target_venv(tmp_path, profile):
    home = tmp_path / "home"
    home.mkdir()
    (home / profile).touch()
    host = _host_python(tmp_path)
    wheel = _wheel(tmp_path)
    env = {
        **os.environ,
        "HOME": str(home),
        "PATH": f"{host}{os.pathsep}{os.defpath}",
        "PIP_NO_INDEX": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PIP_CONFIG_FILE": os.devnull,
        "PYTHONPATH": "",
        "PYTHONHOME": "",
    }
    command = ["bash", str(SETUP), "python", str(wheel)]
    target = home / ".nvflare-venv/bin"
    for _ in range(2):
        result = run_owned_process(command, env=env, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
        result = run_owned_process(
            [str(home / ".local/bin/python"), "-c", "import nvflare_eval_probe; assert nvflare_eval_probe.VALUE == 42"],
            env=env,
            timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        # The created venv has no pip. Its python3 must be skipped on reruns.
        result = run_owned_process([str(target / "python"), "-m", "pip", "--version"], env=env, timeout=30)
        assert result.returncode != 0
        env["PATH"] = f"{target}{os.pathsep}{host}{os.pathsep}{os.defpath}"
    path_line = 'export PATH="$HOME/.nvflare-venv/bin:$PATH"'
    assert (home / profile).read_text().splitlines().count(path_line) == 1
    assert not (home / ".local/bin/nvflare").exists()


def _old_pip_python(tmp_path):
    # pip before 22.3 answers --version but has no --python option.
    binaries = tmp_path / "old-pip-bin"
    binaries.mkdir()
    python = binaries / "python3"
    python.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "args = sys.argv[1:]\n"
        "if args[:2] == ['-m', 'pip']:\n"
        "    if '--python' in args:\n"
        "        sys.exit('no such option: --python')\n"
        "    print('pip 22.2.2' if '--version' in args else 'Usage: pip <command> [options]\\n\\nGeneral Options:\\n  -h, --help')\n"
        "    sys.exit(0)\n"
        "sys.exit('old pip python must not be used to create the venv')\n"
    )
    python.chmod(0o755)
    return binaries


def test_setup_skips_a_host_pip_without_python_option(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    old = _old_pip_python(tmp_path)
    modern = _host_python(tmp_path, "modern")
    env = {
        **os.environ,
        "HOME": str(home),
        "PATH": f"{old}{os.pathsep}{modern}{os.pathsep}{os.defpath}",
        "PIP_NO_INDEX": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PIP_CONFIG_FILE": os.devnull,
        "PYTHONPATH": "",
        "PYTHONHOME": "",
    }

    result = run_owned_process(["bash", str(SETUP), "python", str(_wheel(tmp_path))], env=env, timeout=60)

    assert result.returncode == 0, result.stdout + result.stderr
    result = run_owned_process(
        [str(home / ".local/bin/python"), "-c", "import nvflare_eval_probe; assert nvflare_eval_probe.VALUE == 42"],
        env=env,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_setup_rejects_invalid_source_before_installation(tmp_path):
    env = {**os.environ, "HOME": str(tmp_path), "NVFLARE_EVAL_SOURCE_SHA": "main"}
    result = run_owned_process(["bash", str(SETUP), "sdk"], env=env, timeout=30)
    assert result.returncode != 0
    assert "full Git commit SHA" in result.stderr
    assert not (tmp_path / ".nvflare-venv").exists()


def test_setup_reports_missing_host_pip_before_creating_venv(tmp_path):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    python = binaries / "python3"
    python.write_text("#!/bin/sh\nexit 1\n")
    python.chmod(0o755)
    env = {**os.environ, "HOME": str(tmp_path), "PATH": str(binaries)}

    result = run_owned_process([shutil.which("bash"), str(SETUP), "python"], env=env, timeout=30)

    assert result.returncode != 0
    assert "requires a host python3 with pip 22.3 or newer on PATH" in result.stderr
    assert not (tmp_path / ".nvflare-venv").exists()
