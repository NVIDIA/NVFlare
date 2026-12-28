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

import json
import os
import shlex
import shutil
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

from tests.process_test_utils import run_owned_process

SETUP = Path(__file__).resolve().parents[3] / "ci/skill-evals/nvflare-eval-runtime/scripts/setup.sh"
pytestmark = pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None, reason="Requires Bash and POSIX launchers"
)


def _wheel(directory, name, version, files, *, entry_points=None):
    wheel = directory / f"{name}-{version}-py3-none-any.whl"
    metadata = f"{name}-{version}.dist-info"
    with zipfile.ZipFile(wheel, "w") as archive:
        for filename, content in files.items():
            archive.writestr(filename, content)
        archive.writestr(f"{metadata}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        archive.writestr(
            f"{metadata}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        )
        archive.writestr(f"{metadata}/RECORD", "")
        if entry_points:
            archive.writestr(f"{metadata}/entry_points.txt", entry_points)
    return wheel


def _offline_environment(home):
    return {
        "HOME": str(home),
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.defpath}",
        "PIP_NO_INDEX": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PIP_CONFIG_FILE": os.devnull,
    }


@pytest.mark.parametrize("profile", [".profile", ".bash_profile", ".bash_login"])
def test_python_setup_installs_into_venv_and_updates_profile_once(tmp_path, profile):
    home = tmp_path / "home"
    home.mkdir()
    (home / profile).touch()
    wheel = _wheel(tmp_path, "nvflare_eval_probe", "1.0", {"nvflare_eval_probe.py": "VALUE = 42\n"})
    env = _offline_environment(home)
    command = ["bash", str(SETUP), "python", str(wheel)]
    result = run_owned_process(command, env=env, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr

    result = run_owned_process(
        [
            "bash",
            "-ec",
            'source "$1"; shift; test "$(command -v python3)" = "$HOME/.nvflare-venv/bin/python3"; exec "$@"',
            "retry-setup",
            str(home / profile),
            *command,
        ],
        env=env,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    result = run_owned_process(
        [str(home / ".local/bin/python"), "-c", "import nvflare_eval_probe; assert nvflare_eval_probe.VALUE == 42"],
        env=env,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    path_line = 'export PATH="$HOME/.nvflare-venv/bin:$PATH"'
    assert (home / profile).read_text().splitlines().count(path_line) == 1
    assert not (home / ".local/bin/nvflare").exists()


def _offline_sdk(tmp_path):
    sdk = _wheel(
        tmp_path,
        "nvflare",
        "1.0",
        {"nvflare_eval_cli.py": "def main():\n    print('NVFLARE test SDK 1.0')\n"},
        entry_points="[console_scripts]\nnvflare = nvflare_eval_cli:main\n",
    )
    _wheel(tmp_path, "numpy", "2.4.6", {})
    return sdk


def test_hosted_autofl_setup_matches_approved_interpreter_in_relocated_home(tmp_path):
    evals = Path(__file__).resolve().parents[3] / "skills/nvflare-autofl/evals"
    config = yaml.safe_load((evals / "config.yml").read_text(encoding="utf-8"))
    home = tmp_path / "relocated-home"
    home.mkdir()
    sdk = _offline_sdk(tmp_path)
    env = {
        **_offline_environment(home),
        "NVFLARE_EVAL_SDK_URL": sdk.as_uri(),
        "NVFLARE_EVAL_PIP_INDEX_URL": tmp_path.as_uri(),
        "PIP_FIND_LINKS": tmp_path.as_uri(),
    }
    setup, verify = config["harbor"]["pre_agent_setup"]
    for command in (setup, verify):
        result = run_owned_process(["bash", "-ec", command], env=env, cwd=tmp_path, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
    assert "NVFLARE test SDK 1.0" in result.stdout

    python = home / ".nvflare-venv/bin/python"
    runner = "/workspace/skills/nvflare-autofl/scripts/run_job_campaign.py"
    cases = json.loads((evals / "evals.json").read_text(encoding="utf-8"))["evals"]
    prompts = {case["id"]: case["prompt"] for case in cases}
    for case_id in ("autofl-optimize-existing-job", "autofl-optimize-two-candidates"):
        prompt = prompts[case_id].replace("$HOME", str(home))
        for action in ("initialize", "evaluate"):
            assert f"`{python} {runner} {action} /workspace/input/demo/job.py`" in prompt
    result = run_owned_process(
        [str(python), "-c", "import nvflare_eval_cli; nvflare_eval_cli.main()"],
        env=env,
        cwd=tmp_path,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "NVFLARE test SDK 1.0" in result.stdout


def test_sdk_setup_installs_supplied_url_and_runs_version_check(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    sdk = _offline_sdk(tmp_path)
    extra = _wheel(tmp_path, "nvflare_eval_probe", "1.0", {"nvflare_eval_probe.py": "VALUE = 42\n"})
    binaries = tmp_path / "bin"
    binaries.mkdir()
    python_on_path = binaries / "python3"
    python_on_path.write_text("#!/bin/sh\nexit 97\n")
    python_on_path.chmod(0o755)
    env = {
        **_offline_environment(home),
        "PATH": f"{binaries}{os.pathsep}{os.defpath}",
        "NVFLARE_EVAL_HOST_PYTHON": sys.executable,
        "NVFLARE_EVAL_SDK_URL": sdk.as_uri(),
        "PIP_FIND_LINKS": tmp_path.as_uri(),
    }

    result = run_owned_process(["bash", str(SETUP), "sdk", str(extra)], env=env, timeout=60)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "NVFLARE test SDK 1.0" in result.stdout.splitlines()
    assert (home / ".local/bin/nvflare").resolve() == home / ".nvflare-venv/bin/nvflare"
    result = run_owned_process(
        [str(home / ".local/bin/python"), "-c", "import nvflare_eval_probe; assert nvflare_eval_probe.VALUE == 42"],
        env=env,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("has_pip", [False, True], ids=["missing-pip", "old-pip"])
def test_setup_skips_python_without_compatible_pip(tmp_path, has_pip):
    home = tmp_path / "home"
    home.mkdir()
    binaries = tmp_path / "bin"
    binaries.mkdir()
    python_on_path = binaries / "python3"
    if has_pip:
        pip_command = (
            'if [ "$3" = --help ]; then echo "Usage: pip <command> [options]"; exit 0; fi\n'
            'echo "no such option: --python" >&2; exit 1'
        )
    else:
        pip_command = 'echo "No module named pip" >&2; exit 1'
    python_on_path.write_text(
        '#!/bin/sh\nif [ "$1" = -m ] && [ "$2" = pip ]; then\n'
        f'    {pip_command}\nfi\nexec {shlex.quote(sys.executable)} "$@"\n'
    )
    python_on_path.chmod(0o755)
    env = _offline_environment(home)
    env["PATH"] = f'{binaries}{os.pathsep}{env["PATH"]}'
    wheel = _wheel(tmp_path, "nvflare_eval_probe", "1.0", {"nvflare_eval_probe.py": "VALUE = 42\n"})

    result = run_owned_process(["bash", str(SETUP), "python", str(wheel)], env=env, timeout=60)

    assert result.returncode == 0, result.stdout + result.stderr
    result = run_owned_process(
        [str(home / ".local/bin/python"), "-c", "import nvflare_eval_probe; assert nvflare_eval_probe.VALUE == 42"],
        env=env,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_sdk_setup_requires_a_configured_url(tmp_path):
    result = run_owned_process(["bash", str(SETUP), "sdk"], env=_offline_environment(tmp_path), timeout=30)

    assert result.returncode != 0
    assert "Set NVFLARE_EVAL_SDK_URL" in result.stderr
    assert not (tmp_path / ".nvflare-venv").exists()
