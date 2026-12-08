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

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from nvflare.fuel.sec import step_ca_admin_cert as step_ca
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, serialize_cert
from tests.integration_test.src.utils import stop_process_group
from tests.process_launcher_test_utils import _assert_pid_not_running
from tests.process_test_utils import run_owned_process
from tests.timing_utils import wait_for


@pytest.mark.parametrize("interrupted", [False, True])
def test_step_ca_stops_login_child_and_releases_port(monkeypatch, tmp_path, interrupted):
    ready = tmp_path / "login.ready"
    child_code = (
        "import os, socket, sys, threading\n"
        "from pathlib import Path\n"
        "listener = socket.socket()\n"
        "listener.bind(('127.0.0.1', 0))\n"
        "listener.listen()\n"
        "ready = Path(sys.argv[1])\n"
        "staging = ready.with_suffix('.tmp')\n"
        "staging.write_text(f'{os.getpid()} {listener.getsockname()[1]}')\n"
        "staging.replace(ready)\n"
        "threading.Event().wait(30)\n"
    )
    parent_code = "import subprocess, sys\nsubprocess.run([sys.executable, '-c', sys.argv[1], sys.argv[2]])"
    process = subprocess.Popen([sys.executable, "-c", parent_code, child_code, str(ready)], start_new_session=True)
    wait = process.wait
    try:
        # Start the timeout only after the real child owns its callback port.
        pid, port = map(int, wait_for(lambda: ready.read_text() if ready.exists() else None).split())
        if interrupted:

            def interrupt_wait(*_args, **_kwargs):
                process.wait = wait
                raise KeyboardInterrupt

            process.wait = interrupt_wait
        monkeypatch.setattr(step_ca.subprocess, "Popen", lambda *_args, **_kwargs: process)
        error = KeyboardInterrupt if interrupted else step_ca.AdminCertProviderError
        started = time.monotonic()
        with pytest.raises(error, match=None if interrupted else "timed out after 0.01 seconds"):
            step_ca._run_step(["step"], timeout=0.01)
        assert time.monotonic() - started < 5
        _assert_pid_not_running(pid)
        assert process.poll() is not None
        with socket.socket() as retry:
            retry.bind(("127.0.0.1", port))
    finally:
        process.wait = wait
        stop_process_group(process)


@pytest.mark.skipif(os.name != "posix", reason="Admin certificate caching requires POSIX file locking")
@pytest.mark.parametrize("provider", ["step_ca", "custom"])
def test_json_auth_login_isolates_provider_stdout(tmp_path, provider):
    home = tmp_path / "home"
    home.mkdir()
    kit = tmp_path / "admin"
    startup = kit / "startup"
    startup.mkdir(parents=True)
    (kit / "local").mkdir()
    (kit / "upload").mkdir()

    root_key, root_public_key = generate_keys()
    root = Identity("test-root")
    (startup / "rootCA.pem").write_bytes(serialize_cert(generate_cert(root, root, root_key, root_public_key, ca=True)))

    prompt = "Continue in your browser"
    if provider == "step_ca":
        step_bin = tmp_path / "step"
        step_bin.write_text(f"#!/bin/sh\nprintf '%s\\n' '{prompt}'\nexit 41\n", encoding="utf-8")
        step_bin.chmod(0o700)
        provider_config = {
            "provider": "step_ca",
            "provider_config": {"step_bin": str(step_bin), "ca_url": "https://ca.example.org", "provisioner": "oidc"},
        }
    else:
        buffered_prompt = prompt + "\n"
        (tmp_path / "test_login_provider.py").write_text(
            "import subprocess\n"
            "import sys\n\n"
            "def issue(config, root_ca_file):\n"
            f"    child_code = {f'print({prompt!r})'!r}\n"
            "    subprocess.run([sys.executable, '-c', child_code], check=True, timeout=10)\n"
            "    subprocess.run([sys.executable, '-c', child_code], stdout=sys.stdout, check=True, timeout=10)\n"
            f"    sys.__stdout__.write({buffered_prompt!r})\n"
            "    raise ValueError('private provider failure')\n",
            encoding="utf-8",
        )
        provider_config = {"provider": "test_login_provider:issue"}

    (startup / "fed_admin.json").write_text(
        json.dumps(
            {
                "admin": {
                    "username": "admin",
                    "ca_cert": "rootCA.pem",
                    "upload_dir": "upload",
                    "download_dir": "download",
                    "admin_cert_provider": provider_config,
                }
            }
        ),
        encoding="utf-8",
    )
    repo = Path(__file__).resolve().parents[3]
    python_paths = [str(tmp_path), str(repo)]
    if os.environ.get("PYTHONPATH"):
        python_paths.append(os.environ["PYTHONPATH"])
    env = {**os.environ, "HOME": str(home), "PYTHONPATH": os.pathsep.join(python_paths)}
    env.pop("PYTHONUNBUFFERED", None)
    result = run_owned_process(
        [sys.executable, "-m", "nvflare.cli", "auth", "login", "--startup-kit", str(kit), "--format", "json"],
        cwd=repo,
        env=env,
        timeout=60,
    )

    assert result.returncode == 2, (result.stdout, result.stderr)
    assert prompt not in result.stdout
    assert result.stderr.count(prompt) == (1 if provider == "step_ca" else 3)
    reply = json.loads(result.stdout)
    assert reply["error_code"] == "AUTH_FAILED"
    assert reply["data"]["auth_code"] == "AUTH_ADMIN_ISSUANCE_FAILED"
    assert "private provider failure" not in result.stdout + result.stderr
