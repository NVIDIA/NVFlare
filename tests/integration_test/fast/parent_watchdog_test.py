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

"""Real reparenting and process-group isolation with denied psutil inspection."""

import json
import os
import subprocess
import sys
from pathlib import Path

import psutil
import pytest

from tests.process_test_utils import OwnedProcesses, process_running
from tests.timing_utils import PROCESS_STARTUP_TIMEOUT, WAIT_TIMEOUT, wait_for

pytestmark = [pytest.mark.skipif(os.name != "posix", reason="POSIX reparenting and process groups")]


@pytest.mark.parametrize("denied", ["none", "permission", "psutil"])
@pytest.mark.parametrize("mode,shared_group", [("simulator", "no"), ("simulator", "yes"), ("runner", "no")])
def test_parent_loss_stops_worker_and_preserves_observer(tmp_path, mode, shared_group, denied):
    root = Path(__file__).resolve().parents[3]
    log_path = tmp_path / "launcher.log"
    with log_path.open("w") as log, OwnedProcesses() as owner:
        launcher = owner.start(
            [
                sys.executable,
                "-m",
                "tests.parent_watchdog_test_utils",
                "launcher",
                str(tmp_path),
                mode,
                shared_group,
                denied,
            ],
            cwd=root,
            env={**os.environ, "PYTHONPATH": str(root)},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        wait_for(
            lambda: (tmp_path / "ready.json").exists() or launcher.poll() is not None,
            timeout=PROCESS_STARTUP_TIMEOUT,
            message=f"Worker did not complete its first parent poll; see {log_path}",
        )
        assert launcher.poll() is None, log_path.read_text()
        payload = json.loads((tmp_path / "ready.json").read_text())
        worker = psutil.Process(payload["pid"])
        observer = psutil.Process(int((tmp_path / "observer.pid").read_text()))
        child = psutil.Process(payload["child_pid"]) if payload["child_pid"] else None
        assert payload["ppid"] == launcher.pid
        assert payload["pgid"] == (launcher.pid if shared_group == "yes" else worker.pid)
        assert process_running(worker) and process_running(observer)
        if child:
            assert process_running(child)
        # Keep identities for cleanup even after their launcher exits.
        owner.capture()
        launcher.terminate()
        launcher.wait(timeout=WAIT_TIMEOUT)

        wait_for(
            lambda: not process_running(worker),
            timeout=WAIT_TIMEOUT,
            message=f"Worker survived parent loss; see {log_path}",
        )
        if child:
            wait_for(
                lambda: not process_running(child),
                timeout=WAIT_TIMEOUT,
                message=f"Worker descendant survived cleanup; see {log_path}",
            )
        assert process_running(observer), "worker cleanup killed an unrelated process in the launcher's group"
        if mode == "runner":
            assert (tmp_path / "runner_stopped").read_text() == "stopped"
        elif denied != "none":
            assert "Cannot clean up all worker descendants" in log_path.read_text()
        assert "Traceback" not in log_path.read_text()
