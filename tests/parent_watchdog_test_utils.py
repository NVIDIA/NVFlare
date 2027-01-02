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

"""Subprocess targets for parent-watchdog integration tests."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace


def worker(root, mode, shared_group, denied):
    from nvflare.private.fed.app import utils

    root = Path(root)
    child = None
    if mode == "simulator" and shared_group == "no":
        child = subprocess.Popen([sys.executable, "-c", "import threading; threading.Event().wait()"])

    def restricted(*args, **kwargs):
        if denied == "permission":
            raise PermissionError("procfs restricted")
        raise utils.psutil.AccessDenied(os.getpid())

    if denied != "none":
        utils.psutil.pid_exists = restricted
        utils.psutil.Process = restricted

    class ReadyEvent(threading.Event):
        def wait(self, timeout=None):
            # Reaching this wait proves that a live-parent poll succeeded.
            if not (root / "ready.json").exists():
                payload = {
                    "pid": os.getpid(),
                    "ppid": os.getppid(),
                    "pgid": os.getpgid(0),
                    "child_pid": child.pid if child else None,
                }
                temporary = root / "ready.tmp"
                temporary.write_text(json.dumps(payload))
                temporary.rename(root / "ready.json")
            return super().wait(timeout)

    stop = ReadyEvent()
    if mode == "simulator":
        utils.check_parent_alive(os.getppid(), stop)
    else:
        runner = SimpleNamespace(stop=lambda: (root / "runner_stopped").write_text("stopped"))
        utils.monitor_parent_process(runner, os.getppid(), stop)


def launcher(root, mode, shared_group, denied):
    from nvflare.utils.process_utils import popen_in_new_session

    root = Path(root)
    observer = subprocess.Popen([sys.executable, "-c", "import threading; threading.Event().wait()"])
    (root / "observer.pid").write_text(str(observer.pid))
    start = subprocess.Popen if shared_group == "yes" else popen_in_new_session
    start([sys.executable, "-m", "tests.parent_watchdog_test_utils", "worker", str(root), mode, shared_group, denied])
    threading.Event().wait()


if __name__ == "__main__":
    # A stable module name is needed when __name__ is __main__ in a launcher.
    role, *arguments = sys.argv[1:]
    if role == "launcher":
        launcher(*arguments)
    else:
        worker(*arguments)
