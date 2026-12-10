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

"""Targets for independently owned Flower process lifecycle tests."""

import json
import os
import select
import shlex
import signal
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock, patch

from nvflare.apis.fl_context import FLContext
from nvflare.app_common.tie.process_mgr import CommandDescriptor
from nvflare.app_opt.flower import process_guard
from nvflare.app_opt.flower.process import FlowerProcessManager
from tests.timing_utils import wait_for


def guarded_job(run_dir):
    root = Path(run_dir)
    worker_ready = root / "worker.pid"
    worker_code = (
        "import os,signal,time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM,signal.SIG_IGN); "
        f"Path({str(worker_ready)!r}).write_text(str(os.getpid())); time.sleep(300)"
    )
    code = (
        "import subprocess,sys,time; "
        f"subprocess.Popen([sys.executable,'-c',{worker_code!r}],start_new_session=True); time.sleep(300)"
    )
    context = MagicMock(spec=FLContext)
    context.get_engine.return_value.get_workspace.return_value.get_run_dir.return_value = str(root)
    manager = FlowerProcessManager(CommandDescriptor(shlex.join([sys.executable, "-c", code]), log_stdout=False))
    manager.start(context)
    wait_for(lambda: worker_ready.exists() and worker_ready.read_text().isdigit(), timeout=30)
    (root / "ready.json").write_text(
        json.dumps(
            {"flower": manager.process.pid, "guard": manager._guard.pid, "worker": int(worker_ready.read_text())}
        )
    )
    while not (root / "exit").exists():
        time.sleep(0.05)
    # NVFlare's mpm wrapper also exits without Python thread teardown.
    os._exit(0)


def observe_guard_launch_fence(owner, launch_fence, waiting_path):
    read = os.read

    def observe_read(fd, size):
        # EOF is readable too. Signal only when the real fence read will block.
        if fd == launch_fence and os.get_blocking(fd) and not select.select([fd], [], [], 0)[0]:
            Path(waiting_path).touch()
        return read(fd, size)

    with patch.object(process_guard.os, "read", observe_read):
        process_guard.main(owner, launch_fence)


def guarded_job_during_launch(run_dir):
    root = Path(run_dir)
    context = MagicMock(spec=FLContext)
    context.get_engine.return_value.get_workspace.return_value.get_run_dir.return_value = str(root)
    manager = FlowerProcessManager(
        CommandDescriptor(shlex.join([sys.executable, "-c", "import time; time.sleep(300)"]), log_stdout=False)
    )
    popen = subprocess.Popen

    def pause_before_exec(pass_fds):
        # Model the real close_fds -> execve gap, before the owner environment
        # is installed and while the job's Popen still waits for exec completion.
        # Python runs preexec_fn before close_fds, so close these pipe ends here.
        for fd in (manager._guard.stdin.fileno(), manager._spawn_fence):
            if fd not in pass_fds:
                os.close(fd)
        (root / "launch.json").write_text(json.dumps({"target": os.getpid(), "guard": manager._guard.pid}))
        os.kill(os.getpid(), signal.SIGSTOP)

    def launch(args, **kwargs):
        if manager._guard is not None:
            kwargs["preexec_fn"] = partial(pause_before_exec, kwargs.get("pass_fds", ()))
        else:
            owner, launch_fence = args[-2:]
            waiting_path = root / "launch-fence-waiting"
            args = [
                sys.executable,
                "-c",
                "from tests.flower_process_test_utils import observe_guard_launch_fence; "
                f"observe_guard_launch_fence({owner!r}, {int(launch_fence)}, {str(waiting_path)!r})",
            ]
        return popen(args, **kwargs)

    # This single-threaded test interpreter alone uses preexec_fn. The product
    # uses a fresh interpreter and never runs Python callbacks after fork.
    subprocess.Popen = launch
    manager.start(context)
