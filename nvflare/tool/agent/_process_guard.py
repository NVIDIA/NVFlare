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

"""POSIX session leader for one notebook command. Run with isolated Python and no site imports."""

import os
import signal
import subprocess
import sys
import time
import warnings
from contextlib import suppress


def _wait_for_group_exit(process, timeout):
    deadline = time.monotonic() + timeout
    while True:
        probe_error = None
        # Reap the leader before probing for children that outlived it.
        if process.poll() is not None:
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                return True
            except PermissionError as exc:
                # macOS can briefly report EPERM while the last group member exits.
                probe_error = exc
        if time.monotonic() >= deadline:
            if probe_error is not None:
                raise probe_error
            return False
        time.sleep(0.05)


def _stop_group(process):
    # The guard stays outside the CLI group so it can escalate and reap the CLI
    # even when the kernel dies after the CLI exits but before its children do.
    for sig, timeout in ((signal.SIGTERM, 2), (signal.SIGKILL, 2)):
        with suppress(ProcessLookupError):
            os.killpg(process.pid, sig)
        if _wait_for_group_exit(process, timeout):
            return
    # Some container init processes leave orphaned zombies in the group.
    warnings.warn(f"Could not confirm exit of process group {process.pid} after SIGKILL.", RuntimeWarning)


def main():
    owner = int(sys.argv[1])
    if os.getsid(0) != os.getpid() or os.getppid() != owner:
        return 1

    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    stderr = {"merge": subprocess.STDOUT, "discard": subprocess.DEVNULL}.get(sys.argv[2])
    child = subprocess.Popen(sys.argv[3:], process_group=0, stderr=stderr)
    try:
        os.close(0)
        while not stopping and os.getppid() == owner:
            try:
                status = child.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                continue
            return status if status >= 0 else 128 - status
        return 1
    finally:
        _stop_group(child)


if __name__ == "__main__":
    sys.exit(main())
