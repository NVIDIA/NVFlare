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


def main():
    owner = int(sys.argv[1])
    if os.getsid(0) != os.getpid() or os.getppid() != owner:
        return 1

    # The command inherits the original pipes and the new session's process group.
    child = subprocess.Popen(sys.argv[2:])
    os.close(0)
    while os.getppid() == owner:
        try:
            status = child.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            continue
        if os.getppid() == owner:
            return status if status >= 0 else 128 - status

    # A dead kernel cannot run its finally block. Stay in the group through
    # escalation so a surviving grandchild cannot outlive the group leader.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.killpg(os.getpid(), signal.SIGTERM)
    time.sleep(2)
    os.killpg(os.getpid(), signal.SIGKILL)


if __name__ == "__main__":
    sys.exit(main())
