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

import subprocess
import sys

import pytest


@pytest.mark.parametrize("exit_code", [0, 3])
def test_process_exits_with_script_exit_code_despite_blocked_threads(exit_code):
    script = (
        "import sys, threading\n"
        "from concurrent.futures import ThreadPoolExecutor\n"
        "from nvflare.client.cell import api\n"
        "stop = threading.Event()\n"
        "ThreadPoolExecutor(1).submit(stop.wait)\n"
        "threading.Thread(target=stop.wait).start()\n"
        "api._call_before_thread_join(stop.set)\n"
        f"sys.exit({exit_code})\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], timeout=30)
    assert proc.returncode == exit_code
