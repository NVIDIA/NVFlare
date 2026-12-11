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

import os
import subprocess
import sys
import threading
import time
import uuid

import pytest

from nvflare.client.cell.bootstrap import (
    BOOTSTRAP_SCHEMA_VERSION,
    EXTERNAL_PROCESS_EXECUTION_MODE,
    BootstrapKey,
    write_bootstrap_config,
)
from nvflare.client.cell.defs import CHANNEL, MsgKey, Topic
from nvflare.fuel.f3.cellnet.cell import Cell
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellReturnCode
from nvflare.fuel.f3.cellnet.utils import make_reply as make_cell_reply
from nvflare.fuel.utils.network_utils import get_open_ports
from tests.timing_utils import PROCESS_STARTUP_TIMEOUT


def _wait_for_listener(cell: Cell, timeout: float = 10.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        url = cell.get_internal_listener_url()
        if url:
            return url.replace("localhost", "127.0.0.1")
        time.sleep(0.05)
    raise AssertionError(f"Cell {cell.get_fqcn()} did not create an internal listener")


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


@pytest.mark.parametrize("exit_code", [0, 3])
def test_launched_cell_client_api_exits_without_shutdown(exit_code, tmp_path):
    identity = uuid.uuid4().hex[:8]
    server_url = f"tcp://127.0.0.1:{get_open_ports(1)[0]}"
    cj_fqcn = f"site-1_{identity}.job-1"
    trainer_fqcn = f"{cj_fqcn}.client_api_trainer_1"

    session_ready = threading.Event()

    def _handle_hello(_request):
        return make_cell_reply(
            CellReturnCode.OK,
            body={
                MsgKey.REPLY_TOPIC: Topic.HELLO_ACCEPTED,
                MsgKey.SESSION_ID: "session-exit-test",
                MsgKey.JOB_ID: "job-1",
                MsgKey.SITE_NAME: "site-1",
                MsgKey.HEARTBEAT_INTERVAL: 5.0,
                MsgKey.HEARTBEAT_TIMEOUT: 0.0,
                MsgKey.SECURE_MODE: False,
            },
        )

    def _handle_session_ready(_request):
        session_ready.set()
        return make_cell_reply(
            CellReturnCode.OK,
            body={MsgKey.REPLY_TOPIC: Topic.SESSION_READY, MsgKey.SESSION_ID: "session-exit-test"},
        )

    cells = []
    try:
        server = Cell(
            fqcn=f"server-{identity}",
            root_url=server_url,
            secure=False,
            credentials={},
        )
        server.start()
        cells.append(server)
        cj_cell = Cell(
            fqcn=cj_fqcn,
            root_url=server_url,
            secure=False,
            credentials={},
            create_internal_listener=True,
        )
        cj_cell.register_request_cb(channel=CHANNEL, topic=Topic.HELLO, cb=_handle_hello)
        cj_cell.register_request_cb(channel=CHANNEL, topic=Topic.SESSION_READY, cb=_handle_session_ready)
        cj_cell.start()
        cells.append(cj_cell)
        connect_url = _wait_for_listener(cj_cell)
        bootstrap_path = str(tmp_path / "bootstrap.json")
        write_bootstrap_config(
            bootstrap_path,
            {
                BootstrapKey.SCHEMA_VERSION: BOOTSTRAP_SCHEMA_VERSION,
                BootstrapKey.EXECUTION_MODE: EXTERNAL_PROCESS_EXECUTION_MODE,
                BootstrapKey.CONNECT_URL: connect_url,
                BootstrapKey.CJ_FQCN: cj_fqcn,
                BootstrapKey.TRAINER_FQCN: trainer_fqcn,
                BootstrapKey.LAUNCH_TOKEN: "test-token",
                BootstrapKey.JOB_ID: "job-1",
                BootstrapKey.SITE_NAME: "site-1",
            },
        )
        script = (
            "import sys\n"
            "from nvflare.client.cell.api import CellClientAPI\n"
            f"client_api = CellClientAPI({bootstrap_path!r})\n"
            "client_api.init()\n"
            f"sys.exit({exit_code})\n"
        )
        env = os.environ.copy()
        env.pop("RANK", None)
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=PROCESS_STARTUP_TIMEOUT)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
            pytest.fail(f"trainer subprocess timed out\nstdout:\n{stdout}\nstderr:\n{stderr}")
        assert proc.returncode == exit_code, f"stdout:\n{stdout}\nstderr:\n{stderr}"
        assert session_ready.is_set()
    finally:
        for cell in reversed(cells):
            cell.stop()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_fork_worker_exits_without_touching_parent_api_or_deadlocking():
    script = (
        "import os, signal, sys, threading, time\n"
        "from nvflare.client.cell import api\n"
        "class ParentAPI:\n"
        "    def shutdown(self):\n"
        "        raise SystemExit(99)\n"
        "parent_api = ParentAPI()\n"
        "api._register_launched_api(parent_api)\n"
        "locked = threading.Event()\n"
        "release = threading.Event()\n"
        "def hold_lock():\n"
        "    with api._active_launched_apis_lock:\n"
        "        locked.set()\n"
        "        release.wait(timeout=10.0)\n"
        "t = threading.Thread(target=hold_lock, daemon=True)\n"
        "t.start()\n"
        "assert locked.wait(timeout=5.0)\n"
        "read_fd, write_fd = os.pipe()\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    os.close(read_fd)\n"
        "    class ChildAPI:\n"
        "        def shutdown(self):\n"
        "            os.write(write_fd, b'child_shutdown\\n')\n"
        "            os.close(write_fd)\n"
        "    api._register_launched_api(ChildAPI())\n"
        "    sys.exit(0)\n"
        "os.close(write_fd)\n"
        "release.set()\n"
        "t.join(timeout=5.0)\n"
        "deadline = time.monotonic() + 5.0\n"
        "status = None\n"
        "while time.monotonic() < deadline:\n"
        "    waited_pid, waited_status = os.waitpid(pid, os.WNOHANG)\n"
        "    if waited_pid == pid:\n"
        "        status = waited_status\n"
        "        break\n"
        "    time.sleep(0.05)\n"
        "if status is None:\n"
        "    os.kill(pid, signal.SIGKILL)\n"
        "    _, status = os.waitpid(pid, 0)\n"
        "    os.close(read_fd)\n"
        "    raise AssertionError('forked child timed out')\n"
        "marker = os.read(read_fd, 64)\n"
        "os.close(read_fd)\n"
        "api._unregister_launched_api(parent_api)\n"
        "assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status\n"
        "assert marker == b'child_shutdown\\n', marker\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], timeout=PROCESS_STARTUP_TIMEOUT, capture_output=True, text=True
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
