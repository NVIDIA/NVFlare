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
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.process_test_utils import OwnedProcesses
from tests.timing_utils import wait_for

_TEMPLATE = Path(__file__).resolve().parents[3] / "nvflare" / "lighter" / "templates" / "master_template.yml"


@pytest.fixture
def server_kit(tmp_path):
    templates = yaml.safe_load(_TEMPLATE.read_text())
    startup = tmp_path / "kit" / "startup"
    startup.mkdir(parents=True)
    startup.parent.joinpath("local").mkdir()
    sub_start = templates["sub_start_sh"]
    for key, value in {
        "type": "server",
        "app_name": "server_train",
        "cln_uid": "",
        "org_name": "org",
        "config_folder": "config",
    }.items():
        sub_start = sub_start.replace("{~~" + key + "~~}", value)
    for filename, content in {"start.sh": templates["start_svr_sh"], "sub_start.sh": sub_start}.items():
        script = startup / filename
        script.write_text(content)
        script.chmod(0o755)

    tools = tmp_path / "bin"
    tools.mkdir()
    child = tools / "python3"
    child.write_text(
        f"#!{sys.executable}\n"
        "import os, signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "if sys.argv[1] == '-c':\n"
        "    copier = os.getenv('SERVER_STUB_COPIER')\n"
        "    if copier and Path(sys.argv[3]).name == 'server-stderr.log':\n"
        "        os.execv(sys.executable, [sys.executable, copier, sys.argv[3]])\n"
        "    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
        "def terminate(*_):\n"
        "    os.write(2, b'server received TERM\\n')\n"
        "    raise SystemExit(42)\n"
        "def interrupt(*_):\n"
        "    os.write(2, b'server received INT\\n')\n"
        "    raise SystemExit(130)\n"
        "if os.getenv('SERVER_STUB_CHECK_INT'):\n"
        "    assert signal.getsignal(signal.SIGINT) != signal.SIG_IGN\n"
        "    signal.signal(signal.SIGINT, interrupt)\n"
        "signal.signal(signal.SIGTERM, terminate)\n"
        "holder_ready = os.getenv('SERVER_STUB_HOLDER_READY')\n"
        "if holder_ready:\n"
        "    hold = 'from pathlib import Path; import sys, time; Path(sys.argv[1]).touch(); time.sleep(60)'\n"
        "    subprocess.Popen([sys.executable, '-c', hold, holder_ready], stdout=subprocess.DEVNULL)\n"
        "os.write(2, f'native stderr {os.getpid()}\\n'.encode())\n"
        "print(f'server stdout {os.getpid()}', flush=True)\n"
        "exit_signal = os.getenv('SERVER_STUB_EXIT_FILE')\n"
        "while not exit_signal or not Path(exit_signal).exists():\n"
        "    time.sleep(0.05)\n"
        "raise SystemExit(int(os.getenv('SERVER_STUB_EXIT_STATUS', '0')))\n"
    )
    child.chmod(0o755)
    workspace = tmp_path / "runtime workspace"
    env = {**os.environ, "PATH": str(tools) + os.pathsep + os.environ["PATH"], "NVFL_WORKSPACE": str(workspace)}
    return startup, workspace, env


def test_server_start_copies_native_stderr_on_start_and_restart(server_kit, tmp_path):
    startup, workspace, env = server_kit
    console_path = tmp_path / "console.log"
    stderr_path = workspace / "server-stderr.log"

    def saw_starts(count):
        if not stderr_path.exists():
            return False
        stderr = stderr_path.read_text()
        console = console_path.read_text()
        pids = stderr.splitlines()
        return len(pids) == count and all(line in console for line in pids) and console.count("server stdout") == count

    with OwnedProcesses() as owner, console_path.open("w") as console:
        launcher = owner.start([str(startup / "start.sh")], env=env, stdout=console, stderr=subprocess.STDOUT)
        assert launcher.wait(timeout=20) == 0
        wait_for(lambda: saw_starts(1), timeout=25, message="server startup did not preserve stderr in both streams")
        owner.capture(include_orphans=True)
        first = stderr_path.read_text()
        assert "server stdout" not in first
        (workspace / "restart.fl").touch()
        wait_for(lambda: saw_starts(2), timeout=30, message="server restart did not append native stderr")
        lines = stderr_path.read_text().splitlines()
        assert lines[0] == first.strip()
        assert lines[1] != lines[0]


@pytest.mark.parametrize("destination", ["file", "directory", "fifo"])
def test_server_once_preserves_stderr(server_kit, tmp_path, destination):
    startup, workspace, env = server_kit
    path = workspace / "server-stderr.log"
    if destination == "directory":
        path.mkdir(parents=True)
    elif destination == "fifo":
        workspace.mkdir()
        os.mkfifo(path)

    stdout_path, stderr_path = tmp_path / "stdout", tmp_path / "stderr"
    exit_signal = tmp_path / "exit"
    with OwnedProcesses() as owner, stdout_path.open("w") as out, stderr_path.open("w") as err:
        process = owner.start(
            [str(startup / "sub_start.sh"), "--once"],
            env={**env, "SERVER_STUB_EXIT_FILE": str(exit_signal)},
            stdout=out,
            stderr=err,
        )
        wait_for(
            lambda: "native stderr" in stderr_path.read_text(), timeout=20, message="missing server console stderr"
        )
        if destination == "file":
            wait_for(lambda: path.exists() and "native stderr" in path.read_text(), timeout=10)
        exit_signal.touch()
        assert process.wait(timeout=10) == 0

    assert "server stdout" in stdout_path.read_text()
    if destination == "file":
        assert path.read_text() == stderr_path.read_text()
    else:
        assert "server-stderr.log" in stderr_path.read_text()


@pytest.mark.parametrize(
    "mode, terminate, status", [("--once", False, 23), ("--once", True, 42), ("--foreground", True, 0)]
)
def test_server_waits_for_stderr_copy(server_kit, tmp_path, mode, terminate, status):
    startup, workspace, env = server_kit
    copier = tmp_path / "copier.py"
    copier.write_text(
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "first_line = sys.stdin.buffer.readline()\n"
        "Path(os.environ['COPIER_READY']).touch()\n"
        "data = first_line + sys.stdin.buffer.read()\n"
        "Path(os.environ['COPIER_EOF']).touch()\n"
        "while not Path(os.environ['COPIER_RELEASE']).exists():\n"
        "    time.sleep(0.05)\n"
        "with open(sys.argv[1], 'ab') as output:\n"
        "    output.write(data)\n"
        "sys.stdout.buffer.write(data)\n"
    )
    ready, eof, release, exit_signal = (tmp_path / name for name in ("ready", "eof", "release", "exit"))
    console_path = tmp_path / "stderr"
    with OwnedProcesses() as owner, console_path.open("w") as console:
        process = owner.start(
            [str(startup / "sub_start.sh"), mode],
            env={
                **env,
                "SERVER_STUB_COPIER": str(copier),
                "COPIER_READY": str(ready),
                "COPIER_EOF": str(eof),
                "COPIER_RELEASE": str(release),
                "SERVER_STUB_EXIT_FILE": str(exit_signal),
                "SERVER_STUB_EXIT_STATUS": "23",
            },
            stdout=console if mode == "--foreground" else subprocess.DEVNULL,
            stderr=console,
        )
        try:
            wait_for(ready.exists, timeout=10, message="stderr copier did not receive the first line")
            if mode == "--foreground":
                pid_marker = workspace / "pid.fl"
                wait_for(
                    lambda: pid_marker.exists() and pid_marker.read_text().strip().isdigit(),
                    timeout=10,
                    message="supervisor did not record server PID",
                )
                server_pid = pid_marker.read_text().strip()
            if terminate:
                process.send_signal(signal.SIGTERM)
            else:
                exit_signal.touch()
            wait_for(eof.exists, timeout=10, message="stderr copier did not see the server exit")
            with pytest.raises(subprocess.TimeoutExpired):
                process.wait(timeout=0.5)
        finally:
            release.touch()
        assert process.wait(timeout=10) == status

    captured = (workspace / "server-stderr.log").read_text()
    assert "native stderr" in captured
    assert ("server received TERM" in captured) is terminate
    if mode == "--once":
        assert captured == console_path.read_text()
    else:
        assert captured.startswith(f"native stderr {server_pid}\n")
        assert captured in console_path.read_text()


@pytest.mark.parametrize("mode, status", [("--once", 42), ("--foreground", 0)])
def test_server_bounds_stderr_drain_when_child_keeps_pipe_open(server_kit, tmp_path, mode, status):
    startup, workspace, env = server_kit
    holder_ready = tmp_path / "holder-ready"
    console_path = tmp_path / "console"
    stderr_path = workspace / "server-stderr.log"
    with OwnedProcesses() as owner, console_path.open("w") as console:
        process = owner.start(
            [str(startup / "sub_start.sh"), mode],
            env={**env, "SERVER_STUB_HOLDER_READY": str(holder_ready)},
            stdout=console,
            stderr=console,
        )
        wait_for(holder_ready.exists, timeout=15, message="child did not inherit the stderr pipe")
        wait_for(lambda: stderr_path.exists() and "native stderr" in stderr_path.read_text(), timeout=15)
        if mode == "--foreground":
            wait_for(lambda: "new pid " in console_path.read_text(), timeout=15)
        owner.capture()
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=12) == status

    assert "server received TERM" in stderr_path.read_text()


@pytest.mark.parametrize("mode, status", [("--once", 42), ("--foreground", 0)])
def test_server_records_final_stderr_when_console_stalls(server_kit, tmp_path, mode, status):
    startup, workspace, env = server_kit
    console_path = tmp_path / "console"
    stderr_path = workspace / "server-stderr.log"
    read_fd, write_fd = os.pipe()
    seen = bytearray()

    def received_startup():
        try:
            seen.extend(os.read(read_fd, 65536))
        except BlockingIOError:
            pass
        return b"native stderr" in seen and (mode != "--foreground" or b"new pid " in seen)

    with (
        OwnedProcesses() as owner,
        console_path.open("w") as console,
        os.fdopen(read_fd, "rb"),
        os.fdopen(write_fd, "wb") as collector,
    ):
        os.set_blocking(read_fd, False)
        process = owner.start(
            [str(startup / "sub_start.sh"), mode],
            env=env,
            stdout=collector if mode == "--foreground" else console,
            stderr=collector if mode == "--once" else console,
        )
        wait_for(received_startup, timeout=15, message="stderr copier did not forward startup output")
        os.set_blocking(write_fd, False)
        for chunk in (b"x" * 4096, b"x"):
            with pytest.raises(BlockingIOError):
                while True:
                    os.write(write_fd, chunk)
        os.set_blocking(write_fd, True)

        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=12) == status

    assert "server received TERM" in stderr_path.read_text()


def test_foreground_uses_console_if_fifo_setup_fails(server_kit, tmp_path):
    startup, workspace, env = server_kit
    mkfifo = tmp_path / "bin" / "mkfifo"
    mkfifo.write_text("#!/bin/sh\nexit 1\n")
    mkfifo.chmod(0o755)
    console_path = tmp_path / "console"
    pid_path = workspace / "pid.fl"
    with OwnedProcesses() as owner, console_path.open("w") as console:
        process = owner.start(
            [str(startup / "sub_start.sh"), "--foreground"],
            env=env,
            stdout=console,
            stderr=subprocess.STDOUT,
        )
        wait_for(
            lambda: pid_path.exists()
            and pid_path.read_text().strip().isdigit()
            and f"native stderr {pid_path.read_text().strip()}\n" in console_path.read_text(),
            timeout=15,
            message="supervisor did not record the Python child's PID",
        )
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=12) == 0

    assert "server received TERM" in console_path.read_text()
    assert not (workspace / "server-stderr.log").read_text()


def test_server_once_forwards_sigint(server_kit, tmp_path):
    startup, workspace, env = server_kit
    stderr_path = workspace / "server-stderr.log"
    with OwnedProcesses() as owner:
        process = owner.start(
            # Bash cannot trap SIGINT if it was ignored when Bash started.
            # Establish the signal baseline in the child without changing pytest's handler.
            [
                sys.executable,
                "-c",
                "import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); "
                "os.execv(sys.argv[1], sys.argv[1:])",
                str(startup / "sub_start.sh"),
                "--once",
            ],
            env={**env, "SERVER_STUB_CHECK_INT": "1"},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        wait_for(lambda: stderr_path.exists() and "native stderr" in stderr_path.read_text(), timeout=15)
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=12) == 130

    assert "server received INT" in stderr_path.read_text()
