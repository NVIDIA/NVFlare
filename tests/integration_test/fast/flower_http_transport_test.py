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

"""Real socket and process lifecycle contracts; no Flower installation needed."""

import http.client
import json
import os
import queue
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from unittest.mock import MagicMock, patch

import psutil
import pytest

from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.app_common.tie.process_mgr import CommandDescriptor
from nvflare.app_opt.flower import http_transport
from nvflare.app_opt.flower.http_transport import (
    FleetHttpClient,
    FleetHttpServer,
    HttpError,
    _FleetHandler,
    _RequestReader,
    http_response,
)
from nvflare.app_opt.flower.process import FlowerProcessManager
from nvflare.private.fed.resource_stats import cpu_consumed
from tests.process_test_utils import OwnedProcesses, process_running
from tests.timing_utils import PROCESS_STARTUP_TIMEOUT, ManualClock, ThreadGroup, wait_for


def envelope(path, body=b""):
    value = Shareable()
    value.update(
        method="POST",
        path=path,
        body=body,
        headers={"content-type": "application/protobuf", "flwr-signature": "opaque-signature"},
    )
    return value


@pytest.fixture
def server_factory():
    servers = []

    def create(callback, **kwargs):
        server = FleetHttpServer(callback, **kwargs)
        servers.append(server)
        server.start()
        return server

    yield create
    for server in reversed(servers):
        server.close()


@pytest.fixture
def request_reads(monkeypatch):
    """Observe received bytes before advancing policy time or closing the server."""
    received = queue.Queue()
    readinto = _RequestReader.readinto

    def observe(reader, buffer):
        size = readinto(reader, buffer)
        received.put(size)
        return size

    monkeypatch.setattr(_RequestReader, "readinto", observe)

    def wait_for_bytes(count):
        deadline = time.monotonic() + 10
        while count > 0:
            count -= received.get(timeout=max(0, deadline - time.monotonic()))

    return wait_for_bytes


@pytest.mark.parametrize(
    "phase,path",
    [
        ("request-line", "/v1/fleet/get-run"),
        ("headers", "/v1/fleet/get-run"),
        ("body", "/v1/fleet/get-run"),
        ("body", "/v1/fleet/push-object"),
    ],
)
def test_trickled_request_expires_and_releases_capacity(server_factory, request_reads, monkeypatch, phase, path):
    clock = ManualClock()
    monkeypatch.setattr(http_transport, "time", clock)
    seen = []

    def forward(req):
        seen.append(req)
        return http_response(200, b"ok")

    server = server_factory(forward)
    server._slots = threading.BoundedSemaphore(1)
    server.bulk_slots = threading.BoundedSemaphore(1)
    server.control_slots = threading.BoundedSemaphore(1)
    content_type = b"Content-Type: application/protobuf\r\n"
    request_headers = f"POST {path} HTTP/1.1\r\n".encode() + content_type
    if phase == "request-line":
        chunks = [b"POST /v1/fleet/get-", b"r", b"u", b"n HTTP/1.1\r\n" + content_type + b"Content-Length: 0\r\n\r\n"]
    elif phase == "headers":
        chunks = [request_headers + b"Content-Length: ", b"0", b"0", b"0\r\n\r\n"]
    else:
        chunks = [request_headers + b"Content-Length: 4\r\n\r\na", b"b", b"c", b"d"]
    # Completing this valid request also bounds the negative case: without the
    # total deadline it is forwarded, rather than leaving a test worker blocked.
    with socket.create_connection(("127.0.0.1", server.server_port), timeout=5) as conn:
        for index, chunk in enumerate(chunks):
            if index:
                clock.advance(11 if index == 3 else 10)
            conn.sendall(chunk)
            if index < 3:
                request_reads(len(chunk))
        response = bytearray()
        while True:
            chunk = conn.recv(4096)
            if not chunk:
                break
            response.extend(chunk)
    if phase == "body":
        assert response.startswith(b"HTTP/1.1 504")
    else:
        assert not response
    assert not seen
    wait_for(lambda: not server._sockets)
    client = FleetHttpClient(server.address)
    try:
        assert client.send(envelope(path))["status"] == 200
        assert len(seen) == 1
    finally:
        client.close()


def test_binary_roundtrip_and_error_semantics(server_factory):
    seen = []

    def forward(req):
        seen.append(req)
        return http_response(429, req["body"], {"retry-after": "7", "content-type": "application/protobuf"})

    server = server_factory(forward)
    client = FleetHttpClient(server.address)
    try:
        payload = bytes(range(256)) * (32 * 1024)  # 8 MiB, above the old default gRPC limit
        result = client.send(envelope("/v1/fleet/push-object", payload))
        assert result["status"] == 429
        assert result["body"] == payload
        assert result["headers"]["retry-after"] == "7"
        assert len(seen) == 1  # an HTTP error must not cause a hidden retry
        assert seen[0]["headers"]["flwr-signature"] == "opaque-signature"
    finally:
        client.close()


@pytest.mark.parametrize(
    "path,method,body,headers,status",
    [
        ("/v1/control/start-run", "POST", b"", {}, 404),
        ("/v1/fleet/get-run", "GET", b"", {}, 405),
        ("/v1/fleet/get-run", "POST", b"x" * 33, {}, 413),
        ("/v1/fleet/get-run", "POST", b"", {"Transfer-Encoding": "chunked", "Content-Length": "0"}, 400),
        ("/v1/fleet/get-run", "POST", b"", {"Content-Type": "application/json"}, 415),
    ],
)
def test_invalid_local_requests_never_forward(server_factory, path, method, body, headers, status):
    seen = []
    server = server_factory(lambda req: seen.append(req), max_message_bytes=32)
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        conn.request(method, path, body, headers)
        response = conn.getresponse()
        assert response.status == status
        response.read()
        assert not seen
    finally:
        conn.close()


@pytest.mark.parametrize("lengths", [[], ["0", "0"], ["invalid"]])
def test_missing_or_ambiguous_content_length_is_411(server_factory, lengths):
    seen = []
    server = server_factory(lambda req: seen.append(req))
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        conn.putrequest("POST", "/v1/fleet/get-run")
        for length in lengths:
            conn.putheader("Content-Length", length)
        conn.endheaders()
        response = conn.getresponse()
        assert response.status == 411
        response.read()
        assert not seen
    finally:
        conn.close()


def test_heartbeat_progresses_while_bulk_workers_are_blocked(server_factory):
    entered = [threading.Event() for _ in range(4)]
    release = threading.Event()
    lock = threading.Lock()
    counter = 0

    def forward(req):
        nonlocal counter
        if req["path"] == "/v1/fleet/pull-object":
            with lock:
                index = counter
                counter += 1
            entered[index].set()
            release.wait()
        return http_response(200, b"ok")

    server = server_factory(forward)
    client = FleetHttpClient(server.address)
    try:
        with ThreadGroup(release) as workers:
            for _ in entered:
                workers.start(client.send, envelope("/v1/fleet/pull-object"))
            assert all(event.wait(10) for event in entered)
            assert client.send(envelope("/v1/fleet/pull-object"))["status"] == 503
            assert client.send(envelope("/v1/fleet/send-node-heartbeat"))["body"] == b"ok"
    finally:
        release.set()
        client.close()


def test_bulk_response_writes_keep_slots_and_heartbeat_capacity(server_factory):
    # Gate the response-body write itself, after forwarding has returned. This
    # models socket backpressure without relying on OS buffer sizes or sleeps.
    entered = [threading.Event() for _ in range(4)]
    release = threading.Event()
    lock = threading.Lock()
    body_size = 8 * 1024 * 1024
    forwarded = 0
    writes = 0

    class GatedWriter:
        def __init__(self, writer):
            self.writer = writer

        def __getattr__(self, name):
            return getattr(self.writer, name)

        def write(self, data):
            nonlocal writes
            if len(data) == body_size:
                with lock:
                    index = writes
                    writes += 1
                entered[index].set()
                release.wait()
            return self.writer.write(data)

    class Handler(_FleetHandler):
        def setup(self):
            super().setup()
            self.wfile = GatedWriter(self.wfile)

    def forward(req):
        nonlocal forwarded
        if req["path"] == "/v1/fleet/pull-object":
            with lock:
                forwarded += 1
                index = forwarded
            if index <= 4:
                return http_response(200, b"x" * body_size)
        # A wrongly admitted fifth bulk request returns promptly, so the old
        # implementation fails the assertion without waiting for a write gate.
        return http_response(200, b"ok")

    server = server_factory(forward)
    server.RequestHandlerClass = Handler
    client = FleetHttpClient(server.address)

    def receive_body():
        reply = client.send(envelope("/v1/fleet/pull-object"))
        assert reply["status"] == 200
        assert reply["body"] == b"x" * body_size

    try:
        with ThreadGroup(release) as workers:
            for _ in entered:
                workers.start(receive_body)
            assert all(event.wait(10) for event in entered)
            assert client.send(envelope("/v1/fleet/pull-object"))["status"] == 503
            assert client.send(envelope("/v1/fleet/send-node-heartbeat"))["body"] == b"ok"
            assert forwarded == 4
        assert client.send(envelope("/v1/fleet/pull-object"))["body"] == b"ok"
    finally:
        release.set()
        client.close()


@pytest.mark.parametrize(
    "partial_request",
    [
        b"POST /v1/fleet/",
        b"POST /v1/fleet/get-run HTTP/1.1\r\nContent-Length: ",
        b"POST /v1/fleet/get-run HTTP/1.1\r\nContent-Length: 1000\r\n\r\n",
    ],
)
def test_close_unblocks_partial_http_request(server_factory, request_reads, partial_request):
    server = server_factory(lambda req: http_response(200))
    with socket.create_connection(("127.0.0.1", server.server_port), timeout=5) as conn:
        conn.sendall(partial_request)
        request_reads(len(partial_request))
        start = time.monotonic()
        with ThreadGroup() as workers:
            worker = workers.start(server.close)
            worker.join(5)
            assert not worker.is_alive()
        assert time.monotonic() - start < 5
        assert not server._sockets


@pytest.fixture
def flower_process_factory(tmp_path):
    if os.name != "posix":
        pytest.skip("Flower integration requires POSIX process groups")
    ctx = MagicMock(spec=FLContext)
    ctx.get_engine.return_value.get_workspace.return_value.get_run_dir.return_value = str(tmp_path)
    # A separate marker owns even children orphaned before readiness. Harness
    # cleanup must not depend on the product's stop() or descendant tracking.
    owner = OwnedProcesses(grace=1, process_factory=subprocess.Popen)
    managers = []

    def popen(args, **kwargs):
        kwargs.pop("start_new_session")
        return owner.start(args, **kwargs)

    def create(code):
        manager = FlowerProcessManager(
            CommandDescriptor(shlex.join([sys.executable, "-c", code]), log_stdout=False, log_file_name="process.log")
        )
        managers.append(manager)
        with patch("nvflare.app_opt.flower.process.subprocess.Popen", side_effect=popen):
            manager.start(ctx)
        return manager

    try:
        yield create, managers
    finally:
        errors = []

        def attempt(action):
            try:
                action()
            except Exception as error:
                errors.append(error)

        attempt(owner.close)
        for manager in managers:
            manager._monitor_stop.set()
            manager._log_stop.set()
        for manager in managers:
            for thread in (manager._monitor, manager._log_writer):
                if thread and thread.ident is not None:
                    attempt(lambda thread=thread: thread.join(timeout=10))
                    if thread.is_alive():
                        errors.append(AssertionError("test-owned Flower thread survived cleanup"))
            if manager.process:
                attempt(lambda: manager.process.wait(timeout=10))
                attempt(manager.process.stdout.close)
            if manager._guard:
                attempt(manager._guard.stdin.close)
                attempt(manager._guard.stdout.close)
            if manager.log_file:
                attempt(manager.log_file.close)
        if errors:
            raise RuntimeError(f"Flower test cleanup failed: {errors}") from errors[0]


@pytest.fixture
def detached_flower_factory(flower_process_factory, tmp_path):
    factory, _ = flower_process_factory

    def create(*, clear_marker=False, count=1):
        parent_code = "import os,subprocess,sys,time; env=os.environ.copy(); "
        if clear_marker:
            parent_code += "env.pop('NVFLARE_FLOWER_PROCESS_OWNER',None); "
        ready_dir = tmp_path / f"children-{time.monotonic_ns()}"
        ready_dir.mkdir()
        ready_files = [ready_dir / f"child-{i}.pid" for i in range(count)]
        for ready in ready_files:
            child_code = (
                "import os,signal,sys,time; from pathlib import Path; "
                "signal.signal(signal.SIGTERM,signal.SIG_IGN); "
                "sys.stdout.write('detached log tail'); sys.stdout.flush(); "
                + f"Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(300)"
            )
            parent_code += f"subprocess.Popen([sys.executable,'-c',{child_code!r}],env=env,start_new_session=True); "
        manager = factory(parent_code + "time.sleep(300)")
        children = []
        for ready in ready_files:
            wait_for(
                lambda ready=ready: ready.exists() and ready.read_text().isdigit(),
                timeout=PROCESS_STARTUP_TIMEOUT,
                message=f"Detached Flower worker did not publish its PID to {ready}",
            )
            children.append(psutil.Process(int(ready.read_text())))
        return manager, children

    return create


@pytest.mark.parametrize("scenario", ["running", "parent-exited", "unobserved-parent-exit"])
def test_stops_owned_detached_descendant(detached_flower_factory, monkeypatch, scenario):
    accountant = cpu_consumed.CpuConsumedAccountant()
    monkeypatch.setattr(cpu_consumed, "_active", accountant)
    if scenario == "unobserved-parent-exit":
        # Force the window where a worker is orphaned before any tree snapshot.
        monkeypatch.setattr(FlowerProcessManager, "_monitor_descendants", lambda self: self._monitor_stop.wait())
    manager, (child,) = detached_flower_factory(clear_marker=scenario == "parent-exited")
    assert process_running(child)
    if scenario == "parent-exited":
        # Clearing the marker makes this exercise retained identity ownership.
        wait_for(lambda: child in manager._owned_descendants())
    if scenario != "running":
        manager.process.kill()
        manager.process.wait(timeout=10)
        assert process_running(child)
    manager.stop(timeout=0.2)
    assert manager.process.poll() is not None
    wait_for(lambda: not process_running(child))
    assert not manager._monitor.is_alive()
    assert not manager._log_writer.is_alive()
    assert manager.process.stdout.closed
    assert manager.log_file is None
    assert manager.stop(timeout=0.2) == manager.process.returncode
    cpu = accountant.finish()
    assert cpu["status"] == "partial" and cpu["issues"] == ["attribution_incomplete"]
    assert cpu["cpu_seconds"] >= 0


def test_failed_worker_cleanup_releases_log_reader(detached_flower_factory, tmp_path):
    manager, (blocked, other) = detached_flower_factory(count=2)
    wait_for(lambda: blocked in manager._owned_descendants() and other in manager._owned_descendants())
    manager.process.kill()
    manager.process.wait(timeout=10)
    kill = psutil.Process.kill

    def deny_one_worker(process):
        if process == blocked:
            raise psutil.AccessDenied(process.pid)
        return kill(process)

    with patch.object(psutil.Process, "kill", deny_one_worker):
        with pytest.raises(RuntimeError, match="Flower process cleanup failed"):
            manager.stop(timeout=0.2)
    # The independent guard gets a second chance even if in-process cleanup fails.
    wait_for(lambda: not process_running(blocked))
    wait_for(lambda: not process_running(other))
    assert not manager._monitor.is_alive()
    assert not manager._log_writer.is_alive()
    assert manager.process.stdout.closed
    assert manager.log_file is None
    assert "detached log tail" in (tmp_path / "process.log").read_text()


@pytest.mark.parametrize("target", ["_monitor_descendants", "_write_log"])
def test_flower_thread_start_failure_cleans_up_process(flower_process_factory, target):
    factory, managers = flower_process_factory
    start = threading.Thread.start

    def fail_log_start(thread):
        if thread._target.__name__ == target:
            raise RuntimeError("intentional thread start failure")
        return start(thread)

    with patch.object(threading.Thread, "start", fail_log_start):
        with pytest.raises(RuntimeError, match="intentional thread start failure"):
            factory("import time; time.sleep(300)")
    manager = managers[0]
    assert manager.process.poll() is not None
    assert not manager._monitor.is_alive()
    assert manager._log_writer is None or not manager._log_writer.is_alive()
    assert manager.process.stdout.closed
    assert manager.log_file is None


def test_flower_cleanup_leaves_another_jobs_orphan_alive(detached_flower_factory):
    first, (first_child,) = detached_flower_factory()
    second, (second_child,) = detached_flower_factory()
    for manager in (first, second):
        manager.process.kill()
        manager.process.wait(timeout=10)
    first.stop(timeout=0.2)
    wait_for(lambda: not process_running(first_child))
    assert process_running(second_child)
    second.stop(timeout=0.2)
    wait_for(lambda: not process_running(second_child))


def test_flower_cleanup_finds_worker_spawned_during_shutdown(flower_process_factory, tmp_path, monkeypatch):
    factory, _ = flower_process_factory
    monkeypatch.setattr(FlowerProcessManager, "_monitor_descendants", lambda self: self._monitor_stop.wait())
    ready, late_ready = tmp_path / "worker.pid", tmp_path / "late.pid"
    late_code = (
        "import os,time; from pathlib import Path; "
        + f"Path({str(late_ready)!r}).write_text(str(os.getpid())); time.sleep(300)"
    )
    worker_code = (
        "import os,signal,subprocess,sys,time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM,signal.SIG_IGN); "
        + f"signal.signal(signal.SIGUSR1,lambda *_: subprocess.Popen([sys.executable,'-c',{late_code!r}],start_new_session=True)); "
        + f"Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(300)"
    )
    manager = factory(
        "import subprocess,sys,time; "
        + f"subprocess.Popen([sys.executable,'-c',{worker_code!r}],start_new_session=True); time.sleep(300)"
    )
    wait_for(
        lambda: ready.exists() and ready.read_text().isdigit(),
        timeout=PROCESS_STARTUP_TIMEOUT,
        message=f"Detached Flower worker did not publish its PID to {ready}",
    )
    worker = psutil.Process(int(ready.read_text()))
    manager.process.kill()
    manager.process.wait(timeout=10)
    kill = psutil.Process.kill
    spawned = []

    def spawn_before_kill(process):
        if process == worker and not spawned:
            process.send_signal(signal.SIGUSR1)
            wait_for(
                lambda: late_ready.exists() and late_ready.read_text().isdigit(),
                timeout=PROCESS_STARTUP_TIMEOUT,
                message=f"Flower worker launched during cleanup did not publish its PID to {late_ready}",
            )
            spawned.append(psutil.Process(int(late_ready.read_text())))
        return kill(process)

    with patch.object(psutil.Process, "kill", spawn_before_kill):
        # This functional case launches an interpreter inside the kill hook;
        # its completion budget must include startup under CI contention.
        manager.stop(timeout=PROCESS_STARTUP_TIMEOUT)
    assert spawned
    wait_for(lambda: not process_running(spawned[0]))
    assert not manager._monitor.is_alive()
    assert not manager._log_writer.is_alive()


def test_flower_log_reader_preserves_output(flower_process_factory, tmp_path):
    factory, _ = flower_process_factory
    output = "Flower log: \N{SNOWMAN}\n" * 16384 + "partial final line \N{SNOWMAN}"
    manager = factory("import sys; sys.stdout.write('Flower log: \\u2603\\n' * 16384 + 'partial final line \\u2603')")
    manager.process.wait(timeout=30)
    manager.stop(timeout=0.2)
    assert (tmp_path / "process.log").read_text() == output


def test_truncated_protobuf_is_not_reframed_as_success():
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    listener.settimeout(10)
    client = FleetHttpClient(f"127.0.0.1:{listener.getsockname()[1]}")

    def upstream():
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(10)
            headers = b""
            while b"\r\n\r\n" not in headers:
                chunk = conn.recv(4096)
                assert chunk
                headers += chunk
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\n\x08\x01")

    try:
        with ThreadGroup() as workers:
            workers.start(upstream)
            with pytest.raises(HttpError, match="Incomplete SuperLink response") as error:
                client.send(envelope("/v1/fleet/get-run"))
            assert error.value.status == 502
    finally:
        client.close()
        listener.close()


@pytest.mark.parametrize("exit_kind", ["sigkill", "exit"])
def test_guard_cleans_flower_tree_when_nvflare_job_dies(tmp_path, exit_kind):
    if os.name != "posix":
        pytest.skip("Flower integration requires POSIX process groups")
    with (tmp_path / "job.log").open("w+") as log, OwnedProcesses(grace=2) as owner:
        job = owner.start(
            [
                sys.executable,
                "-c",
                "from tests.flower_process_test_utils import guarded_job; " f"guarded_job({str(tmp_path)!r})",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        ready = tmp_path / "ready.json"
        wait_for(lambda: ready.exists() and ready.read_text().endswith("}"), timeout=60)
        pids = json.loads(ready.read_text())
        processes = [psutil.Process(pid) for pid in pids.values()]
        owner.capture(include_orphans=True)
        assert all(p in owner.identities and process_running(p) for p in processes)
        if exit_kind == "sigkill":
            os.killpg(job.pid, signal.SIGKILL)
        else:
            (tmp_path / "exit").touch()
        job.wait(timeout=10)
        # Assert before independent harness cleanup; otherwise it could hide a leak.
        wait_for(lambda: not any(process_running(p) for p in processes), timeout=15)


def test_control_capacity_is_bounded_and_released(server_factory):
    release = threading.Event()
    entered = threading.Event()
    lock = threading.Lock()
    count = 0

    def forward(req):
        nonlocal count
        with lock:
            count += 1
            if count == 16:
                entered.set()
        release.wait()
        return http_response(200)

    server = server_factory(forward)
    client = FleetHttpClient(server.address)
    try:
        with ThreadGroup(release) as workers:
            for _ in range(16):
                workers.start(client.send, envelope("/v1/fleet/get-run"))
            assert entered.wait(15)
            assert client.send(envelope("/v1/fleet/get-run"))["status"] == 503
        assert client.send(envelope("/v1/fleet/get-run"))["status"] == 200
    finally:
        release.set()
        client.close()


def test_connection_limit_rejects_excess_and_recovers(server_factory):
    server = server_factory(lambda req: http_response(200))
    sockets = []
    try:
        for _ in range(32):
            sockets.append(socket.create_connection(("127.0.0.1", server.server_port), timeout=5))
        wait_for(lambda: len(server._sockets) == 32)
        with socket.create_connection(("127.0.0.1", server.server_port), timeout=5) as extra:
            assert extra.recv(1) == b""
        sockets.pop().close()
        wait_for(lambda: len(server._sockets) == 31)
        client = FleetHttpClient(server.address)
        try:
            assert client.send(envelope("/v1/fleet/get-run"))["status"] == 200
        finally:
            client.close()
    finally:
        for sock in sockets:
            sock.close()


@pytest.mark.skipif(os.name != "posix", reason="Flower integration requires POSIX process groups")
def test_guard_retains_launch_before_owner_marker_is_installed(tmp_path):
    with (tmp_path / "job.log").open("w+") as log, OwnedProcesses(grace=2) as owner:
        job = owner.start(
            [
                sys.executable,
                "-c",
                "from tests.flower_process_test_utils import guarded_job_during_launch; "
                f"guarded_job_during_launch({str(tmp_path)!r})",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        ready = tmp_path / "launch.json"
        wait_for(lambda: ready.exists() and ready.read_text().endswith("}"), timeout=60)
        pids = json.loads(ready.read_text())
        target, guard = psutil.Process(pids["target"]), psutil.Process(pids["guard"])
        owner.capture(include_orphans=True)
        assert target in owner.identities and guard in owner.identities
        wait_for(lambda: target.status() == psutil.STATUS_STOPPED)
        os.killpg(job.pid, signal.SIGKILL)
        job.wait(timeout=10)

        # Wait until the guard starts reading the launch fence after job EOF.
        # The stopped target still holds the write end until it can exec.
        launch_fence_waiting = tmp_path / "launch-fence-waiting"

        def waiting_for_launch():
            assert process_running(guard), "guard exited before launch ownership was established"
            return launch_fence_waiting.exists()

        wait_for(waiting_for_launch, timeout=15, message="guard did not start reading the launch fence")
        target.send_signal(signal.SIGCONT)
        wait_for(lambda: not process_running(target) and not process_running(guard), timeout=15)


def test_close_interrupts_body_after_connection_socket_is_transferred():
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    listener.settimeout(10)
    client = FleetHttpClient(f"127.0.0.1:{listener.getsockname()[1]}")
    release, headers_read, done = threading.Event(), threading.Event(), threading.Event()
    errors = []
    original = http.client.HTTPConnection.getresponse

    def getresponse(conn):
        response = original(conn)
        assert conn.sock is None
        headers_read.set()
        return response

    def upstream():
        conn, _ = listener.accept()
        with conn:
            conn.recv(65536)
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\n")
            release.wait()

    def send():
        try:
            client.send(envelope("/v1/fleet/get-run"))
        except (OSError, HttpError, http.client.HTTPException) as error:
            errors.append(error)
        finally:
            done.set()

    try:
        with patch.object(http.client.HTTPConnection, "getresponse", getresponse), ThreadGroup(release) as workers:
            workers.start(upstream)
            workers.start(send)
            assert headers_read.wait(10)
            start = time.monotonic()
            client.close()
            assert done.wait(5)
            assert time.monotonic() - start < 5
        assert errors
        assert not client._connections
    finally:
        release.set()
        client.close()
        listener.close()
