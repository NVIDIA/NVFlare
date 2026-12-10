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

"""Tests for ClientAPIExecutor's external-process backend and Cell protocol."""

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from nvflare.apis.analytix import AnalyticsDataType
from nvflare.apis.dxo import DXO, DataKind, from_shareable
from nvflare.apis.fl_constant import (
    CellMessageAuthHeaderKey,
    ConnectionSecurity,
    FLContextKey,
    FLMetaKey,
    ReservedKey,
    ReturnCode,
    ServerCommandNames,
)
from nvflare.apis.fl_context import FLContext
from nvflare.apis.fl_exception import UnsafeJobError
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.executors.client_api import cell_backend as cbp
from nvflare.app_common.executors.client_api import external_process_backend as ebp
from nvflare.app_common.executors.client_api.backend_spec import ClientAPIBackendContext
from nvflare.app_common.executors.client_api.external_process_backend import ExternalProcessBackend, bootstrap_file_name
from nvflare.app_common.executors.client_api_executor import ClientAPIExecutor
from nvflare.client.cell.bootstrap import (
    BOOTSTRAP_FILE_ENV_VAR,
    BOOTSTRAP_SCHEMA_VERSION,
    EXTERNAL_PROCESS_EXECUTION_MODE,
    BootstrapKey,
    read_bootstrap_config,
)
from nvflare.client.cell.defs import CHANNEL, PROTOCOL_VERSION, MsgKey, Topic
from nvflare.client.config import ConfigKey, ExchangeFormat, TransferType
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.data_event.utils import set_scope_property
from nvflare.fuel.f3.cellnet.defs import CellChannel, MessageHeaderKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellReturnCode
from nvflare.fuel.f3.cellnet.utils import make_reply as make_cell_reply
from nvflare.fuel.f3.cellnet.utils import new_cell_message
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.streaming.download_service import SOURCE_FAILURE_TOPIC
from nvflare.fuel.utils.fobs import FOBSContextKey
from nvflare.fuel.utils.fobs.decomposers.via_downloader import LazyDownloadRef
from nvflare.private.fed.resource_stats.message_traffic import snapshot_message_traffic
from tests.timing_utils import (
    WAIT_TIMEOUT,
    CheckedThread,
    ManualClock,
    ThreadGroup,
    isolate_time,
    join_thread,
    wait_for,
)

# A policy regression must fail even when its explicitly controlled clock is frozen.
pytestmark = pytest.mark.timeout(60)

CJ_FQCN = "site-1.job-1"

PROTOCOL_TOPICS = (
    Topic.HELLO,
    Topic.SESSION_READY,
    Topic.RESULT_READY,
    Topic.RESULT_SOURCE_SETTLED,
    Topic.LOG,
    Topic.HEARTBEAT,
)


@pytest.fixture(autouse=True)
def client_job_exit(monkeypatch):
    """Keep fatal-source tests from terminating the pytest worker."""
    exit_process = MagicMock()
    monkeypatch.setattr(ebp.os, "_exit", exit_process)
    return exit_process


def _task_accepted_reply():
    return make_cell_reply(CellReturnCode.OK, body={MsgKey.REPLY_TOPIC: Topic.TASK_ACCEPTED})


def _result_shareable() -> Shareable:
    return DXO(data_kind=DataKind.WEIGHTS, data={"w": [1.0]}).to_shareable()


class FakeProcess:
    """Stands in for the Popen handle of the launched trainer process."""

    _next_pid = 90000

    def __init__(self, args, kwargs):
        self.args = args
        self.kwargs = kwargs
        FakeProcess._next_pid += 1
        self.pid = FakeProcess._next_pid
        self.returncode = None
        self.stdout = None
        self.term_calls = []
        self.wait_timeouts = []
        # workers in the launched process group that outlive the leader
        self.extra_group_members = False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        # no natural exit unless a test set returncode; never really sleeps
        if self.returncode is None:
            raise subprocess.TimeoutExpired(cmd=self.args, timeout=timeout or 0)
        return self.returncode

    def terminate(self):
        self.term_calls.append("terminate")
        self.returncode = -signal.SIGTERM

    def kill(self):
        self.term_calls.append("kill")
        self.returncode = -signal.SIGKILL

    def exit(self, rc):
        self.returncode = rc


class FakeCell:
    """The CJ cell: records protocol registrations/sends and lets tests deliver messages."""

    def __init__(self):
        self.fqcn = CJ_FQCN
        self.decode_pass_through_channels = set()
        self.decode_pass_through_topics = set()
        self.listener_url = "tcp://127.0.0.1:56789"
        self.listener_params = {
            DriverParams.SCHEME.value: "tcp",
            DriverParams.HOST.value: "127.0.0.1",
            DriverParams.CONNECTION_SECURITY.value: ConnectionSecurity.CLEAR,
        }
        self.configured_listener_url = None
        self.listener_args = None
        self.internal_listener_made = False
        self.cbs = {}
        self.sent = []  # (topic, target, payload, timeout)
        self.sent_kwargs = []  # extra kwargs per send_request (e.g. the cancel abort_signal)
        self.fired = []  # (topic, targets, payload)
        self.on_request = None  # fn(topic, target, request) -> reply Message
        self.on_shutdown = None  # optional SHUTDOWN-specific reply hook
        self.on_fire = None  # fn(topic, targets, message)
        self.disconnected = set()

    def get_fqcn(self):
        return self.fqcn

    def get_traffic_stats(self):
        return {}

    def is_cell_connected(self, target_fqcn):
        return target_fqcn not in self.disconnected

    def make_internal_listener(self, scheme=None, resources=None):
        self.internal_listener_made = True
        self.listener_args = (scheme, resources)
        if self.configured_listener_url and scheme is None and resources is None:
            self.listener_url = self.configured_listener_url
        elif scheme == "tcp" and resources:
            self.listener_url = "tcp://localhost:56789"
            self.listener_params = {
                DriverParams.SCHEME.value: "tcp",
                DriverParams.HOST.value: resources[DriverParams.LISTEN_HOST.value],
                DriverParams.CONNECTION_SECURITY.value: resources[DriverParams.CONNECTION_SECURITY.value],
            }

    def get_internal_listener_url(self):
        return self.listener_url

    def get_internal_listener_params(self):
        return self.listener_params

    def register_request_cb(self, channel, topic, cb):
        self.cbs[topic] = cb

    def send_request(self, channel, topic, target, request, timeout=None, **kwargs):
        self.sent.append((topic, target, request.payload, timeout))
        self.sent_kwargs.append(kwargs)
        if topic == Topic.SHUTDOWN:
            if self.on_shutdown is not None:
                return self.on_shutdown(topic, target, request)
            return make_cell_reply(CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: False})
        if self.on_request is not None:
            return self.on_request(topic, target, request)
        return _task_accepted_reply()

    def fire_and_forget(self, channel, topic, targets, message, **kwargs):
        self.fired.append((topic, tuple(targets), message.payload))
        if self.on_fire is not None:
            self.on_fire(topic, targets, message)

    def deliver(self, topic, origin, payload, headers=None):
        cb = self.cbs[topic]
        message_headers = {MessageHeaderKey.ORIGIN: origin}
        message_headers.update(headers or {})
        return cb(new_cell_message(message_headers, payload))


class FakeTrainerHarness:
    """A Popen fake that reads bootstrap config and performs HELLO synchronously."""

    def __init__(self, cell):
        self.cell = cell
        self.processes = []
        self.bootstrap_configs = []
        self.hello_replies = []
        self.session_ready_replies = []
        self.killpg_calls = []
        self.auto_hello = True
        self.auto_session_ready = True
        self.hello_mutator = None  # fn(payload) mutating the HELLO payload
        self.origin_override = None
        self.exit_at_launch_rc = None  # simulate a command that dies before HELLO

    def popen(self, args, **kwargs):
        proc = FakeProcess(args, kwargs)
        self.processes.append(proc)
        if self.exit_at_launch_rc is not None:
            proc.returncode = self.exit_at_launch_rc
            return proc
        if self.auto_hello:
            env = kwargs.get("env") or {}
            config = read_bootstrap_config(env[BOOTSTRAP_FILE_ENV_VAR])
            self.bootstrap_configs.append(config)
            payload = {
                MsgKey.TRAINER_FQCN: config[BootstrapKey.TRAINER_FQCN],
                MsgKey.PROOF: config[BootstrapKey.LAUNCH_TOKEN],
                MsgKey.PROTOCOL_VERSION: PROTOCOL_VERSION,
                MsgKey.JOB_ID: config[BootstrapKey.JOB_ID],
                MsgKey.SITE_NAME: config[BootstrapKey.SITE_NAME],
                MsgKey.RANK: 0,
            }
            if self.hello_mutator is not None:
                self.hello_mutator(payload)
            origin = self.origin_override or config[BootstrapKey.TRAINER_FQCN]
            hello_reply = self.cell.deliver(Topic.HELLO, origin, payload)
            self.hello_replies.append(hello_reply)
            if self.auto_session_ready and hello_reply.payload.get(MsgKey.REPLY_TOPIC) == Topic.HELLO_ACCEPTED:
                auth_headers = {}
                if hello_reply.payload.get(MsgKey.SECURE_MODE):
                    auth_headers = {
                        CellMessageAuthHeaderKey.CLIENT_NAME: config[BootstrapKey.SITE_NAME],
                        CellMessageAuthHeaderKey.TOKEN: hello_reply.payload[MsgKey.AUTH_TOKEN],
                        CellMessageAuthHeaderKey.TOKEN_SIGNATURE: hello_reply.payload[MsgKey.AUTH_TOKEN_SIGNATURE],
                    }
                self.session_ready_replies.append(
                    self.cell.deliver(
                        Topic.SESSION_READY,
                        origin,
                        {MsgKey.SESSION_ID: hello_reply.payload[MsgKey.SESSION_ID]},
                        headers=auth_headers,
                    )
                )
        return proc

    def killpg(self, pgid, sig):
        """Model sig-0 probes and signals to a group whose leader may have exited."""
        self.killpg_calls.append((pgid, sig))
        for proc in self.processes:
            if proc.pid == pgid:
                alive = proc.returncode is None or proc.extra_group_members
                if not alive:
                    raise ProcessLookupError(pgid)
                if sig == 0:
                    return
                if proc.returncode is None:
                    proc.returncode = -sig
                proc.extra_group_members = False
                return
        raise ProcessLookupError(pgid)

    def signals_sent(self):
        return [(pgid, sig) for pgid, sig in self.killpg_calls if sig != 0]


@pytest.fixture
def env(tmp_path, monkeypatch):
    cell = FakeCell()
    harness = FakeTrainerHarness(cell)
    holder = SimpleNamespace(
        cell=cell,
        harness=harness,
        app_dir=str(tmp_path),
    )
    # late-bound so a test may swap harness.popen (e.g. multi-HELLO launch sequences)
    monkeypatch.setattr(ebp.subprocess, "Popen", lambda *args, **kwargs: harness.popen(*args, **kwargs))
    monkeypatch.setattr(ebp, "log_subprocess_output", lambda process, logger: None)
    # Keep forced-cleanup tests fast while preserving the production ratio between
    # settled natural-exit time and the reserved TERM grace.
    monkeypatch.setattr(ebp, "_RESULT_REAPER_MAX_TOTAL_TIMEOUT", 0.5)
    monkeypatch.setattr(ebp, "_RESULT_REAPER_FORCE_TERM_GRACE", 0.1)
    # start_new_session gives pgid == pid; route group signals to the fake process table
    monkeypatch.setattr(ebp.os, "killpg", harness.killpg, raising=False)
    return holder


def _make_engine(cell):
    engine = MagicMock()
    engine.get_cell.return_value = cell
    engine.new_context.return_value.__enter__.return_value = FLContext()
    return engine


def _make_fl_ctx(engine, app_dir, secure_mode=False):
    if secure_mode:
        set_scope_property("site-1", FLMetaKey.AUTH_TOKEN, "site-auth-token")
        set_scope_property("site-1", FLMetaKey.AUTH_TOKEN_SIGNATURE, "site-auth-signature")
    fl_ctx = FLContext()
    fl_ctx.put(key=ReservedKey.ENGINE, value=engine, private=True, sticky=False)
    fl_ctx.put(key=ReservedKey.RUN_NUM, value="job-1", private=False, sticky=False)
    fl_ctx.put(key=ReservedKey.IDENTITY_NAME, value="site-1", private=False, sticky=False)
    workspace = Mock()
    workspace.get_run_dir.return_value = app_dir
    workspace.get_app_dir.return_value = app_dir
    workspace.get_app_custom_dir.return_value = app_dir
    fl_ctx.put(key=FLContextKey.WORKSPACE_OBJECT, value=workspace, private=True, sticky=False)
    fl_ctx.put(key=FLContextKey.CURRENT_JOB_ID, value="job-1", private=False, sticky=False)
    fl_ctx.put(key=FLContextKey.SECURE_MODE, value=secure_mode, private=True, sticky=False)
    return fl_ctx


def _make_context(executor=None, **overrides):
    kwargs = dict(
        executor=executor if executor is not None else MagicMock(),
        command="python -u custom/train.py",
        launch_once=True,
        launch_timeout=5.0,
        # bounded by default so a broken round trip FAILS the test instead of hanging it
        result_wait_timeout=10.0,
    )
    kwargs.update(overrides)
    return ClientAPIBackendContext(**kwargs)


def _initialized_backend(env, executor=None, **overrides):
    backend = ExternalProcessBackend()
    engine = _make_engine(env.cell)
    fl_ctx = _make_fl_ctx(engine, env.app_dir)
    backend.initialize(_make_context(executor=executor, **overrides), fl_ctx)
    return backend, fl_ctx


@pytest.fixture
def backend_clock(monkeypatch, request):
    # Install before initialize/execute: session activity and shutdown deadlines
    # must share an origin, including on runners whose uptime is below 1000s.
    clock = ManualClock(now=getattr(request, "param", 1000.0))
    monkeypatch.setattr(ebp, "time", clock)
    monkeypatch.setattr(cbp, "time", clock)
    return clock


def _install_clocked_reaper(backend, trainer, monkeypatch, clock, on_join=lambda: None):
    """Model reaper progress while exercising the real shutdown budget policy.

    join consumes exactly its requested budget; transport and process outcomes
    remain controlled by the caller. Natural reaper behavior is tested separately.
    """

    class ClockedReaper:
        name = "clocked_result_reaper"

        def is_alive(self):
            return not trainer._cleaned

        def join(self, timeout):
            if not self.is_alive():
                backend._result_reapers.discard(trainer)
                return
            clock.advance(timeout)
            on_join()
            if not backend._process_group_alive(trainer):
                backend._cleanup_trainer(trainer)
                backend._result_reapers.discard(trainer)

    assert ebp.time is clock and cbp.time is clock, "install the policy clock before creating a session"
    monkeypatch.setattr(trainer, "reaper_thread", ClockedReaper())
    backend._result_reapers.add(trainer)


def _drive_natural_reaper(backend, trainer, monkeypatch, steps):
    """Advance policy time only between completed reaper samples.

    The production reaper catches BaseException. Record observations here and
    assert them on the test thread so callback failures cannot disappear.
    """
    clock = cbp.time
    assert isinstance(clock, ManualClock), "install the policy clock before creating a session"
    observations = []
    actions = iter(steps)

    def next_sample(_delay):
        observations.append((trainer.process.returncode, backend._process_group_alive(trainer)))
        advance, action = next(actions)
        action()
        clock.advance(advance)

    monkeypatch.setattr(ebp, "time", SimpleNamespace(monotonic=clock.monotonic, sleep=next_sample))
    monkeypatch.setattr(cbp, "time", clock)
    backend._closed = True
    backend._wait_for_natural_exit_and_cleanup(trainer)
    return observations


@pytest.mark.parametrize("pending_task", ["task-1", "task-2"])
def test_traffic_snapshot_requires_existing_session_and_task_validation(env, pending_task):

    backend, _ = _initialized_backend(env)
    trainer = backend._active_launch
    try:
        trainer.result_source_live.set()
        trainer.result_source_task_id = "task-1"
        trainer.traffic_pending_task_id = pending_task
        payload = {
            MsgKey.SESSION_ID: trainer.session_id,
            MsgKey.TASK_ID: "task-1",
            MsgKey.MESSAGE_TRAFFIC: {"sent_bytes": 123, "received_bytes": 456},
        }
        invalid = dict(payload, **{MsgKey.SESSION_ID: "wrong-session"})
        reply = env.cell.deliver(Topic.RESULT_SOURCE_SETTLED, trainer.trainer_fqcn, invalid)
        assert reply.payload[MsgKey.REPLY_TOPIC] == Topic.ERROR
        assert snapshot_message_traffic(env.cell)["status"] == "partial"
        reply = env.cell.deliver(Topic.RESULT_SOURCE_SETTLED, trainer.trainer_fqcn, payload)
        assert reply.payload[MsgKey.REPLY_TOPIC] == Topic.RESULT_SOURCE_SETTLED
        assert snapshot_message_traffic(env.cell) == {"sent_bytes": 123, "received_bytes": 456}
        assert not trainer.result_source_live.is_set()
        assert trainer.traffic_pending_task_id == (None if pending_task == "task-1" else pending_task)
    finally:
        backend.finalize(FLContext())


def test_existing_shutdown_reply_updates_cumulative_trainer_traffic(env):

    backend, _ = _initialized_backend(env)
    trainer = backend._active_launch
    env.cell.on_shutdown = lambda *_: make_cell_reply(
        CellReturnCode.OK,
        body={
            MsgKey.RESULT_SOURCE_LIVE: False,
            MsgKey.MESSAGE_TRAFFIC: {"sent_bytes": 200, "received_bytes": 500},
        },
    )
    try:
        backend._request_trainer_shutdown(trainer, wait_timeout=0.1)
        assert snapshot_message_traffic(env.cell) == {"sent_bytes": 200, "received_bytes": 500}
        backend._request_trainer_shutdown(trainer, wait_timeout=0.1)
        assert snapshot_message_traffic(env.cell) == {"sent_bytes": 200, "received_bytes": 500}
    finally:
        backend.finalize(FLContext())


def test_failed_result_source_keeps_traffic_partial_after_existing_failure_cleanup(env):

    backend, _ = _initialized_backend(env)
    trainer = backend._active_launch
    try:
        ebp.record_external_trainer_traffic(env.cell, trainer.trainer_fqcn, {"sent_bytes": 123, "received_bytes": 456})
        trainer.traffic_pending_task_id = "unobserved-task"
        # Existing source-failure handling clears this live flag before cleanup.
        trainer.result_source_live.clear()
        trainer.result_failure_notified = True
        trainer.result_failure_delivery_done.set()
        trainer.process.exit(1)

        backend._cleanup_trainer(trainer)

        assert snapshot_message_traffic(env.cell) == {
            "sent_bytes": 123,
            "received_bytes": 456,
            "status": "partial",
            "issues": ["observation_incomplete"],
        }
    finally:
        backend.finalize(FLContext())


def _install_auto_result(env, lazy_result=False):
    """Install synchronous TASK_ACCEPTED and RESULT_READY replies.

    Callback assertions are recorded because raises become EXECUTION_EXCEPTION replies.
    """
    seen = SimpleNamespace(task_payloads=[], result_replies=[])

    def handler(topic, target, request):
        seen.task_payloads.append((topic, target, request.payload))
        if topic != Topic.TASK_READY:
            return make_cell_reply(CellReturnCode.INVALID_REQUEST)
        task_payload = request.payload
        result = _result_shareable()
        if lazy_result:
            result["lazy"] = LazyDownloadRef(target, "result-ref", "T0")
        result_payload = {
            MsgKey.SESSION_ID: task_payload[MsgKey.SESSION_ID],
            MsgKey.TASK_ID: task_payload[MsgKey.TASK_ID],
            MsgKey.RESULT: result,
        }
        seen.result_replies.append(env.cell.deliver(Topic.RESULT_READY, target, result_payload))
        return _task_accepted_reply()

    env.cell.on_request = handler
    env.cell.on_shutdown = lambda *_args: make_cell_reply(
        CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: lazy_result}
    )
    return seen


class TestFactory:
    def test_executor_factory_returns_external_process_backend(self):
        executor = ClientAPIExecutor(execution_mode="external_process", command="python custom/train.py")
        backend = executor._create_external_process_backend()
        assert isinstance(backend, ExternalProcessBackend)

    def test_initialize_rejects_missing_command(self, env):
        backend = ExternalProcessBackend()
        fl_ctx = _make_fl_ctx(_make_engine(env.cell), env.app_dir)
        with pytest.raises(ValueError, match="command"):
            backend.initialize(_make_context(command=None), fl_ctx)

    def test_initialize_requires_cell(self, env):
        backend = ExternalProcessBackend()
        engine = _make_engine(env.cell)
        engine.get_cell.return_value = None
        fl_ctx = _make_fl_ctx(engine, env.app_dir)
        with pytest.raises(RuntimeError, match="Cell"):
            backend.initialize(_make_context(), fl_ctx)


class TestInitializeAndFinalize:
    @pytest.mark.parametrize("group_alive", [False, True])
    def test_cleanup_preserves_bootstrap_until_trainer_group_exit(self, env, monkeypatch, group_alive):
        backend, _ = _initialized_backend(env)
        trainer = backend._active_launch
        monkeypatch.setattr(backend, "_process_group_alive", lambda _: group_alive)
        backend._cleanup_trainer(trainer)
        assert os.path.exists(trainer.bootstrap_path) is group_alive

    def test_initialize_launches_trainer_and_establishes_session(self, env):
        executor = MagicMock()
        backend, _ = _initialized_backend(env, executor=executor)
        try:
            trainer = backend._active_launch
            assert trainer is not None and trainer.ready.is_set()
            assert trainer.session_id
            assert trainer.trainer_fqcn == f"{CJ_FQCN}.client_api_trainer_1"
            assert env.cell.internal_listener_made
            assert (CellChannel.SERVER_COMMAND, ServerCommandNames.GET_TASK) in env.cell.decode_pass_through_topics
            assert (CHANNEL, Topic.RESULT_READY) in env.cell.decode_pass_through_topics
            assert CellChannel.SERVER_COMMAND not in env.cell.decode_pass_through_channels
            for topic in PROTOCOL_TOPICS:
                assert topic in env.cell.cbs, f"backend must register a handler for {topic}"
            # LOG analytics go out federation-scoped (MetricRelay ex-process parity)
            executor.set_analytics_fire_fed_event.assert_called_once_with(True)
            # process launched in its own group with the bootstrap path in its env
            process = env.harness.processes[0]
            assert process.kwargs["start_new_session"] is (os.name == "posix")
            assert process.kwargs["cwd"] == env.app_dir
            assert BOOTSTRAP_FILE_ENV_VAR in process.kwargs["env"]
            assert "CLIENT_API_TYPE" not in process.kwargs["env"]
        finally:
            backend.finalize(FLContext())
        assert not backend._active_launch
        assert (CellChannel.SERVER_COMMAND, ServerCommandNames.GET_TASK) not in env.cell.decode_pass_through_topics
        assert (CHANNEL, Topic.RESULT_READY) not in env.cell.decode_pass_through_topics
        # launch-token file is removed after teardown
        assert not os.path.exists(os.path.join(env.app_dir, bootstrap_file_name(1)))

    def test_cleanup_clears_session_under_launch_lock(self, env):
        backend, _ = _initialized_backend(env)
        trainer = backend._active_launch
        session_id = trainer.session_id
        original_lock = backend._launch_lock
        entering_lock = threading.Event()

        class ObservedLock:
            def __enter__(self):
                entering_lock.set()
                original_lock.acquire()
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                original_lock.release()

        backend._launch_lock = ObservedLock()
        original_lock.acquire()
        cleanup_thread = threading.Thread(target=backend._cleanup_trainer, args=(trainer,))
        try:
            entering_lock.clear()
            cleanup_thread.start()
            assert entering_lock.wait(timeout=1.0)
            assert trainer.session_id == session_id
        finally:
            original_lock.release()

        cleanup_thread.join(timeout=1.0)
        backend._launch_lock = original_lock
        assert not cleanup_thread.is_alive()
        assert trainer.session_id is None
        backend.finalize(FLContext())

    def test_initialize_preserves_pass_through_refs_in_secure_mode(self, env):
        backend = ExternalProcessBackend()
        fl_ctx = _make_fl_ctx(_make_engine(env.cell), env.app_dir, secure_mode=True)

        backend.initialize(_make_context(), fl_ctx)
        try:
            assert (CellChannel.SERVER_COMMAND, ServerCommandNames.GET_TASK) in env.cell.decode_pass_through_topics
            assert (CHANNEL, Topic.RESULT_READY) in env.cell.decode_pass_through_topics
            assert CellChannel.SERVER_COMMAND not in env.cell.decode_pass_through_channels
            bootstrap_path = env.harness.processes[0].kwargs["env"][BOOTSTRAP_FILE_ENV_VAR]
            bootstrap = read_bootstrap_config(bootstrap_path)
            assert bootstrap[BootstrapKey.SECURE_MODE] is True
            assert MsgKey.AUTH_TOKEN not in bootstrap
            assert MsgKey.AUTH_TOKEN_SIGNATURE not in bootstrap
            hello_reply = env.harness.hello_replies[-1].payload
            assert hello_reply[MsgKey.SECURE_MODE] is True
            assert hello_reply[MsgKey.AUTH_TOKEN] == "site-auth-token"
            assert hello_reply[MsgKey.AUTH_TOKEN_SIGNATURE] == "site-auth-signature"
        finally:
            backend.finalize(FLContext())

    def test_secure_initialize_fails_before_launch_when_site_credentials_are_missing(self, env, monkeypatch):
        monkeypatch.setattr(cbp, "get_scope_property", lambda **_kwargs: None)
        backend = ExternalProcessBackend()
        fl_ctx = _make_fl_ctx(_make_engine(env.cell), env.app_dir, secure_mode=True)

        with pytest.raises(RuntimeError, match="missing site credential"):
            backend.initialize(_make_context(), fl_ctx)

        assert not env.harness.processes

    def test_initialize_does_not_log_configured_command(self, env):
        literal_secret = "literal-secret-sentinel"
        backend = ExternalProcessBackend()
        backend.logger = MagicMock()
        fl_ctx = _make_fl_ctx(_make_engine(env.cell), env.app_dir)

        backend.initialize(
            _make_context(command=f"python custom/train.py --api-key {literal_secret}"),
            fl_ctx,
        )
        try:
            assert all(literal_secret not in str(call) for call in backend.logger.method_calls)
            backend.logger.info.assert_any_call("launching external trainer (launch 1)")
        finally:
            backend.finalize(FLContext())

    def test_bootstrap_config_contents_and_permission(self, env):
        backend, _ = _initialized_backend(
            env,
            train_task_name="my_train",
            evaluate_task_name="my_eval",
            submit_model_task_name="my_submit",
            memory_gc_rounds=3,
            cuda_empty_cache=True,
        )
        try:
            path = os.path.join(env.app_dir, bootstrap_file_name(1))
            assert os.stat(path).st_mode & 0o777 == 0o600, "launch token must be owner-readable only"
            config = read_bootstrap_config(path)
            assert config[BootstrapKey.SCHEMA_VERSION] == BOOTSTRAP_SCHEMA_VERSION
            assert config[BootstrapKey.EXECUTION_MODE] == EXTERNAL_PROCESS_EXECUTION_MODE
            assert config[BootstrapKey.CONNECT_URL] == env.cell.listener_url
            assert config[BootstrapKey.CJ_FQCN] == CJ_FQCN
            assert config[BootstrapKey.TRAINER_FQCN] == f"{CJ_FQCN}.client_api_trainer_1"
            assert config[BootstrapKey.LAUNCH_TOKEN]
            assert config[BootstrapKey.JOB_ID] == "job-1"
            assert config[BootstrapKey.SITE_NAME] == "site-1"
            assert config[BootstrapKey.MEMORY_GC_ROUNDS] == 3
            assert config[BootstrapKey.CUDA_EMPTY_CACHE] is True
            exchange = config[BootstrapKey.TASK_EXCHANGE]
            assert exchange[ConfigKey.EXCHANGE_FORMAT] == ExchangeFormat.RAW
            assert exchange[ConfigKey.SERVER_EXPECTED_FORMAT] == ExchangeFormat.NUMPY
            assert exchange[ConfigKey.TRANSFER_TYPE] == TransferType.FULL
            assert exchange[ConfigKey.TRAIN_TASK_NAME] == "my_train"
            assert exchange[ConfigKey.EVAL_TASK_NAME] == "my_eval"
            assert exchange[ConfigKey.SUBMIT_MODEL_TASK_NAME] == "my_submit"
        finally:
            backend.finalize(FLContext())

    @pytest.mark.parametrize(
        "parent_scheme,parent_security",
        [
            ("tcp", ConnectionSecurity.CLEAR),
            ("stcp", ConnectionSecurity.MTLS),
        ],
    )
    def test_trainer_listener_is_independent_from_fixed_parent_listener(self, env, parent_scheme, parent_security):
        fixed_parent_url = f"{parent_scheme}://localhost:8102"
        env.cell.parent_url = fixed_parent_url
        env.cell.parent_resources = {DriverParams.CONNECTION_SECURITY.value: parent_security}
        env.cell.configured_listener_url = fixed_parent_url
        original_parent_resources = dict(env.cell.parent_resources)

        backend, fl_ctx = _initialized_backend(env)
        try:
            trainer = backend._active_launch
            assert trainer is not None and trainer.ready.is_set() and trainer.session_id
            assert env.cell.listener_args == (
                "tcp",
                {
                    DriverParams.HOST.value: "localhost",
                    DriverParams.LISTEN_HOST.value: "127.0.0.1",
                    DriverParams.CONNECTION_SECURITY.value: ConnectionSecurity.CLEAR,
                },
            )
            assert env.cell.listener_url == "tcp://localhost:56789"
            assert env.cell.listener_url != fixed_parent_url

            bootstrap_path = env.harness.processes[0].kwargs["env"][BOOTSTRAP_FILE_ENV_VAR]
            bootstrap = read_bootstrap_config(bootstrap_path)
            assert bootstrap[BootstrapKey.CONNECT_URL] == env.cell.listener_url
            for field in ("connection_security", "ca_cert", "client_cert", "client_key"):
                assert field not in bootstrap

            seen = _install_auto_result(env)
            result = backend.execute("train", _result_shareable(), fl_ctx, Signal())
            assert from_shareable(result).data == {"w": [1.0]}
            assert seen.task_payloads
        finally:
            backend.finalize(FLContext())

        assert env.cell.parent_url == fixed_parent_url
        assert env.cell.parent_resources == original_parent_resources

    def test_initialize_rejects_preexisting_mtls_listener_before_launch(self, env):
        env.cell.listener_url = "stcp://localhost:8102"
        env.cell.listener_params = {
            DriverParams.SCHEME.value: "stcp",
            DriverParams.HOST.value: "127.0.0.1",
            DriverParams.CONNECTION_SECURITY.value: ConnectionSecurity.MTLS,
        }
        # CoreCell retains an internal listener that another component created first.
        env.cell.make_internal_listener = MagicMock()
        backend = ExternalProcessBackend()
        fl_ctx = _make_fl_ctx(_make_engine(env.cell), env.app_dir)

        with pytest.raises(RuntimeError, match="listener_scheme='stcp'.*connection_security='mtls'"):
            backend.initialize(_make_context(), fl_ctx)

        env.cell.make_internal_listener.assert_called_once()
        assert not env.harness.processes

    def test_initialize_unwinds_when_hello_never_arrives(self, env):
        env.harness.auto_hello = False
        backend = ExternalProcessBackend()
        fl_ctx = _make_fl_ctx(_make_engine(env.cell), env.app_dir)

        start = time.monotonic()
        with pytest.raises(RuntimeError, match="HELLO handshake within launch_timeout"):
            backend.initialize(_make_context(launch_timeout=0.3), fl_ctx)
        elapsed = time.monotonic() - start

        assert elapsed < 5.0
        # contract: self-unwinding - the launched process group must not leak
        process = env.harness.processes[0]
        assert process.returncode is not None, "unwind must terminate the launched trainer"
        assert backend._active_launch is None

    def test_initialize_fails_fast_when_trainer_exits_before_hello(self, env):
        env.harness.auto_hello = False
        env.harness.exit_at_launch_rc = 7
        backend = ExternalProcessBackend()
        fl_ctx = _make_fl_ctx(_make_engine(env.cell), env.app_dir)

        start = time.monotonic()
        # a large launch_timeout must NOT be waited out: process death bounds the wait
        with pytest.raises(RuntimeError, match=r"exited \(rc=7\)"):
            backend.initialize(_make_context(launch_timeout=30.0), fl_ctx)
        assert time.monotonic() - start < 5.0

    def test_invalid_token_hello_does_not_reject_legitimate_trainer(self, env):
        def bad_token(payload):
            payload[MsgKey.PROOF] = "wrong-token"

        env.harness.hello_mutator = bad_token
        original_popen = env.harness.popen
        legitimate_replies = []

        def popen_with_attacker_hello(args, **kwargs):
            process = original_popen(args, **kwargs)
            config = env.harness.bootstrap_configs[-1]
            origin = config[BootstrapKey.TRAINER_FQCN]
            hello_reply = env.cell.deliver(
                Topic.HELLO,
                origin,
                {
                    MsgKey.TRAINER_FQCN: origin,
                    MsgKey.PROOF: config[BootstrapKey.LAUNCH_TOKEN],
                    MsgKey.PROTOCOL_VERSION: PROTOCOL_VERSION,
                    MsgKey.JOB_ID: "job-1",
                    MsgKey.SITE_NAME: "site-1",
                    MsgKey.RANK: 0,
                },
            )
            legitimate_replies.append(hello_reply)
            env.harness.session_ready_replies.append(
                env.cell.deliver(
                    Topic.SESSION_READY,
                    origin,
                    {MsgKey.SESSION_ID: hello_reply.payload[MsgKey.SESSION_ID]},
                )
            )
            return process

        env.harness.popen = popen_with_attacker_hello
        backend, _ = _initialized_backend(env)
        try:
            assert env.harness.hello_replies[0].payload[MsgKey.REPLY_TOPIC] == Topic.HELLO_REJECTED
            assert legitimate_replies[0].payload[MsgKey.REPLY_TOPIC] == Topic.HELLO_ACCEPTED
            assert backend._active_launch.ready.is_set()
            assert backend._active_launch.reject_reason is None
        finally:
            backend.finalize(FLContext())

    def test_finalize_idempotent_and_stops_process_tree(self, env):
        backend, _ = _initialized_backend(env)
        process = env.harness.processes[0]
        trainer = backend._active_launch

        backend.finalize(FLContext())
        backend.finalize(FLContext())  # contract: idempotent, must not raise

        shutdowns = [request for request in env.cell.sent if request[0] == Topic.SHUTDOWN]
        assert len(shutdowns) == 1, "idempotency means no repeated side effects"
        assert process.returncode is not None
        # launch-scoped token invalidation
        assert trainer.token == "" and trainer.session_id is None
        assert backend._active_launch is None

    def test_finalize_prefers_natural_exit_over_termination(self, env):
        backend, _ = _initialized_backend(env)
        process = env.harness.processes[0]

        # a well-behaved trainer exits on SHUTDOWN before the natural-exit bound
        def exit_on_shutdown(topic, target, message):
            if topic == Topic.SHUTDOWN:
                process.exit(0)
                return make_cell_reply(CellReturnCode.OK)
            return _task_accepted_reply()

        env.cell.on_shutdown = exit_on_shutdown
        backend.finalize(FLContext())

        assert process.returncode == 0
        assert env.harness.signals_sent() == [], "no signals for a trainer that exited naturally"

    def test_abort_preserves_finalize_gate_ordering_and_skips_natural_exit_wait(self, env):
        backend, _ = _initialized_backend(env, shutdown_timeout=30.0)
        process = env.harness.processes[0]
        backend._latch_abort("job aborted")
        execute_gate = MagicMock()
        execute_gate.acquire.return_value = True
        backend._execute_gate = execute_gate

        backend.finalize(FLContext())

        gate_timeout = execute_gate.acquire.call_args.kwargs["timeout"]
        assert gate_timeout == 30.0
        assert process.wait_timeouts == []
        assert [request for request in env.cell.sent if request[0] == Topic.SHUTDOWN] == []
        assert len([message for message in env.cell.fired if message[0] == Topic.SHUTDOWN]) == 1
        assert env.harness.signals_sent() == [(process.pid, signal.SIGTERM)]
        execute_gate.release.assert_called_once_with()

    def test_abort_does_not_preserve_accepted_lazy_result_source(self, env):
        backend, _ = _initialized_backend(env, shutdown_timeout=30.0)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()

        backend.abort(FLContext())
        backend.finalize(FLContext())

        assert backend._abort is True
        assert process.wait_timeouts == []
        assert process.returncode is not None
        assert backend._result_reapers == set()
        assert env.harness.signals_sent() == [(process.pid, signal.SIGTERM)]

    def test_task_only_abort_does_not_poison_later_external_process_tasks(self, env):
        backend, _ = _initialized_backend(env)
        fl_ctx = FLContext()
        fl_ctx.set_prop(FLContextKey.RUN_ABORT_REQUESTED, False, private=True, sticky=False)

        backend.abort(fl_ctx)

        assert backend._abort is False
        assert backend._terminal_intent is None
        assert env.cell.fired[-1][0] == Topic.ABORT
        backend.finalize(FLContext())

    def test_finalize_does_not_kill_an_accepted_lazy_result_source(self, env, monkeypatch, backend_clock):
        backend, _ = _initialized_backend(env, shutdown_timeout=0.2)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        env.cell.on_shutdown = lambda *_args: make_cell_reply(CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: True})
        clock = backend_clock
        started = clock.monotonic()
        observations = []

        def finish_after_transfer():
            observations.append(process.returncode)
            if clock.monotonic() >= started + 0.25:
                process.exit(0)

        _install_clocked_reaper(backend, trainer, monkeypatch, clock, finish_after_transfer)
        backend.finalize(FLContext())

        assert observations and all(code is None for code in observations)
        assert clock.monotonic() - started >= 0.25
        assert env.harness.signals_sent() == []
        assert backend._active_launch is None
        assert not trainer.result_source_live.is_set()
        assert trainer.token == ""

    def test_finalize_reaps_sigkilled_accepted_result_source_without_more_signals(self, env):
        backend, _ = _initialized_backend(env, shutdown_timeout=0.2)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        process.exit(-signal.SIGKILL)

        backend.finalize(FLContext())

        assert process.returncode == -signal.SIGKILL
        assert env.harness.signals_sent() == []
        assert backend._result_reapers == set()
        assert backend._active_launch is None
        assert not trainer.result_source_live.is_set()
        assert trainer.token == ""

    def test_finalize_lets_registered_settled_result_reaper_own_natural_exit(self, env, monkeypatch, backend_clock):
        monkeypatch.setattr(ebp, "_NATURAL_EXIT_REAP_INTERVAL", 0.005)
        backend, _ = _initialized_backend(env, shutdown_timeout=0.2)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        trainer.result_accepted.set()
        trainer.result_source_live.clear()
        clock = backend_clock
        started = clock.monotonic()
        _install_clocked_reaper(
            backend,
            trainer,
            monkeypatch,
            clock,
            lambda: process.exit(0) if clock.monotonic() >= started + 0.03 else None,
        )

        backend.finalize(FLContext())

        assert process.returncode == 0
        assert [request for request in env.cell.sent if request[0] == Topic.SHUTDOWN] == []
        assert env.harness.signals_sent() == []
        assert backend._result_reapers == set()
        assert backend._active_launch is None

    def test_settled_result_reaper_is_not_cut_off_by_live_source_deadline(self, env, monkeypatch, backend_clock):
        monkeypatch.setattr(ebp, "_LIVE_RESULT_SHUTDOWN_ACK_TIMEOUT", 0.01)
        monkeypatch.setattr(ebp, "_NATURAL_EXIT_REAP_INTERVAL", 0.005)
        backend, _ = _initialized_backend(env, shutdown_timeout=0.2, stop_grace_period=0.05)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        trainer.result_accepted.set()
        trainer.result_source_live.clear()
        clock = backend_clock
        started = clock.monotonic()
        _install_clocked_reaper(
            backend,
            trainer,
            monkeypatch,
            clock,
            lambda: process.exit(0) if clock.monotonic() >= started + 0.05 else None,
        )

        backend.finalize(FLContext())

        assert process.returncode == 0
        assert env.harness.signals_sent() == []
        assert backend._result_reapers == set()

    def test_live_result_reaper_allows_settlement_after_shutdown_ack_deadline(self, env, monkeypatch, backend_clock):
        monkeypatch.setattr(ebp, "_LIVE_RESULT_SHUTDOWN_ACK_TIMEOUT", 0.01)
        monkeypatch.setattr(ebp, "_NATURAL_EXIT_REAP_INTERVAL", 0.005)
        backend, _ = _initialized_backend(env, shutdown_timeout=0.2, stop_grace_period=0.05)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        trainer.result_accepted.set()
        trainer.result_source_task_id = "task-1"
        env.cell.on_shutdown = lambda *_args: make_cell_reply(CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: True})
        settlement_replies = []

        def settle_source():
            settlement_replies.append(
                env.cell.deliver(
                    Topic.RESULT_SOURCE_SETTLED,
                    trainer.trainer_fqcn,
                    {MsgKey.SESSION_ID: trainer.session_id, MsgKey.TASK_ID: "task-1"},
                )
            )

        clock = backend_clock
        started = clock.monotonic()

        def progress():
            if not settlement_replies and clock.monotonic() >= started + 0.05:
                settle_source()
            if clock.monotonic() >= started + 0.07:
                process.exit(0)

        _install_clocked_reaper(backend, trainer, monkeypatch, clock, progress)

        backend.finalize(FLContext())

        assert settlement_replies[0].payload == {
            MsgKey.REPLY_TOPIC: Topic.RESULT_SOURCE_SETTLED,
            MsgKey.TASK_ID: "task-1",
        }
        assert process.returncode == 0
        assert env.harness.signals_sent() == []
        assert backend._result_reapers == set()

    def test_abort_stops_registered_result_reaper_without_shutdown_ack_wait(self, env, monkeypatch):
        monkeypatch.setattr(ebp, "_NATURAL_EXIT_REAP_INTERVAL", 0.005)
        backend, _ = _initialized_backend(env, shutdown_timeout=30.0)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        trainer.result_accepted.set()
        backend._reap_trainer_after_result(trainer)

        backend._latch_abort("job aborted")
        backend.finalize(FLContext())

        assert [request for request in env.cell.sent if request[0] == Topic.SHUTDOWN] == []
        assert process.wait_timeouts == []
        assert process.returncode is not None
        assert env.harness.signals_sent() == [(process.pid, signal.SIGTERM)]
        assert backend._result_reapers == set()
        assert backend._active_launch is None

    def test_finalize_stops_source_when_shutdown_ack_says_send_already_settled(self, env):
        backend, _ = _initialized_backend(env, shutdown_timeout=0.2)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        trainer.result_source_task_id = "task-1"

        def settled_shutdown(topic, target, message):
            if topic == Topic.SHUTDOWN:
                return make_cell_reply(CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: False})
            return _task_accepted_reply()

        env.cell.on_shutdown = settled_shutdown
        backend.finalize(FLContext())

        assert not trainer.result_source_live.is_set()
        assert trainer.result_source_task_id is None
        assert process.returncode is not None
        assert backend._active_launch is None
        assert trainer.token == ""

    def test_settled_ack_still_allows_user_thread_natural_exit_grace(self, env, monkeypatch):
        clock = ManualClock()
        monkeypatch.setattr(ebp, "time", clock)
        monkeypatch.setattr(cbp, "time", clock)
        backend, _ = _initialized_backend(env, shutdown_timeout=0.0)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        wait_entered = threading.Event()
        release_exit = threading.Event()

        def natural_wait(timeout=None):
            wait_entered.set()
            assert timeout == 0.1
            release_exit.wait()
            process.exit(0)
            return 0

        process.wait = natural_wait

        def settled_shutdown(topic, target, message):
            if topic == Topic.SHUTDOWN:
                return make_cell_reply(CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: False})
            return _task_accepted_reply()

        env.cell.on_shutdown = settled_shutdown
        finalize_thread = CheckedThread(target=backend.finalize, args=(FLContext(),))
        finalize_thread.start()

        try:
            assert wait_entered.wait(2.0)
            assert env.harness.signals_sent() == []
            assert finalize_thread.is_alive()
        finally:
            # Always release the mocked wait, including when an assertion fails, so
            # test-runner scheduling cannot turn this synchronization into SIGTERM.
            release_exit.set()
        join_thread(finalize_thread)
        assert env.harness.signals_sent() == []
        assert backend._active_launch is None

    @pytest.mark.skipif(os.name != "posix", reason="process-group semantics are POSIX")
    def test_settled_ack_graces_workers_after_launcher_exit(self, env, monkeypatch):
        clock = ManualClock()
        monkeypatch.setattr(ebp, "time", clock)
        monkeypatch.setattr(cbp, "time", clock)
        backend, _ = _initialized_backend(env, shutdown_timeout=0.2)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        process.exit(0)
        process.extra_group_members = True
        env.cell.on_shutdown = lambda *_args: make_cell_reply(
            CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: False}
        )
        wait_entered = threading.Event()
        release_exit = threading.Event()
        observed_budgets = []
        await_exit = backend._await_group_exit

        def await_workers(trainer, timeout):
            observed_budgets.append(timeout)
            wait_entered.set()
            release_exit.wait()
            return await_exit(trainer, timeout)

        monkeypatch.setattr(backend, "_await_group_exit", await_workers)
        finalize_thread = CheckedThread(target=backend.finalize, args=(FLContext(),))
        finalize_thread.start()
        try:
            assert wait_entered.wait(10)
            assert finalize_thread.is_alive()
            assert process.extra_group_members
            assert env.harness.signals_sent() == []
            process.extra_group_members = False
        finally:
            process.extra_group_members = False
            release_exit.set()
            join_thread(finalize_thread)
        assert observed_budgets == [0.2]
        assert env.harness.signals_sent() == []
        assert backend._active_launch is None

    def test_shutdown_timeout_does_not_cut_off_accepted_result_source(self, env, monkeypatch, backend_clock):
        backend, _ = _initialized_backend(env, shutdown_timeout=0.03)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        env.cell.on_shutdown = lambda *_args: make_cell_reply(CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: True})
        clock = backend_clock
        started = clock.monotonic()
        observations = []

        def exit_after_ordinary_bound():
            observations.append(process.returncode)
            if clock.monotonic() >= started + 0.08:
                process.exit(0)

        _install_clocked_reaper(backend, trainer, monkeypatch, clock, exit_after_ordinary_bound)
        backend.finalize(FLContext())

        assert observations and all(code is None for code in observations)
        assert clock.monotonic() - started >= 0.08
        assert env.harness.signals_sent() == []
        assert backend._active_launch is None

    def test_finalize_bounds_connected_wedged_result_source(self, env, monkeypatch, caplog, backend_clock):
        backend, _ = _initialized_backend(env, heartbeat_timeout=0.0, shutdown_timeout=0.01, stop_grace_period=0.0)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        env.cell.on_shutdown = lambda *_args: make_cell_reply(CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: True})
        clock = backend_clock
        started = clock.monotonic()
        _install_clocked_reaper(backend, trainer, monkeypatch, clock)

        backend.finalize(FLContext())

        assert clock.monotonic() - started == pytest.approx(ebp._RESULT_REAPER_MAX_TOTAL_TIMEOUT)
        assert process.returncode is not None
        assert backend._result_reapers == set()
        assert "forcing trainer cleanup" in caplog.text

    def test_finalize_reprobes_source_at_deadline_before_forced_cleanup(
        self, env, monkeypatch, client_job_exit, backend_clock
    ):
        monkeypatch.setattr(ebp, "_RESULT_REAPER_MAX_TOTAL_TIMEOUT", 0.08)
        backend, _ = _initialized_backend(env, shutdown_timeout=0.0, stop_grace_period=0.0)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        shutdown_states = []
        clock = backend_clock
        started = clock.monotonic()

        def on_shutdown(*_args):
            source_live = clock.monotonic() < started + 0.04
            shutdown_states.append(source_live)
            if not source_live:
                process.exit(0)
            return make_cell_reply(CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: source_live})

        env.cell.on_shutdown = on_shutdown
        _install_clocked_reaper(backend, trainer, monkeypatch, clock)
        backend._request_trainer_shutdown(trainer, wait_timeout=ebp._LIVE_RESULT_SHUTDOWN_ACK_TIMEOUT, force_probe=True)
        backend.finalize(FLContext())

        assert shutdown_states == [True, False]
        assert env.harness.signals_sent() == []
        assert backend._result_reapers == set()
        assert backend._active_launch is None
        client_job_exit.assert_not_called()

    def test_late_settlement_gets_fresh_natural_exit_budget(self, env, monkeypatch, caplog, backend_clock):
        monkeypatch.setattr(ebp, "_RESULT_REAPER_MAX_TOTAL_TIMEOUT", 0.4)
        monkeypatch.setattr(ebp, "_RESULT_REAPER_FORCE_TERM_GRACE", 0.05)
        backend, _ = _initialized_backend(env, shutdown_timeout=0.0, stop_grace_period=0.05)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        clock = backend_clock
        started = clock.monotonic()
        env.cell.on_shutdown = lambda *_args: make_cell_reply(
            CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: clock.monotonic() < started + 0.15}
        )

        def progress():
            if clock.monotonic() >= started + 0.43:
                process.exit(0)

        _install_clocked_reaper(backend, trainer, monkeypatch, clock, progress)
        backend.finalize(FLContext())

        assert clock.monotonic() - started >= 0.43
        assert env.harness.signals_sent() == []
        assert "forcing trainer cleanup" not in caplog.text
        assert process.returncode == 0

    def test_settled_source_that_never_exits_is_forced_after_fresh_budget(self, env, monkeypatch):
        monkeypatch.setattr(ebp, "_RESULT_REAPER_MAX_TOTAL_TIMEOUT", 0.2)
        monkeypatch.setattr(ebp, "_RESULT_REAPER_FORCE_TERM_GRACE", 0.05)
        monkeypatch.setattr(ebp, "_NATURAL_EXIT_REAP_INTERVAL", 0.01)
        backend, _ = _initialized_backend(env, shutdown_timeout=0.0, stop_grace_period=0.05)
        trainer = backend._active_launch
        trainer.result_source_live.set()
        clock = [10.0]
        started = clock[0]
        settle_at = started + 0.04
        signals = []

        class ClockedReaper:
            name = "clocked_result_reaper"
            settled_at = None

            def is_alive(self):
                return not trainer._cleaned

            def join(self, timeout):
                if not self.is_alive():
                    return
                clock[0] += timeout
                if self.settled_at is None and clock[0] >= settle_at:
                    trainer.result_source_live.clear()
                    self.settled_at = clock[0]
                assert clock[0] < started + 0.5, "settled deadline did not expire"

        reaper = ClockedReaper()
        trainer.reaper_thread = reaper
        backend._result_reapers.add(trainer)
        monkeypatch.setattr(ebp.time, "monotonic", lambda: clock[0])
        monkeypatch.setattr(backend, "_request_trainer_shutdown", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(backend, "_process_group_alive", lambda _trainer: True)
        monkeypatch.setattr(backend, "_await_group_exit", lambda _trainer, _timeout: True)
        monkeypatch.setattr(
            backend,
            "_signal_process_tree",
            lambda _trainer, hard: signals.append((hard, clock[0])),
        )

        backend._wait_for_result_reapers()

        assert reaper.settled_at is not None
        assert signals[0][0] is False
        assert signals[0][1] - reaper.settled_at == pytest.approx(0.15)

    def test_live_source_sigterm_starts_at_bound_minus_reserved_grace(self, env, monkeypatch):
        monkeypatch.setattr(ebp, "_RESULT_REAPER_MAX_TOTAL_TIMEOUT", 0.2)
        monkeypatch.setattr(ebp, "_RESULT_REAPER_FORCE_TERM_GRACE", 0.05)
        monkeypatch.setattr(ebp, "_NATURAL_EXIT_REAP_INTERVAL", 0.01)
        backend, _ = _initialized_backend(env, shutdown_timeout=0.0, stop_grace_period=0.05)
        trainer = backend._active_launch
        trainer.result_source_live.set()
        clock = [10.0]
        started = clock[0]
        signals = []

        class ClockedReaper:
            name = "clocked_result_reaper"

            def is_alive(self):
                return not trainer._cleaned

            def join(self, timeout):
                if not self.is_alive():
                    return
                clock[0] += timeout
                assert clock[0] < started + 0.3, "live deadline did not expire"

        trainer.reaper_thread = ClockedReaper()
        backend._result_reapers.add(trainer)
        monkeypatch.setattr(ebp.time, "monotonic", lambda: clock[0])
        monkeypatch.setattr(backend, "_request_trainer_shutdown", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(backend, "_process_group_alive", lambda _trainer: True)
        monkeypatch.setattr(backend, "_await_group_exit", lambda _trainer, _timeout: True)
        monkeypatch.setattr(
            backend,
            "_signal_process_tree",
            lambda _trainer, hard: signals.append((hard, clock[0])),
        )

        backend._wait_for_result_reapers()

        assert signals == [(False, pytest.approx(started + 0.15))]

    @pytest.mark.skipif(os.name != "posix", reason="process-group semantics are POSIX")
    def test_live_timeout_reserves_term_grace_before_hard_deadline(self, env, monkeypatch):
        monkeypatch.setattr(ebp, "_RESULT_REAPER_MAX_TOTAL_TIMEOUT", 0.2)
        monkeypatch.setattr(ebp, "_RESULT_REAPER_FORCE_TERM_GRACE", 0.05)
        monkeypatch.setattr(ebp, "_LIVE_RESULT_SHUTDOWN_ACK_TIMEOUT", 0.01)
        monkeypatch.setattr(ebp, "_NATURAL_EXIT_REAP_INTERVAL", 0.005)
        monkeypatch.setattr(ebp, "_LOG_THREAD_JOIN_TIMEOUT", 0.0)
        backend, _ = _initialized_backend(env, shutdown_timeout=0.0, stop_grace_period=0.05)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        env.cell.on_shutdown = lambda *_args: make_cell_reply(CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: True})
        monkeypatch.setattr(env.harness, "killpg", lambda pgid, sig: env.harness.killpg_calls.append((pgid, sig)))
        monkeypatch.setattr(ebp.os, "killpg", env.harness.killpg, raising=False)
        await_timeouts = []

        def record_await_timeout(_trainer, timeout):
            await_timeouts.append(timeout)
            return False

        monkeypatch.setattr(backend, "_await_group_exit", record_await_timeout)

        backend.finalize(FLContext())

        assert await_timeouts[0] == 0.05
        assert env.harness.signals_sent() == [
            (process.pid, signal.SIGTERM),
            (process.pid, signal.SIGKILL),
        ]

    def test_zero_shutdown_live_result_uses_backend_grace_and_releases_on_truth(self, env, monkeypatch, backend_clock):
        monkeypatch.setattr(ebp, "_DEFAULT_SHUTDOWN_TIMEOUT", 0.1)
        backend, _ = _initialized_backend(env, shutdown_timeout=0.0)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        env.cell.on_shutdown = lambda *_args: make_cell_reply(CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: True})
        clock = backend_clock
        started = clock.monotonic()
        observations = []

        def finish_live_result():
            observations.append(process.returncode)
            if clock.monotonic() >= started + 0.02:
                process.exit(0)

        _install_clocked_reaper(backend, trainer, monkeypatch, clock, finish_live_result)
        backend.finalize(FLContext())

        assert observations and all(code is None for code in observations)
        assert env.harness.signals_sent() == []
        assert backend._active_launch is None

    def test_zero_heartbeat_and_shutdown_do_not_make_disconnect_immediately_terminal(
        self, env, monkeypatch, backend_clock
    ):
        monkeypatch.setattr(ebp, "_DEFAULT_SHUTDOWN_TIMEOUT", 0.06)
        backend, _ = _initialized_backend(env, heartbeat_timeout=0.0, shutdown_timeout=0.0)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        env.cell.on_shutdown = lambda *_args: make_cell_reply(CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: True})
        env.cell.disconnected.add(trainer.trainer_fqcn)

        observations = _drive_natural_reaper(
            backend,
            trainer,
            monkeypatch,
            [
                (0.02, lambda: None),  # a second disconnected sample inside the nonzero grace
                (0.08, lambda: env.cell.disconnected.discard(trainer.trainer_fqcn)),
                (0.0, lambda: process.exit(0)),  # reconnect survives beyond the original grace
            ],
        )
        assert observations == [(None, True)] * 3
        assert process.returncode == 0
        assert env.harness.signals_sent() == []
        assert backend._active_launch is None

    def test_lazy_result_reaper_retries_shutdown_then_requires_sustained_disconnect(
        self, env, monkeypatch, caplog, backend_clock
    ):
        monkeypatch.setattr(ebp, "_SHUTDOWN_RETRY_INTERVAL", 0.01)
        backend, _ = _initialized_backend(env, heartbeat_timeout=0.03, shutdown_timeout=0.01)
        process = env.harness.processes[0]
        trainer = backend._active_launch
        trainer.result_source_live.set()
        attempts = []

        def flaky_shutdown(topic, target, message):
            attempts.append((topic, target))
            if len(attempts) == 1:
                return None
            if len(attempts) == 2:
                env.cell.disconnected.add(trainer.trainer_fqcn)
            return make_cell_reply(CellReturnCode.OK)

        env.cell.on_shutdown = flaky_shutdown
        observations = _drive_natural_reaper(
            backend,
            trainer,
            monkeypatch,
            [
                (0.02, lambda: None),
                (0.01, lambda: None),
                (0.04, lambda: env.cell.disconnected.discard(trainer.trainer_fqcn)),
                (0.01, lambda: env.cell.disconnected.add(trainer.trainer_fqcn)),
                (0.02, lambda: None),
                (0.02, lambda: None),
            ],
        )
        assert len(attempts) >= 2
        assert observations == [(None, True)] * 6
        assert process.returncode is not None
        assert "trainer SHUTDOWN was not acknowledged (rc=None)" in caplog.text

    def test_finalize_escalates_sigterm_to_sigkill(self, env, monkeypatch):
        backend, _ = _initialized_backend(env, stop_grace_period=0.01)
        # a wedged group: SIGTERM/SIGKILL are ignored (fake killpg only records; sig-0
        # probes report the group alive), so the escalation must run its full course
        monkeypatch.setattr(env.harness, "killpg", lambda pgid, sig: env.harness.killpg_calls.append((pgid, sig)))
        monkeypatch.setattr(ebp.os, "killpg", env.harness.killpg, raising=False)
        monkeypatch.setattr(ebp, "_LOG_THREAD_JOIN_TIMEOUT", 0.2)  # bound the post-SIGKILL group wait

        backend.finalize(FLContext())

        if os.name == "posix":
            assert env.harness.signals_sent() == [
                (env.harness.processes[0].pid, signal.SIGTERM),
                (env.harness.processes[0].pid, signal.SIGKILL),
            ]

    @pytest.mark.skipif(os.name != "posix", reason="process-group semantics are POSIX")
    def test_abort_preserves_configured_sigterm_grace_before_sigkill(self, env, monkeypatch):
        backend, _ = _initialized_backend(env, stop_grace_period=30.0)
        backend._latch_abort("job aborted")
        monkeypatch.setattr(env.harness, "killpg", lambda pgid, sig: env.harness.killpg_calls.append((pgid, sig)))
        monkeypatch.setattr(ebp.os, "killpg", env.harness.killpg, raising=False)
        monkeypatch.setattr(ebp, "_LOG_THREAD_JOIN_TIMEOUT", 0.0)
        await_timeouts = []

        def record_await_timeout(trainer, timeout):
            await_timeouts.append(timeout)
            return False

        monkeypatch.setattr(backend, "_await_group_exit", record_await_timeout)

        backend.finalize(FLContext())

        assert await_timeouts == [30.0, 0.0]
        if os.name == "posix":
            assert env.harness.signals_sent() == [
                (env.harness.processes[0].pid, signal.SIGTERM),
                (env.harness.processes[0].pid, signal.SIGKILL),
            ]

    @pytest.mark.skipif(os.name != "posix", reason="process-group semantics are POSIX")
    def test_workers_terminated_when_launcher_already_exited(self, env):
        """Launcher exits while workers keep the owned process group
        alive — teardown must still signal the GROUP, not skip on the dead leader."""
        backend, _ = _initialized_backend(env, shutdown_timeout=0.0)
        process = env.harness.processes[0]
        process.exit(0)
        process.extra_group_members = True

        backend.finalize(FLContext())

        assert (process.pid, signal.SIGTERM) in env.harness.signals_sent()
        assert not process.extra_group_members, "surviving workers were signaled"

    def test_command_split_is_platform_appropriate(self, monkeypatch):
        monkeypatch.setattr(ebp.os, "name", "posix")
        assert ExternalProcessBackend._split_command("python -u custom/train.py") == [
            "python",
            "-u",
            "custom/train.py",
        ]
        monkeypatch.setenv("EXTERNAL_BACKEND_TEST_SECRET", "resolved value with spaces")
        assert ExternalProcessBackend._split_command(
            "python custom/train.py --token ${secret:EXTERNAL_BACKEND_TEST_SECRET}"
        ) == ["python", "custom/train.py", "--token", "resolved value with spaces"]
        with pytest.raises(ValueError, match="nested interpreter command strings"):
            ExternalProcessBackend._split_command("bash -c 'echo ${secret:EXTERNAL_BACKEND_TEST_SECRET}'")

        argv = [
            "python",
            "custom/train model.py",
            "--label",
            "two words",
            "--token",
            "${secret:EXTERNAL_BACKEND_TEST_SECRET}",
        ]
        assert ExternalProcessBackend._split_command(argv) == [
            "python",
            "custom/train model.py",
            "--label",
            "two words",
            "--token",
            "resolved value with spaces",
        ]

    def test_signal_fallback_uses_terminate_then_kill(self, env, monkeypatch):
        """Fall back to Popen signals when process-group signaling is unavailable."""
        backend, _ = _initialized_backend(env, stop_grace_period=0.01)
        process = env.harness.processes[0]

        def no_killpg(pgid, sig):
            raise RuntimeError("killpg unavailable")

        monkeypatch.setattr(ebp.os, "killpg", no_killpg, raising=False)
        monkeypatch.setattr(ebp, "_LOG_THREAD_JOIN_TIMEOUT", 0.2)  # unprobeable group: bound the waits
        # a wedged trainer: terminate() is delivered but the process does not die
        process.terminate = lambda: process.term_calls.append("terminate")

        backend.finalize(FLContext())

        assert process.term_calls == ["terminate", "kill"]
        assert process.returncode is not None

    def test_finalize_does_not_raise_when_shutdown_send_fails(self, env, caplog):
        backend, _ = _initialized_backend(env)
        process = env.harness.processes[0]

        def boom(channel, topic, target, request, **kwargs):
            raise RuntimeError("cell send failed")

        env.cell.send_request = boom
        backend.finalize(FLContext())  # must not raise

        assert "cell send failed" in caplog.text
        assert process.returncode is not None, "a failing SHUTDOWN send must not skip process teardown"

    def test_shutdown_ack_time_is_charged_against_natural_exit_bound(self, env, monkeypatch):
        clock = [100.0]
        monkeypatch.setattr(ebp.time, "monotonic", lambda: clock[0])
        backend, _ = _initialized_backend(env, shutdown_timeout=2.0)
        process = env.harness.processes[0]

        def acknowledge_after_delay(topic, target, request):
            if topic == Topic.SHUTDOWN:
                clock[0] += 0.75
                return make_cell_reply(CellReturnCode.OK)
            return _task_accepted_reply()

        env.cell.on_shutdown = acknowledge_after_delay

        def exit_during_remaining_wait(timeout=None):
            process.wait_timeouts.append(timeout)
            process.exit(0)
            return 0

        process.wait = exit_during_remaining_wait
        backend.finalize(FLContext())

        shutdown = [request for request in env.cell.sent if request[0] == Topic.SHUTDOWN]
        assert len(shutdown) == 1
        assert shutdown[0][3] == pytest.approx(2.0)
        assert process.wait_timeouts == [pytest.approx(1.25)]
        assert 0.75 + process.wait_timeouts[0] == pytest.approx(2.0)

    def test_zero_natural_exit_bound_keeps_immediate_fire_and_forget(self, env):
        backend, _ = _initialized_backend(env, shutdown_timeout=0.0)
        backend.finalize(FLContext())

        assert [request for request in env.cell.sent if request[0] == Topic.SHUTDOWN] == []
        assert len([message for message in env.cell.fired if message[0] == Topic.SHUTDOWN]) == 1


class TestHello:
    def test_hello_acceptance_does_not_release_task_until_session_ready(self, env):
        env.harness.auto_session_ready = False
        backend = ExternalProcessBackend()
        fl_ctx = _make_fl_ctx(_make_engine(env.cell), env.app_dir)
        init_errors = []

        def initialize():
            try:
                backend.initialize(_make_context(launch_timeout=5.0), fl_ctx)
            except BaseException as e:
                init_errors.append(e)

        init_thread = threading.Thread(target=initialize)
        init_thread.start()
        try:
            deadline = time.monotonic() + 1.0
            while not env.harness.hello_replies and time.monotonic() < deadline:
                time.sleep(0.005)
            assert env.harness.hello_replies
            trainer = backend._active_launch
            assert trainer.session_id
            assert not trainer.ready.is_set()
            assert init_thread.is_alive()

            rejected = env.cell.deliver(
                Topic.SESSION_READY,
                "foreign.cell",
                {MsgKey.SESSION_ID: trainer.session_id},
            )
            assert rejected.payload[MsgKey.REPLY_TOPIC] == Topic.ERROR
            assert not trainer.ready.is_set()

            accepted = env.cell.deliver(
                Topic.SESSION_READY,
                trainer.trainer_fqcn,
                {MsgKey.SESSION_ID: trainer.session_id},
            )
            init_thread.join(timeout=1.0)
            assert accepted.payload == {
                MsgKey.REPLY_TOPIC: Topic.SESSION_READY,
                MsgKey.SESSION_ID: trainer.session_id,
            }
            assert trainer.ready.is_set()
            assert not init_thread.is_alive()
            assert init_errors == []
        finally:
            backend.finalize(FLContext())
            init_thread.join(timeout=1.0)

    def test_session_ready_reply_uses_locked_session_snapshot(self, env):
        backend, _ = _initialized_backend(env)
        trainer = backend._active_launch
        session_id = trainer.session_id
        original_lock = backend._launch_lock

        class ClearSessionAfterUnlock:
            def __enter__(self):
                original_lock.acquire()
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                original_lock.release()
                trainer.session_id = None

        backend._launch_lock = ClearSessionAfterUnlock()
        try:
            reply = env.cell.deliver(
                Topic.SESSION_READY,
                trainer.trainer_fqcn,
                {MsgKey.SESSION_ID: session_id},
            )
            assert reply.payload == {
                MsgKey.REPLY_TOPIC: Topic.SESSION_READY,
                MsgKey.SESSION_ID: session_id,
            }
        finally:
            backend._launch_lock = original_lock
            backend.finalize(FLContext())

    @pytest.mark.parametrize(
        "bad_header",
        [
            CellMessageAuthHeaderKey.CLIENT_NAME,
            CellMessageAuthHeaderKey.TOKEN,
            CellMessageAuthHeaderKey.TOKEN_SIGNATURE,
        ],
    )
    def test_session_ready_with_non_ascii_auth_header_rejects_cleanly(self, env, bad_header):
        backend = ExternalProcessBackend()
        fl_ctx = _make_fl_ctx(_make_engine(env.cell), env.app_dir, secure_mode=True)
        backend.initialize(_make_context(), fl_ctx)
        try:
            trainer = backend._active_launch
            headers = {
                CellMessageAuthHeaderKey.CLIENT_NAME: "site-1",
                CellMessageAuthHeaderKey.TOKEN: "site-auth-token",
                CellMessageAuthHeaderKey.TOKEN_SIGNATURE: "site-auth-signature",
            }
            headers[bad_header] = "non-ascii-\N{SNOWMAN}"
            reply = env.cell.deliver(
                Topic.SESSION_READY,
                trainer.trainer_fqcn,
                {MsgKey.SESSION_ID: trainer.session_id},
                headers=headers,
            )
            assert reply.payload == {
                MsgKey.REPLY_TOPIC: Topic.ERROR,
                MsgKey.REASON: "delegated site authentication headers are not installed",
            }
        finally:
            backend.finalize(FLContext())

    def test_stale_process_hello_is_rejected_without_failing_session(self, env):
        backend, _ = _initialized_backend(env)
        try:
            trainer = backend._active_launch
            stale_fqcn = f"{CJ_FQCN}.client_api_trainer_99"
            reply = env.cell.deliver(
                Topic.HELLO,
                stale_fqcn,
                {
                    MsgKey.TRAINER_FQCN: stale_fqcn,
                    MsgKey.PROOF: trainer.token,
                    MsgKey.PROTOCOL_VERSION: PROTOCOL_VERSION,
                    MsgKey.JOB_ID: "job-1",
                    MsgKey.SITE_NAME: "site-1",
                    MsgKey.RANK: 0,
                },
            )
            assert reply.payload[MsgKey.REPLY_TOPIC] == Topic.HELLO_REJECTED
            # the current, already-authenticated session is untouched
            assert trainer.ready.is_set() and trainer.reject_reason is None
        finally:
            backend.finalize(FLContext())

    def test_duplicate_hello_is_idempotent(self, env):
        backend, _ = _initialized_backend(env)
        try:
            trainer = backend._active_launch
            first_session_id = trainer.session_id
            config = env.harness.bootstrap_configs[0]
            reply = env.cell.deliver(
                Topic.HELLO,
                trainer.trainer_fqcn,
                {
                    MsgKey.TRAINER_FQCN: config[BootstrapKey.TRAINER_FQCN],
                    MsgKey.PROOF: config[BootstrapKey.LAUNCH_TOKEN],
                    MsgKey.PROTOCOL_VERSION: PROTOCOL_VERSION,
                    MsgKey.JOB_ID: "job-1",
                    MsgKey.SITE_NAME: "site-1",
                    MsgKey.RANK: 0,
                },
            )
            assert reply.payload[MsgKey.REPLY_TOPIC] == Topic.HELLO_ACCEPTED
            assert reply.payload[MsgKey.SESSION_ID] == first_session_id, "duplicate HELLO must not mint a new session"
        finally:
            backend.finalize(FLContext())

    @pytest.mark.parametrize(
        "mutation,expect_reason",
        [
            ({MsgKey.PROTOCOL_VERSION: PROTOCOL_VERSION - 1}, "protocol version"),
            ({MsgKey.PROTOCOL_VERSION: 99}, "protocol version"),
            ({MsgKey.JOB_ID: "job-2"}, "job id mismatch"),
            ({MsgKey.SITE_NAME: "site-2"}, "site name mismatch"),
            ({MsgKey.RANK: 1}, "rank"),
        ],
        ids=["old_version", "future_version", "bad_job_id", "bad_site_name", "nonzero_rank"],
    )
    def test_invalid_hello_fields_rejected(self, env, mutation, expect_reason):
        env.harness.hello_mutator = lambda payload: payload.update(mutation)
        backend = ExternalProcessBackend()
        fl_ctx = _make_fl_ctx(_make_engine(env.cell), env.app_dir)
        with pytest.raises(RuntimeError):
            backend.initialize(_make_context(launch_timeout=0.3), fl_ctx)
        reply = env.harness.hello_replies[0]
        assert reply.payload[MsgKey.REPLY_TOPIC] == Topic.HELLO_REJECTED
        assert expect_reason in reply.payload[MsgKey.REASON]

    def test_nonzero_rank_does_not_latch_launch_failure(self, env):
        """A non-zero rank's HELLO must not fail the launch wait: the real rank 0 may
        still connect (rank contract)."""
        ranks = iter([1, 0])
        env.harness.hello_mutator = lambda payload: payload.update({MsgKey.RANK: next(ranks)})
        original_popen = env.harness.popen

        def popen_with_two_hellos(args, **kwargs):
            process = original_popen(args, **kwargs)  # HELLO with rank 1 -> rejected
            config = env.harness.bootstrap_configs[-1]
            payload = {
                MsgKey.TRAINER_FQCN: config[BootstrapKey.TRAINER_FQCN],
                MsgKey.PROOF: config[BootstrapKey.LAUNCH_TOKEN],
                MsgKey.PROTOCOL_VERSION: PROTOCOL_VERSION,
                MsgKey.JOB_ID: "job-1",
                MsgKey.SITE_NAME: "site-1",
                MsgKey.RANK: next(ranks),
            }
            hello_reply = env.cell.deliver(
                Topic.HELLO, config[BootstrapKey.TRAINER_FQCN], payload
            )  # rank 0 -> accepted
            env.cell.deliver(
                Topic.SESSION_READY,
                config[BootstrapKey.TRAINER_FQCN],
                {MsgKey.SESSION_ID: hello_reply.payload[MsgKey.SESSION_ID]},
            )
            return process

        env.harness.popen = popen_with_two_hellos
        backend, _ = _initialized_backend(env, launch_timeout=5.0)
        try:
            assert backend._active_launch.ready.is_set()
        finally:
            backend.finalize(FLContext())

    def test_hello_with_non_dict_payload_is_a_protocol_error(self, env):
        backend, _ = _initialized_backend(env)
        try:
            reply = env.cell.deliver(Topic.HELLO, "anywhere", "not-a-dict")
            assert reply.get_header(MessageHeaderKey.RETURN_CODE) == CellReturnCode.INVALID_REQUEST
        finally:
            backend.finalize(FLContext())

    def test_hello_after_finalize_is_rejected(self, env):
        backend, _ = _initialized_backend(env)
        config = env.harness.bootstrap_configs[0]
        backend.finalize(FLContext())

        reply = env.cell.deliver(
            Topic.HELLO,
            config[BootstrapKey.TRAINER_FQCN],
            {
                MsgKey.TRAINER_FQCN: config[BootstrapKey.TRAINER_FQCN],
                MsgKey.PROOF: config[BootstrapKey.LAUNCH_TOKEN],
                MsgKey.PROTOCOL_VERSION: PROTOCOL_VERSION,
                MsgKey.JOB_ID: "job-1",
                MsgKey.RANK: 0,
            },
        )
        assert reply.payload[MsgKey.REPLY_TOPIC] == Topic.HELLO_REJECTED
        # by the _closed gate specifically, not merely because the trainer is gone
        assert reply.payload[MsgKey.REASON] == "backend is closed"


class TestFinishedTrainer:
    def _run_one_round_then_exit(self, env, rc, deliver_result=True):
        backend, fl_ctx = _initialized_backend(env)
        if deliver_result:
            _install_auto_result(env)
            assert backend.execute("train", Shareable(), fl_ctx, Signal()).get_return_code() == ReturnCode.OK
        env.harness.processes[0].exit(rc)
        return backend, fl_ctx

    def test_clean_exit_after_result_answers_train_with_zero_steps(self, env):
        backend, fl_ctx = self._run_one_round_then_exit(env, rc=0)
        try:
            for _ in range(2):
                result = backend.execute("train", Shareable(), fl_ctx, Signal())
                assert result.get_return_code() == ReturnCode.OK
                dxo = from_shareable(result)
                assert dxo.data == {}
                assert dxo.get_meta_prop(FLMetaKey.NUM_STEPS_CURRENT_ROUND) == 0
            assert backend._abort is False
        finally:
            backend.finalize(FLContext())

    def test_clean_exit_after_result_fails_non_train_task_without_abort(self, env):
        backend, fl_ctx = self._run_one_round_then_exit(env, rc=0)
        try:
            result = backend.execute("validate", Shareable(), fl_ctx, Signal())
            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            assert backend._abort is False
        finally:
            backend.finalize(FLContext())

    def test_crash_after_result_still_aborts(self, env):
        backend, fl_ctx = self._run_one_round_then_exit(env, rc=1)
        try:
            result = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            assert backend._abort is True
        finally:
            backend.finalize(FLContext())

    def test_clean_exit_without_result_still_aborts(self, env):
        backend, fl_ctx = self._run_one_round_then_exit(env, rc=0, deliver_result=False)
        try:
            result = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            assert backend._abort is True
        finally:
            backend.finalize(FLContext())

    def test_clean_exit_during_result_wait_answers_train_with_zero_steps(self, env, monkeypatch):
        backend, fl_ctx = _initialized_backend(env)
        try:
            _install_auto_result(env)
            assert backend.execute("train", Shareable(), fl_ctx, Signal()).get_return_code() == ReturnCode.OK

            def _accept_without_result(topic, _target, request):
                if topic == Topic.TASK_READY:
                    return make_cell_reply(
                        CellReturnCode.OK,
                        body={
                            MsgKey.REPLY_TOPIC: Topic.TASK_ACCEPTED,
                            MsgKey.TASK_ID: request.payload[MsgKey.TASK_ID],
                        },
                    )
                return make_cell_reply(CellReturnCode.OK)

            env.cell.on_request = _accept_without_result
            task = ebp.CellTask(task_id="result-wait-exit")
            monkeypatch.setattr(ebp, "CellTask", lambda **_kwargs: task)

            def _exit_during_wait(_timeout):
                env.harness.processes[0].exit(0)
                return False

            monkeypatch.setattr(task.result_ready, "wait", _exit_during_wait)

            result = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert result.get_return_code() == ReturnCode.OK
            dxo = from_shareable(result)
            assert dxo.data == {}
            assert dxo.get_meta_prop(FLMetaKey.NUM_STEPS_CURRENT_ROUND) == 0
            assert backend._abort is False
            assert not [f for f in env.cell.fired if f[0] == Topic.ABORT]
        finally:
            backend.finalize(FLContext())

    def test_live_rejection_does_not_wait_for_process_exit(self, env):
        backend, fl_ctx = _initialized_backend(env)
        try:
            _install_auto_result(env)
            assert backend.execute("train", Shareable(), fl_ctx, Signal()).get_return_code() == ReturnCode.OK

            def _reject_task(topic, _target, request):
                if topic == Topic.TASK_READY:
                    return make_cell_reply(
                        CellReturnCode.OK,
                        body={
                            MsgKey.REPLY_TOPIC: Topic.TASK_FAILED,
                            MsgKey.TASK_ID: request.payload[MsgKey.TASK_ID],
                            MsgKey.REASON: "invalid task model",
                        },
                    )
                return make_cell_reply(CellReturnCode.OK)

            env.cell.on_request = _reject_task
            result = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            assert env.harness.processes[0].wait_timeouts == []
        finally:
            backend.finalize(FLContext())

    def test_live_heartbeat_timeout_does_not_wait_for_process_exit(self, env, backend_clock):
        backend, fl_ctx = _initialized_backend(env, heartbeat_interval=0.02, heartbeat_timeout=0.08)
        try:
            _install_auto_result(env)
            assert backend.execute("train", Shareable(), fl_ctx, Signal()).get_return_code() == ReturnCode.OK

            backend_clock.advance(0.1)
            result = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            assert backend._abort is True
            assert env.harness.processes[0].wait_timeouts == []
        finally:
            backend.finalize(FLContext())

    def test_shutting_down_rejection_waits_for_leader_and_group_under_zero_shutdown_timeout(self, env, backend_clock):
        backend, fl_ctx = _initialized_backend(env, shutdown_timeout=0.0)
        try:
            _install_auto_result(env)
            assert backend.execute("train", Shareable(), fl_ctx, Signal()).get_return_code() == ReturnCode.OK

            proc = env.harness.processes[0]
            proc.extra_group_members = True
            wait_started = threading.Event()
            exited = threading.Event()
            orig_wait = proc.wait

            def _wait_and_signal(timeout=None):
                wait_started.set()
                return orig_wait(timeout=timeout)

            proc.wait = _wait_and_signal
            backend_clock.sleep = lambda _t: exited.wait(0.01)

            def _stopping_reply(topic, _target, request):
                if topic == Topic.TASK_READY:
                    return make_cell_reply(
                        CellReturnCode.OK,
                        body={
                            MsgKey.REPLY_TOPIC: Topic.TASK_FAILED,
                            MsgKey.TASK_ID: request.payload[MsgKey.TASK_ID],
                            MsgKey.REASON: "session stopped",
                        },
                    )
                return make_cell_reply(CellReturnCode.OK)

            env.cell.on_request = _stopping_reply

            def _finish_trainer():
                assert wait_started.wait(WAIT_TIMEOUT)
                proc.exit(0)
                proc.extra_group_members = False
                exited.set()

            with ThreadGroup(wait_started, exited) as threads:
                threads.start(_finish_trainer)
                result = backend.execute("train", Shareable(), fl_ctx, Signal())

            assert result.get_return_code() == ReturnCode.OK
            assert from_shareable(result).get_meta_prop(FLMetaKey.NUM_STEPS_CURRENT_ROUND) == 0
            assert backend._abort is False
            assert proc.wait_timeouts != []
        finally:
            backend.finalize(FLContext())

    def test_abort_during_exit_wait_returns_task_aborted(self, env):
        backend, fl_ctx = _initialized_backend(env)
        try:
            _install_auto_result(env)
            assert backend.execute("train", Shareable(), fl_ctx, Signal()).get_return_code() == ReturnCode.OK

            proc = env.harness.processes[0]
            abort_signal = Signal()
            wait_started = threading.Event()
            orig_wait = proc.wait

            def _wait_and_signal(timeout=None):
                wait_started.set()
                return orig_wait(timeout=timeout)

            proc.wait = _wait_and_signal

            def _stopping_reply(topic, _target, request):
                if topic == Topic.TASK_READY:
                    return make_cell_reply(
                        CellReturnCode.OK,
                        body={
                            MsgKey.REPLY_TOPIC: Topic.TASK_FAILED,
                            MsgKey.TASK_ID: request.payload[MsgKey.TASK_ID],
                            MsgKey.REASON: "session stopped",
                        },
                    )
                return make_cell_reply(CellReturnCode.OK)

            env.cell.on_request = _stopping_reply

            def _trigger_abort():
                assert wait_started.wait(WAIT_TIMEOUT)
                abort_signal.trigger("cancelled")

            with ThreadGroup(wait_started) as threads:
                threads.start(_trigger_abort)
                result = backend.execute("train", Shareable(), fl_ctx, abort_signal)

            assert result.get_return_code() == ReturnCode.TASK_ABORTED
        finally:
            backend.finalize(FLContext())

    def test_clean_exit_preserves_diff_transfer_type_and_current_round(self, env):
        backend, fl_ctx = _initialized_backend(env, params_transfer_type=TransferType.DIFF)
        try:
            _install_auto_result(env)
            assert backend.execute("train", Shareable(), fl_ctx, Signal()).get_return_code() == ReturnCode.OK
            env.harness.processes[0].exit(0)

            task = Shareable()
            task.set_header(AppConstants.CURRENT_ROUND, 4)
            result = backend.execute("train", task, fl_ctx, Signal())
            assert result.get_return_code() == ReturnCode.OK
            dxo = from_shareable(result)
            assert dxo.data_kind == DataKind.WEIGHT_DIFF
            assert dxo.get_meta_prop(FLMetaKey.NUM_STEPS_CURRENT_ROUND) == 0
            assert result.get_header(AppConstants.CURRENT_ROUND) == 4
        finally:
            backend.finalize(FLContext())

    def test_clean_exit_after_validate_only_still_aborts_train(self, env):
        backend, fl_ctx = _initialized_backend(env)
        try:
            _install_auto_result(env)
            assert backend.execute("validate", Shareable(), fl_ctx, Signal()).get_return_code() == ReturnCode.OK
            env.harness.processes[0].exit(0)

            result = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            assert backend._abort is True
        finally:
            backend.finalize(FLContext())


class TestHeartbeatAndOperationalLiveness:
    def test_hello_advertises_heartbeat_policy(self, env):
        backend, _ = _initialized_backend(env, heartbeat_interval=0.02, heartbeat_timeout=0.2)
        try:
            body = env.harness.hello_replies[0].payload
            assert body[MsgKey.HEARTBEAT_INTERVAL] == 0.02
            assert body[MsgKey.HEARTBEAT_TIMEOUT] == 0.2
        finally:
            backend.finalize(FLContext())

    def test_heartbeat_is_bound_to_origin_and_session(self, env, monkeypatch):
        clock = ManualClock()
        monkeypatch.setattr(ebp, "time", clock)
        monkeypatch.setattr(cbp, "time", clock)
        backend, _ = _initialized_backend(env)
        try:
            trainer = backend._active_launch
            with trainer._activity_lock:
                trainer._last_peer_activity = clock.monotonic() - 5.0

            rejected = env.cell.deliver(
                Topic.HEARTBEAT,
                "foreign.cell",
                {MsgKey.SESSION_ID: trainer.session_id},
            )
            assert rejected.payload[MsgKey.REPLY_TOPIC] == Topic.ERROR
            assert trainer.peer_silent_for() == 5.0

            accepted = env.cell.deliver(
                Topic.HEARTBEAT,
                trainer.trainer_fqcn,
                {MsgKey.SESSION_ID: trainer.session_id},
            )
            assert accepted.payload == {
                MsgKey.REPLY_TOPIC: Topic.HEARTBEAT,
                MsgKey.SESSION_ID: trainer.session_id,
            }
            assert trainer.peer_silent_for() == 0.0
        finally:
            backend.finalize(FLContext())

    def test_heartbeat_cannot_clear_external_process_result_barrier(self, env):
        backend, _ = _initialized_backend(env)
        trainer = backend._active_launch
        try:
            trainer.result_source_live.set()

            reply = env.cell.deliver(
                Topic.HEARTBEAT,
                trainer.trainer_fqcn,
                {
                    MsgKey.SESSION_ID: trainer.session_id,
                    MsgKey.RESULT_SOURCE_LIVE: False,
                },
            )

            assert reply.payload[MsgKey.REPLY_TOPIC] == Topic.HEARTBEAT
            assert trainer.result_source_live.is_set()
        finally:
            trainer.result_source_live.clear()
            backend.finalize(FLContext())

    def test_missing_heartbeat_bounds_unlimited_result_wait(self, env, monkeypatch):
        backend, fl_ctx = _initialized_backend(
            env,
            heartbeat_interval=0.02,
            heartbeat_timeout=0.08,
            result_wait_timeout=None,
        )
        try:
            trainer = backend._active_launch
            task = ebp.CellTask(task_id="heartbeat-expiry")
            silent_for = 0.0

            def expire_heartbeat(_timeout):
                nonlocal silent_for
                # Advance liveness after entering the result wait, without sleeping.
                # A second wait means heartbeat expiry failed to bound the loop.
                if silent_for:
                    pytest.fail("result wait continued after heartbeat expiry")
                silent_for = 0.09
                return False

            monkeypatch.setattr(trainer, "peer_silent_for", lambda: silent_for)
            monkeypatch.setattr(ebp, "CellTask", lambda **_kwargs: task)
            result_wait = Mock(side_effect=expire_heartbeat)
            monkeypatch.setattr(task.result_ready, "wait", result_wait)

            result = backend.execute("train", Shareable(), fl_ctx, Signal())

            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            result_wait.assert_called_once()
            wait_timeout = result_wait.call_args.args[0]
            assert wait_timeout is not None and 0 < wait_timeout < 1.0
            assert "heartbeat timed out" in backend._abort_reason
            assert [f for f in env.cell.fired if f[0] == Topic.ABORT]
        finally:
            backend.finalize(FLContext())

    def test_completed_task_payload_transaction_does_not_restore_heartbeat_expiry(self, env, monkeypatch):
        clock = ManualClock()
        monkeypatch.setattr(ebp, "time", clock)
        monkeypatch.setattr(cbp, "time", clock)
        task = ebp.CellTask("test-task")
        monkeypatch.setattr(ebp, "CellTask", lambda **_kwargs: task)
        cancellation_observed = []
        pending_result = []
        waiter = SimpleNamespace(transaction_id="task-payload-tx", done=lambda: True)
        get_transfer_waiter = MagicMock(return_value=waiter)
        monkeypatch.setattr(ebp.DownloadService, "get_transfer_waiter", get_transfer_waiter)
        backend, fl_ctx = _initialized_backend(
            env,
            heartbeat_interval=0.02,
            heartbeat_timeout=0.05,
            result_wait_timeout=2.0,
        )
        try:

            def slow_materialization(topic, target, request):
                if topic != Topic.TASK_READY:
                    return make_cell_reply(CellReturnCode.OK)
                tx_created = env.cell.sent_kwargs[-1]["fobs_ctx_props"][ebp.RESULT_UPLOAD_TX_CREATED_CB_CTX_KEY]
                tx_created(SimpleNamespace(tx_id="task-payload-tx"))
                clock.advance(0.1)  # materialization outlasts heartbeat policy
                cancellation_observed.append(env.cell.sent_kwargs[-1]["abort_signal"].triggered)
                payload = request.payload
                result_payload = {
                    MsgKey.SESSION_ID: payload[MsgKey.SESSION_ID],
                    MsgKey.TASK_ID: payload[MsgKey.TASK_ID],
                    MsgKey.RESULT: _result_shareable(),
                }
                pending_result.append((target, result_payload))
                return _task_accepted_reply()

            def deliver_after_task_acceptance(_timeout):
                target, payload = pending_result.pop()
                env.cell.deliver(Topic.RESULT_READY, target, payload)
                return True

            monkeypatch.setattr(task.result_ready, "wait", deliver_after_task_acceptance)
            env.cell.on_request = slow_materialization
            env.cell.on_shutdown = lambda *_args: make_cell_reply(
                CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: False}
            )
            result = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert result.get_return_code() == ReturnCode.OK
            assert cancellation_observed == [False]
            assert pending_result == []
            get_transfer_waiter.assert_called_once_with("task-payload-tx")
        finally:
            # A frozen policy clock must not govern test-owned teardown waits.
            for process in env.harness.processes:
                process.exit(0)
            backend.finalize(FLContext())

    def test_task_ready_late_reply_is_rejected_by_task_wait_timeout(self, env, monkeypatch):
        # Heartbeat expiry is unrelated to this test and can win the race under a loaded CI worker.
        backend, fl_ctx = _initialized_backend(
            env,
            heartbeat_timeout=0.0,
            task_wait_timeout=0.1,
            result_wait_timeout=None,
        )
        try:
            now = [0.0]

            def delayed_inline_reply(topic, target, request):
                assert topic == Topic.TASK_READY
                now[0] = 0.15
                return _task_accepted_reply()

            env.cell.on_request = delayed_inline_reply
            # Replace only this module's clock, leaving logging and teardown alone.
            with monkeypatch.context() as clock_patch:
                clock_patch.setattr(ebp, "time", SimpleNamespace(monotonic=lambda: now[0]))
                result = backend.execute("train", Shareable(), fl_ctx, Signal())

            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            assert "TASK_READY timed out after 0.1s" in backend._abort_reason
            assert "TASK_READY was pending" in backend._abort_reason
        finally:
            backend.finalize(FLContext())

    @pytest.mark.skipif(os.name != "posix", reason="process-group semantics are POSIX")
    def test_surviving_worker_group_is_operationally_alive(self, env):
        backend, fl_ctx = _initialized_backend(env, shutdown_timeout=0.0)
        process = env.harness.processes[0]
        process.exit(0)
        process.extra_group_members = True
        try:
            _install_auto_result(env)
            result = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert result.get_return_code() == ReturnCode.OK
            assert backend._abort is False
        finally:
            process.extra_group_members = False
            backend.finalize(FLContext())

    @pytest.mark.skipif(sys.platform != "linux", reason="requires Linux procfs and subreaper semantics")
    def test_zombie_only_worker_group_is_not_alive(self):
        # A container PID 1 may leave orphaned trainer workers unreaped. Isolate
        # subreaper state and zombies in a child process so pytest owns neither.
        script = textwrap.dedent(
            """
            import ctypes
            import os
            import signal
            import subprocess
            import sys
            import threading
            import time
            from types import SimpleNamespace
            from unittest.mock import Mock, patch

            from nvflare.app_common.executors.client_api.external_process_backend import ExternalProcessBackend

            signal.signal(signal.SIGCHLD, signal.SIG_DFL)
            assert ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
            assert ctypes.CDLL(None).prctl(15, b"\\xff") == 0  # PR_SET_NAME with invalid UTF-8
            with open(f"/proc/{os.getpid()}/stat", "rb") as stat_file:
                assert b"\\xff" in stat_file.read()
            backend = ExternalProcessBackend()

            def states(pid):
                with open(f"/proc/{pid}/stat") as stat_file:
                    leader = stat_file.read().rsplit(")", 1)[1].split()[0]
                threads = []
                for tid in os.listdir(f"/proc/{pid}/task"):
                    try:
                        with open(f"/proc/{pid}/task/{tid}/stat") as stat_file:
                            threads.append(stat_file.read().rsplit(")", 1)[1].split()[0])
                    except FileNotFoundError:
                        continue
                return leader, threads

            def exercise(main_thread_exits):
                read_fd, write_fd = os.pipe()
                launcher = None
                worker_pid = None
                try:
                    if main_thread_exits:
                        worker_code = (
                            "import ctypes,os,sys,threading; "
                            "threading.Thread(target=lambda: os.read(int(sys.argv[1]), 1)).start(); "
                            "ctypes.CDLL(None).pthread_exit(None)"
                        )
                    else:
                        worker_code = "import os,sys; os.read(int(sys.argv[1]), 1)"
                    launcher_code = (
                        "import subprocess,sys; "
                        f"p=subprocess.Popen([sys.executable, '-c', {worker_code!r}, {str(read_fd)!r}], "
                        f"pass_fds=({read_fd},)); "
                        "print(p.pid, flush=True)"
                    )
                    launcher = subprocess.Popen(
                        [sys.executable, "-c", launcher_code],
                        start_new_session=True,
                        stdout=subprocess.PIPE,
                        text=True,
                        pass_fds=(read_fd,),
                    )
                    os.close(read_fd)
                    read_fd = None
                    worker_pid = int(launcher.stdout.readline())
                    assert launcher.wait(timeout=5) == 0
                    trainer = SimpleNamespace(
                        process=launcher,
                        pgid=launcher.pid,
                        _zombie_group_warning_lock=threading.Lock(),
                        _zombie_group_warning_logged=False,
                    )
                    warning = Mock()
                    backend.logger.warning = warning
                    if main_thread_exits:
                        deadline = time.monotonic() + 5
                        while time.monotonic() < deadline:
                            leader, threads = states(worker_pid)
                            if leader == "Z" and any(state != "Z" for state in threads):
                                break
                            time.sleep(0.02)
                        assert leader == "Z" and any(state != "Z" for state in threads)
                    assert backend._process_group_alive(trainer), "live orphaned worker was missed"
                    warning.assert_not_called()
                    os.write(write_fd, b"x")
                    os.close(write_fd)
                    write_fd = None
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        leader, threads = states(worker_pid)
                        if leader == "Z" and threads and all(state == "Z" for state in threads):
                            break
                        time.sleep(0.02)
                    assert leader == "Z" and threads and all(state == "Z" for state in threads)
                    os.killpg(trainer.pgid, 0)  # the original liveness probe still succeeds
                    real_scandir = os.scandir

                    def deny_task_status(path):
                        if path.endswith("/task"):
                            raise PermissionError("task status unavailable")
                        return real_scandir(path)

                    with patch.object(os, "scandir", deny_task_status):
                        assert backend._process_group_alive(trainer), "unknown thread state must stay conservative"
                    warning.assert_not_called()

                    real_open = open

                    for error in (PermissionError, ProcessLookupError):
                        def deny_stat(path, *args, **kwargs):
                            if path == f"/proc/{os.getpid()}/stat":
                                raise error("unrelated stat unavailable")
                            return real_open(path, *args, **kwargs)

                        with patch("builtins.open", deny_stat):
                            assert not backend._process_group_alive(trainer), "unrelated stat hid zombie group"
                    warning.assert_called_once()

                    def deny_group_stat(path, *args, **kwargs):
                        if path == f"/proc/{worker_pid}/stat":
                            raise PermissionError("trainer stat unavailable")
                        return real_open(path, *args, **kwargs)

                    with patch("builtins.open", deny_group_stat):
                        assert backend._process_group_alive(trainer), "unknown trainer state must stay conservative"

                    assert not backend._process_group_alive(trainer)
                    assert backend._await_group_exit(trainer, 0.1)
                    warning.assert_called_once()
                    message = warning.call_args.args[0]
                    assert "unreaped zombies" in message and "--init or tini" in message
                finally:
                    if read_fd is not None:
                        os.close(read_fd)
                    if write_fd is not None:
                        os.close(write_fd)
                    if launcher is not None:
                        try:
                            os.killpg(launcher.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        launcher.wait(timeout=5)
                    if worker_pid is not None:
                        os.waitpid(worker_pid, 0)

            exercise(main_thread_exits=False)
            exercise(main_thread_exits=True)
            """
        )
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=20)
        assert result.returncode == 0, result.stdout + result.stderr


class TestClosedGate:
    """Isolate _closed by restoring trainer state after callback teardown."""

    @staticmethod
    def _restore_launch(backend, trainer, token, session_id):
        trainer.token = token
        trainer.session_id = session_id
        backend._active_launch = trainer

    def _finalized_backend_with_launch(self, env, executor=None):
        backend, _ = _initialized_backend(env, executor=executor)
        trainer = backend._active_launch
        token, session_id = trainer.token, trainer.session_id
        backend.finalize(FLContext())
        self._restore_launch(backend, trainer, token, session_id)
        return backend, trainer

    def test_closed_gate_rejects_authenticated_hello(self, env):
        backend, trainer = self._finalized_backend_with_launch(env)
        reply = env.cell.deliver(
            Topic.HELLO,
            trainer.trainer_fqcn,
            {
                MsgKey.TRAINER_FQCN: trainer.trainer_fqcn,
                MsgKey.PROOF: trainer.token,
                MsgKey.PROTOCOL_VERSION: PROTOCOL_VERSION,
                MsgKey.JOB_ID: "job-1",
                MsgKey.RANK: 0,
            },
        )
        assert reply.payload[MsgKey.REPLY_TOPIC] == Topic.HELLO_REJECTED
        assert reply.payload[MsgKey.REASON] == "backend is closed"

    def test_closed_gate_rejects_valid_result_ready(self, env):
        backend, trainer = self._finalized_backend_with_launch(env)
        task = ebp._TaskContext(task_id="task-1")
        backend._current_task = task

        reply = env.cell.deliver(
            Topic.RESULT_READY,
            trainer.trainer_fqcn,
            {
                MsgKey.SESSION_ID: trainer.session_id,
                MsgKey.TASK_ID: "task-1",
                MsgKey.RESULT: _result_shareable(),
            },
        )
        assert reply.payload[MsgKey.REPLY_TOPIC] == Topic.RESULT_REJECTED
        assert reply.payload[MsgKey.REASON] == "backend is closed"
        assert not task.result_ready.is_set()

    def test_closed_gate_drops_log(self, env):
        executor = MagicMock()
        backend, trainer = self._finalized_backend_with_launch(env, executor=executor)
        executor.fire_log_analytics.reset_mock()

        env.cell.deliver(
            Topic.LOG,
            trainer.trainer_fqcn,
            {
                MsgKey.SESSION_ID: trainer.session_id,
                "key": "accuracy",
                "value": 0.9,
                "data_type": AnalyticsDataType.SCALAR,
            },
        )
        executor.fire_log_analytics.assert_not_called()


class TestExecute:
    def test_execute_round_trip(self, env):
        backend, fl_ctx = _initialized_backend(env)
        try:
            seen = _install_auto_result(env)

            task = Shareable()
            task.set_header(AppConstants.CURRENT_ROUND, 3)
            result = backend.execute("train", task, fl_ctx, Signal())

            assert isinstance(result, Shareable)
            assert result.get_return_code() == ReturnCode.OK
            # the round travels back on the result for workflow bookkeeping
            assert result.get_header(AppConstants.CURRENT_ROUND) == 3

            # TASK_READY carried the full correlation envelope
            topic, target, payload = seen.task_payloads[0]
            trainer = backend._active_launch
            assert topic == Topic.TASK_READY and target == trainer.trainer_fqcn
            assert env.cell.sent[0][3] is None
            assert payload[MsgKey.SESSION_ID] == trainer.session_id
            assert payload[MsgKey.TASK_NAME] == "train"
            assert payload[MsgKey.TASK_ID]
            assert payload[MsgKey.MODEL] is task
            # Call-scoped FOBS metadata tells Cell/ViaDownloader who must materialize
            # the direct task Shareable; there is no second payload-attempt envelope.
            assert env.cell.sent_kwargs[0]["receiver_ids"] == (trainer.trainer_fqcn,)
            assert "fobs_ctx_props" in env.cell.sent_kwargs[0]
            assert task.get_header(FLMetaKey.JOB_ID) == "job-1"
            assert task.get_header(FLMetaKey.SITE_NAME) == "site-1"
            # RESULT_READY carried a direct Shareable and was control-acked.
            assert seen.result_replies[0].payload[MsgKey.REPLY_TOPIC] == Topic.RESULT_ACCEPTED
        finally:
            backend.finalize(FLContext())

    def test_next_task_does_not_clear_a_prior_send_barrier(self, env):
        backend, fl_ctx = _initialized_backend(env)
        trainer = backend._active_launch
        trainer.result_source_live.set()  # prior round accepted; trainer send still settling
        barrier_seen = []

        def handler(topic, target, request):
            barrier_seen.append(trainer.result_source_live.is_set())
            payload = request.payload
            env.cell.deliver(
                Topic.RESULT_READY,
                target,
                {
                    MsgKey.SESSION_ID: payload[MsgKey.SESSION_ID],
                    MsgKey.TASK_ID: payload[MsgKey.TASK_ID],
                    MsgKey.RESULT: _result_shareable(),
                },
            )
            return _task_accepted_reply()

        env.cell.on_request = handler
        env.cell.on_shutdown = lambda *_args: make_cell_reply(
            CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: False}
        )
        try:
            result = backend.execute("train", Shareable(), fl_ctx, Signal())

            assert result.get_return_code() == ReturnCode.OK
            assert barrier_seen == [True]
        finally:
            backend.finalize(FLContext())

    def test_result_arriving_asynchronously_wakes_the_wait(self, env, monkeypatch):
        """Deliver only after the result wait starts and verify event notification."""
        backend, fl_ctx = _initialized_backend(env, result_wait_timeout=30.0)
        task = ebp.CellTask(task_id="async-result")
        wait_entered = threading.Event()
        original_wait = task.result_ready.wait
        workers = []
        deliveries = []
        now = [0.0]

        def advance_clock():
            now[0] += 0.01
            return now[0]

        def advance_sleep(delay):
            now[0] += delay

        def wait_for_result(_timeout):
            wait_entered.set()
            assert original_wait(5.0), "the result handler must notify the waiting event"
            return True

        result_wait = Mock(side_effect=wait_for_result)
        monkeypatch.setattr(task.result_ready, "wait", result_wait)
        monkeypatch.setattr(ebp, "CellTask", lambda **_kwargs: task)
        try:

            def handler(topic, target, request):
                payload = request.payload
                result_payload = {
                    MsgKey.SESSION_ID: payload[MsgKey.SESSION_ID],
                    MsgKey.TASK_ID: payload[MsgKey.TASK_ID],
                    MsgKey.RESULT: _result_shareable(),
                }

                def deliver_after_wait_starts():
                    if wait_entered.wait(5.0):
                        deliveries.append(env.cell.deliver(Topic.RESULT_READY, target, result_payload))

                worker = threading.Thread(target=deliver_after_wait_starts, daemon=True)
                workers.append(worker)
                worker.start()
                return _task_accepted_reply()

            env.cell.on_request = handler
            env.cell.on_shutdown = lambda *_args: make_cell_reply(
                CellReturnCode.OK, body={MsgKey.RESULT_SOURCE_LIVE: False}
            )
            # A regression that skips the event wait reaches the deadline in
            # simulated time; the worker/event handoff retains its real watchdog.
            with monkeypatch.context() as clock_patch:
                clock_patch.setattr(ebp, "time", SimpleNamespace(monotonic=advance_clock, sleep=advance_sleep))
                result = backend.execute("train", Shareable(), fl_ctx, Signal())

            assert result.get_return_code() == ReturnCode.OK
            for worker in workers:
                worker.join(5.0)
                assert not worker.is_alive()
            result_wait.assert_called_once()
            assert deliveries
            assert deliveries[0].get_header(MessageHeaderKey.RETURN_CODE) == CellReturnCode.OK
        finally:
            wait_entered.set()
            for worker in workers:
                worker.join(5.0)
            backend.finalize(FLContext())

    def test_client_api_channel_takes_the_streaming_request_path(self):
        """Verify CLIENT_API routing supplies streaming timeout and cancellation."""
        from nvflare.fuel.f3.cellnet.cell import _is_stream_channel

        assert _is_stream_channel(CHANNEL) is True

    def test_task_wait_timeout_is_not_a_cell_idle_timeout(self, env):
        backend, fl_ctx = _initialized_backend(env, task_wait_timeout=7.5)
        try:
            _install_auto_result(env)
            assert backend.execute("train", Shareable(), fl_ctx, Signal()).get_return_code() == ReturnCode.OK
            assert env.cell.sent[0][3] is None
        finally:
            backend.finalize(FLContext())

    def test_task_ready_send_does_not_hang_past_abort(self, env):
        backend, fl_ctx = _initialized_backend(env, result_wait_timeout=30.0)
        request_entered = threading.Event()
        cancellation_started = []
        try:
            abort_signal = Signal()

            def wedged_handler(topic, target, request):
                cancel = env.cell.sent_kwargs[-1]["abort_signal"]
                request_entered.set()
                wait_for(lambda: cancel.triggered, message="in-flight request was not cancelled")
                return _task_accepted_reply()

            env.cell.on_request = wedged_handler

            def abort_request():
                assert request_entered.wait(WAIT_TIMEOUT), "TASK_READY was not sent"
                cancellation_started.append(time.monotonic())
                abort_signal.trigger("stop")

            with ThreadGroup(request_entered) as workers:
                workers.start(abort_request)
                result = backend.execute("train", Shareable(), fl_ctx, abort_signal)
                execution_finished = time.monotonic()

            assert (
                cancellation_started and cancellation_started[0] <= execution_finished
            ), "execute completed before the test triggered cancellation"
            assert (
                execution_finished - cancellation_started[0] < 5
            ), "in-flight cancellation exceeded its response budget"
            assert result.get_return_code() == ReturnCode.TASK_ABORTED
            assert [f for f in env.cell.fired if f[0] == Topic.ABORT]
            # the request itself was cancelled through the streaming path's native
            # abort_signal — the cell waiter is released, not abandoned until timeout
            cancel = env.cell.sent_kwargs[0].get("abort_signal")
            assert cancel is not None and cancel.triggered
        finally:
            backend.finalize(FLContext())

    def test_task_ready_send_detects_process_death(self, env):
        backend, fl_ctx = _initialized_backend(env, result_wait_timeout=30.0)
        request_entered = threading.Event()
        cancellation_started = []
        try:

            def wedged_handler(topic, target, request):
                cancel = env.cell.sent_kwargs[-1]["abort_signal"]
                request_entered.set()
                wait_for(lambda: cancel.triggered, message="dead trainer did not cancel TASK_READY")
                return _task_accepted_reply()

            env.cell.on_request = wedged_handler

            def exit_during_request():
                assert request_entered.wait(WAIT_TIMEOUT), "TASK_READY was not sent"
                cancellation_started.append(time.monotonic())
                env.harness.processes[0].exit(1)

            with ThreadGroup(request_entered) as workers:
                workers.start(exit_during_request)
                result = backend.execute("train", Shareable(), fl_ctx, Signal())
                execution_finished = time.monotonic()

            assert (
                cancellation_started and cancellation_started[0] <= execution_finished
            ), "execute completed before the test triggered cancellation"
            assert (
                execution_finished - cancellation_started[0] < 5
            ), "in-flight cancellation exceeded its response budget"
            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            assert "TASK_READY was pending" in backend._abort_reason
        finally:
            backend.finalize(FLContext())

    def test_task_ready_cancellation_deletes_tracked_transactions(self, env, monkeypatch):
        waiter = SimpleNamespace(transaction_id="task-payload-tx", done=lambda: False)
        deleted = []
        monkeypatch.setattr(ebp.DownloadService, "get_transfer_waiter", lambda _tx_id: waiter)
        monkeypatch.setattr(ebp.DownloadService, "delete_transaction", deleted.append)
        backend, fl_ctx = _initialized_backend(env, result_wait_timeout=30.0)
        try:

            def wedged_handler(topic, target, request):
                tx_created = env.cell.sent_kwargs[-1]["fobs_ctx_props"][ebp.RESULT_UPLOAD_TX_CREATED_CB_CTX_KEY]
                tx_created(SimpleNamespace(tx_id="task-payload-tx"))
                env.harness.processes[0].exit(1)
                cancel = env.cell.sent_kwargs[-1]["abort_signal"]
                while not cancel.triggered:
                    time.sleep(0.005)
                return _task_accepted_reply()

            env.cell.on_request = wedged_handler
            result = backend.execute("train", Shareable(), fl_ctx, Signal())

            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            assert deleted == ["task-payload-tx"]
        finally:
            backend.finalize(FLContext())

    def test_task_ready_rejection_deletes_tracked_transactions(self, env, monkeypatch):
        waiter = SimpleNamespace(transaction_id="task-payload-tx", done=lambda: False)
        deleted = []
        monkeypatch.setattr(ebp.DownloadService, "get_transfer_waiter", lambda _tx_id: waiter)
        monkeypatch.setattr(ebp.DownloadService, "delete_transaction", deleted.append)
        backend, fl_ctx = _initialized_backend(env)
        try:

            def reject_task(topic, target, request):
                tx_created = env.cell.sent_kwargs[-1]["fobs_ctx_props"][ebp.RESULT_UPLOAD_TX_CREATED_CB_CTX_KEY]
                tx_created(SimpleNamespace(tx_id="task-payload-tx"))
                return make_cell_reply(
                    CellReturnCode.OK,
                    body={MsgKey.REPLY_TOPIC: Topic.TASK_FAILED, MsgKey.REASON: "trainer rejected task"},
                )

            env.cell.on_request = reject_task
            result = backend.execute("train", Shareable(), fl_ctx, Signal())

            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            assert deleted == ["task-payload-tx"]
        finally:
            backend.finalize(FLContext())

    def test_task_ready_send_detects_backend_close(self, env):
        """Backend closure must cancel an in-flight TASK_READY send."""
        backend, fl_ctx = _initialized_backend(env, result_wait_timeout=30.0)
        request_entered = threading.Event()
        cancellation_started = []
        try:

            def wedged_handler(topic, target, request):
                cancel = env.cell.sent_kwargs[-1]["abort_signal"]
                request_entered.set()
                wait_for(lambda: cancel.triggered, message="backend close did not cancel TASK_READY")
                return _task_accepted_reply()

            env.cell.on_request = wedged_handler

            def close_during_request():
                assert request_entered.wait(WAIT_TIMEOUT), "TASK_READY was not sent"
                cancellation_started.append(time.monotonic())
                backend._closed = True

            with ThreadGroup(request_entered) as workers:
                workers.start(close_during_request)
                result = backend.execute("train", Shareable(), fl_ctx, Signal())
                execution_finished = time.monotonic()

            assert (
                cancellation_started and cancellation_started[0] <= execution_finished
            ), "execute completed before the test triggered cancellation"
            assert (
                execution_finished - cancellation_started[0] < 5
            ), "in-flight cancellation exceeded its response budget"
            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            # the parked request was cancelled through the streaming path's native signal
            cancel = env.cell.sent_kwargs[0].get("abort_signal")
            assert cancel is not None and cancel.triggered
        finally:
            backend._closed = False  # let finalize run its normal teardown
            backend.finalize(FLContext())

    def test_concurrent_execute_rejects_second_without_disturbing_first(self, env):
        """ClientRunner may call execute concurrently; rejection must preserve the active task."""
        backend, fl_ctx = _initialized_backend(env, result_wait_timeout=30.0)
        first_in_flight = threading.Event()
        let_first_finish = threading.Event()
        results = {}

        def handler(topic, target, request):
            payload = request.payload
            # park the FIRST task inside execute (current task installed, awaiting result)
            # so the second arrives concurrently; then release it with a real result
            first_in_flight.set()
            let_first_finish.wait(10.0)
            env.cell.deliver(
                Topic.RESULT_READY,
                target,
                {
                    MsgKey.SESSION_ID: payload[MsgKey.SESSION_ID],
                    MsgKey.TASK_ID: payload[MsgKey.TASK_ID],
                    MsgKey.RESULT: _result_shareable(),
                },
            )
            return _task_accepted_reply()

        env.cell.on_request = handler
        try:
            t1 = threading.Thread(
                target=lambda: results.__setitem__("first", backend.execute("train", Shareable(), fl_ctx, Signal()))
            )
            t1.start()
            assert first_in_flight.wait(5.0), "first task did not reach in-flight state"
            active_task = backend._current_task

            # second task arrives while the first is active -> must be rejected, not admitted
            second = backend.execute("evaluate", Shareable(), fl_ctx, Signal())
            assert second.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            assert backend._current_task is active_task, "the rejected task must not replace or clear the active one"

            let_first_finish.set()
            t1.join(10.0)
            assert results["first"].get_return_code() == ReturnCode.OK, "first task's result must still be accepted"
        finally:
            let_first_finish.set()
            backend.finalize(FLContext())

    def test_busy_rejection_honors_triggered_abort(self, env):
        backend, fl_ctx = _initialized_backend(env, result_wait_timeout=30.0)
        first_in_flight = threading.Event()
        let_first_finish = threading.Event()

        def handler(topic, target, request):
            payload = request.payload
            first_in_flight.set()
            let_first_finish.wait(10.0)
            env.cell.deliver(
                Topic.RESULT_READY,
                target,
                {
                    MsgKey.SESSION_ID: payload[MsgKey.SESSION_ID],
                    MsgKey.TASK_ID: payload[MsgKey.TASK_ID],
                    MsgKey.RESULT: _result_shareable(),
                },
            )
            return _task_accepted_reply()

        env.cell.on_request = handler
        try:
            t1 = threading.Thread(target=lambda: backend.execute("train", Shareable(), fl_ctx, Signal()))
            t1.start()
            assert first_in_flight.wait(5.0)
            active_task = backend._current_task

            aborted = Signal()
            aborted.trigger("stop")
            second = backend.execute("evaluate", Shareable(), fl_ctx, aborted)
            assert second.get_return_code() == ReturnCode.TASK_ABORTED
            # the active task's trainer was untouched: no ABORT was sent for the rejected call
            assert backend._current_task is active_task

            let_first_finish.set()
            t1.join(10.0)
        finally:
            let_first_finish.set()
            backend.finalize(FLContext())

    def test_raising_per_task_stop_still_releases_the_gate(self, env, monkeypatch):
        backend, fl_ctx = _initialized_backend(env, launch_once=False)
        _install_auto_result(env)
        real_stop = backend._stop_trainer
        calls = {"n": 0}

        def raising_stop(trainer, natural_exit_wait):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("stop boom")
            return real_stop(trainer, natural_exit_wait)

        monkeypatch.setattr(backend, "_stop_trainer", raising_stop)
        try:
            first = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert first.get_return_code() == ReturnCode.OK  # a raising stop must not mask the result
            # the gate was released despite the raising stop: a second task is admitted
            second = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert second.get_return_code() == ReturnCode.OK
        finally:
            backend.finalize(FLContext())

    def test_finalize_barriers_no_process_started_after_close(self, env, monkeypatch):
        """Finalize must close admission before an in-progress launch reaches Popen."""
        backend, fl_ctx = _initialized_backend(env, launch_once=False)
        in_write = threading.Event()
        let_write = threading.Event()
        real_write = ebp.write_bootstrap_config

        def hooked_write(path, config):
            in_write.set()
            let_write.wait(5.0)
            return real_write(path, config)

        monkeypatch.setattr(ebp, "write_bootstrap_config", hooked_write)

        box = {}
        t = threading.Thread(
            target=lambda: box.__setitem__("r", backend.execute("train", Shareable(), fl_ctx, Signal()))
        )
        t.start()
        assert in_write.wait(5.0), "execute did not reach the bootstrap write (trainer installed, pre-Popen)"

        f = threading.Thread(target=lambda: backend.finalize(FLContext()))
        f.start()
        # finalize sets _closed synchronously, then barriers on the gate the execute holds
        deadline = time.monotonic() + 5.0
        while not backend._closed and time.monotonic() < deadline:
            time.sleep(0.01)
        assert backend._closed

        let_write.set()  # let the launch proceed to the pre-Popen _closed check -> bail
        t.join(5.0)
        f.join(5.0)

        assert env.harness.processes == [], "no trainer process may be started after finalize set _closed"
        assert box["r"].get_return_code() == ReturnCode.EXECUTION_EXCEPTION

    def test_closed_launch_path_does_not_self_deadlock(self, env, monkeypatch):
        """Launch releases its stop lock before exception cleanup reacquires it."""
        backend, fl_ctx = _initialized_backend(env, launch_once=False, shutdown_timeout=0.0)
        in_write = threading.Event()
        let_write_finish = threading.Event()
        launch_has_stop_lock = threading.Event()
        let_launch_check_closed = threading.Event()
        finalize_reached_gate = threading.Event()
        real_write = ebp.write_bootstrap_config

        def hooked_write(path, config):
            in_write.set()
            assert let_write_finish.wait(5.0)
            return real_write(path, config)

        monkeypatch.setattr(ebp, "write_bootstrap_config", hooked_write)

        box = {}
        execute_thread = threading.Thread(
            target=lambda: box.__setitem__("result", backend.execute("train", Shareable(), fl_ctx, Signal()))
        )
        execute_thread.start()
        assert in_write.wait(5.0), "execute did not register its trainer before Popen"

        trainer = backend._active_launch
        real_stop_lock = trainer._stop_lock

        class PausingStopLock:
            pause_next_enter = True

            def __enter__(self):
                real_stop_lock.acquire()
                if self.pause_next_enter:
                    self.pause_next_enter = False
                    launch_has_stop_lock.set()
                    if not let_launch_check_closed.wait(5.0):
                        real_stop_lock.release()
                        raise AssertionError("finalize did not close the backend while launch held the stop lock")
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                real_stop_lock.release()

        real_execute_gate = backend._execute_gate

        class ObservedExecuteGate:
            def acquire(self, *args, **kwargs):
                finalize_reached_gate.set()
                return real_execute_gate.acquire(*args, **kwargs)

            def release(self):
                real_execute_gate.release()

        trainer._stop_lock = PausingStopLock()
        backend._execute_gate = ObservedExecuteGate()
        let_write_finish.set()
        assert launch_has_stop_lock.wait(5.0), "launch did not enter the stop-lock critical section"

        finalize_thread = threading.Thread(target=lambda: backend.finalize(FLContext()))
        finalize_thread.start()
        assert finalize_reached_gate.wait(5.0), "finalize did not close the backend before its gate wait"
        assert backend._closed
        let_launch_check_closed.set()

        execute_thread.join(5.0)
        finalize_thread.join(5.0)

        assert not execute_thread.is_alive()
        assert not finalize_thread.is_alive()
        assert env.harness.processes == []
        assert box["result"].get_return_code() == ReturnCode.EXECUTION_EXCEPTION

    @pytest.mark.parametrize("abort_latched", [False, True], ids=["normal", "abort"])
    def test_finalize_stops_process_returned_after_launch_cleanup(self, env, monkeypatch, abort_latched):
        """Finalize must wait for an in-flight Popen and stop its process before returning."""
        backend, fl_ctx = _initialized_backend(
            env,
            launch_once=False,
            shutdown_timeout=0.0,
            stop_grace_period=0.0,
        )
        env.harness.auto_hello = False
        process_started = threading.Event()
        let_popen_return = threading.Event()
        real_popen = env.harness.popen

        def blocked_popen(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            process_started.set()
            let_popen_return.wait(5.0)
            return process

        monkeypatch.setattr(ebp.subprocess, "Popen", blocked_popen)

        box = {}
        execute_thread = threading.Thread(
            target=lambda: box.__setitem__("result", backend.execute("train", Shareable(), fl_ctx, Signal()))
        )
        execute_thread.start()
        assert process_started.wait(5.0), "execute did not enter the Popen-in-flight window"

        if abort_latched:
            backend._latch_abort("job aborted")
        process = env.harness.processes[0]
        stop_started = threading.Event()
        finalize_done = threading.Event()
        process_alive_at_finalize_return = []
        real_stop = backend._stop_trainer

        def observed_stop(trainer, natural_exit_wait):
            stop_started.set()
            return real_stop(trainer, natural_exit_wait)

        monkeypatch.setattr(backend, "_stop_trainer", observed_stop)

        def finalize():
            backend.finalize(FLContext())
            process_alive_at_finalize_return.append(process.returncode is None)
            finalize_done.set()

        finalize_thread = threading.Thread(target=finalize)
        finalize_thread.start()
        assert stop_started.wait(5.0), "finalize did not reach trainer cleanup"
        assert not finalize_done.is_set(), "finalize returned before the Popen handle was installed"

        let_popen_return.set()
        execute_thread.join(5.0)
        finalize_thread.join(5.0)

        assert not execute_thread.is_alive()
        assert not finalize_thread.is_alive()
        assert finalize_done.is_set()
        assert process_alive_at_finalize_return == [False]
        assert box["result"].get_return_code() == ReturnCode.EXECUTION_EXCEPTION
        assert process.returncode is not None, "finalize returned with the spawned process still alive"

    def test_abort_signal_mid_wait_returns_task_aborted(self, env):
        backend, fl_ctx = _initialized_backend(env, result_wait_timeout=30.0)
        try:
            abort_signal = Signal()

            def accept_then_abort(topic, target, request):
                abort_signal.trigger("stop")
                return _task_accepted_reply()

            env.cell.on_request = accept_then_abort
            start = time.monotonic()
            result = backend.execute("train", Shareable(), fl_ctx, abort_signal)
            elapsed = time.monotonic() - start

            assert result.get_return_code() == ReturnCode.TASK_ABORTED
            assert elapsed < 10.0, "abort must not wait out the result bound"
            assert [f for f in env.cell.fired if f[0] == Topic.ABORT]
            assert backend._abort is False
            assert backend._terminal_intent is None
            assert backend._active_launch is not None
        finally:
            backend.finalize(FLContext())

    @pytest.mark.skipif(os.name != "posix", reason="process-group semantics are POSIX")
    def test_launch_once_task_abort_after_result_preserves_owned_trainer_for_later_tasks(self, env):
        backend, fl_ctx = _initialized_backend(env, result_wait_timeout=30.0)
        abort_signal = Signal()
        task_count = 0

        def result_then_abort(topic, target, request):
            nonlocal task_count
            task_count += 1
            if task_count == 1:
                task_payload = request.payload
                result = _result_shareable()
                result["lazy"] = LazyDownloadRef(target, "round-0-ref", "T0")
                env.cell.deliver(
                    Topic.RESULT_READY,
                    target,
                    {
                        MsgKey.SESSION_ID: task_payload[MsgKey.SESSION_ID],
                        MsgKey.TASK_ID: task_payload[MsgKey.TASK_ID],
                        MsgKey.RESULT: result,
                    },
                )
            else:
                abort_signal.trigger("stop round 1")
            return _task_accepted_reply()

        env.cell.on_request = result_then_abort
        process = env.harness.processes[0]
        try:
            round_0 = Shareable()
            round_0.set_header(AppConstants.CURRENT_ROUND, 0)
            first = backend.execute("train", round_0, fl_ctx, Signal())
            assert first.get_return_code() == ReturnCode.OK
            assert process.returncode is None
            assert backend._active_launch.result_source_live.is_set()

            round_1 = Shareable()
            round_1.set_header(AppConstants.CURRENT_ROUND, 1)
            second = backend.execute("train", round_1, fl_ctx, abort_signal)

            assert second.get_return_code() == ReturnCode.TASK_ABORTED
            assert len(env.harness.processes) == 1, "launch_once must reuse the round-0 trainer"
            assert process.returncode is None
            assert env.harness.signals_sent() == []
            assert backend._active_launch is not None
            assert backend._abort is False
            assert backend._terminal_intent is None

            # The task-only signal must not disarm fatal detection for the already
            # accepted round-0 source.
            process.exit(-signal.SIGKILL)
            deadline = time.monotonic() + 1.0
            while not backend._context.executor.system_panic.called and time.monotonic() < deadline:
                time.sleep(0.005)
            backend._context.executor.system_panic.assert_called_once()
            assert backend._terminal_intent == ebp._TERMINAL_INTENT_FAILURE
        finally:
            backend.finalize(FLContext())

    def test_execute_returns_task_aborted_on_triggered_signal(self, env):
        backend, fl_ctx = _initialized_backend(env)
        try:
            signal_ = Signal()
            signal_.trigger("stop")
            result = backend.execute("train", Shareable(), fl_ctx, signal_)

            assert result.get_return_code() == ReturnCode.TASK_ABORTED
            # the trainer was told the task is aborted
            assert [f for f in env.cell.fired if f[0] == Topic.ABORT]
            assert backend._active_launch is not None
            assert env.harness.processes[0].returncode is None
            assert backend._abort is False
            assert backend._terminal_intent is None
        finally:
            backend.finalize(FLContext())

    def test_execute_bounded_by_result_wait_timeout(self, env, monkeypatch):
        backend, fl_ctx = _initialized_backend(env, heartbeat_timeout=0.0, result_wait_timeout=0.05)
        try:
            # trainer accepts the task but never sends a result
            task = ebp.CellTask(task_id="result-timeout")
            now = [0.0]

            def advance_wait(timeout):
                if now[0]:
                    pytest.fail("result wait continued after its deadline")
                now[0] += timeout
                return False

            result_wait = Mock(side_effect=advance_wait)
            with monkeypatch.context() as clock_patch:
                clock_patch.setattr(ebp, "time", SimpleNamespace(monotonic=lambda: now[0]))
                clock_patch.setattr(ebp, "CellTask", lambda **_kwargs: task)
                clock_patch.setattr(task.result_ready, "wait", result_wait)
                result = backend.execute("train", Shareable(), fl_ctx, Signal())

            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            result_wait.assert_called_once_with(pytest.approx(0.05))
            assert "result wait timed out" in backend._abort_reason
            # the trainer was told to stop the task
            assert [f for f in env.cell.fired if f[0] == Topic.ABORT]
        finally:
            backend.finalize(FLContext())

    def test_execute_after_timeout_fails_fast_with_accurate_rc(self, env, monkeypatch):
        backend, fl_ctx = _initialized_backend(env, result_wait_timeout=0.05)
        try:
            first = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert first.get_return_code() == ReturnCode.EXECUTION_EXCEPTION

            create_task = Mock(side_effect=AssertionError("an aborted backend must not start another task"))
            monkeypatch.setattr(ebp, "CellTask", create_task)
            second = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert second.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            create_task.assert_not_called()
        finally:
            backend.finalize(FLContext())

    def test_execute_fails_fast_when_trainer_process_dies(self, env):
        backend, fl_ctx = _initialized_backend(env, result_wait_timeout=30.0)
        try:

            def accept_then_die(topic, target, request):
                env.harness.processes[0].exit(1)
                return _task_accepted_reply()

            env.cell.on_request = accept_then_die
            start = time.monotonic()
            result = backend.execute("train", Shareable(), fl_ctx, Signal())
            elapsed = time.monotonic() - start

            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            assert elapsed < 5.0, "a dead trainer must be detected, not waited out"
            assert "exited" in backend._abort_reason
        finally:
            backend.finalize(FLContext())

    def test_direct_task_delivery_failure_fails_task(self, env):
        backend, fl_ctx = _initialized_backend(env, result_wait_timeout=30.0)
        try:
            env.cell.on_request = lambda topic, target, request: (_ for _ in ()).throw(
                RuntimeError("direct Cell payload delivery failed")
            )
            start = time.monotonic()
            result = backend.execute("train", Shareable(), fl_ctx, Signal())
            elapsed = time.monotonic() - start

            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
            assert elapsed < 10.0, "a failed direct Cell send must not wait out the result bound"
        finally:
            backend.finalize(FLContext())

    @pytest.mark.parametrize(
        "reply_factory",
        [
            lambda: None,
            lambda: make_cell_reply(CellReturnCode.TIMEOUT),
            lambda: make_cell_reply(CellReturnCode.OK, body={MsgKey.REPLY_TOPIC: Topic.TASK_FAILED}),
            lambda: make_cell_reply(CellReturnCode.OK, body="bad-body"),
        ],
        ids=["no_reply", "cell_timeout", "not_accepted", "bad_body"],
    )
    def test_task_ready_not_accepted_returns_execution_exception(self, env, reply_factory):
        backend, fl_ctx = _initialized_backend(env)
        try:
            env.cell.on_request = lambda topic, target, request: reply_factory()
            result = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
        finally:
            backend.finalize(FLContext())

    def test_multi_round_sequential_execute(self, env):
        backend, fl_ctx = _initialized_backend(env)
        try:
            _install_auto_result(env)
            for round_num in (0, 1, 2):
                task = Shareable()
                task.set_header(AppConstants.CURRENT_ROUND, round_num)
                result = backend.execute("train", task, fl_ctx, Signal())
                assert result.get_return_code() == ReturnCode.OK
                assert result.get_header(AppConstants.CURRENT_ROUND) == round_num
            assert len(env.harness.processes) == 1, "launch_once means one process for the whole job"
            task_ids = [payload[MsgKey.TASK_ID] for _, _, payload, _ in env.cell.sent]
            assert len(set(task_ids)) == 3
            assert all(isinstance(payload[MsgKey.MODEL], Shareable) for _, _, payload, _ in env.cell.sent)
        finally:
            backend.finalize(FLContext())

    def test_unsafe_job_error_propagates(self, env, monkeypatch):
        backend, fl_ctx = _initialized_backend(env)
        try:
            monkeypatch.setattr(backend, "_send_task_ready", Mock(side_effect=UnsafeJobError("unsafe")))
            with pytest.raises(UnsafeJobError, match="unsafe"):
                backend.execute("train", Shareable(), fl_ctx, Signal())
        finally:
            backend.finalize(FLContext())

    def test_execute_exception_returns_execution_exception(self, env, monkeypatch):
        backend, fl_ctx = _initialized_backend(env)
        try:
            monkeypatch.setattr(backend, "_send_task_ready", Mock(side_effect=RuntimeError("boom")))
            result = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
        finally:
            backend.finalize(FLContext())


class TestResultReadyHandler:
    def _task(self, backend):
        task = ebp._TaskContext(task_id="task-1")
        with backend._task_lock:
            backend._current_task = task
        return task

    def _payload(self, backend, **overrides):
        payload = {
            MsgKey.SESSION_ID: backend._active_launch.session_id,
            MsgKey.TASK_ID: "task-1",
            MsgKey.RESULT: _result_shareable(),
        }
        payload.update(overrides)
        return payload

    def test_second_result_ready_is_rejected(self, env):
        backend, _ = _initialized_backend(env)
        try:
            task = self._task(backend)
            origin = backend._active_launch.trainer_fqcn
            first = env.cell.deliver(Topic.RESULT_READY, origin, self._payload(backend))
            second = env.cell.deliver(Topic.RESULT_READY, origin, self._payload(backend))

            assert first.payload[MsgKey.REPLY_TOPIC] == Topic.RESULT_ACCEPTED
            assert second.payload[MsgKey.REPLY_TOPIC] == Topic.RESULT_REJECTED
            assert "already accepted" in second.payload[MsgKey.REASON]
            assert isinstance(task.result, Shareable)
        finally:
            backend.finalize(FLContext())

    def test_finalize_wins_after_result_validation_before_acceptance(self, env, monkeypatch):
        """Finalize winning after validation must prevent a newly live result source."""
        backend, _ = _initialized_backend(env, shutdown_timeout=0.0, stop_grace_period=0.0)
        task = self._task(backend)
        trainer = backend._active_launch
        validation_done = threading.Event()
        release_validation = threading.Event()
        reply_box = {}
        real_validate = backend._validate_session_msg

        def validate_then_pause(request, payload):
            validated = real_validate(request, payload)
            validation_done.set()
            assert release_validation.wait(5.0)
            return validated

        monkeypatch.setattr(backend, "_validate_session_msg", validate_then_pause)
        result = _result_shareable()
        result["lazy"] = LazyDownloadRef("trainer", "ref-1", "T0")
        delivery = threading.Thread(
            target=lambda: reply_box.setdefault(
                "reply",
                env.cell.deliver(
                    Topic.RESULT_READY,
                    trainer.trainer_fqcn,
                    self._payload(backend, **{MsgKey.RESULT: result}),
                ),
            )
        )
        delivery.start()
        assert validation_done.wait(5.0)

        backend.finalize(FLContext())
        release_validation.set()
        delivery.join(timeout=5.0)

        assert not delivery.is_alive()
        assert reply_box["reply"].payload[MsgKey.REPLY_TOPIC] == Topic.RESULT_REJECTED
        assert reply_box["reply"].payload[MsgKey.REASON] == "backend is closed"
        assert task.result is None
        assert not task.result_ready.is_set()
        assert not trainer.result_source_live.is_set()

    def test_accepted_result_marks_the_trainer_send_as_pending(self, env):
        backend, _ = _initialized_backend(env)
        try:
            task = self._task(backend)
            reply = env.cell.deliver(
                Topic.RESULT_READY,
                backend._active_launch.trainer_fqcn,
                self._payload(backend),
            )

            assert reply.payload[MsgKey.REPLY_TOPIC] == Topic.RESULT_ACCEPTED
            assert backend._active_launch.result_source_live.is_set()
            assert backend._active_launch.result_accepted.is_set()
            assert backend._active_launch.result_source_task_id == task.task_id
        finally:
            # This test does not model the trainer's send-completion acknowledgement.
            backend._active_launch.result_source_live.clear()
            backend.finalize(FLContext())

    def test_result_source_settlement_is_task_correlated(self, env):
        backend, _ = _initialized_backend(env)
        trainer = backend._active_launch
        try:
            task = self._task(backend)
            accepted = env.cell.deliver(Topic.RESULT_READY, trainer.trainer_fqcn, self._payload(backend))
            assert accepted.payload[MsgKey.REPLY_TOPIC] == Topic.RESULT_ACCEPTED

            stale = env.cell.deliver(
                Topic.RESULT_SOURCE_SETTLED,
                trainer.trainer_fqcn,
                {MsgKey.SESSION_ID: trainer.session_id, MsgKey.TASK_ID: "previous-task"},
            )
            assert stale.payload[MsgKey.REPLY_TOPIC] == Topic.ERROR
            assert trainer.result_source_live.is_set()

            settled = env.cell.deliver(
                Topic.RESULT_SOURCE_SETTLED,
                trainer.trainer_fqcn,
                {MsgKey.SESSION_ID: trainer.session_id, MsgKey.TASK_ID: task.task_id},
            )
            assert settled.payload == {
                MsgKey.REPLY_TOPIC: Topic.RESULT_SOURCE_SETTLED,
                MsgKey.TASK_ID: task.task_id,
            }
            assert not trainer.result_source_live.is_set()
            assert trainer.result_accepted.is_set()
            assert trainer.result_source_task_id is None
        finally:
            backend.finalize(FLContext())

    @pytest.mark.parametrize(
        "origin_override,payload_overrides,expect",
        [
            (None, {MsgKey.TASK_ID: "task-99"}, "no current task"),
            (None, {MsgKey.SESSION_ID: "stale"}, "session id"),
            ("site-1.job-1.client_api_trainer_99", {}, "origin"),
            (None, {MsgKey.RESULT: "not-a-shareable"}, "invalid result"),
        ],
        ids=["wrong_task", "stale_session", "wrong_origin", "empty_manifest"],
    )
    def test_invalid_result_ready_is_rejected(self, env, origin_override, payload_overrides, expect):
        backend, _ = _initialized_backend(env)
        try:
            task = self._task(backend)
            origin = origin_override or backend._active_launch.trainer_fqcn
            reply = env.cell.deliver(Topic.RESULT_READY, origin, self._payload(backend, **payload_overrides))

            assert reply.payload[MsgKey.REPLY_TOPIC] == Topic.RESULT_REJECTED
            assert expect in reply.payload[MsgKey.REASON]
            assert not task.result_ready.is_set()
        finally:
            backend.finalize(FLContext())


class TestAcceptedResultSourceFailure:
    @staticmethod
    def _accept_lazy_result(backend, env, receiver_ids=("server.job-1",), source_fqcn=None):
        task = ebp._TaskContext(task_id="task-1")
        task.result_receiver_ids = receiver_ids
        with backend._task_lock:
            backend._current_task = task
        trainer = backend._active_launch
        result = _result_shareable()
        result["nested"] = [{"tensor": LazyDownloadRef(source_fqcn or trainer.trainer_fqcn, "ref-1", "T0")}]
        reply = env.cell.deliver(
            Topic.RESULT_READY,
            trainer.trainer_fqcn,
            {
                MsgKey.SESSION_ID: trainer.session_id,
                MsgKey.TASK_ID: task.task_id,
                MsgKey.RESULT: result,
            },
        )
        assert reply.payload[MsgKey.REPLY_TOPIC] == Topic.RESULT_ACCEPTED
        return task, trainer

    @staticmethod
    def _wait_for_source_failure(cell, timeout=1.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            failures = [message for message in cell.sent if message[0] == SOURCE_FAILURE_TOPIC]
            if failures:
                return failures
            time.sleep(0.005)
        return []

    @staticmethod
    def _wait_for_job_failure(backend, timeout=1.0):
        executor = backend._context.executor
        deadline = time.monotonic() + timeout
        while not executor.system_panic.called and time.monotonic() < deadline:
            time.sleep(0.005)
        return executor

    def test_launch_once_trainer_death_notifies_exact_result_receiver(self, env, monkeypatch, client_job_exit):
        monkeypatch.setattr(ebp, "_RESULT_POLL_INTERVAL", 0.005)
        backend, _ = _initialized_backend(env, launch_once=True)
        backend._run_abort_signal = Signal()
        try:
            task, trainer = self._accept_lazy_result(backend, env)

            trainer.process.exit(-signal.SIGKILL)
            failures = self._wait_for_source_failure(env.cell)

            assert len(failures) == 1
            topic, target, payload, timeout = failures[0]
            assert topic == SOURCE_FAILURE_TOPIC
            assert target == "server.job-1"
            assert timeout == 3.0
            assert payload["source_fqcn"] == trainer.trainer_fqcn
            assert payload["ref_ids"] == ("ref-1",)
            assert "rc=-9" in payload["reason"]
            assert trainer.result_failure_notified
            assert not trainer.result_source_live.is_set()
            assert trainer.result_source_task_id is None
            executor = self._wait_for_job_failure(backend)
            executor.system_panic.assert_called_once()
            client_job_exit.assert_not_called()
            assert backend._run_abort_signal.triggered
            with open(os.path.join(env.app_dir, FLMetaKey.PROCESS_RC_FILE), encoding="utf-8") as f:
                assert int(f.read()) == ProcessExitCode.EXCEPTION

            backend._fail_accepted_result_source(trainer, task.task_id, "duplicate")
            backend._fail_job_for_lost_result_source("duplicate")
            assert len([message for message in env.cell.sent if message[0] == SOURCE_FAILURE_TOPIC]) == 1
            executor.system_panic.assert_called_once()
        finally:
            backend.finalize(FLContext())

    def test_explicit_abort_wins_before_accepted_source_death(self, env, monkeypatch, client_job_exit):
        monkeypatch.setattr(ebp, "_RESULT_POLL_INTERVAL", 0.005)
        backend, _ = _initialized_backend(env, launch_once=True)
        try:
            _, trainer = self._accept_lazy_result(backend, env)

            backend.abort(FLContext())
            trainer.process.exit(-signal.SIGKILL)
            trainer.source_monitor_thread.join(timeout=1.0)

            assert not trainer.source_monitor_thread.is_alive()
            backend._context.executor.system_panic.assert_not_called()
            client_job_exit.assert_not_called()
            assert not os.path.exists(os.path.join(env.app_dir, FLMetaKey.PROCESS_RC_FILE))
        finally:
            backend.finalize(FLContext())

    def test_accepted_source_failure_wins_before_late_abort(self, env, monkeypatch, client_job_exit):
        monkeypatch.setattr(ebp, "_RESULT_POLL_INTERVAL", 0.005)
        backend, _ = _initialized_backend(env, launch_once=True)
        delivery_started = threading.Event()
        release_delivery = threading.Event()

        def blocked_source_failure(**_kwargs):
            delivery_started.set()
            assert release_delivery.wait(timeout=1.0)
            return {}

        monkeypatch.setattr(ebp.DownloadService, "notify_source_failure", blocked_source_failure)
        try:
            _, trainer = self._accept_lazy_result(backend, env)

            trainer.process.exit(-signal.SIGKILL)
            assert delivery_started.wait(timeout=1.0)
            backend.abort(FLContext())
            release_delivery.set()

            executor = self._wait_for_job_failure(backend)
            executor.system_panic.assert_called_once()
            client_job_exit.assert_not_called()
            with open(os.path.join(env.app_dir, FLMetaKey.PROCESS_RC_FILE), encoding="utf-8") as f:
                assert int(f.read()) == ProcessExitCode.EXCEPTION
        finally:
            release_delivery.set()
            backend.finalize(FLContext())

    def test_per_task_trainer_death_notifies_swarm_aggregation_receiver_once(self, env, monkeypatch, client_job_exit):
        monkeypatch.setattr(ebp, "_RESULT_POLL_INTERVAL", 0.005)
        monkeypatch.setattr(ebp, "_NATURAL_EXIT_REAP_INTERVAL", 0.005)
        backend, fl_ctx = _initialized_backend(env, launch_once=False)
        try:
            _install_auto_result(env, lazy_result=True)
            task_data = Shareable()
            task_data.set_header(FOBSContextKey.RECEIVER_IDS, ["site-4.job-1"])

            result = backend.execute("train", task_data, fl_ctx, Signal())
            trainer = backend._active_launch
            trainer.process.exit(-signal.SIGKILL)
            failures = self._wait_for_source_failure(env.cell)

            assert result.get_return_code() == ReturnCode.OK
            assert len(failures) == 1
            assert failures[0][1] == "site-4.job-1"
            assert failures[0][2]["source_fqcn"] == trainer.trainer_fqcn
            assert failures[0][2]["ref_ids"] == ("result-ref",)
            executor = self._wait_for_job_failure(backend)
            executor.system_panic.assert_called_once()
            client_job_exit.assert_not_called()
        finally:
            backend.finalize(FLContext())

    def test_result_settlement_before_exit_suppresses_source_failure(self, env, monkeypatch):
        monkeypatch.setattr(ebp, "_RESULT_POLL_INTERVAL", 0.005)
        backend, _ = _initialized_backend(env, launch_once=True)
        try:
            task, trainer = self._accept_lazy_result(backend, env)
            settled = env.cell.deliver(
                Topic.RESULT_SOURCE_SETTLED,
                trainer.trainer_fqcn,
                {MsgKey.SESSION_ID: trainer.session_id, MsgKey.TASK_ID: task.task_id},
            )
            assert settled.payload[MsgKey.REPLY_TOPIC] == Topic.RESULT_SOURCE_SETTLED

            trainer.process.exit(0)
            deadline = time.monotonic() + 0.2
            while trainer.source_monitor_thread.is_alive() and time.monotonic() < deadline:
                time.sleep(0.005)

            assert not [message for message in env.cell.sent if message[0] == SOURCE_FAILURE_TOPIC]
        finally:
            backend.finalize(FLContext())

    @pytest.mark.skipif(os.name != "posix", reason="process-group semantics are POSIX")
    def test_rc_zero_launcher_cannot_mask_unsettled_worker_group_death(self, env, monkeypatch, client_job_exit):
        monkeypatch.setattr(ebp, "_RESULT_POLL_INTERVAL", 0.005)
        backend, _ = _initialized_backend(env, launch_once=True)
        try:
            _, trainer = self._accept_lazy_result(backend, env)
            group_observed = threading.Event()
            group_alive = backend._process_group_alive

            def observe_workers(active):
                alive = group_alive(active)
                if active is trainer and alive and active.process.returncode == 0:
                    group_observed.set()
                return alive

            monkeypatch.setattr(backend, "_process_group_alive", observe_workers)
            # Publish the workers first so the monitor cannot observe a dead group
            # between the two writes.
            trainer.process.extra_group_members = True
            trainer.process.exit(0)
            assert group_observed.wait(10)
            assert backend._context.executor.system_panic.call_count == 0
            assert not [message for message in env.cell.sent if message[0] == SOURCE_FAILURE_TOPIC]

            trainer.process.extra_group_members = False
            failures = self._wait_for_source_failure(env.cell)

            assert len(failures) == 1
            assert "rc=0" in failures[0][2]["reason"]
            self._wait_for_job_failure(backend).system_panic.assert_called_once()
            client_job_exit.assert_not_called()
        finally:
            backend.finalize(FLContext())

    def test_only_refs_owned_by_the_launched_trainer_are_reported(self, env, monkeypatch):
        monkeypatch.setattr(ebp, "_RESULT_POLL_INTERVAL", 0.005)
        backend, _ = _initialized_backend(env, launch_once=True)
        try:
            _, trainer = self._accept_lazy_result(backend, env, source_fqcn="site-3.job-1.other-trainer")
            trainer.process.exit(-signal.SIGKILL)
            deadline = time.monotonic() + 0.2
            while backend._active_launch is not None and time.monotonic() < deadline:
                time.sleep(0.005)

            assert not [message for message in env.cell.sent if message[0] == SOURCE_FAILURE_TOPIC]
        finally:
            backend.finalize(FLContext())

    def test_live_group_with_dead_source_session_is_bounded(self, env, monkeypatch, client_job_exit):
        monkeypatch.setattr(ebp, "_RESULT_POLL_INTERVAL", 0.005)
        backend, _ = _initialized_backend(env, launch_once=True, heartbeat_timeout=0.0)
        monkeypatch.setattr(backend, "_result_source_disconnect_grace", lambda: 0.01)
        try:
            _, trainer = self._accept_lazy_result(backend, env)
            env.cell.disconnected.add(trainer.trainer_fqcn)

            failures = self._wait_for_source_failure(env.cell)

            assert len(failures) == 1
            assert "disconnected" in failures[0][2]["reason"]
            assert trainer.process.returncode == -signal.SIGTERM
            executor = self._wait_for_job_failure(backend)
            executor.system_panic.assert_called_once()
            client_job_exit.assert_not_called()
        finally:
            backend.finalize(FLContext())

    def test_source_heartbeat_timeout_is_bounded_while_process_group_survives(self, env, monkeypatch, client_job_exit):
        monkeypatch.setattr(ebp, "_RESULT_POLL_INTERVAL", 0.005)
        backend, _ = _initialized_backend(env, launch_once=True, heartbeat_timeout=0.01)
        try:
            _, trainer = self._accept_lazy_result(backend, env)
            monkeypatch.setattr(trainer, "peer_silent_for", lambda: 1.0)

            failures = self._wait_for_source_failure(env.cell)

            assert len(failures) == 1
            assert "heartbeat timed out" in failures[0][2]["reason"]
            assert trainer.process.returncode == -signal.SIGTERM
            executor = self._wait_for_job_failure(backend)
            executor.system_panic.assert_called_once()
            client_job_exit.assert_not_called()
        finally:
            backend.finalize(FLContext())

    def test_fedavg_fallback_and_swarm_header_select_the_downstream_receiver(self, env):
        backend, fl_ctx = _initialized_backend(env, launch_once=True)
        try:
            assert SOURCE_FAILURE_TOPIC in env.cell.cbs
            assert backend._get_result_receiver_ids(Shareable(), fl_ctx) == ("server.job-1",)

            swarm_task = Shareable()
            swarm_task.set_header(FOBSContextKey.RECEIVER_IDS, ["site-1.job-1", "site-1.job-1"])
            assert backend._get_result_receiver_ids(swarm_task, fl_ctx) == ("site-1.job-1",)

            string_receiver_task = Shareable()
            string_receiver_task.set_header(FOBSContextKey.RECEIVER_IDS, "site-3.job-1")
            assert backend._get_result_receiver_ids(string_receiver_task, fl_ctx) == ("site-3.job-1",)
        finally:
            backend.finalize(FLContext())


class TestLaunchPerTask:
    def test_initialize_does_not_launch(self, env):
        backend, _ = _initialized_backend(env, launch_once=False)
        try:
            assert env.harness.processes == []
            assert backend._active_launch is None
        finally:
            backend.finalize(FLContext())

    def test_each_task_gets_fresh_process_token_and_fqcn(self, env):
        backend, fl_ctx = _initialized_backend(env, launch_once=False)
        try:
            _install_auto_result(env, lazy_result=True)

            first = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert first.get_return_code() == ReturnCode.OK
            assert len(env.harness.processes) == 1
            first_process = env.harness.processes[0]
            assert first_process.returncode is None, "CJ must not kill a trainer that still owns lazy result refs"
            first_process.exit(0)  # trainer exits itself after its result transfer settles
            deadline = time.monotonic() + 1.0
            while backend._active_launch is not None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert backend._active_launch is None

            second = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert second.get_return_code() == ReturnCode.OK
            assert len(env.harness.processes) == 2
            env.harness.processes[1].exit(0)
            deadline = time.monotonic() + 1.0
            while backend._active_launch is not None and time.monotonic() < deadline:
                time.sleep(0.01)

            config_1, config_2 = env.harness.bootstrap_configs
            assert config_1[BootstrapKey.LAUNCH_TOKEN] != config_2[BootstrapKey.LAUNCH_TOKEN]
            assert config_1[BootstrapKey.CJ_PID] == os.getpid()
            assert config_2[BootstrapKey.CJ_PID] == os.getpid()
            assert config_1[BootstrapKey.TRAINER_FQCN].endswith("_1")
            assert config_2[BootstrapKey.TRAINER_FQCN].endswith("_2")
            assert config_1[BootstrapKey.TASK_EXCHANGE][ConfigKey.LAUNCH_ONCE] is False
            assert config_2[BootstrapKey.TASK_EXCHANGE][ConfigKey.LAUNCH_ONCE] is False

            # Bootstrap files are launch-scoped and removed after natural exit: a survivor
            # of launch 1 can never re-read a file and find launch 2's valid credentials.
            path_1 = env.harness.processes[0].kwargs["env"][BOOTSTRAP_FILE_ENV_VAR]
            path_2 = env.harness.processes[1].kwargs["env"][BOOTSTRAP_FILE_ENV_VAR]
            assert path_1 != path_2
            assert not os.path.exists(path_1) and not os.path.exists(path_2)
        finally:
            backend.finalize(FLContext())

    def test_entry_abort_does_not_abort_previous_live_result_source(self, env):
        backend, fl_ctx = _initialized_backend(env, launch_once=False)
        _install_auto_result(env, lazy_result=True)
        trainer = None
        process = None
        try:
            first = backend.execute("train", Shareable(), fl_ctx, Signal())
            trainer = backend._active_launch
            process = env.harness.processes[0]
            aborts_before = len([message for message in env.cell.fired if message[0] == Topic.ABORT])

            abort_signal = Signal()
            abort_signal.trigger("cancel before launch")
            second = backend.execute("train", Shareable(), fl_ctx, abort_signal)

            assert first.get_return_code() == ReturnCode.OK
            assert second.get_return_code() == ReturnCode.TASK_ABORTED
            assert len(env.harness.processes) == 1, "an entry-aborted task must not launch"
            assert len([message for message in env.cell.fired if message[0] == Topic.ABORT]) == aborts_before
            assert trainer.result_source_live.is_set()
            assert process.returncode is None
            assert backend._abort is False
        finally:
            if process is not None:
                process.exit(0)
            backend.finalize(FLContext())

    def test_inline_result_uses_the_send_completion_reaper(self, env):
        backend, fl_ctx = _initialized_backend(env, launch_once=False, shutdown_timeout=0.0)
        _install_auto_result(env)
        try:
            result = backend.execute("train", Shareable(), fl_ctx, Signal())
            process = env.harness.processes[0]
            trainer = backend._active_launch

            assert result.get_return_code() == ReturnCode.OK
            assert process.returncode is None
            assert trainer.reaper_thread is not None and trainer.reaper_thread.is_alive()

            # Even an inline result can still be returning through RESULT_ACCEPTED when
            # execute() finishes. The real trainer exits after send() returns; model that
            # truthful completion instead of expecting the CJ to kill it synchronously.
            process.exit(0)
            deadline = time.monotonic() + 1.0
            while backend._active_launch is not None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert backend._active_launch is None
        finally:
            backend.finalize(FLContext())

    def test_finalize_stops_retired_per_task_launch_replaced_by_next_launch(self, env, monkeypatch):
        monkeypatch.setattr(ebp, "_NATURAL_EXIT_REAP_INTERVAL", 0.005)
        backend, fl_ctx = _initialized_backend(env, launch_once=False, heartbeat_timeout=0.03)
        _install_auto_result(env, lazy_result=True)

        first = backend.execute("train", Shareable(), fl_ctx, Signal())
        retired_trainer = backend._active_launch
        second = backend.execute("train", Shareable(), fl_ctx, Signal())
        current_trainer = backend._active_launch
        assert first.get_return_code() == ReturnCode.OK
        assert second.get_return_code() == ReturnCode.OK
        assert len(env.harness.processes) == 2
        assert all(process.returncode is None for process in env.harness.processes)
        assert retired_trainer is not current_trainer

        finalize_thread = threading.Thread(target=backend.finalize, args=(FLContext(),), daemon=True)
        finalize_thread.start()
        try:
            deadline = time.monotonic() + 1.0
            while (
                retired_trainer.reaper_thread is None or current_trainer.reaper_thread is None
            ) and time.monotonic() < deadline:
                time.sleep(0.005)
            assert retired_trainer.reaper_thread is not None
            assert current_trainer.reaper_thread is not None
            assert finalize_thread.is_alive(), "END_RUN must wait for every owned result source"

            # Terminal truth for only the newest source is insufficient: the older
            # launch is no longer in backend._active_launch but still owns download refs.
            env.cell.disconnected.add(current_trainer.trainer_fqcn)
            deadline = time.monotonic() + 1.0
            while env.harness.processes[1].returncode is None and time.monotonic() < deadline:
                time.sleep(0.005)
            assert env.harness.processes[1].returncode is not None
            assert env.harness.processes[0].returncode is None
            assert finalize_thread.is_alive()

            env.cell.disconnected.add(retired_trainer.trainer_fqcn)
            finalize_thread.join(timeout=1.0)
            assert not finalize_thread.is_alive()
            assert all(process.returncode is not None for process in env.harness.processes)
            assert backend._result_reapers == set()
        finally:
            env.cell.disconnected.update((retired_trainer.trainer_fqcn, current_trainer.trainer_fqcn))
            finalize_thread.join(timeout=1.0)

    def test_retired_result_source_can_heartbeat_and_settle_after_next_launch(self, env, client_job_exit):
        # This exercises the retired session protocol, not heartbeat expiry. Disable
        # the liveness deadline so a busy runner cannot reap it before the assertions.
        backend, fl_ctx = _initialized_backend(env, launch_once=False, heartbeat_timeout=0.0)
        _install_auto_result(env, lazy_result=True)

        first = backend.execute("train", Shareable(), fl_ctx, Signal())
        retired_trainer = backend._active_launch
        second = backend.execute("train", Shareable(), fl_ctx, Signal())
        current_trainer = backend._active_launch
        assert first.get_return_code() == ReturnCode.OK
        assert second.get_return_code() == ReturnCode.OK
        assert retired_trainer is not current_trainer

        heartbeat = env.cell.deliver(
            Topic.HEARTBEAT,
            retired_trainer.trainer_fqcn,
            {MsgKey.SESSION_ID: retired_trainer.session_id, MsgKey.RESULT_SOURCE_LIVE: True},
        )
        assert heartbeat.payload == {
            MsgKey.REPLY_TOPIC: Topic.HEARTBEAT,
            MsgKey.SESSION_ID: retired_trainer.session_id,
        }

        retired_task_id = retired_trainer.result_source_task_id
        settled = env.cell.deliver(
            Topic.RESULT_SOURCE_SETTLED,
            retired_trainer.trainer_fqcn,
            {MsgKey.SESSION_ID: retired_trainer.session_id, MsgKey.TASK_ID: retired_task_id},
        )
        assert settled.payload == {MsgKey.REPLY_TOPIC: Topic.RESULT_SOURCE_SETTLED, MsgKey.TASK_ID: retired_task_id}
        assert not retired_trainer.result_source_live.is_set()

        retired_trainer.process.exit(0)
        deadline = time.monotonic() + 1.0
        while retired_trainer.trainer_fqcn in backend._protocol_sessions and time.monotonic() < deadline:
            time.sleep(0.01)
        assert retired_trainer.trainer_fqcn not in backend._protocol_sessions
        client_job_exit.assert_not_called()

        current_trainer.result_source_live.clear()
        current_trainer.process.exit(0)
        backend.finalize(FLContext())
        assert backend._protocol_sessions == {}

    def test_clean_launcher_exit_without_settle_ack_fails_result_source(self, env, monkeypatch, client_job_exit):
        monkeypatch.setattr(ebp, "_RESULT_POLL_INTERVAL", 0.005)
        backend, fl_ctx = _initialized_backend(env, launch_once=False)
        _install_auto_result(env, lazy_result=True)

        result = backend.execute("train", Shareable(), fl_ctx, Signal())
        trainer = backend._active_launch
        trainer.process.exit(0)
        trainer.reaper_thread.join(timeout=1.0)

        assert result.get_return_code() == ReturnCode.OK
        assert not trainer.reaper_thread.is_alive()
        assert not trainer.result_source_live.is_set()
        failures = [message for message in env.cell.sent if message[0] == SOURCE_FAILURE_TOPIC]
        assert len(failures) == 1
        assert "rc=0" in failures[0][2]["reason"]
        executor = backend._context.executor
        deadline = time.monotonic() + 1.0
        while not executor.system_panic.called and time.monotonic() < deadline:
            time.sleep(0.005)
        executor.system_panic.assert_called_once()
        client_job_exit.assert_not_called()
        backend.finalize(FLContext())

    @pytest.mark.parametrize("backend_clock", [0.0, 1000.0, 1e9], indirect=True)
    def test_finalize_force_stops_connected_late_result_sources_within_end_run_budget(
        self, env, monkeypatch, caplog, backend_clock
    ):
        """Late results that nobody consumes must not outlive their owning CJ."""
        monkeypatch.setattr(ebp, "_LIVE_RESULT_SHUTDOWN_ACK_TIMEOUT", 0.02)
        monkeypatch.setattr(ebp, "_NATURAL_EXIT_REAP_INTERVAL", 0.005)
        backend, fl_ctx = _initialized_backend(
            env,
            launch_once=False,
            stop_grace_period=30.0,
        )
        _install_auto_result(env, lazy_result=True)
        # Drive END_RUN's reaper budget without a competing result-source monitor
        # cleaning launch state after the process exits.
        monkeypatch.setattr(backend, "_monitor_accepted_result_source", lambda *_args: None)
        monkeypatch.setattr(backend, "_reap_trainer_after_result", lambda _trainer: None)

        first = backend.execute("train", Shareable(), fl_ctx, Signal())
        retired_trainer = backend._active_launch
        second = backend.execute("train", Shareable(), fl_ctx, Signal())
        current_trainer = backend._active_launch

        assert first.get_return_code() == ReturnCode.OK
        assert second.get_return_code() == ReturnCode.OK
        assert retired_trainer is not current_trainer
        assert backend._active_launch is current_trainer
        assert all(process.returncode is None for process in env.harness.processes)
        assert all(trainer.result_source_live.is_set() for trainer in (retired_trainer, current_trainer))

        clock = backend_clock
        started = clock.monotonic()
        for trainer in (retired_trainer, current_trainer):
            assert trainer.peer_silent_for() == 0.0
            _install_clocked_reaper(backend, trainer, monkeypatch, clock)
        backend.finalize(FLContext())

        assert clock.monotonic() - started <= ebp._RESULT_REAPER_MAX_TOTAL_TIMEOUT
        assert all(process.returncode is not None for process in env.harness.processes)
        assert backend._result_reapers == set()
        assert backend._active_launch is None
        assert "forcing trainer cleanup" in caplog.text

    def test_abort_during_per_task_launch_returns_task_aborted(self, env):
        """Abort is the only bound when launch_timeout is unset and HELLO never arrives."""
        env.harness.auto_hello = False
        backend, fl_ctx = _initialized_backend(env, launch_once=False, launch_timeout=None)
        process_started = threading.Event()
        cancellation_started = []
        original_popen = env.harness.popen

        def observe_launch(*args, **kwargs):
            process = original_popen(*args, **kwargs)
            process_started.set()
            return process

        env.harness.popen = observe_launch
        try:
            abort_signal = Signal()

            def abort_launch():
                assert process_started.wait(WAIT_TIMEOUT), "per-task trainer was not launched"
                cancellation_started.append(time.monotonic())
                abort_signal.trigger("stop")

            with ThreadGroup(process_started) as workers:
                workers.start(abort_launch)
                result = backend.execute("train", Shareable(), fl_ctx, abort_signal)
                execution_finished = time.monotonic()

            assert (
                cancellation_started and cancellation_started[0] <= execution_finished
            ), "execute completed before the test triggered cancellation"
            assert (
                execution_finished - cancellation_started[0] < 5
            ), "in-flight cancellation exceeded its response budget"
            assert result.get_return_code() == ReturnCode.TASK_ABORTED
            assert env.harness.processes[0].returncode is not None, "the aborted launch was unwound"
        finally:
            backend.finalize(FLContext())

    def test_abort_skips_per_task_natural_exit_wait(self, env):
        backend, fl_ctx = _initialized_backend(env, launch_once=False, shutdown_timeout=30.0)
        abort_signal = Signal()

        def accept_then_abort(topic, target, request):
            abort_signal.trigger("stop")
            return _task_accepted_reply()

        env.cell.on_request = accept_then_abort
        result = backend.execute("train", Shareable(), fl_ctx, abort_signal)

        process = env.harness.processes[0]
        assert result.get_return_code() == ReturnCode.TASK_ABORTED
        assert process.wait_timeouts == []
        assert [request for request in env.cell.sent if request[0] == Topic.SHUTDOWN] == []
        assert len([message for message in env.cell.fired if message[0] == Topic.SHUTDOWN]) == 1
        assert env.harness.signals_sent() == [(process.pid, signal.SIGTERM)]
        assert backend._abort is False
        assert backend._terminal_intent is None

    def test_abort_finalize_waits_for_mid_popen_launch_cleanup(self, env):
        """Abort finalize must not return while Popen has created an unowned process."""
        backend, fl_ctx = _initialized_backend(env, launch_once=False, shutdown_timeout=30.0)
        backend._latch_abort("job aborted")
        env.harness.auto_hello = False  # the child never gets far enough to HELLO
        inner_popen = env.harness.popen
        seen = {}
        finalize_done = threading.Event()

        def popen_with_concurrent_finalize(args, **kwargs):
            process = inner_popen(args, **kwargs)

            def finalize():
                backend.finalize(FLContext())
                finalize_done.set()

            finalize_thread = threading.Thread(target=finalize)
            seen["finalize_thread"] = finalize_thread
            finalize_thread.start()

            deadline = time.monotonic() + 5.0
            while not backend._closed and time.monotonic() < deadline:
                time.sleep(0.01)
            assert backend._closed
            seen["finalize_done_before_popen_return"] = finalize_done.is_set()
            return process

        env.harness.popen = popen_with_concurrent_finalize
        result = backend.execute("train", Shareable(), fl_ctx, Signal())
        seen["finalize_thread"].join(5.0)

        process = env.harness.processes[0]
        assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
        assert not seen["finalize_done_before_popen_return"]
        assert finalize_done.is_set()
        assert not seen["finalize_thread"].is_alive()
        assert env.harness.signals_sent() == [(process.pid, signal.SIGTERM)]
        assert process.returncode == -signal.SIGTERM
        assert backend._active_launch is None

    def test_execute_after_finalize_fails_without_launching(self, env):
        backend, fl_ctx = _initialized_backend(env, launch_once=False)
        backend.finalize(FLContext())

        result = backend.execute("train", Shareable(), fl_ctx, Signal())

        assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
        assert env.harness.processes == [], "no trainer may be launched after teardown"

    def test_stale_launch_hello_is_rejected_after_stop(self, env):
        backend, fl_ctx = _initialized_backend(env, launch_once=False)
        try:
            _install_auto_result(env)
            assert backend.execute("train", Shareable(), fl_ctx, Signal()).get_return_code() == ReturnCode.OK

            # a zombie of launch 1 tries to authenticate with its (now invalidated) token
            config_1 = env.harness.bootstrap_configs[0]
            reply = env.cell.deliver(
                Topic.HELLO,
                config_1[BootstrapKey.TRAINER_FQCN],
                {
                    MsgKey.TRAINER_FQCN: config_1[BootstrapKey.TRAINER_FQCN],
                    MsgKey.PROOF: config_1[BootstrapKey.LAUNCH_TOKEN],
                    MsgKey.PROTOCOL_VERSION: PROTOCOL_VERSION,
                    MsgKey.JOB_ID: "job-1",
                    MsgKey.RANK: 0,
                },
            )
            assert reply.payload[MsgKey.REPLY_TOPIC] == Topic.HELLO_REJECTED
        finally:
            backend.finalize(FLContext())

    def test_task_timeout_does_not_poison_next_task(self, env):
        """The abort latch only fail-fasts persistent trainer launches."""
        backend, fl_ctx = _initialized_backend(env, launch_once=False, result_wait_timeout=0.05)
        try:
            # task 1: trainer accepts but never sends a result -> timeout
            first = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert first.get_return_code() == ReturnCode.EXECUTION_EXCEPTION

            # task 2: fresh launch works
            _install_auto_result(env)
            second = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert second.get_return_code() == ReturnCode.OK
        finally:
            backend.finalize(FLContext())

    def test_per_task_launch_failure_returns_error_reply(self, env):
        backend, fl_ctx = _initialized_backend(env, launch_once=False)
        try:
            env.harness.exit_at_launch_rc = 3
            result = backend.execute("train", Shareable(), fl_ctx, Signal())
            assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
        finally:
            backend.finalize(FLContext())


class TestLogRouting:
    def _log_payload(self, backend, **overrides):
        payload = {
            MsgKey.SESSION_ID: backend._active_launch.session_id,
            "key": "accuracy",
            "value": 0.9,
            "data_type": AnalyticsDataType.SCALAR,
        }
        payload.update(overrides)
        return payload

    def test_log_routes_through_executor_fire_log_analytics(self, env):
        executor = MagicMock()
        backend, _ = _initialized_backend(env, executor=executor)
        try:
            env.cell.deliver(Topic.LOG, backend._active_launch.trainer_fqcn, self._log_payload(backend))

            assert executor.fire_log_analytics.call_count == 1
            dxo = executor.fire_log_analytics.call_args[0][1]
            # the key->tag rename happened and the DXO carries the exact metric
            assert dxo.data == {"track_key": "accuracy", "track_value": 0.9}
        finally:
            backend.finalize(FLContext())

    def test_stale_session_log_is_dropped(self, env, caplog):
        executor = MagicMock()
        backend, _ = _initialized_backend(env, executor=executor)
        try:
            env.cell.deliver(
                Topic.LOG,
                backend._active_launch.trainer_fqcn,
                self._log_payload(backend, **{MsgKey.SESSION_ID: "stale-session"}),
            )
            executor.fire_log_analytics.assert_not_called()
            assert "dropping LOG data" in caplog.text
        finally:
            backend.finalize(FLContext())

    def test_invalid_log_data_is_logged_and_ignored(self, env, caplog):
        executor = MagicMock()
        backend, _ = _initialized_backend(env, executor=executor)
        try:
            env.cell.deliver(Topic.LOG, backend._active_launch.trainer_fqcn, None)
            executor.fire_log_analytics.assert_not_called()
            assert "invalid LOG data format" in caplog.text
        finally:
            backend.finalize(FLContext())

    def test_log_processing_error_is_logged_and_ignored(self, env, caplog):
        executor = MagicMock()
        executor.fire_log_analytics.side_effect = RuntimeError("analytics failed")
        backend, _ = _initialized_backend(env, executor=executor)
        try:
            env.cell.deliver(Topic.LOG, backend._active_launch.trainer_fqcn, self._log_payload(backend))
            assert "failed to process trainer LOG data" in caplog.text
        finally:
            backend.finalize(FLContext())


@pytest.fixture(autouse=True)
def _isolate_module_clocks(monkeypatch):
    isolate_time(
        monkeypatch,
        "nvflare.app_common.executors.client_api.cell_backend",
        "nvflare.app_common.executors.client_api.external_process_backend",
    )


@pytest.mark.parametrize("fresh_shutdown", [False, True])
def test_persistent_trainer_needs_traffic_for_its_latest_task(env, fresh_shutdown):
    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    ebp.record_external_trainer_traffic(env.cell, trainer.trainer_fqcn, {"sent_bytes": 100, "received_bytes": 200})
    seen = []

    def fail_task(topic, target, request):
        seen.append(request.payload[MsgKey.TASK_ID])
        if fresh_shutdown:
            return make_cell_reply(CellReturnCode.OK, body={MsgKey.REPLY_TOPIC: Topic.TASK_FAILED})
        trainer.process.exit(1)
        return _task_accepted_reply()

    env.cell.on_request = fail_task
    try:
        result = backend._run_task(trainer, "train", Shareable(), fl_ctx, Signal())
        assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
        assert seen == [trainer.traffic_pending_task_id]
        if fresh_shutdown:
            env.cell.on_shutdown = lambda *_: make_cell_reply(
                CellReturnCode.OK,
                body={
                    MsgKey.RESULT_SOURCE_LIVE: False,
                    MsgKey.MESSAGE_TRAFFIC: {"sent_bytes": 150, "received_bytes": 300},
                },
            )
            backend._request_trainer_shutdown(trainer, wait_timeout=0.1, force_probe=True)
            trainer.process.exit(1)
        backend._cleanup_trainer(trainer)
        expected = (
            {"sent_bytes": 150, "received_bytes": 300}
            if fresh_shutdown
            else {"sent_bytes": 100, "received_bytes": 200, "status": "partial", "issues": ["observation_incomplete"]}
        )
        assert snapshot_message_traffic(env.cell) == expected
    finally:
        backend.finalize(FLContext())


@pytest.mark.parametrize("new_task,shutdown_sent", [(False, 100), (True, 100), (True, 200)])
def test_delayed_shutdown_cannot_downgrade_settled_traffic_during_cleanup(env, new_task, shutdown_sent):
    backend, _ = _initialized_backend(env)
    trainer = backend._active_launch
    trainer.traffic_pending_task_id = trainer.result_source_task_id = "task"
    trainer.result_source_live.set()

    replies = []

    def delayed_reply(*_):
        reply = env.cell.deliver(
            Topic.RESULT_SOURCE_SETTLED,
            trainer.trainer_fqcn,
            {
                MsgKey.SESSION_ID: trainer.session_id,
                MsgKey.TASK_ID: "task",
                MsgKey.MESSAGE_TRAFFIC: {"sent_bytes": 150, "received_bytes": 300},
            },
        )
        replies.append(reply)
        if new_task:
            trainer.traffic_pending_task_id = "next-task"
        return make_cell_reply(
            CellReturnCode.OK,
            body={
                MsgKey.RESULT_SOURCE_LIVE: shutdown_sent < 150,
                MsgKey.MESSAGE_TRAFFIC: {"sent_bytes": shutdown_sent, "received_bytes": shutdown_sent * 2},
            },
        )

    env.cell.on_shutdown = delayed_reply
    try:
        backend._request_trainer_shutdown(trainer, wait_timeout=0.1)
        assert replies[0].payload[MsgKey.REPLY_TOPIC] == Topic.RESULT_SOURCE_SETTLED
        assert trainer.traffic_pending_task_id == ("next-task" if new_task else None)
        trainer.process.exit(0)
        backend._cleanup_trainer(trainer)
        expected = {"sent_bytes": max(150, shutdown_sent), "received_bytes": max(300, shutdown_sent * 2)}
        if new_task:
            expected.update(status="partial", issues=["observation_incomplete"])
        assert snapshot_message_traffic(env.cell) == expected
    finally:
        backend.finalize(FLContext())


def test_liveness_fallback_preserves_concurrently_accepted_result(env, monkeypatch):
    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    trainer.train_result_accepted.set()

    accepted_result = Shareable()
    accepted_result["marker"] = "real-result"
    accepted_result.set_return_code(ReturnCode.OK)

    task_id_holder = {}
    deliver_replies = []

    def accept_task(topic, target, request):
        task_id_holder["task_id"] = request.payload[MsgKey.TASK_ID]
        return _task_accepted_reply()

    env.cell.on_request = accept_task

    orig_trainer_finished = backend._trainer_finished

    def interleave_result_before_fallback(target_trainer, *args, **kwargs):
        if target_trainer is trainer and not deliver_replies:
            reply = env.cell.deliver(
                Topic.RESULT_READY,
                trainer.trainer_fqcn,
                {
                    MsgKey.SESSION_ID: trainer.session_id,
                    MsgKey.TASK_ID: task_id_holder["task_id"],
                    MsgKey.RESULT: accepted_result,
                },
            )
            deliver_replies.append(reply)
        return orig_trainer_finished(target_trainer, *args, **kwargs)

    monkeypatch.setattr(backend, "_trainer_finished", interleave_result_before_fallback)
    monkeypatch.setattr(backend, "_trainer_liveness_error", lambda _trainer: "trainer exited")
    trainer.process.exit(0)
    try:
        result = backend._run_task(trainer, "train", Shareable(), fl_ctx, Signal())
        assert deliver_replies[0].payload[MsgKey.REPLY_TOPIC] == Topic.RESULT_ACCEPTED
        assert result is accepted_result
        assert result.get("marker") == "real-result"
    finally:
        backend.finalize(FLContext())


def test_task_ready_death_fallback_preserves_already_accepted_result(env):
    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    trainer.train_result_accepted.set()

    accepted_result = Shareable()
    accepted_result["marker"] = "task-ready-race-result"
    accepted_result.set_return_code(ReturnCode.OK)

    deliver_replies = []

    def deliver_result_then_die(topic, target, request):
        reply = env.cell.deliver(
            Topic.RESULT_READY,
            trainer.trainer_fqcn,
            {
                MsgKey.SESSION_ID: trainer.session_id,
                MsgKey.TASK_ID: request.payload[MsgKey.TASK_ID],
                MsgKey.RESULT: accepted_result,
            },
        )
        deliver_replies.append(reply)
        trainer.process.exit(0)
        return None

    env.cell.on_request = deliver_result_then_die
    try:
        result = backend._run_task(trainer, "train", Shareable(), fl_ctx, Signal())
        assert deliver_replies[0].payload[MsgKey.REPLY_TOPIC] == Topic.RESULT_ACCEPTED
        assert result is accepted_result
        assert result.get("marker") == "task-ready-race-result"
    finally:
        backend.finalize(FLContext())


def test_finished_fallback_rejects_late_result_under_task_lock(env, monkeypatch):
    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    trainer.train_result_accepted.set()

    task_id_holder = {}
    late_replies = []

    def accept_task(topic, target, request):
        task_id_holder["task_id"] = request.payload[MsgKey.TASK_ID]
        return _task_accepted_reply()

    env.cell.on_request = accept_task

    orig_finished_reply = backend._finished_trainer_reply

    def deliver_late_result_after_fallback(task_name, shareable, ctx):
        late_result = Shareable()
        late_result.set_return_code(ReturnCode.OK)
        reply = env.cell.deliver(
            Topic.RESULT_READY,
            trainer.trainer_fqcn,
            {
                MsgKey.SESSION_ID: trainer.session_id,
                MsgKey.TASK_ID: task_id_holder["task_id"],
                MsgKey.RESULT: late_result,
            },
        )
        late_replies.append(reply)
        return orig_finished_reply(task_name, shareable, ctx)

    monkeypatch.setattr(backend, "_finished_trainer_reply", deliver_late_result_after_fallback)
    monkeypatch.setattr(backend, "_trainer_liveness_error", lambda _trainer: "trainer exited")
    trainer.process.exit(0)
    try:
        result = backend._run_task(trainer, "train", Shareable(), fl_ctx, Signal())
        assert late_replies[0].payload[MsgKey.REPLY_TOPIC] == Topic.RESULT_REJECTED
        assert result.get_return_code() == ReturnCode.OK
    finally:
        backend.finalize(FLContext())


def test_task_ready_nonzero_exit_after_accepted_result_is_fatal(env):
    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    trainer.train_result_accepted.set()

    accepted_result = Shareable()
    accepted_result.set_return_code(ReturnCode.OK)

    def deliver_result_then_crash(topic, target, request):
        env.cell.deliver(
            Topic.RESULT_READY,
            trainer.trainer_fqcn,
            {
                MsgKey.SESSION_ID: trainer.session_id,
                MsgKey.TASK_ID: request.payload[MsgKey.TASK_ID],
                MsgKey.RESULT: accepted_result,
            },
        )
        trainer.process.exit(3)
        return None

    env.cell.on_request = deliver_result_then_crash
    try:
        result = backend._run_task(trainer, "train", Shareable(), fl_ctx, Signal())
        assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
        assert backend._abort is True
    finally:
        backend.finalize(FLContext())


def test_stopping_rejection_with_abort_during_process_wait_returns_task_aborted(env, monkeypatch):
    from nvflare.client.cell.defs import TaskRejectReason

    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    trainer.train_result_accepted.set()
    abort_signal = Signal()

    def reject_stopped(topic, target, request):
        return make_cell_reply(
            CellReturnCode.OK,
            body={
                MsgKey.REPLY_TOPIC: Topic.TASK_FAILED,
                MsgKey.TASK_ID: request.payload[MsgKey.TASK_ID],
                MsgKey.REASON: "session stopped",
                MsgKey.REASON_CODE: TaskRejectReason.SESSION_STOPPED,
            },
        )

    def wait_triggers_abort_and_clean_exit(timeout=None):
        abort_signal.trigger("cancelled")
        trainer.process.exit(0)
        return 0

    env.cell.on_request = reject_stopped
    monkeypatch.setattr(trainer.process, "wait", wait_triggers_abort_and_clean_exit)
    try:
        result = backend._run_task(trainer, "train", Shareable(), fl_ctx, abort_signal)
        assert result.get_return_code() == ReturnCode.TASK_ABORTED
    finally:
        backend.finalize(FLContext())


def test_abort_after_task_accepted_sends_abort_to_trainer(env, monkeypatch):
    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    abort_signal = Signal()

    env.cell.on_request = lambda *_args: _task_accepted_reply()
    orig_check = backend._check_task_accepted

    def accept_then_abort(reply):
        reason = orig_check(reply)
        abort_signal.trigger("cancelled")
        return reason

    monkeypatch.setattr(backend, "_check_task_accepted", accept_then_abort)
    try:
        result = backend._run_task(trainer, "train", Shareable(), fl_ctx, abort_signal)
        assert result.get_return_code() == ReturnCode.TASK_ABORTED
        assert any(topic == Topic.ABORT for topic, _, _ in env.cell.fired)
    finally:
        backend.finalize(FLContext())


def test_non_stopped_rejection_does_not_wait_for_group_exit(env, monkeypatch):
    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    trainer.train_result_accepted.set()
    wait_calls = []

    def reject_invalid_model(topic, target, request):
        return make_cell_reply(
            CellReturnCode.OK,
            body={
                MsgKey.REPLY_TOPIC: Topic.TASK_FAILED,
                MsgKey.TASK_ID: request.payload[MsgKey.TASK_ID],
                MsgKey.REASON: "invalid task model: bad payload",
            },
        )

    def fail_if_waited(*_args, **_kwargs):
        wait_calls.append(True)
        return False

    env.cell.on_request = reject_invalid_model
    monkeypatch.setattr(backend, "_await_group_exit", fail_if_waited)
    try:
        result = backend._run_task(trainer, "train", Shareable(), fl_ctx, Signal())
        assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
        assert wait_calls == []
    finally:
        backend.finalize(FLContext())


def test_result_wait_nonzero_exit_after_late_result_ready_is_fatal(env, monkeypatch):
    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    trainer.train_result_accepted.set()

    accepted_result = Shareable()
    accepted_result.set_return_code(ReturnCode.OK)
    accepted_result["payload"] = "late"
    task_id_holder = {}

    def accept_task(topic, target, request):
        task_id_holder["task_id"] = request.payload[MsgKey.TASK_ID]
        return _task_accepted_reply()

    def deliver_result_then_nonzero_exit(_trainer):
        env.cell.deliver(
            Topic.RESULT_READY,
            trainer.trainer_fqcn,
            {
                MsgKey.SESSION_ID: trainer.session_id,
                MsgKey.TASK_ID: task_id_holder["task_id"],
                MsgKey.RESULT: accepted_result,
            },
        )
        trainer.process.exit(3)
        return "trainer process group exited (rc=3)"

    env.cell.on_request = accept_task
    monkeypatch.setattr(backend, "_trainer_liveness_error", deliver_result_then_nonzero_exit)
    try:
        result = backend._run_task(trainer, "train", Shareable(), fl_ctx, Signal())
        assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
        assert backend._abort is True
    finally:
        backend.finalize(FLContext())


def test_result_wait_abort_during_liveness_check_with_clean_exit_returns_aborted(env, monkeypatch):
    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    trainer.train_result_accepted.set()
    abort_signal = Signal()

    env.cell.on_request = lambda *_args: _task_accepted_reply()

    def abort_and_clean_exit(_trainer):
        abort_signal.trigger("cancelled")
        trainer.process.exit(0)
        return "trainer process group exited (rc=0)"

    monkeypatch.setattr(backend, "_trainer_liveness_error", abort_and_clean_exit)
    try:
        result = backend._run_task(trainer, "train", Shareable(), fl_ctx, abort_signal)
        assert result.get_return_code() == ReturnCode.TASK_ABORTED
    finally:
        backend.finalize(FLContext())


def test_result_wait_clean_exit_after_late_result_ready_returns_accepted_result(env, monkeypatch):
    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    trainer.train_result_accepted.set()

    accepted_result = Shareable()
    accepted_result.set_return_code(ReturnCode.OK)
    accepted_result["payload"] = "accepted"
    task_id_holder = {}

    def accept_task(topic, target, request):
        task_id_holder["task_id"] = request.payload[MsgKey.TASK_ID]
        return _task_accepted_reply()

    def deliver_result_then_clean_exit(_trainer):
        env.cell.deliver(
            Topic.RESULT_READY,
            trainer.trainer_fqcn,
            {
                MsgKey.SESSION_ID: trainer.session_id,
                MsgKey.TASK_ID: task_id_holder["task_id"],
                MsgKey.RESULT: accepted_result,
            },
        )
        trainer.process.exit(0)
        return "trainer process group exited (rc=0)"

    env.cell.on_request = accept_task
    monkeypatch.setattr(backend, "_trainer_liveness_error", deliver_result_then_clean_exit)
    try:
        result = backend._run_task(trainer, "train", Shareable(), fl_ctx, Signal())
        assert result.get_return_code() == ReturnCode.OK
        assert result["payload"] == "accepted"
    finally:
        backend.finalize(FLContext())


@pytest.mark.parametrize(
    "reply_factory",
    [
        lambda: None,
        lambda: make_cell_reply(CellReturnCode.TARGET_UNREACHABLE),
        lambda: make_cell_reply(CellReturnCode.COMM_ERROR),
    ],
)
def test_ambiguous_transport_error_uses_short_exit_wait_for_live_trainer(env, monkeypatch, reply_factory):
    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    trainer.train_result_accepted.set()
    wait_timeouts = []

    env.cell.on_request = lambda *_args: reply_factory()

    def record_wait(_trainer, timeout, abort_signal=None):
        wait_timeouts.append(timeout)
        return False

    monkeypatch.setattr(backend, "_await_group_exit", record_wait)
    try:
        result = backend._run_task(trainer, "train", Shareable(), fl_ctx, Signal())
        assert result.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
        assert wait_timeouts == [ebp._AMBIGUOUS_STOP_EXIT_WAIT]
        assert wait_timeouts[0] < backend._result_source_disconnect_grace()
    finally:
        backend.finalize(FLContext())


def test_ambiguous_transport_error_exiting_trainer_finishes_within_short_bound(env, monkeypatch):
    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    trainer.train_result_accepted.set()
    wait_timeouts = []

    env.cell.on_request = lambda *_args: make_cell_reply(CellReturnCode.COMM_ERROR)

    def exit_during_short_wait(_trainer, timeout, abort_signal=None):
        wait_timeouts.append(timeout)
        trainer.process.exit(0)
        return True

    monkeypatch.setattr(backend, "_await_group_exit", exit_during_short_wait)
    try:
        result = backend._run_task(trainer, "train", Shareable(), fl_ctx, Signal())
        assert result.get_return_code() == ReturnCode.OK
        assert wait_timeouts == [ebp._AMBIGUOUS_STOP_EXIT_WAIT]
        dxo = from_shareable(result)
        assert dxo.get_meta_prop("NUM_STEPS_CURRENT_ROUND") == 0
    finally:
        backend.finalize(FLContext())


def test_confirmed_session_stopped_uses_full_disconnect_grace(env, monkeypatch):
    from nvflare.client.cell.defs import TaskRejectReason

    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    trainer.train_result_accepted.set()
    wait_timeouts = []

    def reject_stopped(topic, target, request):
        return make_cell_reply(
            CellReturnCode.OK,
            body={
                MsgKey.REPLY_TOPIC: Topic.TASK_FAILED,
                MsgKey.TASK_ID: request.payload[MsgKey.TASK_ID],
                MsgKey.REASON: "session stopped",
                MsgKey.REASON_CODE: TaskRejectReason.SESSION_STOPPED,
            },
        )

    def record_wait(_trainer, timeout, abort_signal=None):
        wait_timeouts.append(timeout)
        trainer.process.exit(0)
        return True

    env.cell.on_request = reject_stopped
    monkeypatch.setattr(backend, "_await_group_exit", record_wait)
    try:
        result = backend._run_task(trainer, "train", Shareable(), fl_ctx, Signal())
        assert result.get_return_code() == ReturnCode.OK
        assert wait_timeouts == [backend._result_source_disconnect_grace()]
    finally:
        backend.finalize(FLContext())


def test_execute_honors_abort_during_initial_liveness_check_for_finished_trainer(env, monkeypatch):
    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    trainer.train_result_accepted.set()
    trainer.process.exit(0)
    abort_signal = Signal()

    def trigger_abort_during_liveness(_trainer):
        abort_signal.trigger("cancelled during liveness check")
        return "trainer process group exited (rc=0)"

    monkeypatch.setattr(backend, "_trainer_liveness_error", trigger_abort_during_liveness)
    try:
        result = backend.execute("train", Shareable(), fl_ctx, abort_signal)
        assert result.get_return_code() == ReturnCode.TASK_ABORTED
    finally:
        backend.finalize(FLContext())


def test_trainer_stopping_notice_sets_flag_and_rejects_invalid_session(env):
    backend, _fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    try:
        bad_origin_reply = env.cell.deliver(
            Topic.TRAINER_STOPPING,
            "site-1.job-1.other_trainer",
            {MsgKey.SESSION_ID: trainer.session_id},
        )
        assert bad_origin_reply.payload[MsgKey.REPLY_TOPIC] == Topic.ERROR
        assert not trainer.stopping.is_set()

        bad_session_reply = env.cell.deliver(
            Topic.TRAINER_STOPPING,
            trainer.trainer_fqcn,
            {MsgKey.SESSION_ID: "wrong-session"},
        )
        assert bad_session_reply.payload[MsgKey.REPLY_TOPIC] == Topic.ERROR
        assert not trainer.stopping.is_set()

        ok_reply = env.cell.deliver(
            Topic.TRAINER_STOPPING,
            trainer.trainer_fqcn,
            {MsgKey.SESSION_ID: trainer.session_id},
        )
        assert ok_reply.payload[MsgKey.REPLY_TOPIC] == Topic.TRAINER_STOPPING
        assert ok_reply.payload[MsgKey.SESSION_ID] == trainer.session_id
        assert trainer.stopping.is_set()
    finally:
        backend.finalize(FLContext())


def test_confirmed_stopping_notice_uses_full_disconnect_grace_on_transport_error(env, monkeypatch):
    backend, fl_ctx = _initialized_backend(env)
    trainer = backend._active_launch
    trainer.train_result_accepted.set()
    wait_timeouts = []

    ok_reply = env.cell.deliver(
        Topic.TRAINER_STOPPING,
        trainer.trainer_fqcn,
        {MsgKey.SESSION_ID: trainer.session_id},
    )
    assert ok_reply.payload[MsgKey.REPLY_TOPIC] == Topic.TRAINER_STOPPING

    env.cell.on_request = lambda *_args: make_cell_reply(CellReturnCode.COMM_ERROR)

    def exit_during_grace(_trainer, timeout, abort_signal=None):
        wait_timeouts.append(timeout)
        trainer.process.exit(0)
        return True

    monkeypatch.setattr(backend, "_await_group_exit", exit_during_grace)
    try:
        result = backend._run_task(trainer, "train", Shareable(), fl_ctx, Signal())
        assert result.get_return_code() == ReturnCode.OK
        assert wait_timeouts == [backend._result_source_disconnect_grace()]
        dxo = from_shareable(result)
        assert dxo.get_meta_prop("NUM_STEPS_CURRENT_ROUND") == 0
    finally:
        backend.finalize(FLContext())
