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

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from nvflare.fuel.common.excepts import ConfigError
from nvflare.fuel.flare_api.api_spec import ClientInfo, ServerInfo
from nvflare.fuel.sec.admin_cert_provider import AdminCertProviderError
from nvflare.tool import cli_output
from tests.timing_utils import WAIT_TIMEOUT, isolate_time, join_thread


def _synchronize_probe_start(monkeypatch, entered):
    """Exclude worker scheduling/setup from the blocked-operation timeout test."""
    from nvflare.tool import api_utils

    started_at = None
    wait_timeouts = []

    def elapsed():
        return 0.0 if started_at is None else time.monotonic() - started_at

    class SynchronizedThread(threading.Thread):
        def start(self):
            nonlocal started_at
            super().start()
            assert entered.wait(5), "readiness worker did not reach the tested phase"
            started_at = time.monotonic()

    class BoundedFuture(api_utils.Future):
        def result(self, timeout=None):
            assert timeout is not None, "readiness must bound the caller's wait"
            wait_timeouts.append(timeout)
            return super().result(timeout=timeout)

    # The deadline is computed before Thread.start(), so freeze only the probe's
    # clock until phase entry. Transport and streaming retain their real clocks.
    monkeypatch.setattr(api_utils, "time", SimpleNamespace(monotonic=elapsed, sleep=time.sleep))
    monkeypatch.setattr(api_utils, "threading", SimpleNamespace(Thread=SynchronizedThread, Event=threading.Event))
    monkeypatch.setattr(api_utils, "Future", BoundedFuture)
    return wait_timeouts


@pytest.mark.parametrize("connection_options", [{}, {"conn_timeout": 0.1}])
def test_wait_for_system_start_formats_client_list_and_ready_line(capsys, monkeypatch, connection_options):
    from nvflare.tool.api_utils import wait_for_system_start

    monkeypatch.setattr(cli_output, "_output_format", "txt")
    sys_info = MagicMock(
        server_info=ServerInfo("running", None),
        client_info=[ClientInfo("site-1", None), ClientInfo("site-2", None)],
    )
    sess = MagicMock()
    sess.get_system_info.return_value = sys_info

    with patch("nvflare.tool.api_utils.Session", return_value=sess):
        assert (
            wait_for_system_start(
                2,
                "/tmp/prod",
                username="admin@nvidia.com",
                second_to_wait=0,
                timeout_in_sec=30,
                **connection_options,
            )
            is sys_info
        )

    sess.try_connect.assert_called_once_with(connection_options.get("conn_timeout", 10.0))
    out = capsys.readouterr().out
    assert "Connecting and logging in to the admin server" in out
    assert "seconds remaining" in out
    assert "deadline" not in out
    assert "Server info:" not in out
    assert "Client info" not in out
    assert "last_connect_time" not in out
    assert "trying to connect to server" not in out
    assert "Clients ready: 2/2 (site-1, site-2)" in out
    assert "\nReady to go.\n" in out


def test_wait_for_system_start_reports_missing_expected_clients_concisely(capsys, monkeypatch):
    from nvflare.tool.api_utils import wait_for_system_start

    monkeypatch.setattr(cli_output, "_output_format", "txt")
    sys_info_waiting = MagicMock(
        server_info=ServerInfo("running", None),
        client_info=[ClientInfo("site-1", None)],
    )
    sys_info_ready = MagicMock(
        server_info=ServerInfo("running", None),
        client_info=[ClientInfo("site-1", None), ClientInfo("site-2", None)],
    )
    sess = MagicMock()
    sess.get_system_info.side_effect = [sys_info_waiting, sys_info_ready]

    with patch("nvflare.tool.api_utils.Session", return_value=sess):
        assert (
            wait_for_system_start(
                2,
                "/tmp/prod",
                username="admin@nvidia.com",
                second_to_wait=0,
                timeout_in_sec=1,
                poll_interval=0,
                conn_timeout=0.1,
                expected_clients=["site-1", "site-2"],
            )
            is sys_info_ready
        )

    out = capsys.readouterr().out
    assert "Waiting for clients: site-2 (1/2 ready)" in out
    assert "Clients ready: 2/2 (site-1, site-2)" in out


def test_wait_for_system_start_timeout_message_uses_expected_clients(monkeypatch):
    from nvflare.tool.api_utils import SystemStartTimeout, wait_for_system_start

    monkeypatch.setattr(cli_output, "_output_format", "txt")
    sys_info = MagicMock(
        server_info=ServerInfo("running", None),
        client_info=[ClientInfo("site-1", None)],
    )
    sess = MagicMock()
    sess.get_system_info.return_value = sys_info

    with patch("nvflare.tool.api_utils.Session", return_value=sess):
        with pytest.raises(SystemStartTimeout) as exc_info:
            wait_for_system_start(
                99,
                "/tmp/prod",
                username="admin@nvidia.com",
                second_to_wait=0,
                timeout_in_sec=0.05,
                poll_interval=0.1,
                conn_timeout=0.1,
                expected_clients=["site-1", "site-2"],
            )

    message = str(exc_info.value)
    assert "expected clients site-1, site-2" in message
    assert "99 clients" not in message


@pytest.mark.parametrize("state", ["unreachable", "partial", "ready", "renewal"])
def test_wait_for_system_start_bounds_blocking_session_cleanup(monkeypatch, state):
    from nvflare.fuel.flare_api.api_spec import NoConnection
    from nvflare.tool.api_utils import SystemStartTimeout, wait_for_system_start

    monkeypatch.setattr(cli_output, "_output_format", "txt")
    release_close = threading.Event()
    close_started = threading.Event()
    close_finished = threading.Event()
    sys_info = MagicMock(client_info=[ClientInfo("site-1", None)])

    class BlockingCloseSession:
        api = MagicMock()

        def __init__(self, **kwargs):
            pass

        def try_connect(self, timeout):
            if state == "renewal":
                raise ConfigError("certificate service unavailable")
            if state == "unreachable":
                raise NoConnection("server is not reachable")

        def get_system_info(self):
            return sys_info

        def close(self):
            close_started.set()
            release_close.wait(5)
            close_finished.set()

    wait_timeouts = _synchronize_probe_start(monkeypatch, close_started)
    try:
        with patch("nvflare.tool.api_utils.Session", BlockingCloseSession):
            kwargs = dict(second_to_wait=0, timeout_in_sec=0.05, poll_interval=0, conn_timeout=0.01)
            if state == "ready":
                assert wait_for_system_start(1, "/tmp/prod", **kwargs) is sys_info
            else:
                with pytest.raises(SystemStartTimeout, match="Could not confirm") as exc_info:
                    wait_for_system_start(2, "/tmp/prod", **kwargs)
                assert type(exc_info.value) is SystemStartTimeout
                assert "closing" not in str(exc_info.value)
                if state == "partial":
                    assert "Last observation: Waiting for clients: 1/2 ready" in str(exc_info.value)
                elif state == "renewal":
                    assert "Last observation: certificate service unavailable" in str(exc_info.value)
                else:
                    assert "Last observation: server is not reachable" in str(exc_info.value)
        assert len(wait_timeouts) == 1
        assert 0 <= wait_timeouts[0] <= 0.05
        assert close_started.wait(1)
        assert not close_finished.is_set()
    finally:
        release_close.set()
        assert close_finished.wait(1)


@pytest.mark.parametrize("phase", ["construction", "connect", "status"])
def test_readiness_bounds_blocked_operations_and_cleans_up_after_return(monkeypatch, phase):
    from nvflare.tool import api_utils

    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    session = MagicMock()
    info = MagicMock(client_info=[ClientInfo("site-1", None)])
    session.get_system_info.return_value = info
    session.close.side_effect = closed.set

    def block():
        entered.set()
        assert release.wait(5)
        return info

    def construct(**kwargs):
        if phase == "construction":
            block()
        return session

    if phase == "connect":
        session.try_connect.side_effect = lambda timeout: block()
    elif phase == "status":
        session.get_system_info.side_effect = block
    monkeypatch.setattr(api_utils, "Session", construct)
    wait_timeouts = _synchronize_probe_start(monkeypatch, entered)
    try:
        with pytest.raises(api_utils.SystemStartTimeout):
            api_utils.wait_for_system_start(1, "/tmp/prod", second_to_wait=0, timeout_in_sec=0.1)
        assert len(wait_timeouts) == 1
        assert 0 <= wait_timeouts[0] <= 0.1
        assert entered.is_set()
        assert not closed.is_set()
    finally:
        release.set()
        assert closed.wait(1)
    if phase != "status":
        session.get_system_info.assert_not_called()
    if phase == "construction":
        session.try_connect.assert_not_called()
    session.close.assert_called_once()


def test_slow_transport_leaves_outer_readiness_budget_for_real_login(monkeypatch):
    import json

    from nvflare.fuel.flare_api import flare_api
    from nvflare.fuel.hci.client import api as admin_api
    from nvflare.fuel.hci.client.api_spec import AdminConfigKey
    from nvflare.tool import api_utils

    # Advance a virtual clock at the transport/network boundaries while retaining
    # the real Session, login requests, and login result processing.
    clock = [100.0]

    def advance(seconds):
        clock[0] += seconds

    timer = SimpleNamespace(monotonic=lambda: clock[0], time=lambda: clock[0], sleep=advance)
    monkeypatch.setattr(api_utils, "time", timer)
    api = admin_api.AdminAPI(
        admin_config={
            AdminConfigKey.CA_CERT: "ca.pem",
            AdminConfigKey.CLIENT_CERT: "client.pem",
            AdminConfigKey.CLIENT_KEY: "client.key",
        },
        user_name="admin",
        cmd_modules=[],
    )
    session = flare_api.Session.__new__(flare_api.Session)
    session.api = api
    requests = []

    def connect(timeout):
        assert timeout == 10.0
        advance(9.0)

    def respond(**kwargs):
        if api.in_logout:
            return SimpleNamespace(payload=None)
        requests.append(kwargs["timeout"])
        if len(requests) == 1:
            # Login needs more than the one second left from transport's cap.
            advance(min(2.0, kwargs["timeout"]))
            if kwargs["timeout"] < 2.0:
                return SimpleNamespace(payload=None)
            data = [{"type": "string", "data": "OK"}]
        else:
            data = [{"type": "table", "rows": []}]
        return SimpleNamespace(payload=json.dumps({"data": data}))

    closed = threading.Event()
    api.cell = MagicMock()
    api.cell.stop.side_effect = closed.set
    api.cell.send_request.side_effect = respond
    sys_info = MagicMock(client_info=[ClientInfo("site-1", None)])
    monkeypatch.setattr(api, "connect", connect)
    monkeypatch.setattr(admin_api, "IdentityAsserter", MagicMock())
    monkeypatch.setattr(session, "get_system_info", lambda: sys_info)
    monkeypatch.setattr(api_utils, "Session", lambda **kwargs: session)

    assert api_utils.wait_for_system_start(1, "/tmp/prod", second_to_wait=0, timeout_in_sec=30) is sys_info
    assert closed.wait(1)
    assert requests == [5.0, 5.0]
    assert clock[0] == 111.0


@pytest.mark.parametrize("parameter", ["timeout_in_sec", "conn_timeout", "poll_interval", "second_to_wait"])
@pytest.mark.parametrize("value", [-1, float("inf"), float("nan"), "30", None, True])
def test_readiness_rejects_invalid_time_settings_before_any_work(parameter, value):
    from nvflare.tool.api_utils import wait_for_system_start

    with patch("nvflare.tool.api_utils.Session") as session, patch("nvflare.tool.api_utils.time.sleep") as sleep:
        with pytest.raises(ValueError, match=parameter + " must be a finite"):
            wait_for_system_start(1, "/tmp/prod", **{parameter: value})
    session.assert_not_called()
    sleep.assert_not_called()


@pytest.mark.parametrize("parameter", ["timeout_in_sec", "conn_timeout"])
def test_readiness_rejects_zero_timeout(parameter):
    from nvflare.tool.api_utils import wait_for_system_start

    with patch("nvflare.tool.api_utils.Session") as session, patch("nvflare.tool.api_utils.time.sleep") as sleep:
        with pytest.raises(ValueError, match=parameter + " must be a finite positive"):
            wait_for_system_start(1, "/tmp/prod", **{parameter: 0})
    session.assert_not_called()
    sleep.assert_not_called()


@pytest.mark.parametrize("failure_type", [ValueError, ConfigError])
@pytest.mark.parametrize("failure_source", ["connection", "status_request", "status_parsing"])
def test_readiness_preserves_session_error_retries(failure_source, failure_type):
    from nvflare.tool.api_utils import wait_for_system_start

    sys_info = MagicMock(client_info=[ClientInfo("site-1", None)])
    sessions = [MagicMock(), MagicMock()]
    closed = threading.Event()
    sessions[-1].close.side_effect = closed.set
    for session in sessions:
        session.get_system_info.return_value = sys_info
    parsing_results = [["site-1"], ["site-1"]]
    error = failure_type("session request failed")
    if failure_source == "connection":
        sessions[0].try_connect.side_effect = error
    elif failure_source == "status_request":
        sessions[0].get_system_info.side_effect = error
    else:
        parsing_results[0] = error

    with (
        patch("nvflare.tool.api_utils.Session", side_effect=sessions) as factory,
        patch("nvflare.tool.api_utils._client_names", side_effect=parsing_results),
    ):
        assert wait_for_system_start(1, "/tmp/prod", second_to_wait=0, poll_interval=0) is sys_info

    assert closed.wait(1)
    assert factory.call_count == 2
    for session in sessions:
        session.try_connect.assert_called_once()
        session.close.assert_called_once()


@pytest.mark.parametrize("phase", ["authentication", "login_stream", "command_list_stream", "login_retry"])
def test_readiness_bounds_real_authentication_and_stream_waits(monkeypatch, phase):
    import json

    from nvflare.fuel.f3.cellnet.cell import Cell
    from nvflare.fuel.f3.cellnet.defs import ReturnCode
    from nvflare.fuel.f3.cellnet.utils import make_reply
    from nvflare.fuel.flare_api.flare_api import Session
    from nvflare.fuel.hci.client import api as admin_api
    from nvflare.fuel.hci.client.api_spec import AdminConfigKey
    from nvflare.tool import api_utils

    api = admin_api.AdminAPI(
        admin_config={
            AdminConfigKey.CA_CERT: "ca.pem",
            AdminConfigKey.CLIENT_CERT: "client.pem",
            AdminConfigKey.CLIENT_KEY: "client.key",
        },
        user_name="admin",
        cmd_modules=[],
    )
    session = Session.__new__(Session)
    session.api = api
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    cell = MagicMock()
    cell.stop.side_effect = closed.set
    calls = []
    progress = []

    def send_request(**kwargs):
        if api.in_logout:
            return make_reply(ReturnCode.OK)
        calls.append(kwargs["timeout"])
        if phase == "authentication":
            entered.set()
            assert release.wait(5)
            return make_reply(ReturnCode.TARGET_UNREACHABLE)
        if phase == "login_retry":
            return make_reply(ReturnCode.COMM_ERROR)
        if phase == "command_list_stream" and len(calls) == 1:
            return SimpleNamespace(payload=json.dumps({"data": [{"type": "string", "data": "OK"}]}))
        return stream._send_one_request(**kwargs)

    cell.send_request.side_effect = send_request
    if phase == "authentication":
        # Keep Session.try_connect, AdminAPI.connect and Authenticator's real
        # challenge/retry loop; only replace the network endpoint.
        monkeypatch.setattr(admin_api, "Cell", lambda **kwargs: cell)
        monkeypatch.setattr(admin_api, "NetAgent", MagicMock())
        monkeypatch.setattr("nvflare.private.fed.authenticator._get_client_ip", lambda: "127.0.0.1")
    else:
        # Keep real login, command-list retrieval, _send_one_request,
        # _future_wait and conditional_wait. Send progress extends idle waits.
        api.cell = cell
        api.set_command_timeout(0.01)
        api.auto_login_max_tries = 1
        if phase == "login_retry":

            def retry_sleep(delay):
                assert delay == admin_api.AUTO_LOGIN_INTERVAL
                entered.set()
                assert release.wait(5)

            # Exercise the real retry loop with its sleep held until teardown.
            monkeypatch.setattr(admin_api, "time", SimpleNamespace(time=time.time, sleep=retry_sleep))
        else:
            monkeypatch.setattr(admin_api, "AUTO_LOGIN_INTERVAL", 0)
        monkeypatch.setattr(admin_api, "IdentityAsserter", MagicMock())
        stream = Cell.__new__(Cell)
        stream.logger, stream.requests_dict = MagicMock(), {}

        def get_progress():
            progress.append(1)
            if len(progress) == 2:
                entered.set()
            return len(progress)

        future = SimpleNamespace(error=None, waiter=release, get_progress=get_progress)

        def send_blob(**kwargs):
            return future

        stream.send_blob = send_blob

    monkeypatch.setattr(api_utils, "Session", lambda **kwargs: session)
    wait_timeouts = _synchronize_probe_start(monkeypatch, entered)
    try:
        with pytest.raises(api_utils.SystemStartTimeout, match="Could not confirm"):
            api_utils.wait_for_system_start(1, "/tmp/prod", second_to_wait=0, timeout_in_sec=0.1)
        assert len(wait_timeouts) == 1
        assert 0 <= wait_timeouts[0] <= 0.1
        assert entered.is_set()
        assert not closed.is_set()
        if phase == "authentication":
            assert calls == [5.0]  # The existing transport wait can outlast readiness.
        elif phase != "login_retry":
            assert len(progress) >= 2  # Actual idle waits renewed while sending.
            future.error = RuntimeError("test stream ended")
    finally:
        release.set()
        assert closed.wait(2)
    cell.stop.assert_called_once()


@pytest.mark.parametrize("operation", ["wait_for_shutdown", "shutdown"])
def test_slow_successful_transport_is_not_evidence_of_shutdown(monkeypatch, operation):

    from nvflare.fuel.flare_api import flare_api
    from nvflare.fuel.hci.client.api import APIStatus, ResultKey
    from nvflare.tool import api_utils

    clock = [100.0]

    def advance(seconds):
        clock[0] += seconds

    session = flare_api.Session.__new__(flare_api.Session)
    session.api = MagicMock(closed=False)
    session.api.connect.side_effect = lambda timeout: advance(timeout + 0.1)
    session.api.login.return_value = {ResultKey.STATUS: APIStatus.SUCCESS}
    session.get_system_info = MagicMock(return_value=MagicMock(server_info=ServerInfo("running", None)))
    monkeypatch.setattr(flare_api, "time", SimpleNamespace(time=lambda: clock[0], sleep=advance))
    if operation == "wait_for_shutdown":
        session._new_poll_session = lambda: session
        with pytest.raises(TimeoutError, match="server did not stop"):
            session._wait_for_server_down(2)
        session.get_system_info.assert_called()
    else:
        session.list_jobs, session.shutdown = MagicMock(return_value=[]), MagicMock()
        monkeypatch.setattr(api_utils, "Session", lambda **kwargs: session)
        result = api_utils.shutdown_system("/tmp/prod", wait=False)
        assert result["server_reachable"] is True
        assert result["already_stopped"] is False
        session.shutdown.assert_called_once()
    session.api.login.assert_called()


@pytest.mark.parametrize("failure_type", [ConnectionError, AdminCertProviderError, OSError])
@pytest.mark.parametrize("phase", ["initial", "renewal"])
@pytest.mark.parametrize("recovers", [True, False])
def test_certificate_acquisition_failures_retry_with_real_session(tmp_path, monkeypatch, phase, recovers, failure_type):
    import json

    from nvflare.fuel.flare_api import flare_api
    from nvflare.fuel.hci.client import api as admin_api
    from nvflare.fuel.sec.admin_cert_provider import AdminCertFiles
    from nvflare.tool import api_utils

    startup = tmp_path / "admin" / "startup"
    startup.mkdir(parents=True)
    (tmp_path / "admin" / "local").mkdir()
    config = {
        "admin": {
            "ca_cert": "rootCA.pem",
            "upload_dir": "transfer",
            "download_dir": "transfer",
            "admin_cert_provider": {"provider": "step_ca", "provider_config": {}},
        }
    }
    (startup / "fed_admin.json").write_text(json.dumps(config))
    expired = AdminCertFiles(client_key="old.key", client_cert="old.pem", expires_at=1)
    renewed = AdminCertFiles(client_key="new.key", client_cert="new.pem", expires_at=9999999999)
    entered = threading.Event()
    requests, workers, sessions = [], set(), []
    failed_at = 2 if phase == "renewal" else 1

    def obtain(**kwargs):
        workers.add(threading.current_thread())
        requests.append(kwargs)
        if len(requests) >= 2:
            entered.set()
        if phase == "renewal" and len(requests) == 1:
            return expired
        if len(requests) == failed_at or not recovers:
            raise failure_type("certificate service temporarily unavailable")
        return renewed

    def connect_cell(api, timeout):
        api.cell = MagicMock()

    def construct(**kwargs):
        session = flare_api.Session(**kwargs)
        sessions.append(session)
        return session

    info = MagicMock(client_info=[ClientInfo("site-1", None)])
    monkeypatch.setattr(admin_api, "obtain_admin_cert_files", obtain)
    monkeypatch.setattr(admin_api.AdminAPI, "_connect_cell", connect_cell)
    monkeypatch.setattr(admin_api.AdminAPI, "login", lambda self: {"status": admin_api.APIStatus.SUCCESS})
    monkeypatch.setattr(admin_api.AdminAPI, "logout", lambda self: self.close())
    monkeypatch.setattr(flare_api.Session, "get_system_info", lambda self: info)
    monkeypatch.setattr(api_utils, "Session", construct)
    wait_timeouts = _synchronize_probe_start(monkeypatch, entered)
    # Recovery includes real session construction and renewal cleanup. Its
    # deadline is a failure guard, not a throughput assertion.
    timeout = WAIT_TIMEOUT if recovers else 0.1
    try:
        kwargs = dict(second_to_wait=0, timeout_in_sec=timeout, poll_interval=0.01, secure_mode=True)
        if recovers:
            assert api_utils.wait_for_system_start(1, str(tmp_path), **kwargs) is info
            assert len(requests) == failed_at + 1
        else:
            with pytest.raises(api_utils.SystemStartTimeout, match="certificate service temporarily unavailable"):
                api_utils.wait_for_system_start(1, str(tmp_path), **kwargs)
        assert len(wait_timeouts) == 1
        assert 0 <= wait_timeouts[0] <= timeout
    finally:
        for worker in workers:
            join_thread(worker)
    assert len(requests) >= 2
    assert all(session.api.closed for session in sessions)


@pytest.fixture(autouse=True)
def _isolate_module_clocks(monkeypatch):
    isolate_time(
        monkeypatch,
        "nvflare.tool.api_utils",
    )


@pytest.mark.parametrize("second_error", [None, "genuine error"])
def test_shutdown_continues_aborting_other_jobs_after_explicit_finishing(second_error):
    from nvflare.fuel.flare_api.api_spec import InternalError, JobFinishing, TargetType
    from nvflare.tool.api_utils import shutdown_system_by_session

    sess = MagicMock()
    sess.list_jobs.return_value = [{"job_id": jid, "status": "RUNNING"} for jid in ["finishing", "active"]]
    sess.abort_job.side_effect = [
        JobFinishing("publication pending"),
        InternalError(second_error) if second_error else None,
    ]
    if second_error:
        with pytest.raises(InternalError, match=second_error):
            shutdown_system_by_session(sess, wait=False, verbose=False)
        sess.shutdown.assert_not_called()
    else:
        result = shutdown_system_by_session(sess, wait=False, verbose=False)
        sess.shutdown.assert_called_once_with(TargetType.ALL, wait=False, timeout=20)
        assert result["finishing_job_ids"] == ["finishing"]
        assert result["active_jobs_aborted"] is True
    assert [c.args[0] for c in sess.abort_job.call_args_list] == ["finishing", "active"]
