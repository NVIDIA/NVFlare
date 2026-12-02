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

import pytest

from nvflare.apis.fl_constant import AdminCommandNames
from nvflare.fuel.hci.proto import MetaKey, MetaStatusValue
from nvflare.private.fed.server import training_cmds as training_cmds_module
from nvflare.private.fed.server.training_cmds import TrainingCommandModule


class _FakeConnection:
    def __init__(self, engine):
        self.app_ctx = engine
        self.errors = []
        self.dicts = []

    def append_error(self, msg, meta=None):
        self.errors.append((msg, meta))

    def append_dict(self, data, meta=None):
        self.dicts.append((data, meta))


class _FakeEngine:
    def __init__(self, disable_error=None, enable_error=None):
        self.disable_error = disable_error
        self.enable_error = enable_error

    def disable_clients(self, client_names):
        if self.disable_error:
            raise self.disable_error
        return {"disabled": client_names}

    def enable_clients(self, client_names):
        if self.enable_error:
            raise self.enable_error
        return {"enabled": client_names}


def test_disable_client_reports_engine_exception_as_structured_error(monkeypatch):
    monkeypatch.setattr(training_cmds_module, "ServerEngineInternalSpec", _FakeEngine)
    conn = _FakeConnection(_FakeEngine(disable_error=RuntimeError("persist failed")))

    TrainingCommandModule().disable_client(conn, ["disable_client", "site-1"])

    assert conn.dicts == []
    assert len(conn.errors) == 1
    assert "persist failed" in conn.errors[0][0]
    assert conn.errors[0][1][MetaKey.STATUS] == MetaStatusValue.INTERNAL_ERROR


def test_enable_client_reports_engine_exception_as_structured_error(monkeypatch):
    monkeypatch.setattr(training_cmds_module, "ServerEngineInternalSpec", _FakeEngine)
    conn = _FakeConnection(_FakeEngine(enable_error=RuntimeError("persist failed")))

    TrainingCommandModule().enable_client(conn, ["enable_client", "site-1"])

    assert conn.dicts == []
    assert len(conn.errors) == 1
    assert "persist failed" in conn.errors[0][0]
    assert conn.errors[0][1][MetaKey.STATUS] == MetaStatusValue.INTERNAL_ERROR


def test_remove_client_is_hidden_and_described_as_token_cleanup():
    spec = TrainingCommandModule().get_spec()
    commands = {cmd.name: cmd for cmd in spec.cmd_specs}

    remove_cmd = commands[AdminCommandNames.REMOVE_CLIENT]

    assert remove_cmd.visible is False
    assert remove_cmd.usage == "remove_client <client-name>"
    assert "active token" in remove_cmd.description
    assert "register again" in remove_cmd.description


@pytest.fixture
def shutdown_inputs():
    from unittest.mock import MagicMock

    from nvflare.private.fed.server.job_runner import JobRunner
    from nvflare.private.fed.server.server_engine import ServerEngine

    engine = ServerEngine.__new__(ServerEngine)
    engine.job_runner = JobRunner("/tmp")
    engine.get_clients = MagicMock(return_value=[])
    engine.has_relays = MagicMock(return_value=False)
    conn = MagicMock(app_ctx=engine)
    module = TrainingCommandModule()
    module._shutdown_app_on_clients = MagicMock(return_value=True)
    module._shutdown_app_on_server = MagicMock(return_value="")
    return engine, conn, module


def test_shutdown_reply_names_starting_job(shutdown_inputs):
    engine, conn, module = shutdown_inputs
    engine.job_runner._starting_jobs.add("starting-job")
    module.shutdown(conn, ["shutdown", "server"])
    (message,) = conn.append_error.call_args.args
    assert "starting-job" in message
    assert conn.append_error.call_args.kwargs["meta"][MetaKey.INFO] == "starting-job"
    assert conn.append_error.call_args.kwargs["meta"][MetaKey.STATUS] == MetaStatusValue.JOB_RUNNING
    module._shutdown_app_on_server.assert_not_called()
    assert not engine.job_runner._shutdown_requests


@pytest.mark.parametrize("aborted", [False, True])
def test_shutdown_still_requires_tracked_jobs_to_be_aborted(shutdown_inputs, aborted):
    from types import SimpleNamespace

    engine, conn, module = shutdown_inputs
    engine.job_runner.running_jobs = {"job-1": SimpleNamespace(job_id="job-1", run_aborted=aborted)}
    module.shutdown(conn, ["shutdown", "server"])
    if aborted:
        module._shutdown_app_on_server.assert_called_once_with(conn)
        conn.append_error.assert_not_called()
    else:
        module._shutdown_app_on_server.assert_not_called()
        assert conn.append_error.call_args.kwargs["meta"][MetaKey.INFO] == "job-1"


@pytest.mark.parametrize("case", ["clients_active", "client_only", "client_failure", "server_error", "exception"])
def test_unsuccessful_or_client_only_shutdown_releases_admission_gate(shutdown_inputs, case):
    engine, conn, module = shutdown_inputs
    target = "server"
    if case == "clients_active":
        engine.get_clients.return_value = [object()]
    elif case == "client_only":
        target = "client"
    elif case == "client_failure":
        target = "all"
        module._shutdown_app_on_clients.return_value = False
    elif case == "server_error":
        module._shutdown_app_on_server.return_value = "cannot shut down"
    else:
        module._shutdown_app_on_server.side_effect = OSError("cannot schedule shutdown")
    if case == "exception":
        with pytest.raises(OSError, match="cannot schedule shutdown"):
            module.shutdown(conn, ["shutdown", target])
    else:
        module.shutdown(conn, ["shutdown", target])
    assert engine.job_runner._shutdown_requests == 0


@pytest.mark.parametrize("accepted", [False, True])
def test_overlapping_shutdown_requests_keep_admission_blocked(shutdown_inputs, accepted):
    engine, conn, module = shutdown_inputs
    observed = []

    def targets(connection, args):
        observed.append(engine.job_runner._shutdown_requests)
        if args[1] == "all":
            module.shutdown(conn, ["shutdown", "client"])
            observed.append(engine.job_runner._shutdown_requests)
            return accepted
        return False

    module._shutdown_targets = targets
    module.shutdown(conn, ["shutdown", "all"])
    assert observed == [1, 2, 1]
    assert engine.job_runner._shutdown_requests == int(accepted)


def test_extra_shutdown_release_does_not_block_admission(shutdown_inputs):
    engine, _, _ = shutdown_inputs
    engine.job_runner.cancel_shutdown()
    assert engine.job_runner._shutdown_requests == 0
    assert engine.job_runner.begin_shutdown() is None
    assert engine.job_runner._shutdown_requests == 1
