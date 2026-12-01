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

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.apis.fl_constant import AdminCommandNames
from nvflare.apis.job_def import RunStatus
from nvflare.fuel.hci.proto import MetaKey, MetaStatusValue
from nvflare.private.fed.server import training_cmds as training_cmds_module
from nvflare.private.fed.server.job_runner import JobRunner, _FinishedJobState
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


@pytest.mark.parametrize("state", ["active", "aborted", "finishing"])
@pytest.mark.parametrize("server_error", ["", "shutdown failed"])
def test_explicit_shutdown_allows_selected_verdict_but_rejects_active_job(monkeypatch, tmp_path, state, server_error):
    runner = JobRunner(str(tmp_path))
    runner.running_jobs["job"] = SimpleNamespace(job_id="job", run_aborted=state == "aborted")
    if state == "finishing":
        runner._finished_job_states["job"] = _FinishedJobState(RunStatus.FINISHED_COMPLETED)
    engine = SimpleNamespace(job_runner=runner, has_relays=lambda: False)
    monkeypatch.setattr(training_cmds_module, "ServerEngine", SimpleNamespace)
    conn = MagicMock(app_ctx=engine)
    module = TrainingCommandModule()
    module._shutdown_app_on_clients = MagicMock(return_value=True)
    module._shutdown_app_on_server = MagicMock(return_value=server_error)

    module.shutdown(conn, ["shutdown", "all"])

    if state == "active":
        assert conn.append_error.call_args.kwargs["meta"][MetaKey.STATUS] == MetaStatusValue.JOB_RUNNING
        module._shutdown_app_on_clients.assert_not_called()
        module._shutdown_app_on_server.assert_not_called()
    else:
        module._shutdown_app_on_clients.assert_called_once_with(conn)
        module._shutdown_app_on_server.assert_called_once_with(conn)
        if server_error:
            assert conn.update_meta.call_args.args[0][MetaKey.STATUS] == MetaStatusValue.ERROR
            conn.append_success.assert_not_called()
        else:
            conn.append_success.assert_called_once()
    if state == "finishing":
        assert runner._finished_job_states["job"].status == RunStatus.FINISHED_COMPLETED
        assert runner.running_jobs["job"].run_aborted is False
