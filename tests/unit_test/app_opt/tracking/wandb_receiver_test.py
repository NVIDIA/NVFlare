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

import json
import pickle
from copy import deepcopy
from pathlib import Path
from queue import Full
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

wandb = pytest.importorskip("wandb")

from nvflare.apis.analytix import ANALYTIC_EVENT_TYPE, AnalyticsData, AnalyticsDataType
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import EventScope, FLContextKey, ProcessType, ReservedKey
from nvflare.apis.workspace import Workspace
from nvflare.app_opt.tracking.wandb import wandb_receiver as subject


@pytest.fixture
def context(tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "Pipe", MagicMock(side_effect=lambda **_: (MagicMock(), MagicMock())))
    monkeypatch.setattr(subject, "Thread", MagicMock())
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("WANDB_CONFIG_DIR", str(tmp_path / "wandb-sdk"))
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    ctx = MagicMock()
    ctx.get_workspace.return_value = Workspace(str(tmp_path))
    ctx.get_peer_context.return_value = None
    ctx.get_prop.return_value = None
    ctx.get_process_type.return_value = ProcessType.SERVER_JOB
    ctx.get_engine.return_value.get_clients.return_value = [
        SimpleNamespace(name="site-1"),
        SimpleNamespace(name="site-2"),
    ]
    ctx.get_job_id.return_value = "job-1"
    return ctx


def args(**updates):
    return {"name": "test-run", "project": "test", "group": "test", "job_type": "train", **updates}


def approve(context, value, default=False):
    workspace = context.get_workspace()
    path = Path(workspace.get_site_config_dir()) / ("resources.json.default" if default else "resources.json")
    path.write_text(json.dumps({"wandb_base_urls": value}))


def capture_workers(monkeypatch):
    queues, processes = [], []

    def make_queue(maxsize=0):
        queue = MagicMock(maxsize=maxsize)
        queues.append(queue)
        return queue

    def make_process(**kwargs):
        process = MagicMock()
        process.is_alive.return_value = False
        process.exitcode = None
        process.join.side_effect = lambda timeout: setattr(process, "exitcode", process.exitcode or 0)
        process.target = kwargs["target"]
        process.worker_args = kwargs["args"]
        processes.append(process)
        return process

    monkeypatch.setattr(subject, "Queue", make_queue)
    monkeypatch.setattr(subject, "Process", make_process)
    monkeypatch.setattr(subject, "time", SimpleNamespace(time=lambda: 123, sleep=lambda _: None))
    return queues, processes


@pytest.mark.parametrize(
    "timeout,error",
    [("1", TypeError), (True, TypeError), (0, ValueError), (float("nan"), ValueError), (float("inf"), ValueError)],
)
def test_invalid_worker_timeout_is_rejected_before_launch(timeout, error):
    with pytest.raises(error, match="process_timeout"):
        subject.WandBReceiver(args(), process_timeout=timeout)


def test_string_false_cannot_enable_coordinator_tracking():
    with pytest.raises(TypeError, match="track_server"):
        subject.WandBReceiver(args(), track_server="False")


def test_default_backend_is_explicitly_pinned_to_sdk_default(context):
    config = subject.WandBReceiver(args())._get_wandb_args(context)
    assert config["settings"]["base_url"] == wandb.Settings().base_url
    assert config["settings"]["insecure_disable_ssl"] is False


@pytest.mark.parametrize("mode", ["online", "run", "offline", "disabled"])
@pytest.mark.parametrize("placement", [ProcessType.SERVER_JOB, ProcessType.CLIENT_JOB])
@pytest.mark.parametrize("key_present", [False, True])
def test_unapproved_backend_stops_before_login_queue_or_process(context, monkeypatch, mode, placement, key_present):
    context.get_process_type.return_value = placement
    if key_present:
        monkeypatch.setenv("WANDB_API_KEY", "a" * 40)
    login = MagicMock()
    queue = MagicMock()
    process = MagicMock()
    monkeypatch.setattr(subject, "_verify_backend", login)
    monkeypatch.setattr(subject, "Queue", queue)
    monkeypatch.setattr(subject, "Process", process)
    receiver = subject.WandBReceiver(args(settings={"base_url": "http://127.0.0.1:19999"}), mode=mode)
    with pytest.raises(ValueError, match="approval in site wandb_base_urls"):
        receiver.initialize(context)
    login.assert_not_called()
    queue.assert_not_called()
    process.assert_not_called()


def test_operator_environment_supplies_default_and_cannot_be_replaced_by_job(context, monkeypatch):
    monkeypatch.setenv("WANDB_BASE_URL", "https://trusted.example/")
    config = subject.WandBReceiver(args())._get_wandb_args(context)
    assert config["settings"]["base_url"] == "https://trusted.example"
    with pytest.raises(ValueError, match="approval"):
        subject.WandBReceiver(args(settings={"base_url": "https://other.example"}))._get_wandb_args(context)


@pytest.mark.parametrize("default", [False, True])
def test_operator_approval_accepts_exact_backend_and_sdk_settings_objects(context, default):
    approve(context, ["https://tracking.example/"], default=default)
    settings = wandb.Settings(base_url="https://tracking.example")
    receiver = subject.WandBReceiver(args(settings=settings))
    result = receiver._get_wandb_args(context)
    assert result["settings"].base_url == "https://tracking.example"
    assert result["settings"] is not settings


@pytest.mark.parametrize(
    "url", ["https://tracking.example.evil", "http://tracking.example", "https://tracking.example/other"]
)
def test_approval_has_no_prefix_scheme_or_path_wildcards(context, url):
    approve(context, ["https://tracking.example"])
    with pytest.raises(ValueError, match="approval"):
        subject.WandBReceiver(args(settings={"base_url": url}))._get_wandb_args(context)


@pytest.mark.parametrize(
    "url",
    [
        "https://u:p@tracking.example",
        "file:///tmp/store",
        "https://tracking.example?q=1",
        "https://tracking.example/#x",
        "https://tracking.example\n",
        123,
    ],
)
def test_invalid_urls_fail_closed(context, url):
    with pytest.raises(ValueError):
        subject.WandBReceiver(args(settings={"base_url": url}))._get_wandb_args(context)


@pytest.mark.parametrize("value", ["https://tracking.example", [None], [False], [""], ["file:///tmp/store"], {}])
def test_malformed_operator_approval_fails_closed(context, value):
    approve(context, value)
    with pytest.raises(ValueError):
        subject.WandBReceiver(args())._get_wandb_args(context)


def test_job_resources_cannot_grant_backend_approval(context, tmp_path, monkeypatch):
    job = tmp_path / "job-1" / "app_server" / "config"
    job.mkdir(parents=True)
    (job / "resources.json").write_text(json.dumps({"wandb_base_urls": ["https://job.example"]}))
    (tmp_path / "local" / "resources.json").write_text("{}")
    (tmp_path / "local" / "resources.json.default").write_text(json.dumps({"wandb_base_urls": ["https://job.example"]}))
    monkeypatch.chdir(job)
    with pytest.raises(ValueError, match="approval"):
        subject.WandBReceiver(args(settings={"base_url": "https://job.example"}))._get_wandb_args(context)


@pytest.mark.parametrize(
    "setting,value",
    [
        ("http_proxy", "http://proxy.example"),
        ("https_proxy", "http://proxy.example"),
        ("x_proxies", {"http": "http://proxy.example"}),
        ("_proxies", {"https": "http://proxy.example"}),
        ("insecure_disable_ssl", True),
        ("insecure_disable_ssl", "false"),
    ],
)
def test_job_cannot_bypass_backend_policy_through_transport_overrides(context, setting, value):
    with pytest.raises(ValueError, match="proxies or disable TLS"):
        subject.WandBReceiver(args(settings={setting: value}))._get_wandb_args(context)


def test_approved_online_login_and_worker_init_use_same_destination(context, monkeypatch):
    approve(context, ["https://approved.example"])
    login = MagicMock()
    monkeypatch.setattr(subject, "_verify_backend", login)
    queues, processes = capture_workers(monkeypatch)
    original = args(settings={"base_url": "https://approved.example/"}, config={"learning_rate": 0.1})
    snapshot = deepcopy(original)
    receiver = subject.WandBReceiver(original, mode="online")
    receiver.initialize(context)
    login.assert_called_once_with("https://approved.example")
    assert len(queues) == len(processes) == 2
    first, second = [q.put.call_args.args[0].task_data for q in queues]
    assert first["settings"]["base_url"] == second["settings"]["base_url"] == "https://approved.example"
    assert first["name"] == "site-1-job-1-test-run"
    assert second["name"] == "site-2-job-1-test-run"
    assert first["config"]["client"] == "site-1"
    assert second["config"]["client"] == "site-2"
    assert original == snapshot
    for process in processes:
        process.start.assert_called_once()
    original["settings"]["base_url"] = "https://changed.example"
    assert first["settings"]["base_url"] == "https://approved.example"


def test_offline_mode_preserves_no_login_behavior(context, monkeypatch):
    login = MagicMock()
    monkeypatch.setattr(subject, "_verify_backend", login)
    queues, _ = capture_workers(monkeypatch)
    subject.WandBReceiver(args(), mode="offline").initialize(context)
    login.assert_not_called()
    assert queues[0].put.call_args.args[0].task_data["mode"] == "offline"


def test_worker_targets_can_be_pickled(context, monkeypatch):
    process = MagicMock()
    monkeypatch.setattr(subject, "Queue", MagicMock())
    monkeypatch.setattr(subject, "Process", process)

    subject.WandBReceiver(args()).initialize(context)

    assert process.call_count == 2
    for process_call in process.call_args_list:
        pickle.dumps(process_call.kwargs["target"])


def test_worker_is_not_started_if_enqueueing_init_fails(context, monkeypatch):
    queue = MagicMock()
    queue.put.side_effect = RuntimeError("can't start new thread")
    process = MagicMock()
    monkeypatch.setattr(subject, "Queue", MagicMock(return_value=queue))
    monkeypatch.setattr(subject, "Process", process)

    with pytest.raises(RuntimeError, match="can't start new thread"):
        subject.WandBReceiver(args()).initialize(context)

    process.assert_not_called()
    queue.close.assert_called_once()


def test_worker_flushes_metrics_on_step_change_and_stop(monkeypatch, caplog):
    queue = MagicMock()
    queue.get.side_effect = [
        subject.WandBTask("site-1", "init", {}, 0),
        # A burst of updates for the same step should produce one record with the latest value.
        *(subject.WandBTask("site-1", "log", {"loss": i}, 0) for i in range(500)),
        subject.WandBTask("site-1", "log", {"loss": 0.25}, 0),
        subject.WandBTask("site-1", "log", {"accuracy": 0.75}, None),
        subject.WandBTask("site-1", "log", {"loss": 0.125}, 1),
        subject.WandBTask("site-1", "stop", {}, 0),
    ]
    run = MagicMock()
    log = MagicMock()
    monkeypatch.setattr(wandb, "init", MagicMock(return_value=run))
    monkeypatch.setattr(wandb, "log", log)

    with caplog.at_level("INFO", logger=subject.logger.name):
        subject._process_queue_tasks(queue, "[site=site-1]")

    assert "[site=site-1] processed 500 tasks" in caplog.text

    assert log.call_args_list == [call({"loss": 0.25, "accuracy": 0.75}, 0), call({"loss": 0.125}, 1)]
    run.finish.assert_called_once_with()


def test_settings_object_without_explicit_backend_inherits_site_default(context, monkeypatch):
    monkeypatch.setenv("WANDB_BASE_URL", "https://trusted.example")
    settings = wandb.Settings(init_timeout=3)
    result = subject.WandBReceiver(args(settings=settings))._get_wandb_args(context)
    assert result["settings"].base_url == "https://trusted.example"
    assert "base_url" in result["settings"].model_fields_set
    assert result["settings"].init_timeout == 3


@pytest.mark.parametrize("invalid_source", ["job-settings", "site-resources", "name", "project", "job_type"])
def test_invalid_configuration_is_rejected_before_credentials_or_workers(context, monkeypatch, invalid_source):
    monkeypatch.setenv("WANDB_API_KEY", "a" * 40)
    login = MagicMock()
    monkeypatch.setattr(subject, "_verify_backend", login)
    queues, processes = capture_workers(monkeypatch)
    config = args()
    if invalid_source in ("name", "project", "job_type"):
        del config[invalid_source]
        expected_error = f"wandb_args must include '{invalid_source}'"
    elif invalid_source == "job-settings":
        config["settings"] = "https://unapproved.example"
        expected_error = "wandb_args.settings must be a dict or wandb.Settings"
    else:
        resources = Path(context.get_workspace().get_site_config_dir()) / "resources.json"
        resources.write_text(json.dumps([{"wandb_base_urls": ["https://unapproved.example"]}]))
        expected_error = "site resources must be a JSON object"
    receiver = subject.WandBReceiver(config, mode="online")
    with pytest.raises(ValueError, match=expected_error):
        receiver.initialize(context)
    login.assert_not_called()
    assert queues == processes == []


def test_local_metrics_start_one_coordinator_run_in_the_same_group(context, monkeypatch):
    queues, processes = capture_workers(monkeypatch)
    context.get_job_id.return_value = "simulate_job"
    context.get_identity_name.return_value = "coordinator"
    receiver = subject.WandBReceiver(args(), track_server=True)
    receiver.handle_event(EventType.START_RUN, context)
    assert len(queues) == 2

    # The first server metric might arrive well after the clients were initialized.
    subject.time.time = lambda: 456
    props = {FLContextKey.EVENT_SCOPE: EventScope.LOCAL}
    context.get_prop.side_effect = props.get
    for step, value in enumerate((3.0, 4.0)):
        data = AnalyticsData("mean", value, AnalyticsDataType.SCALAR, global_step=step)
        props[FLContextKey.EVENT_DATA] = data.to_dxo().to_shareable()
        receiver.handle_event(ANALYTIC_EVENT_TYPE, context)
    receiver.handle_event(EventType.END_RUN, context)

    assert len(queues) == len(processes) == 3
    for queue, process in zip(queues, processes):
        queue.close.assert_called_once_with()
        process.terminate.assert_not_called()
    tasks = [c.args[0] for c in queues[2].put.call_args_list]
    assert [t.task_type for t in tasks] == ["init", "log", "log", "stop"]
    config = tasks[0].task_data
    assert config["name"] == "coordinator-123-test-run"
    assert config["group"] == queues[0].put.call_args_list[0].args[0].task_data["group"]
    assert config["config"]["client"] == "coordinator"
    assert config["mode"] == "offline"

    # Exercise the spawn serialization boundary and final flush without a process or SDK run.
    worker = processes[2].target
    pickle.dumps(worker)
    sdk = MagicMock()
    monkeypatch.setattr(subject, "wandb", sdk)
    queues[2].get.side_effect = tasks
    _, log_prefix, log_writer = processes[2].worker_args
    assert log_prefix == "[run=123, site=coordinator]"
    worker(*processes[2].worker_args)
    messages = [c.args[0].getMessage() for c in log_writer.send.call_args_list]
    assert any(log_prefix in message and "init" in message for message in messages)
    assert any(log_prefix in message and "stop" in message for message in messages)
    assert sdk.log.call_args_list == [call({"mean": 3.0}, 0), call({"mean": 4.0}, 1)]
    sdk.init.return_value.finish.assert_called_once_with()


@pytest.mark.parametrize("project_name", ["server", "site-1"])
def test_federated_metrics_cannot_start_or_write_a_coordinator_run(context, monkeypatch, project_name):
    queues, _ = capture_workers(monkeypatch)
    context.get_identity_name.return_value = project_name
    receiver = subject.WandBReceiver(args(), track_server=True)
    receiver.handle_event(EventType.START_RUN, context)
    data = AnalyticsData("loss", 1, AnalyticsDataType.SCALAR, global_step=0).to_dxo().to_shareable()
    props = {FLContextKey.EVENT_SCOPE: EventScope.FEDERATION, FLContextKey.EVENT_DATA: data}
    context.get_prop.side_effect = props.get
    for origin in ("server", "unknown", "site-1"):
        data.set_peer_props({ReservedKey.IDENTITY_NAME: origin})
        receiver.handle_event(f"fed.{ANALYTIC_EVENT_TYPE}", context)
    assert len(queues) == 2
    assert queues[0].put.call_args.args[0] == subject.WandBTask("site-1", "log", {"loss": 1}, 0)

    props[FLContextKey.EVENT_SCOPE] = EventScope.LOCAL
    receiver.handle_event(ANALYTIC_EVENT_TYPE, context)
    assert len(queues) == 3
    props[FLContextKey.EVENT_SCOPE] = EventScope.FEDERATION
    data.set_peer_props({ReservedKey.IDENTITY_NAME: "server"})
    receiver.handle_event(f"fed.{ANALYTIC_EVENT_TYPE}", context)
    assert queues[2].put.call_count == 2  # init and one local metric


def test_parameters_start_a_coordinator_run_and_reach_the_same_queue_as_metrics(context, monkeypatch):
    queues, _ = capture_workers(monkeypatch)
    context.get_identity_name.return_value = "server"
    context.get_prop.side_effect = {FLContextKey.EVENT_SCOPE: EventScope.LOCAL}.get
    receiver = subject.WandBReceiver(args(), track_server=True)
    receiver.initialize(context)
    metric = AnalyticsData("mean", 2.0, AnalyticsDataType.SCALAR, global_step=1).to_dxo().to_shareable()
    param = AnalyticsData("config", "other writer", AnalyticsDataType.PARAMETER).to_dxo().to_shareable()
    params = AnalyticsData("configs", {"key": "value"}, AnalyticsDataType.PARAMETERS).to_dxo().to_shareable()

    note = AnalyticsData("text", "unsupported", AnalyticsDataType.TEXT).to_dxo().to_shareable()
    receiver.save(context, note, "server")
    assert len(queues) == 2
    receiver.save(context, param, "server")
    assert len(queues) == 3
    receiver.save(context, metric, "server")
    receiver.save(context, params, "server")
    assert [c.args[0] for c in queues[2].put.call_args_list[1:]] == [
        subject.WandBTask("server", "log", {"config": "other writer"}, None),
        subject.WandBTask("server", "log", {"mean": 2.0}, 1),
        subject.WandBTask("server", "log", {"key": "value"}, None),
    ]
    receiver.save(context, param, "site-1")
    assert queues[0].put.call_args.args[0].task_data == {"config": "other writer"}
    receiver.save(context, params, "site-1")
    assert queues[0].put.call_args.args[0].task_data == {"key": "value"}
    receiver.finalize(context)


def test_client_metric_groups_keep_their_step_and_skip_text(context, monkeypatch):
    queues, _ = capture_workers(monkeypatch)
    receiver = subject.WandBReceiver(args())
    receiver.initialize(context)
    values = {"loss": 0.5, "accuracy": 0.8}
    group = AnalyticsData("train", values, AnalyticsDataType.SCALARS, global_step=3)
    note = AnalyticsData("note", "local", AnalyticsDataType.TEXT)
    for record in (group, note):
        receiver.save(context, record.to_dxo().to_shareable(), "site-1")
    receiver.finalize(context)
    tasks = [c.args[0] for c in queues[0].put.call_args_list]
    assert [t.task_type for t in tasks] == ["init", "log", "stop"]
    assert tasks[1] == subject.WandBTask("site-1", "log", values, 3)


@pytest.mark.parametrize("origin", ["site-1", "server"])
def test_worker_exit_disables_only_its_own_queue(context, monkeypatch, origin):
    queues, processes = capture_workers(monkeypatch)
    context.get_identity_name.return_value = "server"
    context.get_prop.side_effect = {FLContextKey.EVENT_SCOPE: EventScope.LOCAL}.get
    receiver = subject.WandBReceiver(args(), track_server=True)
    receiver.log_error = MagicMock()
    receiver.initialize(context)
    metric = AnalyticsData("loss", 1, AnalyticsDataType.SCALAR, global_step=0).to_dxo().to_shareable()
    receiver.save(context, metric, origin)
    failed = receiver.get_task_queue(origin)
    receiver.processes[origin].exitcode = 1
    receiver.save(context, metric, origin)
    receiver.save(context, metric, origin)
    assert receiver.get_task_queue(origin) is None
    assert len(processes) == (3 if origin == "server" else 2)
    assert failed.put.call_count == 2
    failed.close.assert_called_once_with()
    receiver.save(context, metric, "site-2")
    assert queues[1].put.call_args.args[0].task_type == "log"
    receiver.finalize(context)
    assert queues[1].put.call_args.args[0].task_type == "stop"
    receiver.log_error.assert_called_once()
    assert origin in receiver.log_error.call_args.args[1]
    assert failed.put.call_count == 2


def test_finalized_receiver_cannot_start_a_late_coordinator_worker(context, monkeypatch):
    queues, _ = capture_workers(monkeypatch)
    context.get_identity_name.return_value = "server"
    context.get_prop.side_effect = {FLContextKey.EVENT_SCOPE: EventScope.LOCAL}.get
    receiver = subject.WandBReceiver(args(), track_server=True)
    receiver.initialize(context)
    receiver.finalize(context)
    metric = AnalyticsData("loss", 1, AnalyticsDataType.SCALAR, global_step=0).to_dxo().to_shareable()
    receiver.save(context, metric, "server")
    assert len(queues) == 2
    assert not receiver.queues


def test_full_queue_drops_without_blocking_and_recovers(context, monkeypatch):
    queues, _ = capture_workers(monkeypatch)
    receiver = subject.WandBReceiver(args())
    receiver.log_warning = MagicMock()
    receiver.initialize(context)
    assert queues[0].maxsize > 0
    queues[0].put.side_effect = [Full, Full, None, None]
    for step in range(3):
        metric = AnalyticsData("loss", step, AnalyticsDataType.SCALAR, global_step=step).to_dxo().to_shareable()
        receiver.save(context, metric, "site-1")
    for attempt in queues[0].put.call_args_list[1:]:
        assert attempt.kwargs["block"] is False
    assert queues[0].put.call_args.args[0].step == 2
    receiver.log_warning.assert_called_once()
    receiver.finalize(context)
    assert queues[0].put.call_args.kwargs["timeout"] == receiver.process_timeout


def test_existing_server_receivers_do_not_publish_local_metrics(context, monkeypatch):
    queues, _ = capture_workers(monkeypatch)
    context.get_identity_name.return_value = "server"
    receiver = subject.WandBReceiver(args())
    receiver.handle_event(EventType.START_RUN, context)
    data = AnalyticsData("loss", 1, AnalyticsDataType.SCALAR, global_step=0).to_dxo().to_shareable()
    context.get_prop.side_effect = {FLContextKey.EVENT_SCOPE: EventScope.LOCAL, FLContextKey.EVENT_DATA: data}.get
    receiver.handle_event(ANALYTIC_EVENT_TYPE, context)
    assert len(queues) == 2
    assert all(q.put.call_count == 1 for q in queues)


def test_failed_worker_start_stops_other_runs(context, monkeypatch):
    queues, processes = capture_workers(monkeypatch)
    make_process = subject.Process

    def fail_second_start(**kwargs):
        process = make_process(**kwargs)
        if len(processes) == 2:
            process.start.side_effect = OSError("cannot start")
        return process

    monkeypatch.setattr(subject, "Process", fail_second_start)
    receiver = subject.WandBReceiver(args())
    with pytest.raises(OSError, match="cannot start"):
        receiver.initialize(context)
    assert queues[0].put.call_args.args[0].task_type == "stop"
    processes[0].join.assert_called_once_with(receiver.process_timeout)
    for queue in queues:
        queue.close.assert_called_once_with()


def test_lazy_worker_init_failure_preserves_client_workers(context, monkeypatch):
    queues, processes = capture_workers(monkeypatch)
    context.get_identity_name.return_value = "server"
    receiver = subject.WandBReceiver(args(), track_server=True)
    receiver.initialize(context)
    context.get_prop.side_effect = {FLContextKey.EVENT_SCOPE: EventScope.LOCAL}.get
    data = AnalyticsData("loss", 1, AnalyticsDataType.SCALAR, global_step=0).to_dxo().to_shareable()
    broken_queue = MagicMock()
    broken_queue.put.side_effect = RuntimeError("can't start new thread")
    monkeypatch.setattr(subject, "Queue", MagicMock(return_value=broken_queue))
    with pytest.raises(RuntimeError, match="can't start new thread"):
        receiver.save(context, data, "server")
    broken_queue.close.assert_called_once_with()
    assert len(processes) == 2
    assert set(receiver.processes) == {"site-1", "site-2"}
    receiver.finalize(context)
    for queue in queues:
        assert queue.put.call_args.args[0].task_type == "stop"
        queue.close.assert_called_once_with()


@pytest.mark.parametrize("join_error", [False, True])
def test_worker_failure_at_shutdown_does_not_skip_healthy_site(context, monkeypatch, join_error, caplog):
    queues, processes = capture_workers(monkeypatch)
    receiver = subject.WandBReceiver(args())
    receiver.initialize(context)
    processes[0].exitcode = 1
    if join_error:
        processes[0].join.side_effect = OSError("cannot join")

    receiver.finalize(context)

    expected = "Cannot join W&B worker for site-1" if join_error else "W&B worker for site-1 exited with code 1"
    assert expected in caplog.text
    assert queues[0].put.call_count == 1  # Only init, no stop for an exited worker.
    queues[0].cancel_join_thread.assert_called_once_with()
    assert queues[1].put.call_args.args[0].task_type == "stop"
    processes[1].join.assert_called_once_with(receiver.process_timeout)
    for queue in queues:
        queue.close.assert_called_once_with()


@pytest.mark.parametrize("needs_kill", [False, True])
def test_failure_sending_stop_still_reaps_all_workers_and_joins_log_forwarders(context, monkeypatch, needs_kill):
    queues, processes = capture_workers(monkeypatch)
    forwarders = [MagicMock(), MagicMock()]
    monkeypatch.setattr(subject, "Thread", MagicMock(side_effect=forwarders))
    receiver = subject.WandBReceiver(args())
    receiver.initialize(context)
    queues[0].put.side_effect = OSError("broken pipe")
    queues[0].close.side_effect = OSError("cannot close")
    processes[0].is_alive.side_effect = [True, needs_kill]
    processes[0].join.side_effect = None
    if needs_kill:
        processes[0].kill.side_effect = lambda: setattr(processes[0], "exitcode", -9)
    else:
        processes[0].terminate.side_effect = lambda: setattr(processes[0], "exitcode", -15)
    receiver.finalize(context)
    receiver.finalize(context)
    assert queues[1].put.call_args.args[0].task_type == "stop"
    processes[0].terminate.assert_called_once_with()
    assert processes[0].kill.called is needs_kill
    assert processes[0].join.call_args_list == [call(receiver.process_timeout)] * (3 if needs_kill else 2)
    processes[1].terminate.assert_not_called()
    processes[1].join.assert_called_once_with(receiver.process_timeout)
    queues[0].cancel_join_thread.assert_called_once_with()
    for queue, forwarder in zip(queues, forwarders):
        queue.close.assert_called_once_with()
        forwarder.join.assert_called_once_with(receiver.process_timeout)


def test_lazy_worker_forwarder_failure_rolls_back_launched_worker(context, monkeypatch):
    queues, processes = capture_workers(monkeypatch)
    context.get_identity_name.return_value = "server"
    receiver = subject.WandBReceiver(args(), track_server=True)
    receiver.initialize(context)
    context.get_prop.side_effect = {FLContextKey.EVENT_SCOPE: EventScope.LOCAL}.get
    data = AnalyticsData("loss", 1, AnalyticsDataType.SCALAR, global_step=0).to_dxo().to_shareable()
    subject.Thread.return_value.start.side_effect = RuntimeError("can't start log thread")
    with pytest.raises(RuntimeError, match="can't start log thread"):
        receiver.save(context, data, "server")
    assert set(receiver.processes) == {"site-1", "site-2"}
    assert receiver.get_task_queue("server") is None
    processes[2].terminate.assert_called_once_with()
    processes[2].join.assert_called_once_with(receiver.process_timeout)
    queues[2].close.assert_called_once_with()
    receiver.finalize(context)
