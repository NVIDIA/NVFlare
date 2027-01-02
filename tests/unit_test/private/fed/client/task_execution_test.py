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


import errno
import importlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, ReservedKey, TaskResultReceipt
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_launcher_spec import JobProcessEnv
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.apis.task_launcher_spec import TaskLauncherSpec
from nvflare.job_config.task_execution import STATISTICS_EXECUTOR_PATH, prepare_task_execution, validate_task_resources
from nvflare.private.fed.client import task_execution_policy as policy_module
from nvflare.private.fed.client.task_execution_policy import TaskExecutionPolicy
from nvflare.private.fed.client.task_worker_executor import TASK_ATTEMPT_IDENTITY, TaskWorkerExecutor
from nvflare.private.fed.task_worker.artifacts import FileTaskArtifactStore
from tests.local_task_launcher import local_policy
from tests.task_execution_test_utils import _config, _configure, _statistics_config
from tests.timing_utils import isolate_time


def test_unknown_launcher_pairing_is_rejected_instead_of_using_native_fallback():
    with pytest.raises(ValueError, match="unsupported client-job/task launcher pairing"):
        policy_module._prepare_cp_host_cj(SimpleNamespace(), SimpleNamespace(), {}, None)


@pytest.mark.parametrize(
    "settings,expected", [({}, 30.0), ({"poll_read_retry_timeout": 0}, 0), ({"poll_read_retry_timeout": 60.0}, 60.0)]
)
def test_site_poll_read_retry_policy_reaches_the_supervisor(tmp_path, monkeypatch, settings, expected):
    launcher = Mock(spec=TaskLauncherSpec, validate_site_config=Mock())
    monkeypatch.setattr(policy_module._SiteBuilder, "build_component", lambda *_: launcher)
    monkeypatch.setattr(policy_module, "_supported_native_launcher", lambda _: True)
    path = tmp_path / "resources.json"
    path.write_text(json.dumps({"task_execution": {"launcher": {"path": "site.Launcher"}, **settings}}))
    policy = TaskExecutionPolicy.from_workspace(SimpleNamespace(get_resources_file_path=lambda: str(path)))
    adapter = TaskWorkerExecutor({}, (), policy)
    assert policy.poll_read_retry_timeout == expected
    assert adapter.options.poll_read_retry_timeout == expected


@pytest.mark.parametrize("value", [None, True, False, -1, float("inf"), float("nan"), "30"])
def test_site_poll_read_retry_policy_rejects_invalid_limits(value):
    with pytest.raises(ValueError, match="poll_read_retry_timeout"):
        TaskExecutionPolicy.from_config({"poll_read_retry_timeout": value})


def test_alias_timeout_and_specs_are_inert_snapshots():
    config = _config(result_wait_timeout=12)
    spec = config["executors"][0]["executor"]
    spec["name"] = "ClientAPIExecutor"
    del spec["path"]
    plan = prepare_task_execution(config)
    assert plan.executors[0].result_wait_timeout == 12
    spec["args"]["result_wait_timeout"] = 99
    assert plan.executors[0].result_wait_timeout == 12


@pytest.mark.parametrize("field", ["enable_task_input_disk_offload", "enable_task_result_disk_offload"])
@pytest.mark.parametrize("enabled", [None, False, True])
def test_tensor_disk_opt_in_reaches_the_managed_executor(tmp_path, field, enabled):
    config = _config(params_exchange_format="pytorch", server_expected_format="pytorch")
    if enabled is not None:
        config[field] = enabled
    plan = prepare_task_execution(config)
    assert getattr(plan, field) is (enabled is True)
    configurator = _configure(tmp_path, config)
    assert getattr(configurator.executors[0].executor, field) is (enabled is True)


@pytest.mark.parametrize("field", ["enable_task_input_disk_offload", "enable_task_result_disk_offload"])
@pytest.mark.parametrize("enabled", [None, 0, 1, "true", [], {}])
def test_tensor_disk_opt_in_rejects_non_boolean_values(field, enabled):
    config = _config()
    config[field] = enabled
    with pytest.raises(ValueError, match=f"{field} must be bool"):
        prepare_task_execution(config)
    with pytest.raises(TypeError, match=f"{field} must be bool"):
        TaskWorkerExecutor({}, (), local_policy(), **{field: enabled})


@pytest.mark.parametrize("field", ["enable_task_input_disk_offload", "enable_task_result_disk_offload"])
def test_tensor_disk_opt_in_requires_task_lifetime(field):
    with pytest.raises(ValueError, match=f"{field} requires execution_lifetime='task'"):
        prepare_task_execution({"execution_lifetime": "job", field: True})


@pytest.mark.parametrize(
    "trainer_format,wire_format,transfer,expected",
    [
        ("pytorch", "numpy", "FULL", "requires native PyTorch exchange"),
        ("numpy", "pytorch", "FULL", "requires native PyTorch exchange"),
        ("pytorch", "pytorch", "DIFF", "requires params_transfer_type='FULL'"),
    ],
)
def test_lazy_task_input_rejects_tensor_conversion_and_automatic_diff(trainer_format, wire_format, transfer, expected):
    config = _config(
        params_exchange_format=trainer_format, server_expected_format=wire_format, params_transfer_type=transfer
    )
    assert not prepare_task_execution(config).enable_task_input_disk_offload
    config["enable_task_input_disk_offload"] = True
    with pytest.raises(ValueError, match=expected):
        prepare_task_execution(config)


def test_lazy_task_input_rejects_non_client_api_executor():
    config = _statistics_config()
    assert not prepare_task_execution(config).enable_task_input_disk_offload
    config["enable_task_input_disk_offload"] = True
    with pytest.raises(ValueError, match="requires a ClientAPIExecutor"):
        prepare_task_execution(config)


def test_lazy_task_input_rejects_external_client_api_executor():
    config = _config(
        execution_mode="external_process",
        launch_once=False,
        params_exchange_format="pytorch",
        server_expected_format="pytorch",
    )
    assert not prepare_task_execution(config).enable_task_input_disk_offload
    config["enable_task_input_disk_offload"] = True
    with pytest.raises(ValueError, match="enable_task_input_disk_offload requires an in_process Client API executor"):
        prepare_task_execution(config)


@pytest.mark.parametrize(
    "mode, message", [("external_process", "launch_once=False"), ("attach", "attach uses job lifetime")]
)
def test_task_script_rejects_live_external_modes(mode, message):
    with pytest.raises(ValueError, match=message):
        prepare_task_execution(_config(execution_mode=mode))


def test_task_torchrun_keeps_script_arguments_and_owns_rendezvous():
    from nvflare.private.fed.app.client import task_trainer_process
    from nvflare.private.fed.client.client_api_task_runner import _task_trainer_command

    command = [
        "/site/venv/bin/python3.12",
        "-u",
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        "2",
        "custom/client.py",
        "--nnodes",
        "literal arg",
    ]
    assert _task_trainer_command(command, "/job/app") == [
        *command[:4],
        "--standalone",
        "--local-addr=127.0.0.1",
        "--nnodes=1",
        "--max-restarts=0",
        "--start-method=spawn",
        "--run-path",
        "--nproc-per-node=2",
        task_trainer_process.__file__,
        "/job/app/custom/client.py",
        "--nnodes",
        "literal arg",
    ]


@pytest.mark.parametrize(
    "option",
    [
        "--nnodes=2",
        "--max-restarts=1",
        "--no-python",
        "--rdzv-endpoint=localhost:1234",
        "--master_port=7777",
        "--local-addr=127.0.0.1",
        "--tee=3",
    ],
)
def test_task_torchrun_rejects_launch_options_that_break_group_ownership(option):
    from nvflare.private.fed.client.client_api_task_runner import _task_trainer_command

    with pytest.raises(ValueError, match="unsupported torchrun command") as error:
        _task_trainer_command(["torchrun", option, "custom/client.py"], "/job/app")
    for accepted in ("--standalone", "--nnodes", "--nproc-per-node", "--max-restarts", "--run-path"):
        assert accepted in str(error.value)
    assert "task worker selects the rendezvous address and port" in str(error.value)
    assert option not in str(error.value)


@pytest.mark.parametrize("field", ["task_execution", "task_launcher", "task_state"])
def test_jobs_cannot_select_site_policy_or_state(field):
    config = _config()
    config[field] = {}
    with pytest.raises(ValueError):
        prepare_task_execution(config)


def test_application_components_and_filter_dependencies_stay_resident():
    config = _config(task_script_args=["--model", "train"])
    config["components"] = [
        {"id": "train", "path": "unused.Model", "args": {"loader_id": "loader"}},
        {"id": "loader", "path": "unused.Loader"},
        {"id": "filter_helper", "path": "unused.Helper"},
    ]
    config["task_data_filters"] = [
        {"tasks": ["train"], "filters": [{"path": "unused.Filter", "args": {"helper_id": "filter_helper"}}]}
    ]
    plan = prepare_task_execution(config)
    assert plan.executors[0].components == ()
    assert [c["id"] for c in config["components"]] == ["train", "loader", "filter_helper"]
    assert plan.executors[0].executor["args"]["task_script_args"] == ["--model", "train"]


@pytest.mark.parametrize("field", ["component_dependencies", "execution_scope"])
def test_task_profile_rejects_compute_placement_flags(field):
    config = _config()
    config["executors"][0]["executor"][field] = ["receiver"] if field == "component_dependencies" else "job"
    config["components"] = [{"id": "receiver", "path": "unused.Receiver"}]
    with pytest.raises(ValueError, match=field + ".*not supported"):
        prepare_task_execution(config)


def test_collab_rpc_service_requires_job_lifetime():
    config = _config()
    config["executors"][0]["executor"] = {"path": "nvflare.collab.runtime.executor.CollabExecutor"}
    with pytest.raises(ValueError, match="not supported.*use job lifetime"):
        prepare_task_execution(config)


@pytest.mark.parametrize(
    "path",
    [
        "nvflare.app_common.ccwf.client_ctl.ClientControllerExecutor",
        "nvflare.app_opt.flower.executors.flower_executor.FlowerExecutor",
        "nvflare.app_opt.xgboost.tree_based.executor.XGBTreeExecutor",
        "nvflare.app_common.psi.dh_psi.dh_psi_executor.DhPSIExecutor",
        "custom.UnqualifiedExecutor",
    ],
)
def test_initial_task_profile_rejects_unqualified_executors_without_importing(path):
    config = _config()
    config["executors"][0]["executor"] = {"path": path}
    with pytest.raises(ValueError, match="not supported.*use job lifetime"):
        prepare_task_execution(config)


def test_task_config_requires_format_that_older_clients_reject():
    config = _config()
    config["format_version"] = 2
    with pytest.raises(ValueError, match="older clients reject"):
        prepare_task_execution(config)


@pytest.mark.parametrize("lifetime", ["job", "task"])
def test_jobs_cannot_select_the_internal_adapter(lifetime):
    config = _config()
    config["execution_lifetime"] = lifetime
    config["executors"][0]["executor"] = {"path": "nvflare.private.fed.client.task_worker_executor.TaskWorkerExecutor"}
    with pytest.raises(ValueError, match="framework-managed"):
        prepare_task_execution(config)


def test_gpu_count_validation_only_considers_receiving_site():
    meta = {"resource_spec": {"site-2": {"num_of_gpus": -1}}}
    validate_task_resources(meta, "site-1")
    with pytest.raises(ValueError, match="num_of_gpus"):
        validate_task_resources(meta, "site-2")
    meta = {"launcher_spec": {"default": {"process": {"num_of_gpus": -1}}, "site-1": {"process": {"num_of_gpus": 0}}}}
    validate_task_resources(meta, "site-1")
    with pytest.raises(ValueError, match="GPUs"):
        validate_task_resources(meta, "site-2")


@pytest.mark.parametrize(
    "name",
    [
        *JobProcessEnv.ALL,
        "CUDA_VISIBLE_DEVICES",
        "NVFLARE_CLIENT_API_CONFIG",
        "NVFLARE_CLIENT_API_BOOTSTRAP",
        "CLIENT_API_TYPE",
    ],
)
def test_site_policy_rejects_retired_environment_forwarding(name):
    with pytest.raises(ValueError, match="environment_variables is not supported"):
        TaskExecutionPolicy.from_config({"environment_variables": [name]})


@pytest.mark.parametrize("value", [[], ["APP_DATA"], None, "APP_DATA"])
def test_site_policy_rejects_environment_forwarding_key_even_when_empty(value):
    with pytest.raises(ValueError, match="environment_variables is not supported"):
        TaskExecutionPolicy.from_config({"environment_variables": value})


@pytest.mark.parametrize("name", sorted(policy_module.FORBIDDEN_ENVIRONMENT_NAMES))
def test_test_policy_cannot_forward_forbidden_environment_names(monkeypatch, name):
    monkeypatch.setenv(name, "must-not-forward")
    environment = local_policy(environment_variables=(name,)).worker_environment()
    assert environment.get(name) != "must-not-forward"


@pytest.mark.parametrize("config", [{}, {"task_execution": {}}])
def test_missing_site_launcher_fails_closed(tmp_path, config):
    path = tmp_path / "resources.json"
    path.write_text(json.dumps(config))
    for workspace_path in (str(path), None):
        with pytest.raises(ValueError, match="explicit site Kubernetes or Slurm"):
            TaskExecutionPolicy.from_workspace(SimpleNamespace(get_resources_file_path=lambda: workspace_path))


@pytest.mark.parametrize("field", ["path", "class_path", "name"])
@pytest.mark.parametrize("launcher", ["ProcessTaskLauncher", "DockerTaskLauncher"])
@pytest.mark.parametrize("prefix", ["", "nvflare.app_common.task_launcher.process_launcher."])
def test_local_backend_paths_and_aliases_rejected_before_import(monkeypatch, field, launcher, prefix):
    build = Mock(side_effect=AssertionError("must reject before component construction"))
    monkeypatch.setattr(policy_module._SiteBuilder, "build_component", build)
    with pytest.raises(ValueError, match="deferred"):
        TaskExecutionPolicy.from_config({"launcher": {field: prefix + launcher}})
    build.assert_not_called()


@pytest.mark.parametrize("mode", ["process", "docker"])
def test_local_backend_cannot_impersonate_an_admitted_launcher(monkeypatch, mode):
    class LocalLauncher(TaskLauncherSpec):
        launch_mode = mode

        def launch_task(self, request):
            raise AssertionError("no local task should launch")

    monkeypatch.setattr(policy_module._SiteBuilder, "build_component", lambda *_: LocalLauncher())
    with pytest.raises(ValueError, match="supported Kubernetes or Slurm"):
        TaskExecutionPolicy.from_config({"launcher": {"path": "custom.LocalLauncher"}})


def test_client_config_does_not_import_or_construct_task_executor(tmp_path, monkeypatch):
    from nvflare.app_common.executors.client_api_executor import ClientAPIExecutor

    monkeypatch.setattr(ClientAPIExecutor, "__init__", Mock(side_effect=AssertionError("must construct in worker")))
    config = _config(default_task_fetch_interval=-10)
    config["components"] = [
        {
            "id": "converter",
            "path": "nvflare.app_common.widgets.convert_to_fed_event.ConvertToFedEvent",
            "args": {"events_to_convert": ["analytix_log_stats"]},
        },
    ]
    configurator = _configure(tmp_path, config)
    assert isinstance(configurator.executors[0].executor, TaskWorkerExecutor)
    assert set(configurator.components) == {"converter"}
    assert configurator.executors[0].executor.component_specs == ()
    assert configurator.runner_config.default_task_fetch_interval == 0.5


@pytest.mark.parametrize(
    "nested",
    [
        {"helper": {"path": "never_imported.Forbidden"}},
        {"helpers": [{"path": "never_imported.Forbidden"}]},
        {"path": "/data", "helper": {"path": "never_imported.Forbidden"}},
    ],
)
def test_task_profile_rejects_nested_compute_before_application_import(tmp_path, nested):
    config = _config(**nested)
    with pytest.raises(ValueError, match="nested components are not supported"):
        _configure(tmp_path, config)
    assert "never_imported" not in sys.modules


@pytest.mark.parametrize("worker_origin,cj_origin", [(100.0, 100.0), (100.0, 10000.0), (10000.0, 100.0)])
def test_result_deadline_pauses_only_during_framework_staging(tmp_path, monkeypatch, worker_origin, cj_origin):
    from nvflare.private.fed.client import client_api_task_runner as runner
    from nvflare.private.fed.task_worker.protocol import TaskAttemptIdentity

    identity = TaskAttemptIdentity("job", "site", "task", "train", "attempt")
    store = FileTaskArtifactStore(str(tmp_path / "artifacts"))
    store.create_attempt(identity)
    clock = [worker_origin]
    observed = {}
    from nvflare.client import task_api

    isolate_time(monkeypatch, runner)
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(task_api, "time", runner.time)
    runner._mark_progress(store, identity, "result_wait_started.json")
    clock[0] = cj_origin
    assert runner.result_wait_deadline(store, identity, 10, 30, observed_progress=observed) == cj_origin + 10
    clock[0] = worker_origin + 2
    runner._mark_progress(store, identity, "result_staging_started.json")
    clock[0] = cj_origin + 100
    assert runner.result_wait_deadline(store, identity, 10, 30, observed_progress=observed) is None
    clock[0] = worker_origin + 100
    runner._mark_progress(store, identity, "script_result_sent.json")
    clock[0] = cj_origin + 100
    assert runner.result_wait_deadline(store, identity, 10, 30, observed_progress=observed) == cj_origin + 108
    clock[0] = cj_origin + 109
    assert runner.result_wait_deadline(store, identity, 10, 30, observed_progress=observed) < clock[0]
    runner._mark_progress(store, identity, "script_finalized.json")
    assert runner.result_wait_deadline(store, identity, 10, 30, observed_progress=observed) is None


@pytest.mark.parametrize("worker_clock,cj_clock", [(100.0, 10000.0), (10000.0, 100.0)])
def test_result_finalization_uses_observer_clock_and_does_not_reset_on_poll(
    tmp_path, monkeypatch, worker_clock, cj_clock
):
    from nvflare.private.fed.client import client_api_task_runner as runner
    from nvflare.private.fed.task_worker.protocol import TaskAttemptIdentity

    identity = TaskAttemptIdentity("job", "site", "task", "train", "attempt")
    store = FileTaskArtifactStore(str(tmp_path / "artifacts"))
    store.create_attempt(identity)
    clock = [worker_clock]
    from nvflare.client import task_api

    isolate_time(monkeypatch, runner)
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(task_api, "time", runner.time)
    runner._mark_progress(store, identity, "script_result_sent.json")
    clock[0] = cj_clock
    observed = {}
    deadline = runner.result_wait_deadline(store, identity, None, 30, observed_progress=observed)
    assert deadline == cj_clock + 30
    clock[0] += 31
    assert runner.result_wait_deadline(store, identity, None, 30, observed_progress=observed) == deadline
    assert deadline < clock[0]


@pytest.mark.parametrize("marker", ["result_wait_started.json", "script_result_sent.json"])
def test_transient_progress_open_does_not_drop_or_restart_observed_deadline(tmp_path, monkeypatch, marker):
    from nvflare.private.fed.client import client_api_task_runner as runner
    from nvflare.private.fed.task_worker import protocol

    identity = protocol.TaskAttemptIdentity("job", "site", "task", "train", "attempt")
    store = FileTaskArtifactStore(str(tmp_path / "artifacts"))
    store.create_attempt(identity)
    now = [1000.0]
    clock = isolate_time(monkeypatch, runner, protocol)
    monkeypatch.setattr(clock, "monotonic", lambda: now[0])
    runner._mark_progress(store, identity, marker)
    observed = {}
    deadline = runner.result_wait_deadline(store, identity, 10, 30, observed_progress=observed)
    now[0] = deadline - 0.005
    real_open = os.open
    opens = []

    def transient_open(name, flags, **kwargs):
        if name == marker:
            opens.append(name)
            if len(opens) == 1:
                raise BlockingIOError(errno.EAGAIN, "try again", name)
        return real_open(name, flags, **kwargs)

    def sleep(seconds):
        assert len(opens) < 100
        now[0] += seconds

    monkeypatch.setattr(protocol.os, "open", transient_open)
    monkeypatch.setattr(clock, "sleep", sleep)
    assert runner.result_wait_deadline(store, identity, 10, 30, observed_progress=observed) == deadline
    assert now[0] > deadline
    assert len(opens) == 2


@pytest.mark.parametrize("scoped", [False, True])
def test_cj_replacement_scopes_native_receipts_to_launch_id(tmp_path, monkeypatch, scoped):
    from nvflare.app_opt.task_launcher.k8s_launcher import K8sTaskLauncher
    from nvflare.fuel.utils.config_service import ConfigService
    from nvflare.private.defs import RequestHeader

    launcher = K8sTaskLauncher("test", "worker:latest", "/workspace", "jobs", "worker")
    adapter = TaskWorkerExecutor({}, (), TaskExecutionPolicy(launcher=launcher))
    context = FLContext()
    for key, value in (
        (ReservedKey.RUN_NUM, "job"),
        (ReservedKey.IDENTITY_NAME, "site"),
        (FLContextKey.TASK_ID, "task"),
        (FLContextKey.TASK_NAME, "train"),
        (FLContextKey.TASK_ATTEMPT_ID, "attempt"),
    ):
        context.set_prop(key, value, private=True, sticky=False)
    store = FileTaskArtifactStore(str(tmp_path / "attempts"))
    identities = []
    for generation in range(2):
        monkeypatch.setattr(ConfigService, "_var_values", {})
        launch_vars = {RequestHeader.CJ_LAUNCH_ID: f"cj-{generation}"} if scoped else {}
        monkeypatch.setattr(ConfigService, "_var_dict", launch_vars)
        identities.append(adapter._identity("train", context))
    store.create_attempt(identities[0])
    if scoped:
        assert identities[0].attempt_id != identities[1].attempt_id
        store.create_attempt(identities[1])
    else:
        assert identities[0] == identities[1]
        assert identities[1].attempt_id == "attempt"
        with pytest.raises(FileExistsError):
            store.create_attempt(identities[1])
    assert all(identity.task_id == "task" for identity in identities)
    adapter.supervisor = Mock()
    context.set_prop(TASK_ATTEMPT_IDENTITY, identities[1], private=True, sticky=False)
    context.set_prop(FLContextKey.TASK_RESULT, Shareable(), private=True, sticky=False)
    context.set_prop(FLContextKey.TASK_RESULT_RECEIPT, TaskResultReceipt.RECEIVED, private=True, sticky=False)
    adapter._record_receipt(context)
    adapter.supervisor.record_receipt.assert_called_once_with(identities[1], TaskResultReceipt.RECEIVED)


@pytest.mark.parametrize("missing_result", [False, True])
def test_replacement_cj_resends_result_after_checkpoint_commit_without_retraining(
    tmp_path, monkeypatch, isolated_fobs, missing_result
):
    from pathlib import Path

    from nvflare.apis.task_launcher_spec import TaskExecutionPhase, TaskExecutionStatus
    from nvflare.apis.workspace import Workspace
    from nvflare.app_opt.task_launcher.k8s_launcher import K8sTaskLauncher
    from nvflare.fuel.utils.config_service import ConfigService
    from nvflare.private.defs import RequestHeader
    from nvflare.private.fed.client import task_worker_executor as executor_module
    from nvflare.private.fed.task_worker.artifacts import IncompleteTaskArtifactError
    from nvflare.private.fed.task_worker.protocol import read_bootstrap
    from nvflare.private.fed.utils.fed_utils import nvflare_fobs_initialize

    nvflare_fobs_initialize()
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    workspace = Workspace(str(tmp_path), site_name="site")
    Path(workspace.get_run_dir("job")).mkdir()
    context = FLContext()
    for key, value in (
        (ReservedKey.RUN_NUM, "job"),
        (ReservedKey.IDENTITY_NAME, "site"),
        (ReservedKey.ENGINE, SimpleNamespace(get_cell=lambda: None)),
        (FLContextKey.WORKSPACE_OBJECT, workspace),
        (FLContextKey.TASK_ID, "task"),
        (FLContextKey.TASK_NAME, "train"),
        (FLContextKey.TASK_ATTEMPT_ID, "attempt"),
    ):
        context.set_prop(key, value, private=True, sticky=False)
    launcher = K8sTaskLauncher("test", "worker:latest", "/workspace", "jobs", "worker")
    status = TaskExecutionStatus(TaskExecutionPhase.TERMINAL, exit_code=0, settled=True)

    def train(request):
        bootstrap = read_bootstrap(request.argv[4])
        store = FileTaskArtifactStore(bootstrap.artifact_root)
        paths = store.checkpoint_paths(bootstrap.identity)
        previous = int(Path(paths["input"]).read_text()) if paths["input"] else 0
        Path(paths["output"]).write_text(str(previous + 1))
        checkpoint = store.stage_checkpoint(bootstrap.identity)
        store.commit_result(
            bootstrap.identity, Shareable({"value": previous + 1}), diagnostics={"checkpoint": checkpoint.to_dict()}
        )
        return SimpleNamespace(
            execution_id="pod",
            request=request,
            poll=lambda: status,
            cancel=lambda: status,
            wait_for_settlement=lambda **_: status,
        )

    launcher.launch_task = Mock(side_effect=train)
    monkeypatch.setattr(
        executor_module.cell_session,
        "CellWorkerSession",
        lambda *args: SimpleNamespace(bootstrap_fields=lambda: None, close=lambda **kwargs: None),
    )

    class CJCrash(BaseException):
        pass

    original_commit = FileTaskArtifactStore.commit_checkpoint

    def commit_then_crash(*args, **kwargs):
        original_commit(*args, **kwargs)
        raise CJCrash()

    def replacement(generation):
        monkeypatch.setattr(ConfigService, "_var_values", {})
        monkeypatch.setattr(ConfigService, "_var_dict", {RequestHeader.CJ_LAUNCH_ID: f"cj-{generation}"})
        adapter = TaskWorkerExecutor({}, (), TaskExecutionPolicy(launcher=launcher))
        adapter._started = True
        return adapter

    first = replacement(1)
    monkeypatch.setattr(FileTaskArtifactStore, "commit_checkpoint", commit_then_crash)
    with pytest.raises(CJCrash):
        first.execute("train", Shareable(), context, Signal())
    checkpoint_file = next(tmp_path.rglob("*.checkpoint"))
    committed = checkpoint_file.read_bytes()
    monkeypatch.setattr(FileTaskArtifactStore, "commit_checkpoint", original_commit)
    if missing_result:
        next(tmp_path.rglob("result.fobs")).unlink()
        with pytest.raises(IncompleteTaskArtifactError):
            replacement(2).execute("train", Shareable(), context, Signal())
        assert launcher.launch_task.call_count == 1
        assert checkpoint_file.read_bytes() == committed
        return
    for generation in (2, 3):
        recovered = replacement(generation)
        result = recovered.execute("train", Shareable(), context, Signal())
        assert result["value"] == 1
        assert recovered.execute("train", Shareable(), context, Signal())["value"] == 1
        assert checkpoint_file.read_bytes() == committed
    assert launcher.launch_task.call_count == 1
    identity = context.get_prop(TASK_ATTEMPT_IDENTITY)
    context.set_prop(FLContextKey.TASK_RESULT, result, private=True, sticky=False)
    context.set_prop(FLContextKey.TASK_RESULT_RECEIPT, TaskResultReceipt.RECEIVED, private=True, sticky=False)
    recovered._record_receipt(context)
    assert not list(tmp_path.rglob("result.fobs"))
    context.set_prop(FLContextKey.TASK_ID, "next-task", private=True, sticky=False)
    context.set_prop(FLContextKey.TASK_ATTEMPT_ID, "next-attempt", private=True, sticky=False)
    assert recovered.execute("train", Shareable(), context, Signal())["value"] == 2
    assert context.get_prop(TASK_ATTEMPT_IDENTITY) != identity
    assert launcher.launch_task.call_count == 2


def test_receipts_ignore_other_identity_and_retain_filtered_failure():
    from nvflare.apis.fl_constant import ReturnCode
    from nvflare.apis.shareable import make_reply
    from nvflare.private.fed.task_worker.protocol import TaskAttemptIdentity

    adapter = TaskWorkerExecutor({"path": "unused.Executor"}, (), local_policy())
    adapter.supervisor = Mock()
    context = FLContext()
    identity = TaskAttemptIdentity("job", "site", "task", "train", "attempt")
    for key, value in (
        (ReservedKey.RUN_NUM, "job"),
        (ReservedKey.IDENTITY_NAME, "site"),
        (FLContextKey.TASK_ID, "task"),
        (FLContextKey.TASK_NAME, "evaluate"),
        (FLContextKey.TASK_ATTEMPT_ID, "attempt"),
        (TASK_ATTEMPT_IDENTITY, identity),
        (FLContextKey.TASK_RESULT, make_reply(ReturnCode.TASK_RESULT_FILTER_ERROR)),
        (FLContextKey.TASK_RESULT_RECEIPT, TaskResultReceipt.RECEIVED),
    ):
        context.set_prop(key, value, private=True, sticky=False)
    adapter._record_receipt(context)
    adapter.supervisor.record_receipt.assert_not_called()
    context.set_prop(FLContextKey.TASK_NAME, "train", private=True, sticky=False)
    adapter._record_receipt(context)
    adapter.supervisor.retain_attempt.assert_called_once_with(identity)
    adapter.supervisor.record_receipt.assert_called_once_with(identity, TaskResultReceipt.RECEIVED)


def test_task_runner_finalizes_api_even_if_script_cleanup_fails():
    from nvflare.app_common.executors.client_api_executor import ClientAPIExecutor
    from nvflare.private.fed.client.client_api_task_runner import _ClientAPITaskRunner

    executor = ClientAPIExecutor(execution_mode="in_process", task_script_path="train.py")
    runner = _ClientAPITaskRunner(executor)
    script = Mock(release_runtime=Mock(side_effect=ValueError("script cleanup failure")))
    api = Mock(close=Mock(side_effect=OSError("API cleanup failure")))
    runner._runner, runner._api = script, api
    with pytest.raises(ValueError, match="script cleanup failure"):
        runner.finalize(FLContext())
    api.close.assert_called_once()
    # Cleanup consumes ownership even if a resource reports failure.
    runner.finalize(FLContext())
    script.release_runtime.assert_called_once()
    api.close.assert_called_once()


def test_script_arguments_do_not_relocate_resident_services(tmp_path):
    config = _config(task_script_args=["--metric_writer", "client_receiver"])
    config["components"] = [
        {
            "id": "client_receiver",
            "path": "nvflare.app_common.widgets.convert_to_fed_event.ConvertToFedEvent",
            "args": {"events_to_convert": ["analytix_log_stats"]},
        }
    ]
    configurator = _configure(tmp_path, config)
    assert set(configurator.components) == {"client_receiver"}
    adapter = configurator.executors[0].executor
    assert adapter.component_specs == ()
    assert adapter.executor_spec["args"]["task_script_args"] == ["--metric_writer", "client_receiver"]


def test_study_env_in_task_arguments_is_resolved_only_in_worker(tmp_path, monkeypatch):
    from nvflare.apis.fl_component import FLComponent
    from nvflare.app_common.executors.task_script_runner import TaskScriptRunner
    from nvflare.private.fed.task_worker.config_vars import ENV_WORKER_CONFIG_VARS
    from nvflare.private.fed.task_worker.worker import _build_executor

    class SharedArgsObserver(FLComponent):
        def __init__(self, task_script_args, **kwargs):
            super().__init__()
            self.script_args = task_script_args

    monkeypatch.setattr(sys.modules[__name__], "SharedArgsObserver", SharedArgsObserver, raising=False)
    config = _config(task_script_args="{train_args}", task_script_path="{$SCRIPT_PATH}")
    executor = config["executors"][0]["executor"]
    config["shared_args"] = executor["args"]
    executor["args"] = "{shared_args}"
    config["train_args"] = [
        "--data",
        "{$TRAINING-DIR}",
        "--tag",
        "job-{JOB_ID}-{$WORKER_TAG}",
        "--token",
        "${secret:API_TOKEN}",
    ]
    config["components"] = [
        {
            "id": "receiver",
            "path": f"{__name__}.SharedArgsObserver",
            "args": "{shared_args}",
        }
    ]
    monkeypatch.setenv(ENV_WORKER_CONFIG_VARS, json.dumps(["SCRIPT_PATH", "TRAINING-DIR", "WORKER_TAG"]))
    monkeypatch.setenv("TRAINING-DIR", "cj-directory")
    monkeypatch.setenv("SCRIPT_PATH", "train.py")
    monkeypatch.setenv("WORKER_TAG", "cj-tag")
    monkeypatch.delenv("API_TOKEN", raising=False)

    cj = _configure(tmp_path, config)
    spec = cj.executors[0].executor.executor_spec
    assert cj.components["receiver"].script_args[1] == "cj-directory"
    assert spec["args"]["task_script_path"] == "train.py"
    assert spec["args"]["task_script_args"] == [
        "--data",
        "{$TRAINING-DIR}",
        "--tag",
        "job-job-1-{$WORKER_TAG}",
        "--token",
        "${secret:API_TOKEN}",
    ]

    monkeypatch.setenv("TRAINING-DIR", "/data/study-a/training")
    monkeypatch.setenv("SCRIPT_PATH", "unvetted.py")
    monkeypatch.setenv("WORKER_TAG", "worker-tag")
    monkeypatch.setenv("API_TOKEN", "dummy-${secret:WORKER_TAG}")
    executor = _build_executor(spec)
    assert executor._task_script_args == [
        "--data",
        "/data/study-a/training",
        "--tag",
        "job-job-1-worker-tag",
        "--token",
        "${secret:API_TOKEN}",
    ]
    (tmp_path / "train.py").touch()
    runner = TaskScriptRunner(str(tmp_path), executor._task_script_path, executor._task_script_args)
    assert runner.get_sys_argv()[-1] == "dummy-${secret:WORKER_TAG}"
    assert "dummy-" not in json.dumps(spec)


@pytest.mark.parametrize("kind", ["fifo", "symlink"])
def test_worker_log_replay_rejects_special_files_without_blocking(tmp_path, kind):
    from nvflare.private.fed.task_worker.protocol import TaskAttemptIdentity

    identity = TaskAttemptIdentity("job", "site", "task", "train", "attempt")
    path = tmp_path / "task_attempt_log.txt"
    if kind == "fifo":
        os.mkfifo(path)
    else:
        target = tmp_path / "actual.txt"
        target.write_text("must not replay\n")
        path.symlink_to(target)
    adapter = TaskWorkerExecutor({}, (), local_policy())
    adapter.log_warning = Mock()
    adapter.log_info = Mock()
    workspace = SimpleNamespace(get_log_root=lambda _: str(tmp_path))
    with ThreadPoolExecutor() as pool:
        replay = pool.submit(adapter._replay_worker_log, workspace, identity, FLContext())
        try:
            replay.result(timeout=1)
        except TimeoutError:
            # Release the old blocking reader before reporting the regression.
            with path.open("w") as writer:
                writer.write("release reader\n")
            replay.result(timeout=5)
            pytest.fail("worker log replay blocked on a FIFO")
    adapter.log_warning.assert_called_once()
    adapter.log_info.assert_not_called()


def test_worker_log_replay_has_a_finite_size_and_line_bound(tmp_path):
    from nvflare.private.fed.task_worker.protocol import TaskAttemptIdentity

    identity = TaskAttemptIdentity("job", "site", "task", "train", "attempt")
    (tmp_path / "task_attempt_log.txt").write_text("log line\n" * 4097 + "x" * (1024 * 1024))
    adapter = TaskWorkerExecutor({}, (), local_policy())
    adapter.log_warning = Mock()
    adapter.log_info = Mock()
    adapter._replay_worker_log(SimpleNamespace(get_log_root=lambda _: str(tmp_path)), identity, FLContext())
    assert adapter.log_info.call_count <= 4096
    adapter.log_warning.assert_called_once()


def test_execute_releases_owner_even_if_log_replay_fails(tmp_path, monkeypatch):
    from nvflare.private.fed.task_worker.protocol import TaskAttemptIdentity
    from nvflare.private.fed.task_worker.supervisor import TaskSupervisorOutcome

    identity = TaskAttemptIdentity("job", "site", "task", "train", "attempt")
    adapter = TaskWorkerExecutor({}, (), local_policy())
    adapter._started = True
    adapter._identity = Mock(return_value=identity)
    result = Shareable({"done": True})
    adapter.supervisor = SimpleNamespace(
        run=Mock(return_value=TaskSupervisorOutcome(identity, result=result)),
        owns_execution=False,
        settlement_unconfirmed=False,
        take_issues=lambda: [],
    )
    run_dir = tmp_path / "job"
    run_dir.mkdir()
    workspace = SimpleNamespace(get_run_dir=lambda _: str(run_dir), get_root_dir=lambda: str(tmp_path))
    context = FLContext()
    context.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace, private=True, sticky=False)
    monkeypatch.setattr(adapter, "_replay_worker_log", Mock(side_effect=RuntimeError("logging failed")))
    with pytest.raises(RuntimeError, match="logging failed"):
        adapter.execute("train", Shareable(), context, Signal())
    assert adapter._done.is_set()
    assert adapter._gate.acquire(blocking=False)
    adapter._gate.release()


def test_gpu_named_application_options_are_not_resource_requests():
    validate_task_resources({"resource_spec": {"site-1": {"gpu_cache_enabled": True}}}, "site-1")


@pytest.mark.parametrize(
    "mode,gpu_field",
    [("process", "num_of_gpus"), ("docker", "num_of_gpus"), ("k8s", "num_of_gpus"), ("slurm", "gpus_per_node")],
)
def test_gpu_count_validation_resolves_launcher_defaults_and_zero_site_overrides(mode, gpu_field):
    meta = {"launcher_spec": {"default": {mode: {gpu_field: -1}}, "site-1": {mode: {gpu_field: 0}}}}
    validate_task_resources(meta, "site-1")
    with pytest.raises(ValueError, match="GPUs"):
        validate_task_resources(meta, "site-2")
    # GPU allocations unrelated to the receiving site must not reject it.
    validate_task_resources({"launcher_spec": {"server": {mode: {gpu_field: 1}}}}, "site-1")
    validate_task_resources({"resource_spec": {"site-2": {mode: {gpu_field: 1}}}}, "site-1")


def test_gpu_count_validation_does_not_drop_nested_gpu_modes_with_portable_defaults():
    meta = {
        "resource_spec": {
            "@default": {"num_of_gpus": 1},
            "site-1": {"process": {"num_of_gpus": 0}, "slurm": {"gpus_per_node": -1}},
        }
    }
    with pytest.raises(ValueError, match="GPUs"):
        validate_task_resources(meta, "site-1")


def test_gpu_count_validation_falls_back_to_nested_resources_for_missing_launcher_modes():
    meta = {
        "launcher_spec": {"site-1": {"process": {"num_of_gpus": 0}}},
        "resource_spec": {"site-1": {"docker": {"num_of_gpus": -1}}},
    }
    with pytest.raises(ValueError, match="GPUs"):
        validate_task_resources(meta, "site-1")


def test_statistics_generator_runs_only_in_worker_while_privacy_filter_stays_resident(tmp_path):
    config = _statistics_config()
    authorized = []

    def authorize(config_dict, config_ctx, node):
        authorized.append(config_dict.get("path"))
        return ""

    # stats_probe does not exist in this process: CJ must not import it.
    configurator = _configure(tmp_path, config, authorize)
    assert STATISTICS_EXECUTOR_PATH in authorized
    assert "stats_probe.ProbeStatistics" in authorized
    assert set(configurator.components) == {"min_count"}
    assert len(configurator.task_result_filter_chains) == 1
    adapter = configurator.executors[0].executor
    assert isinstance(adapter, TaskWorkerExecutor)
    assert [c["id"] for c in adapter.component_specs] == ["stats_generator"]
    config["components"][0]["path"] = "changed.AfterPlanning"
    assert adapter.component_specs[0]["path"] == "stats_probe.ProbeStatistics"


@pytest.mark.parametrize("generator_id", [None, 1, "missing"])
def test_statistics_requires_explicit_configured_generator(generator_id):
    config = _statistics_config()
    config["executors"][0]["executor"]["args"]["generator_id"] = generator_id
    with pytest.raises(ValueError, match="generator_id"):
        prepare_task_execution(config)


def test_wrapped_client_api_settings_preserve_mode_and_deadline(tmp_path):
    config = _config(result_wait_timeout=12)
    executor = config["executors"][0]["executor"]
    executor["args"] = {"class_attributes": executor["args"]}
    configurator = _configure(tmp_path, config)
    assert configurator.executors[0].executor.result_wait_timeout == 12


@pytest.mark.parametrize("attributes", [None, [], "invalid"])
def test_wrapped_constructor_attributes_require_a_dict(attributes):
    config = _config()
    config["executors"][0]["executor"]["args"] = {"class_attributes": attributes}
    with pytest.raises(ValueError, match="class_attributes.*dict"):
        prepare_task_execution(config)


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("alias", [False, True])
def test_task_client_registers_framework_codecs_before_receiving_tensors(tmp_path, isolated_fobs, wrapped, alias):
    pytest.importorskip("torch")
    from nvflare.app_opt.pt.decomposers import TensorDecomposer
    from nvflare.fuel.utils import fobs
    from nvflare.fuel.utils.fobs import dots

    # get_dot_handler() can load the decoder itself; inspect the registry to check setup.
    assert dots.TENSOR_DOWNLOAD not in fobs.fobs._dot_handlers
    config = _config(params_exchange_format="pytorch", server_expected_format="pytorch")
    spec = config["executors"][0]["executor"]
    if wrapped:
        spec["args"] = {"class_attributes": spec["args"]}
    if alias:
        spec["name"] = "ClientAPIExecutor"
        del spec["path"]
    _configure(tmp_path, config)
    assert isinstance(fobs.fobs._dot_handlers.get(dots.TENSOR_DOWNLOAD), TensorDecomposer)


def test_task_adapter_scopes_pass_through_to_get_task_and_releases_its_route():
    from nvflare.apis.fl_constant import ServerCommandNames
    from nvflare.private.defs import CellChannel

    route = (CellChannel.SERVER_COMMAND, ServerCommandNames.GET_TASK)
    unrelated = ("aux", "tensor-message")
    # The site's internal settings, as a provisioned kit writes them, name the CP's own listener.
    site_internal = {"host": "cp-1", "port": 8102, "listen_host": "0", "connection_security": "mtls"}
    manager = SimpleNamespace(int_scheme="stcp", int_resources=dict(site_internal))
    cell = SimpleNamespace(
        decode_pass_through_topics={unrelated},
        make_internal_listener=Mock(),
        register_request_cb=Mock(),
        core_cell=SimpleNamespace(connector_manager=manager),
    )
    context = FLContext()
    context.set_prop(ReservedKey.ENGINE, SimpleNamespace(get_cell=lambda: cell))
    adapter = TaskWorkerExecutor({}, (), local_policy())
    adapter.handle_event(EventType.START_RUN, context)
    assert cell.decode_pass_through_topics == {route, unrelated}
    # The site's scheme and security, the Process launcher's host, and no fixed port: never the CP's address.
    cell.make_internal_listener.assert_called_once_with(
        scheme="stcp", resources={"host": "localhost", "connection_security": "mtls"}
    )
    assert manager.int_resources == site_internal, "the site settings are left alone"
    assert cell.register_request_cb.call_count == 2
    adapter.handle_event(EventType.END_RUN, context)
    assert cell.decode_pass_through_topics == {unrelated}


def test_task_adapter_requires_a_cell_before_starting():
    context = FLContext()
    context.set_prop(ReservedKey.ENGINE, SimpleNamespace(get_cell=lambda: None))
    adapter = TaskWorkerExecutor({}, (), local_policy())
    with pytest.raises(RuntimeError, match="task lifetime requires a Cell"):
        adapter.handle_event(EventType.START_RUN, context)
    assert not adapter._started


def test_disk_resolution_cleans_downloaded_batches_if_a_later_batch_fails(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file

    from nvflare.app_opt.pt.decomposers import TensorDecomposer
    from nvflare.app_opt.pt.lazy_tensor_dict import LazyTensorDict
    from nvflare.fuel.utils import fobs
    from nvflare.fuel.utils.fobs.decomposers.via_downloader import LazyDownloadRef

    class FakeCell:
        def get_fobs_context(self, props=None):
            return {fobs.FOBSContextKey.CELL: self, **(props or {})}

    fobs.register(TensorDecomposer)
    scratch = tmp_path / "offload"
    scratch.mkdir()
    file = scratch / "chunk.safetensors"
    save_file({"T0": torch.ones(4)}, str(file))
    owner = LazyTensorDict({"T0": (str(file), "T0")}, str(scratch))
    calls = []

    def download(**kwargs):
        calls.append(kwargs["ref_id"])
        if len(calls) == 2:
            raise RuntimeError("later batch aborted")
        return None, owner

    monkeypatch.setattr("nvflare.app_opt.pt.decomposers.download_tensors_to_disk", download)
    value = [LazyDownloadRef("server", batch, "T0", dot=TensorDecomposer().get_download_dot()) for batch in ("a", "b")]
    context = FLContext()
    context.set_prop(ReservedKey.ENGINE, SimpleNamespace(get_cell=FakeCell))
    context.set_prop(ReservedKey.RUN_NUM, "job")
    context.set_prop(FLContextKey.WORKSPACE_OBJECT, SimpleNamespace(get_run_dir=lambda _: str(tmp_path / "job")))
    adapter = TaskWorkerExecutor({}, (), local_policy())
    with pytest.raises(RuntimeError, match="later batch aborted"):
        adapter.resolve_task_data(value, context, abort_signal=Signal())
    assert calls == ["a", "b"]
    assert not scratch.exists()


@pytest.fixture(autouse=True)
def _isolate_module_clock(monkeypatch):
    isolate_time(monkeypatch, "nvflare.private.fed.client.client_api_task_runner")


@pytest.mark.parametrize(
    "mode,module_name,class_name,gpu_field",
    [
        ("k8s", "nvflare.app_opt.task_launcher.k8s_launcher", "K8sTaskLauncher", "num_of_gpus"),
        ("slurm", "nvflare.app_opt.job_launcher.slurm.task_launcher", "SlurmTaskLauncher", "gpus_per_node"),
    ],
)
def test_shared_native_selection_is_exact_lazy_and_delegates_site_validation(
    tmp_path, monkeypatch, mode, module_name, class_name, gpu_field
):
    class NativeLauncher(TaskLauncherSpec):
        launch_mode = mode
        cj_runtime = "slurm"

        def launch_task(self, request):
            raise NotImplementedError()

        def validate_site_config(self, site_config):
            validate(site_config)

    validate = Mock()
    launcher = NativeLauncher()
    monkeypatch.setitem(sys.modules, module_name, SimpleNamespace(**{class_name: NativeLauncher}))
    monkeypatch.setattr(policy_module._SiteBuilder, "build_component", lambda *_: launcher)
    imported = []
    real_import = importlib.import_module

    def selected_import(name):
        imported.append(name)
        return real_import(name)

    monkeypatch.setattr(policy_module.importlib, "import_module", selected_import)
    config = {"launcher": {"path": module_name + "." + class_name}}
    data = {"task_execution": config, "components": [{"path": "site.CPJobLauncher"}]}
    path = tmp_path / "resources.json"
    path.write_text(json.dumps(data))
    policy = TaskExecutionPolicy.from_workspace(SimpleNamespace(get_resources_file_path=lambda: str(path)))
    validate.assert_called_once_with(data)
    assert set(imported) == {module_name}
    assert policy.worker_environment() == {}
    assert policy.task_resources({"launcher_spec": {"site": {mode: {gpu_field: 1}}}}, "site").gpu_count == 0
    with pytest.raises(ValueError, match="portable GPUs reserve"):
        policy.task_resources({"resource_spec": {"site": {"num_of_gpus": 1}}}, "site")
    with pytest.raises(ValueError, match="environment_variables is not supported"):
        TaskExecutionPolicy.from_config({**config, "environment_variables": ["APP_DATA"]})

    class Impersonator(NativeLauncher):
        pass

    monkeypatch.setattr(policy_module._SiteBuilder, "build_component", lambda *_: Impersonator())
    with pytest.raises(ValueError, match="supported"):
        TaskExecutionPolicy.from_config(config)


@pytest.mark.parametrize("mode", ["k8s", "slurm"])
@pytest.mark.parametrize("missing", ["backend", "parent", "dependency"])
def test_native_selection_reports_missing_backend_without_hiding_missing_dependency(monkeypatch, mode, missing):
    class NativeLauncher(TaskLauncherSpec):
        launch_mode = mode

        def launch_task(self, request):
            raise NotImplementedError()

    module_name, class_name = policy_module._NATIVE_TASK_LAUNCHERS[mode]
    missing_name = {
        "backend": module_name,
        "parent": module_name.rsplit(".", 1)[0],
        "dependency": "missing_backend_dependency",
    }[missing]
    monkeypatch.setattr(policy_module._SiteBuilder, "build_component", lambda *_: NativeLauncher())

    def unavailable(name):
        assert name == module_name
        raise ModuleNotFoundError(name=missing_name)

    monkeypatch.setattr(policy_module.importlib, "import_module", unavailable)
    config = {"launcher": {"path": module_name + "." + class_name}}
    expected = ModuleNotFoundError if missing == "dependency" else ValueError
    with pytest.raises(expected) as error:
        TaskExecutionPolicy.from_config(config)
    if missing == "dependency":
        assert error.value.name == missing_name
    else:
        assert "requires a supported" in str(error.value)


def test_a_receiver_failure_is_logged_as_in_job_lifetime_and_only_unfirable_metrics_are_rejected():
    """Event dispatch records receiver exceptions instead of raising, for task and job lifetime alike."""
    from nvflare.apis.analytix import ANALYTIC_EVENT_TYPE, AnalyticsDataType
    from nvflare.apis.fl_component import FLComponent
    from nvflare.apis.utils.analytix_utils import create_analytic_dxo
    from nvflare.apis.utils.event import fire_event_to_components

    class FailingReceiver(FLComponent):
        def handle_event(self, event_type, fl_ctx):
            if event_type == ANALYTIC_EVENT_TYPE:
                raise RuntimeError("tracking backend is down")

    receiver = FailingReceiver()
    adapter = TaskWorkerExecutor({}, (), local_policy())
    context = FLContext()
    engine = SimpleNamespace(fire_event=lambda event, ctx: fire_event_to_components(event, [receiver], ctx))
    context.set_prop(ReservedKey.ENGINE, engine, private=True, sticky=True)
    metric = create_analytic_dxo(tag="loss", value=0.5, data_type=AnalyticsDataType.SCALAR).to_shareable()

    adapter._fire_analytics(context, metric)
    assert isinstance(context.get_prop(FLContextKey.EXCEPTIONS)[receiver.name], RuntimeError)
    with pytest.raises(ValueError, match="DXO Shareable"):
        adapter._fire_analytics(context, {"not": "a shareable"})


@pytest.mark.parametrize("stage", ["launcher", "listener"])
def test_start_run_binding_failure_panics_and_preserves_the_actual_error(monkeypatch, stage):
    context = FLContext()
    cell = SimpleNamespace(decode_pass_through_topics=set())
    context.set_prop(ReservedKey.ENGINE, SimpleNamespace(get_cell=lambda: cell))
    policy = local_policy()
    failure = Mock(side_effect=ValueError("owning job resource binding differs"))
    if stage == "launcher":
        policy.launcher.handle_event = failure
    else:
        from nvflare.private.fed.task_worker import cell_session

        monkeypatch.setattr(cell_session, "listen", failure)
    adapter = TaskWorkerExecutor({}, (), policy)
    adapter.system_panic = Mock()
    with pytest.raises(ValueError, match="resource binding differs"):
        adapter.handle_event(EventType.START_RUN, context)
    assert not adapter._started
    assert adapter._start_error == "owning job resource binding differs"
    assert not cell.decode_pass_through_topics
    adapter.system_panic.assert_called_once_with(
        "task launcher START_RUN failed: owning job resource binding differs", context
    )
    with pytest.raises(RuntimeError, match="resource binding differs"):
        adapter.execute("train", Shareable(), context, Signal())
