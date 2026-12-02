# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import importlib.util
import json
import sys
from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.fl_constant import WorkspaceConstants
from nvflare.apis.fl_exception import UnsafeComponentError
from nvflare.apis.job_def import RunStatus
from nvflare.app_common.default_component_policy import DEFAULT_CLASS_ALLOW_LIST
from nvflare.app_common.widgets.component_path_authorizer import CLASS_ALLOW_LIST, ComponentPathAuthorizer
from nvflare.app_common.workflows.scatter_and_gather import ScatterAndGather
from nvflare.collab.fedbuff.simulation_plan import SIMULATION_PLAN_FILE
from nvflare.job_config.api import FedJob
from nvflare.recipe.sim_env import SIMULATOR_WORKSPACE_ROOT_ENV_VAR, SimEnv


class _ResourcesWorkspace:
    def __init__(self, resources_file):
        self.resources_file = resources_file

    def get_resources_file_path(self):
        return self.resources_file


def _make_job(name="test_job"):
    return FedJob(name=name)


def _deploy_with_mocked_simulator(env, job):
    with patch("nvflare.recipe.sim_env.collect_non_local_scripts", return_value=[]):
        with patch.object(job, "simulator_run", return_value=0) as mock_run:
            env.deploy(job)
    return mock_run


def _default_resources_path(workspace_root, job_name):
    return workspace_root / job_name / WorkspaceConstants.SITE_FOLDER_NAME / WorkspaceConstants.DEFAULT_RESOURCES_CONFIG


def _mock_simulator_popen():
    process = MagicMock()
    process.wait.return_value = 0
    return patch("nvflare.job_config.fed_job_config.popen_in_new_session", return_value=process)


def test_sim_env_validation():
    # Test with valid inputs
    env = SimEnv(num_clients=3, clients=["client1", "client2", "client3"])
    assert env.num_clients == 3
    assert env.clients == ["client1", "client2", "client3"]

    # Test with inconsistent number of clients
    with pytest.raises(ValueError, match="Inconsistent number of clients"):
        SimEnv(num_clients=2, clients=["client1", "client2", "client3"])

    # Test with no clients specified (invalid)
    with pytest.raises(ValueError, match="Either 'num_clients' must be > 0 or 'clients' list must be provided"):
        SimEnv()

    # Test with empty clients list and zero num_clients (invalid)
    with pytest.raises(ValueError, match="Either 'num_clients' must be > 0 or 'clients' list must be provided"):
        SimEnv(num_clients=0, clients=[])

    # BUG-3 regression: when clients list is provided and num_clients=0,
    # env should derive client/thread counts from the list.
    env = SimEnv(num_clients=0, clients=["client1", "client2", "client3"])
    assert env.num_clients == 3
    assert env.num_threads == 3


def test_sim_env_rejects_invalid_api_logging_selector_before_creating_workspace(tmp_path):
    env = SimEnv(num_clients=1, log_config="progres", workspace_root=str(tmp_path / "simulation"))
    job = _make_job()
    with patch.object(job, "simulator_run") as run:
        with pytest.raises(ValueError, match="unknown logging configuration 'progres'"):
            env.deploy(job)
    run.assert_not_called()
    assert not (tmp_path / "simulation").exists()


def test_sim_env_validates_at_deployment_after_api_configuration_changes(tmp_path):
    env = SimEnv(num_clients=1, log_config="full", workspace_root=str(tmp_path / "simulation"))
    env.log_config = "progres"
    with pytest.raises(ValueError, match="unknown logging configuration 'progres'"):
        env.deploy(_make_job())
    assert not (tmp_path / "simulation").exists()


@pytest.mark.parametrize("source", ["api", "environment", "argument"])
def test_failed_logging_retry_does_not_return_previous_success(monkeypatch, tmp_path, source):
    from nvflare.recipe import _args

    monkeypatch.setenv("FL_LOG_LEVEL", "full")
    if source == "argument":
        monkeypatch.setattr(_args, "_RECIPE_LOG_CONFIG", "full")
    env = SimEnv(
        num_clients=1,
        log_config="full" if source == "api" else None,
        workspace_root=str(tmp_path / "simulation"),
    )
    job = _make_job()
    _deploy_with_mocked_simulator(env, job)
    workspace = tmp_path / "simulation" / job.name
    artifact = workspace / "previous-result.txt"
    artifact.write_text("previous successful run")
    assert env.get_job_status(job.name) == RunStatus.FINISHED_COMPLETED.value
    assert env.get_job_result(job.name) == str(workspace)
    assert not env.last_run_failed

    if source == "environment":
        monkeypatch.setenv("FL_LOG_LEVEL", "progres")
    else:
        env.log_config = "progres"
    error_type = ValueError if source == "api" else SystemExit
    with patch.object(job, "simulator_run") as run, patch.object(env, "_ensure_default_component_policy") as policy:
        with pytest.raises(error_type) as error:
            env.deploy(job)
    if source != "api":
        assert error.value.code == 2
    run.assert_not_called()
    policy.assert_not_called()
    assert env.get_job_status(job.name) == RunStatus.FAILED_TO_RUN.value
    assert env.last_run_failed
    assert env.get_job_result(job.name) is None
    assert artifact.read_text() == "previous successful run"


def test_sim_env_uses_environment_repaired_after_construction(monkeypatch, tmp_path):
    monkeypatch.setenv("FL_LOG_LEVEL", "missing.json")
    env = SimEnv(num_clients=1, workspace_root=str(tmp_path / "simulation"))
    monkeypatch.setenv("FL_LOG_LEVEL", "full")
    run = _deploy_with_mocked_simulator(env, _make_job())
    run.assert_called_once()


def test_sim_env_explicit_logging_ignores_invalid_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("FL_LOG_LEVEL", "missing.json")
    env = SimEnv(num_clients=1, log_config="full", workspace_root=str(tmp_path / "simulation"))
    run = _deploy_with_mocked_simulator(env, _make_job())
    assert run.call_args.kwargs["log_config"] == "full"


def test_sim_env_ignores_an_empty_log_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("FL_LOG_LEVEL", "")
    assert SimEnv(num_clients=1, workspace_root=str(tmp_path / "simulation")).log_config is None


@pytest.mark.parametrize(
    "kwargs,expected_count",
    [
        ({"num_clients": 2}, 2),
        ({"num_clients": 2, "clients": []}, 2),
        ({"clients": ["site-1", "site-2", "site-3"]}, 3),
        ({"num_clients": 2, "clients": ["site-1", "site-2"]}, 2),
    ],
)
def test_preparation_reports_resolved_client_count(tmp_path, capsys, kwargs, expected_count):
    env = SimEnv(workspace_root=str(tmp_path), **kwargs)
    _deploy_with_mocked_simulator(env, _make_job())
    output = capsys.readouterr().out
    assert f"Simulation · {expected_count} clients\nStarting server and clients..." in output


def test_sim_env_status_tracks_synchronous_deployment(tmp_path):
    job = _make_job()
    env = SimEnv(num_clients=2, workspace_root=str(tmp_path))

    assert env.get_job_status(job.name) is None

    _deploy_with_mocked_simulator(env, job)

    assert env.get_job_status(job.name) == RunStatus.FINISHED_COMPLETED.value


def test_sim_env_process_workspace_override_takes_precedence(tmp_path, monkeypatch):
    job = _make_job()
    isolated_workspace = tmp_path / "isolated"
    monkeypatch.setenv(SIMULATOR_WORKSPACE_ROOT_ENV_VAR, str(isolated_workspace))
    with pytest.warns(RuntimeWarning, match="overrides SimEnv workspace_root"):
        env = SimEnv(num_clients=2, workspace_root=str(tmp_path / "configured"))

    mock_run = _deploy_with_mocked_simulator(env, job)

    assert env.workspace_root == str(isolated_workspace)
    assert mock_run.call_args.kwargs["workspace"] == str(isolated_workspace / job.name)


def test_sim_env_deploy_with_explicit_clients_does_not_pass_n_clients(tmp_path):
    """SimEnv.deploy() must not pass n_clients when clients are explicit."""
    job = _make_job()
    env = SimEnv(clients=["site-1", "site-2"], workspace_root=str(tmp_path))

    mock_run = _deploy_with_mocked_simulator(env, job)

    _, kwargs = mock_run.call_args
    assert kwargs.get("n_clients") is None
    assert kwargs.get("clients") == ["site-1", "site-2"]
    assert not env.last_run_failed


def test_sim_env_passes_validated_plan_outside_the_job(tmp_path):
    plan = {"format_version": 1, "async_execution": {"logical_sequence": ["a"], "arrival_sequence": [0]}}
    env = SimEnv(num_clients=2, workspace_root=str(tmp_path), reprod=True, plan=plan)
    job = _make_job()
    mock_run = _deploy_with_mocked_simulator(env, job)
    path = tmp_path / job.name / SIMULATION_PLAN_FILE
    assert json.loads(path.read_text()) == plan
    assert mock_run.call_args.kwargs["simulation_plan"] == str(path)
    with pytest.raises(ValueError, match="requires plan"):
        SimEnv(num_clients=2, reprod=True)


@pytest.mark.parametrize(
    "return_code,expected_status",
    [(2, RunStatus.FINISHED_EXECUTION_EXCEPTION), (-9, RunStatus.FINISHED_ABNORMAL)],
)
def test_sim_env_deploy_raises_on_failed_simulation(tmp_path, return_code, expected_status):
    job = _make_job()
    env = SimEnv(num_clients=2, workspace_root=str(tmp_path))
    failed_workspace = tmp_path / job.name
    failed_workspace.mkdir()
    (failed_workspace / "partial-result.txt").write_text("created before the simulator failed")

    with patch("nvflare.recipe.sim_env.collect_non_local_scripts", return_value=[]):
        with patch.object(job, "simulator_run", return_value=return_code):
            with pytest.raises(RuntimeError, match=f"Simulation failed with return code {return_code}") as error:
                env.deploy(job)

    summary = str(error.value).split("RUN SUMMARY", 1)[1]
    assert f"NVIDIA FLARE · {job.name}" in summary
    assert "Simulation · 2 clients" in summary
    assert "  ✗ Failed" in summary
    assert f"  Status    {expected_status.value}" in summary
    assert f"  Results   {failed_workspace}" in summary
    assert "  Workspace" not in summary
    assert env.last_run_failed
    assert env.get_job_status(job.name) == expected_status.value
    assert env.get_job_result(job.name) is None


def test_sim_env_deploy_records_exception_as_failed_to_run(tmp_path):
    job = _make_job()
    env = SimEnv(num_clients=2, workspace_root=str(tmp_path))

    with patch("nvflare.recipe.sim_env.collect_non_local_scripts", return_value=[]):
        with patch.object(job, "simulator_run", side_effect=RuntimeError("startup failed")):
            with pytest.raises(RuntimeError, match="startup failed"):
                env.deploy(job)

    assert env.last_run_failed
    assert env.get_job_status(job.name) == RunStatus.FAILED_TO_RUN.value


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
def test_sim_env_deploy_records_base_exception_as_failed_to_run(tmp_path, error_type):
    job = _make_job()
    env = SimEnv(num_clients=2, workspace_root=str(tmp_path))

    with patch("nvflare.recipe.sim_env.collect_non_local_scripts", return_value=[]):
        with patch.object(job, "simulator_run", side_effect=error_type):
            with pytest.raises(error_type):
                env.deploy(job)

    assert env.last_run_failed
    assert env.get_job_status(job.name) == RunStatus.FAILED_TO_RUN.value


def test_sim_env_bootstraps_standard_component_policy(tmp_path):
    job = _make_job("standard-policy")
    env = SimEnv(num_clients=2, workspace_root=str(tmp_path))

    _deploy_with_mocked_simulator(env, job)

    resources = json.loads(_default_resources_path(tmp_path, job.name).read_text())
    assert resources == {"format_version": 2, CLASS_ALLOW_LIST: list(DEFAULT_CLASS_ALLOW_LIST)}
    assert all(not path.endswith(".") for path in resources[CLASS_ALLOW_LIST])


@pytest.mark.parametrize(
    "resources_name", [WorkspaceConstants.DEFAULT_RESOURCES_CONFIG, WorkspaceConstants.RESOURCES_CONFIG]
)
def test_sim_env_adds_standard_policy_to_existing_resources(tmp_path, resources_name):
    job = _make_job("missing-policy")
    resources_file = tmp_path / job.name / WorkspaceConstants.SITE_FOLDER_NAME / resources_name
    resources_file.parent.mkdir(parents=True)
    resources_file.write_text(json.dumps({"format_version": 2, "preserved": True}))
    env = SimEnv(num_clients=2, workspace_root=str(tmp_path))

    _deploy_with_mocked_simulator(env, job)

    resources = json.loads(resources_file.read_text())
    assert resources["preserved"] is True
    assert resources[CLASS_ALLOW_LIST] == list(DEFAULT_CLASS_ALLOW_LIST)


@pytest.mark.parametrize("policy", [[], ["example.custom.ExactComponent"]])
def test_sim_env_preserves_explicit_component_policy(tmp_path, policy):
    job = _make_job("explicit-policy")
    resources_file = tmp_path / job.name / WorkspaceConstants.SITE_FOLDER_NAME / WorkspaceConstants.RESOURCES_CONFIG
    resources_file.parent.mkdir(parents=True)
    original = {"format_version": 2, "preserved": True, CLASS_ALLOW_LIST: policy}
    resources_file.write_text(json.dumps(original))
    env = SimEnv(num_clients=2, workspace_root=str(tmp_path))

    _deploy_with_mocked_simulator(env, job)

    assert json.loads(resources_file.read_text()) == original
    assert not _default_resources_path(tmp_path, job.name).exists()


def test_sim_env_invalid_explicit_policy_remains_fail_closed(tmp_path):
    job = _make_job("invalid-policy")
    resources_file = _default_resources_path(tmp_path, job.name)
    resources_file.parent.mkdir(parents=True)
    resources_file.write_text(json.dumps({CLASS_ALLOW_LIST: "invalid"}))
    env = SimEnv(num_clients=2, workspace_root=str(tmp_path))

    _deploy_with_mocked_simulator(env, job)

    with pytest.raises(UnsafeComponentError, match="class_allow_list must be list"):
        ComponentPathAuthorizer().authorize_component_config(
            {"path": DEFAULT_CLASS_ALLOW_LIST[0]}, workspace=_ResourcesWorkspace(str(resources_file))
        )


def test_sim_env_rejects_invalid_resources_file(tmp_path):
    job = _make_job("invalid-resources")
    resources_file = _default_resources_path(tmp_path, job.name)
    resources_file.parent.mkdir(parents=True)
    resources_file.write_text("[]")
    env = SimEnv(num_clients=2, workspace_root=str(tmp_path))

    with patch("nvflare.recipe.sim_env.collect_non_local_scripts", return_value=[]):
        with patch.object(job, "simulator_run", return_value=0) as mock_run:
            with pytest.raises(ValueError, match="must contain a JSON object"):
                env.deploy(job)

    mock_run.assert_not_called()
    assert env.last_run_failed
    assert env.get_job_status(job.name) == RunStatus.FAILED_TO_RUN.value


def test_sim_env_preflight_failure_has_no_result_path(tmp_path):
    job = _make_job("missing-script")
    env = SimEnv(num_clients=2, workspace_root=str(tmp_path))
    stale_result = tmp_path / job.name
    stale_result.mkdir()
    (stale_result / "old-result.txt").write_text("from an earlier run")

    with patch("nvflare.recipe.sim_env.collect_non_local_scripts", return_value=["missing.py"]):
        with pytest.raises(ValueError, match="missing.py"):
            env.deploy(job)

    assert env.get_job_status(job.name) == RunStatus.FAILED_TO_RUN.value
    assert env.get_job_result(job.name) is None


def test_sim_env_byoc_job_does_not_expand_standard_policy(tmp_path):
    module_path = tmp_path / "simenv_custom_executor.py"
    module_path.write_text(
        "from nvflare.apis.executor import Executor\n\n"
        "class CustomExecutor(Executor):\n"
        "    def execute(self, task_name, shareable, fl_ctx, abort_signal):\n"
        "        return shareable\n"
    )
    spec = importlib.util.spec_from_file_location("simenv_custom_executor", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)

    try:
        job = FedJob(name="byoc-policy", min_clients=1)
        job.to_server(ScatterAndGather(min_clients=1, num_rounds=1))
        job.to_clients(module.CustomExecutor())
        export_root = tmp_path / "exported"
        job.export_job(str(export_root))
        assert any((entry / "custom").is_dir() for entry in (export_root / job.name).iterdir() if entry.is_dir())

        workspace_root = tmp_path / "simulation"
        env = SimEnv(num_clients=1, workspace_root=str(workspace_root))
        with _mock_simulator_popen() as popen:
            env.deploy(job)

        assert popen.called
        resources = json.loads(_default_resources_path(workspace_root, job.name).read_text())
        assert resources[CLASS_ALLOW_LIST] == list(DEFAULT_CLASS_ALLOW_LIST)
        assert f"{module.CustomExecutor.__module__}.{module.CustomExecutor.__name__}" not in resources[CLASS_ALLOW_LIST]
    finally:
        sys.modules.pop(spec.name, None)


@pytest.mark.parametrize("log_config", ["concise", "full"])
def test_empty_clients_reaches_real_simulator_boundary_as_resolved_count(tmp_path, log_config):
    from nvflare.app_common.np.np_trainer import NPTrainer

    job = _make_job("empty-client-list")
    job.to_server(ScatterAndGather(min_clients=2, num_rounds=1))
    job.to_clients(NPTrainer())
    env = SimEnv(num_clients=2, clients=[], workspace_root=str(tmp_path), log_config=log_config)
    # Keep FedJob.simulator_run, client resolution and job export real. Only
    # intercept the OS boundary to inspect the actual simulator command.
    with _mock_simulator_popen() as popen:
        env.deploy(job)
    command = popen.call_args.args[0]
    assert env.clients is None
    assert command[command.index("-n") + 1] == "2"
    assert command[command.index("-c") + 1] == "site-1,site-2"
    assert command[command.index("-t") + 1] == "2"
    assert f"-l{log_config}" in command
