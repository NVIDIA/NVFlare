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

"""FedBuff simulation plans: FedBuffSimEnv rules, run-scoped transport and the virtual clock."""

import json
import os
import stat
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import quote, unquote

import pytest

from nvflare.apis.fl_constant import FLContextKey
from nvflare.collab import FedBuffRecipe, FedBuffSimEnv, collab
from nvflare.collab.fedbuff.simulation_plan import SIMULATION_PLAN_FILE, SIMULATION_PLAN_PROP, SimulationPlanRuntime
from nvflare.collab.runtime.controller import CollabController
from nvflare.fuel.utils.job_secret_scanner import warn_on_potential_secrets_in_job_dir
from nvflare.recipe import SimEnv

from . import recipe_test
from .recipe_test import _Client, _execute, _numpy_module, _Observer

FIXED_PLAN = {
    "format_version": 1,
    "async_execution": {"logical_sequence": ["a", "b"], "arrival_sequence": [1, 0]},
}


def _recipe(monkeypatch, **options):
    module = _numpy_module(monkeypatch)
    return FedBuffRecipe(
        name="plan_wiring",
        client=module.ArrayClient(),
        model_loader=module.ArrayModelLoader(),
        model_ops=module.NumpyModelOps(),
        num_rounds=2,
        concurrency=2,
        **options,
    )


def _env(tmp_path, num_clients=1, simulation_plan=FIXED_PLAN):
    return FedBuffSimEnv(num_clients=num_clients, workspace_root=str(tmp_path), simulation_plan=simulation_plan)


def _job_meta(job_dir):
    return json.loads(next(job_dir.rglob("meta.json")).read_text())


def _job_text(job_dir):
    return "\n".join(path.read_text() for path in job_dir.rglob("*.json"))


def _controller(job):
    workflows = job._deploy_map["server"].get_app_config().workflows
    return next(wf.controller for wf in workflows if isinstance(wf.controller, CollabController))


def _plan_prop(job):
    value = (_controller(job).props or {}).get(SIMULATION_PLAN_PROP)
    return value and unquote(value)


def _exported_plan_props(job_dir):
    config = json.loads(next(job_dir.rglob("config_fed_server.json")).read_text())
    return [wf["args"].get("props", {}).get(SIMULATION_PLAN_PROP) for wf in config["workflows"]]


def _run(recipe, env, observe):
    """Run the recipe; SimEnv's simulator launch is replaced by observe(job), which sees the job as deployed."""

    def launch(_env, job):
        observe(job)
        return job.name

    with patch.object(SimEnv, "deploy", autospec=True, side_effect=launch):
        recipe.run(env)


def test_plan_reaches_server_only_as_a_run_scoped_file(monkeypatch, tmp_path):
    recipe = _recipe(monkeypatch)
    seen = {}

    def observe(job):
        path = _plan_prop(job)
        seen["path"] = path
        with open(path, encoding="utf-8") as stream:
            seen["plan"] = json.load(stream)
        seen["mode"] = stat.S_IMODE(os.stat(path).st_mode)
        job.export_job(str(tmp_path / "deployed"))
        seen["job"] = _job_text(tmp_path / "deployed")
        seen["meta"] = _job_meta(tmp_path / "deployed")
        seen["secrets"] = warn_on_potential_secrets_in_job_dir(str(tmp_path / "deployed"))
        seen["props"] = _exported_plan_props(tmp_path / "deployed")

    _run(recipe, _env(tmp_path), observe)
    assert seen["plan"] == FIXED_PLAN
    assert seen["mode"] == 0o600
    # This launch's server config carries only the file path, on the controller that runs the workflow.
    assert seen["props"] == [quote(seen["path"])]
    # The plan never enters the job configuration, so it is not copied to clients or scanned.
    assert "logical_sequence" not in seen["job"]
    assert seen["secrets"] == []
    # Replay maps two logical clients onto one simulated client.
    assert seen["meta"]["min_clients"] == 1

    # Cleared after the run.
    assert _plan_prop(recipe.finalize()) is None
    assert not os.path.exists(seen["path"])
    recipe.finalize().export_job(str(tmp_path / "after"))
    assert set(_exported_plan_props(tmp_path / "after")) == {None}
    assert _job_meta(tmp_path / "after")["min_clients"] == 2


def test_live_run_ignores_an_inherited_plan_variable(monkeypatch, tmp_path):
    # The plan reaches the server only through a FedBuffSimEnv launch's config; the variable the
    # plan used to travel in has no effect on a plain SimEnv run of the same recipe.
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(FIXED_PLAN))
    monkeypatch.setenv("NVFLARE_FEDBUFF_SIMULATION_PLAN", str(plan_file))
    recipe = _recipe(monkeypatch, buffer_size=1)
    job = recipe.finalize()
    seen = []

    def launch(*_args, **_kwargs):
        seen.append(_plan_prop(job))
        return 0

    # Keep FedJob.simulator_run in the call path and replace only the lower-level simulator launch.
    with patch.object(job.job, "simulator_run", side_effect=launch) as simulator:
        recipe.run(_env(tmp_path / "planned", num_clients=2))
        recipe.run(SimEnv(num_clients=2, workspace_root=str(tmp_path / "live")))

    assert seen[0] is not None and seen[1] is None
    assert [(call.kwargs["clients"], call.kwargs["n_clients"]) for call in simulator.call_args_list] == [
        ("site-1,site-2", 2),
        ("site-1,site-2", 2),
    ]


@pytest.mark.parametrize("num_clients,explicit,expected", [(1, None, 1), (4, None, 2), (4, 1, 1)])
def test_min_clients_adjusted_only_for_planned_runs(monkeypatch, tmp_path, num_clients, explicit, expected):
    options = {} if explicit is None else {"min_clients": explicit}
    recipe = _recipe(monkeypatch, **options)
    seen = {}
    _run(
        recipe, _env(tmp_path, num_clients=num_clients), lambda job: seen.setdefault("min_clients", job.job.min_clients)
    )
    assert seen["min_clients"] == expected
    assert recipe.finalize().job.min_clients == (2 if explicit is None else explicit)


def test_configured_min_clients_is_validated_before_the_replay_cap(monkeypatch, tmp_path):
    recipe = _recipe(monkeypatch, min_clients=1_000_001)
    with patch.object(SimEnv, "deploy", autospec=True) as launch:
        with pytest.raises(ValueError, match="min_clients 1000001 must be less than"):
            recipe.run(_env(tmp_path, num_clients=2))
    launch.assert_not_called()


@pytest.mark.parametrize("live_env", [SimEnv, FedBuffSimEnv])
def test_live_runs_keep_concurrency_floor_and_set_no_plan(monkeypatch, tmp_path, live_env):
    recipe = _recipe(monkeypatch)
    seen = {}
    _run(
        recipe,
        live_env(num_clients=1, workspace_root=str(tmp_path)),
        lambda job: seen.update(min_clients=job.job.min_clients, plan=_plan_prop(job)),
    )
    assert seen == {"min_clients": 2, "plan": None}


def test_plan_with_a_non_fedbuff_job_is_rejected_before_launch(tmp_path):
    from nvflare.app_common.np.recipes import NumpyFedAvgRecipe

    train_script = tmp_path / "train.py"
    train_script.write_text("")
    recipe = NumpyFedAvgRecipe(
        name="fedavg", min_clients=1, num_rounds=1, train_script=str(train_script), model=[[1.0]]
    )
    with patch.object(SimEnv, "deploy", autospec=True) as launch:
        with pytest.raises(ValueError) as error:
            recipe.run(_env(tmp_path))
    assert str(error.value) == (
        "FedBuffSimEnv simulation plan ('async_execution') requires a FedBuffWorkflow; job 'fedavg' does not "
        "run one: the server runs FedAvg 'controller', not a CollabController."
    )
    launch.assert_not_called()
    assert recipe._job.job.min_clients == 1  # unchanged


class _OtherServer:
    @collab.main
    def run(self):
        return None


def test_plan_with_an_unused_fedbuff_workflow_is_rejected_before_launch(monkeypatch, tmp_path):
    # A FedBuffWorkflow registered as an auxiliary server object never runs, so it cannot consume the plan.
    from nvflare.collab.recipe import CollabRecipe

    workflow = _recipe(monkeypatch).server
    recipe = CollabRecipe(
        job_name="aux", server=_OtherServer(), client=_Client(), server_objects={"buffer": workflow}, min_clients=2
    )
    with patch.object(SimEnv, "deploy", autospec=True) as launch:
        with pytest.raises(ValueError) as error:
            recipe.run(_env(tmp_path))
    assert str(error.value) == (
        "FedBuffSimEnv simulation plan ('async_execution') requires a FedBuffWorkflow; job 'aux' does not "
        "run one: the CollabController runs server object '_server' of type _OtherServer."
    )
    launch.assert_not_called()
    assert recipe.finalize().job.min_clients == 2


@pytest.mark.parametrize("key", ["workflows", "components"])
def test_server_exec_params_replacing_the_workflow_are_rejected_before_launch(monkeypatch, tmp_path, key):
    # server_exec_params are written over the generated server config and could select another workflow.
    recipe = _recipe(monkeypatch)
    override = {key: [{"id": "controller", "path": "other.Controller", "args": {}}]}
    with patch.object(SimEnv, "deploy", autospec=True) as launch:
        with pytest.raises(
            ValueError, match=f"server parameters override '{key}', which replaces the checked workflow"
        ):
            recipe.run(_env(tmp_path), server_exec_params=override)
    launch.assert_not_called()
    job = recipe.finalize()
    assert job.job.min_clients == 2
    assert key not in job._deploy_map["server"].get_app_config().additional_params


@pytest.mark.parametrize(
    "name,as_dir",
    [("config_fed_server.json", False), ("CONFIG_FED_SERVER.JSON", False), ("config_fed_server.json", True)],
)
def test_bundled_server_config_is_rejected_before_launch(monkeypatch, tmp_path, name, as_dir):
    # Files bundled into the server config folder are copied after the config is generated, so one
    # landing on config_fed_server.json (in any case, on a case-insensitive filesystem) could run
    # another workflow.
    source = tmp_path / "bundle"
    source.mkdir()
    (source / name).write_text("{}")
    recipe = _recipe(monkeypatch)
    job = recipe.finalize()
    job.add_file_to_server(str(source if as_dir else source / name), app_folder_type="config")
    with patch.object(SimEnv, "deploy", autospec=True) as launch:
        with pytest.raises(ValueError, match="bundled with the server app .* replaces the generated server config"):
            recipe.run(_env(tmp_path))
    launch.assert_not_called()
    assert job.job.min_clients == 2


@pytest.mark.parametrize(
    "name,dest_dir",
    [
        ("other.json", None),
        ("config_fed_server.json", "extra"),
        ("config_fed_server.json.bak", None),
        ("config_fed_server.conf", None),
        ("config_fed_server.json.default", None),
    ],
)
def test_other_bundled_server_files_still_run_a_plan(monkeypatch, tmp_path, name, dest_dir):
    source = tmp_path / name
    source.write_text("{}")
    recipe = _recipe(monkeypatch)
    recipe.finalize().add_file_to_server(str(source), dest_dir=dest_dir, app_folder_type="config")
    seen = []
    _run(recipe, _env(tmp_path), lambda job: seen.append(_plan_prop(job)))
    assert seen[0] is not None


def test_plan_path_survives_config_substitution(monkeypatch, tmp_path):
    # The server resolves {name} references in config strings; a temporary directory whose name
    # contains one must still reach the workflow unchanged.
    from nvflare.fuel.utils.json_scanner import JsonScanner
    from nvflare.fuel.utils.wfconf import resolve_var_refs

    temp_dir = tmp_path / "{SITE_NAME}"
    temp_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_dir))
    seen = {}

    def observe(job):
        seen["path"] = _plan_prop(job)
        job.export_job(str(tmp_path / "deployed"))
        config = json.loads(next((tmp_path / "deployed").rglob("config_fed_server.json")).read_text())
        resolve_var_refs(JsonScanner(config), {"SITE_NAME": "server"})
        props = [wf["args"].get("props", {}) for wf in config["workflows"]]
        seen["resolved"] = next(p[SIMULATION_PLAN_PROP] for p in props if SIMULATION_PLAN_PROP in p)
        seen["exists"] = os.path.exists(unquote(seen["resolved"]))

    _run(_recipe(monkeypatch), _env(tmp_path), observe)
    assert "{SITE_NAME}" in seen["path"]
    assert unquote(seen["resolved"]) == seen["path"]
    assert seen["exists"]


def test_other_server_exec_params_still_run_a_plan(monkeypatch, tmp_path):
    seen = {}
    recipe = _recipe(monkeypatch)

    def launch(_env, job):
        seen["params"] = dict(job._deploy_map["server"].get_app_config().additional_params)
        return job.name

    with patch.object(SimEnv, "deploy", autospec=True, side_effect=launch):
        recipe.run(_env(tmp_path), server_exec_params={"timeout": 30})
    assert seen["params"]["timeout"] == 30


@pytest.mark.parametrize("change", ["missing", "ambiguous"])
def test_missing_or_ambiguous_server_object_is_reported_before_launch(monkeypatch, tmp_path, change):
    from nvflare.collab.runtime.controller import CollabController

    recipe = _recipe(monkeypatch)
    job = recipe.finalize()
    app_config = job._deploy_map["server"].get_app_config()
    if change == "missing":
        del app_config.components["_server"]
        expected = "the CollabController server object '_server' is missing"
    else:
        job.to_server(CollabController(server_obj_id="_server"), id="controller2")
        expected = (
            "the executing server object is ambiguous: "
            "the server runs CollabController 'controller', CollabController 'controller2'"
        )
    with patch.object(SimEnv, "deploy", autospec=True) as launch:
        with pytest.raises(ValueError, match=f"job 'plan_wiring' does not run one: {expected}.$"):
            recipe.run(_env(tmp_path))
    launch.assert_not_called()
    assert job.job.min_clients == 2


@pytest.mark.parametrize("value", [2, "2"])
def test_meta_props_min_clients_is_capped_and_restored(monkeypatch, tmp_path, value):
    # meta_props are written over min_clients, so the cap must apply to them too; the job
    # validator accepts int-convertible strings there.
    recipe = _recipe(monkeypatch)
    job_config = recipe.finalize().job
    job_config.meta_props = {"min_clients": value, "tag": "x"}
    seen = {}
    _run(recipe, _env(tmp_path, num_clients=1), lambda job: seen.update(meta=dict(job.job.meta_props)))
    assert seen["meta"] == {"min_clients": 1, "tag": "x"}
    assert job_config.meta_props == {"min_clients": value, "tag": "x"}


@pytest.mark.parametrize(
    "value,error",
    [
        (1_000_001, "min_clients 1000001 must be less than"),
        ("x", "invalid min_clients 'x'"),
        (True, "invalid min_clients True"),
        (False, "invalid min_clients False"),
        (float("inf"), "invalid min_clients inf"),
    ],
)
def test_invalid_meta_props_min_clients_is_rejected_before_launch(monkeypatch, tmp_path, value, error):
    recipe = _recipe(monkeypatch)
    recipe.finalize().job.meta_props = {"min_clients": value}
    with patch.object(SimEnv, "deploy", autospec=True) as launch:
        with pytest.raises(ValueError, match=error):
            recipe.run(_env(tmp_path, num_clients=2))
    launch.assert_not_called()


def test_none_configured_min_clients_is_preserved_during_planned_run(monkeypatch, tmp_path):
    recipe = _recipe(monkeypatch)
    job_config = recipe.finalize().job
    job_config.min_clients = None
    seen = {}
    _run(recipe, _env(tmp_path, num_clients=2), lambda job: seen.setdefault("min_clients", job.job.min_clients))
    assert seen["min_clients"] is None
    assert job_config.min_clients is None


@pytest.mark.parametrize("fail", [False, True])
def test_existing_server_props_are_kept_and_restored(monkeypatch, tmp_path, fail):
    recipe = _recipe(monkeypatch)
    recipe.set_server_prop("tag", "x")
    controller = _controller(recipe.finalize())
    original = controller.props
    seen = {}

    def observe(job):
        seen.update(_controller(job).props)
        if fail:
            raise RuntimeError("deploy failed")

    if fail:
        with pytest.raises(RuntimeError, match="deploy failed"):
            _run(recipe, _env(tmp_path), observe)
    else:
        _run(recipe, _env(tmp_path), observe)
    assert seen["tag"] == "x" and SIMULATION_PLAN_PROP in seen
    assert controller.props is original and original == {"tag": "x"}


def test_failed_deployment_restores_state(monkeypatch, tmp_path):
    recipe = _recipe(monkeypatch)
    seen = {}

    def fail(job):
        seen["path"] = _plan_prop(job)
        raise RuntimeError("deploy failed")

    with pytest.raises(RuntimeError, match="deploy failed"):
        _run(recipe, _env(tmp_path), fail)
    assert _plan_prop(recipe.finalize()) is None
    assert not os.path.exists(seen["path"])
    assert recipe.finalize().job.min_clients == 2


@pytest.mark.parametrize("via_execute", [False, True])
def test_recipe_has_no_plan_and_exports_the_live_job(monkeypatch, tmp_path, caplog, via_execute):
    with pytest.raises(TypeError, match="simulation_plan"):
        _recipe(monkeypatch, simulation_plan=FIXED_PLAN)
    recipe = _recipe(monkeypatch)
    job_dir = tmp_path / "job"
    with caplog.at_level("WARNING"):
        if via_execute:
            # `python job.py --export` with a planned FedBuffSimEnv exports without deploying.
            with patch("nvflare.recipe.spec._args._peek_recipe_args", return_value=(True, str(job_dir))):
                with pytest.raises(SystemExit):
                    recipe.execute(_env(tmp_path))
        else:
            recipe.export(str(job_dir))
    assert "plan" not in caplog.text
    assert "logical_sequence" not in _job_text(job_dir)
    assert _job_meta(job_dir)["min_clients"] == 2


def test_simulation_plan_argument_types(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(FIXED_PLAN))
    assert _env(tmp_path, simulation_plan=str(path)).simulation_plan == FIXED_PLAN
    assert _env(tmp_path, simulation_plan=path).simulation_plan == FIXED_PLAN
    assert _env(tmp_path, simulation_plan=None).simulation_plan is None
    with pytest.raises(TypeError, match="dictionary, a JSON file path"):
        _env(tmp_path, simulation_plan=[FIXED_PLAN])
    with pytest.raises(ValueError):
        _env(tmp_path, simulation_plan={"format_version": 1, "unknown": {}})
    # Every other SimEnv argument passes through.
    env = FedBuffSimEnv(clients=["x", "y"], num_threads=1, workspace_root=str(tmp_path), simulation_plan=FIXED_PLAN)
    assert (env.num_clients, env.clients, env.num_threads) == (2, ["x", "y"], 1)


def test_plan_strings_reach_the_server_unchanged(monkeypatch, tmp_path):
    # Outside the job configuration, names that look like config variables are not rewritten.
    plan = {
        "format_version": 1,
        "async_execution": {"logical_sequence": ["{SITE_NAME}", "b"], "arrival_sequence": [0, 1]},
    }
    seen = {}

    def observe(job):
        with open(_plan_prop(job), encoding="utf-8") as stream:
            seen["plan"] = json.load(stream)

    _run(_recipe(monkeypatch), _env(tmp_path, simulation_plan=plan), observe)
    assert seen["plan"]["async_execution"]["logical_sequence"] == ["{SITE_NAME}", "b"]


def test_workflow_builds_runtime_from_the_plan_file(monkeypatch, tmp_path):
    workflow = _recipe(monkeypatch).server
    run_dir = tmp_path / "simulate_job"
    fl_ctx = SimpleNamespace(
        get_engine=lambda: SimpleNamespace(get_workspace=lambda: SimpleNamespace(get_run_dir=lambda _: str(run_dir))),
        get_job_id=lambda: "simulate_job",
        get_prop=lambda key, default=None: key == FLContextKey.SIMULATE_MODE or default,
    )
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(FIXED_PLAN))
    # Without the launch's plan property the workflow runs live, whatever the environment holds.
    monkeypatch.setenv("NVFLARE_FEDBUFF_SIMULATION_PLAN", str(plan_file))
    assert workflow._create_plan_runtime(fl_ctx, None) is None
    assert not (run_dir / "simulation").exists()

    runtime = workflow._create_plan_runtime(fl_ctx, str(plan_file))
    assert runtime.trace_dir == run_dir / "simulation"
    assert json.loads((run_dir / "simulation" / SIMULATION_PLAN_FILE).read_text()) == FIXED_PLAN


def test_poc_and_production_servers_ignore_the_plan_property(monkeypatch, tmp_path, caplog):
    # Only the simulator marks the server job context as simulated; elsewhere the workflow runs live.
    workflow = _recipe(monkeypatch).server
    run_dir = tmp_path / "job"
    fl_ctx = SimpleNamespace(
        get_engine=lambda: SimpleNamespace(get_workspace=lambda: SimpleNamespace(get_run_dir=lambda _: str(run_dir))),
        get_job_id=lambda: "job",
        get_prop=lambda key, default=None: default,
    )
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(FIXED_PLAN))

    assert workflow._create_plan_runtime(fl_ctx, str(plan_file)) is None
    assert "simulation plans run only in the simulator" in caplog.text
    assert not (run_dir / "simulation").exists()


class _ClockObserver(_Observer):
    def __init__(self):
        super().__init__()
        self.calls = []

    def on_time(self, instant):
        self.calls.append(("time", instant))

    def on_model(self, model, version):
        super().on_model(model, version)
        self.calls.append(("model", version))

    def on_finish(self, model, version):
        super().on_finish(model, version)
        self.calls.append(("finish", version))


def test_workflow_sends_start_and_horizon_times(tmp_path):
    # The second upload lands after the horizon, so the replay stops at the horizon
    # without an event there; only the workflow's final on_time reports it.
    plan = {
        "format_version": 1,
        "async_execution": {
            "logical_sequence": ["a", "b"],
            "timing": {
                "starts": [0, 0],
                "delays": [{"download": 0, "train": 1, "upload": 0}, {"download": 0, "train": 10, "upload": 0}],
                "horizon": 7,
            },
        },
    }
    observer = _ClockObserver()
    runtime = SimulationPlanRuntime(plan, tmp_path)
    _execute(observer, [_Client(), _Client()], runtime=runtime, num_rounds=2, concurrency=2, buffer_size=1)
    assert observer.calls[:2] == [("time", 0.0), ("model", 0)]
    assert observer.calls[-2:] == [("time", 7), ("finish", observer.finish_version)]


def test_fixed_plan_sends_no_virtual_time(tmp_path):
    observer = _ClockObserver()
    runtime = SimulationPlanRuntime(FIXED_PLAN, tmp_path)
    _execute(observer, [_Client(), _Client()], runtime=runtime, num_rounds=2, concurrency=2, buffer_size=1)
    assert not [call for call in observer.calls if call[0] == "time"]


def test_setup_failure_still_finalizes_the_run_record(monkeypatch, tmp_path):
    def fail(self):
        raise RuntimeError("model load failed")

    monkeypatch.setattr(recipe_test._ModelLoader, "load_model", fail)
    runtime = SimulationPlanRuntime(FIXED_PLAN, tmp_path)
    with pytest.raises(RuntimeError, match="model load failed"):
        _execute(_Observer(), [_Client(), _Client()], runtime=runtime, num_rounds=2, concurrency=2, buffer_size=1)
    record = json.loads((tmp_path / "run.jsonl").read_text())
    assert record["logical_trace_verified"] is None
