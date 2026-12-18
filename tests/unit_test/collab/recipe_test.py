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

import importlib
import json
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

import pytest

from nvflare.apis.analytix import ANALYTIC_EVENT_TYPE
from nvflare.app_common.widgets.convert_to_fed_event import ConvertToFedEvent
from nvflare.collab import CollabRecipe, collab
from nvflare.collab.api import ClientApp, ModuleWrapper, ServerApp
from nvflare.collab.api.decorators import supports_context
from nvflare.recipe import add_experiment_tracking


@collab.main
def module_run():
    return None


@collab.publish
def module_train(value):
    return value


def _make_module(name):
    module = ModuleType(name)
    module.value = None

    @collab.init
    def initialize_value():
        module.value = "initialized"

    @collab.final
    def clear_value():
        module.value = None

    @collab.main
    def run():
        return None

    @collab.publish
    def train(value):
        return value

    module.initialize_value = initialize_value
    module.clear_value = clear_value
    module.run = run
    module.train = train
    return module


@pytest.mark.parametrize("job_name", ["", " "])
def test_recipe_rejects_empty_job_name(job_name):
    with pytest.raises(ValueError, match="job_name must not be empty"):
        CollabRecipe(job_name=job_name)


@pytest.mark.parametrize("per_site", [False, True])
def test_client_defaults_update_prepared_executors_without_overwriting_site_values(per_site):
    module = _make_module("late_defaults_module")
    recipe = CollabRecipe(job_name="late_defaults", server=module, client=module)
    if per_site:
        recipe.set_per_site_config({"site-1": {"interval": 3}, "site-2": {"other": 1}})
    recipe.set_client_prop("interval", 7)
    recipe.add_client_config({"format_version": 2})
    recipe.set_client_prop("interval", 0)
    recipe.set_client_prop("enabled", True)
    job = recipe.finalize()

    expected = {"site-1": 3, "site-2": 0} if per_site else {"@ALL": 0}
    for site, interval in expected.items():
        props = job._deploy_map[site].app_config.executors[0].executor.props
        assert props["enabled"] is True
        assert props["interval"] == interval


def test_recipe_uses_caller_module_for_missing_server_and_client():
    explicit_module = _make_module("explicit_recipe_module")

    recipe = CollabRecipe(job_name="default_recipe_apps_test")
    assert recipe.server_app.obj.module_name == __name__
    assert recipe.client_app.obj.module_name == __name__

    recipe = CollabRecipe(job_name="default_recipe_server_test", client=explicit_module)
    assert recipe.server_app.obj.module_name == __name__
    assert recipe.client_app.obj.module_name == "explicit_recipe_module"

    recipe = CollabRecipe(job_name="default_recipe_client_test", server=explicit_module)
    assert recipe.server_app.obj.module_name == "explicit_recipe_module"
    assert recipe.client_app.obj.module_name == __name__


def test_apps_automatically_wrap_primary_and_named_modules():
    main_module = _make_module("main_app_module")
    extra_module = _make_module("extra_app_module")

    server_app = ServerApp(main_module)
    client_app = ClientApp(main_module)
    server_app.add_collab_object("extra", extra_module)
    client_app.add_collab_object("extra", extra_module)

    assert isinstance(server_app.obj, ModuleWrapper)
    assert isinstance(client_app.obj, ModuleWrapper)
    assert isinstance(server_app.get_collab_objects()["extra"], ModuleWrapper)
    assert isinstance(client_app.get_collab_objects()["extra"], ModuleWrapper)
    assert [name for name, _ in server_app.mains] == ["run"]
    assert client_app.get_collab_interface()["client"] == {
        "train": [{"name": "value", "kind": "POSITIONAL_OR_KEYWORD", "required": True}]
    }

    context = server_app.new_context("server", "server")
    server_app.initialize(context)
    assert main_module.value == "initialized"
    server_app.finalize(context)
    assert main_module.value is None


def test_server_app_requires_exactly_one_main_function():
    no_main_module = ModuleType("no_main_module")
    with pytest.raises(ValueError, match=r"exactly one @collab\.main function but got 0"):
        ServerApp(no_main_module)

    multiple_main_module = _make_module("multiple_main_module")

    @collab.main
    def run_again():
        return None

    multiple_main_module.run_again = run_again
    with pytest.raises(ValueError, match=r"exactly one @collab\.main function but got 2"):
        ServerApp(multiple_main_module)


def test_module_main_wrapper_forwards_context():
    module = ModuleType("context_main_module")
    received = []

    @collab.main
    def run(context):
        received.append(context)

    module.run = run
    app = ServerApp(module)
    _, main_func = app.mains[0]
    context = object()

    assert supports_context(main_func)
    main_func(context=context)
    assert received == [context]


def test_app_runs_multiple_init_functions_in_name_order():
    calls = []
    module = ModuleType("multiple_init_module")

    @collab.init
    def init_second():
        calls.append("second")

    @collab.init
    def init_first():
        calls.append("first")

    module.init_second = init_second
    module.init_first = init_first

    app = ClientApp(module)
    app.initialize(app.new_context("site-1", "site-1"))

    assert calls == ["first", "second"]


def test_recipe_accepts_modules_for_all_collab_objects():
    main_module = _make_module("main_recipe_module")
    extra_module = _make_module("extra_recipe_module")

    recipe = CollabRecipe(
        job_name="module_recipe_test",
        server=main_module,
        client=main_module,
        server_objects={"extra": extra_module},
        client_objects={"extra": extra_module},
    )

    assert isinstance(recipe.server, ModuleWrapper)
    assert isinstance(recipe.client, ModuleWrapper)
    assert isinstance(recipe.server_objects["extra"], ModuleWrapper)
    assert isinstance(recipe.client_objects["extra"], ModuleWrapper)


def test_recipe_materializes_only_each_sites_config_into_targeted_executor_props():
    module = _make_module("per_site_config_module")
    recipe = CollabRecipe(job_name="per_site_config_test", server=module, client=module)
    config = {
        "site-1": {"learning_rate": 0.01},
        "site-2": {"learning_rate": 0.02},
    }

    recipe.set_per_site_config(config)
    recipe.set_client_prop("shared", "value")
    config["site-1"]["learning_rate"] = 1.0

    job = recipe.finalize()

    assert "@ALL" not in job._deploy_map
    site_1_executor = job._deploy_map["site-1"].app_config.executors[0].executor
    site_2_executor = job._deploy_map["site-2"].app_config.executors[0].executor
    assert site_1_executor.props == {"shared": "value", "learning_rate": 0.01}
    assert site_2_executor.props == {"shared": "value", "learning_rate": 0.02}
    assert "__per_site_config__" not in site_1_executor.props
    assert "__per_site_config__" not in site_2_executor.props


class _TrackingApp:
    @collab.main
    def run(self):
        pass

    @collab.publish
    def train(self):
        pass


@pytest.mark.parametrize("tracking_first", [False, True])
@pytest.mark.parametrize(
    "tracker,receiver",
    [("tensorboard", "TBAnalyticsReceiver"), ("mlflow", "MLflowReceiver"), ("wandb", "WandBReceiver")],
)
def test_tracking_export_preserves_properties_and_places_each_component_once(
    tracker, receiver, tracking_first, tmp_path
):
    spec = find_spec(tracker)
    if spec is None or spec.origin is None:
        pytest.skip(f"{tracker} not installed")
    config = {
        "mlflow": {"buffer_flush_time": 3},
        "wandb": {"wandb_args": {"project": "test", "name": "test", "job_type": "train"}},
    }.get(tracker)
    recipe = CollabRecipe("tracking", server=_TrackingApp(), client=_TrackingApp())
    recipe.set_per_site_config({"site-1": {"rate": 0.1}, "site-2": {}})
    if not tracking_first:
        recipe.set_client_prop("rate", 0.2)
    for clients in (["site-1"], None):
        add_experiment_tracking(recipe, tracker, config, clients=clients, client_metrics="client")
        add_experiment_tracking(recipe, tracker, config, clients=clients, client_metrics="server")
    if tracking_first:
        recipe.set_client_prop("rate", 0.2)
    recipe.export(str(tmp_path))

    root = tmp_path / "tracking"
    server = json.loads((root / "app_server/config/config_fed_server.json").read_text())
    receivers = [c for c in server["components"] if c["path"].endswith(f".{receiver}")]
    assert len(receivers) == 1
    if tracker != "tensorboard":
        assert receivers[0]["args"]["track_server"] is True
    if tracker == "mlflow":
        assert receivers[0]["args"]["buffer_flush_time"] == 3
    assert set(receivers[0]["args"]["events"]) == {ANALYTIC_EVENT_TYPE, f"fed.{ANALYTIC_EVENT_TYPE}"}
    for site, rate in (("site-1", 0.1), ("site-2", 0.2)):
        client = json.loads((root / f"app_{site}/config/config_fed_client.json").read_text())
        assert client["executors"][0]["executor"]["args"]["props"] == {"rate": rate}
        components = [c["path"].split(".")[-1] for c in client["components"]]
        assert components.count(receiver) == components.count("ConvertToFedEvent") == 1
        route = client["components"][components.index("ConvertToFedEvent")]["args"]
        assert route["events_to_convert"] == [ANALYTIC_EVENT_TYPE]
        assert client["components"][components.index(receiver)]["args"]["events"] == [ANALYTIC_EVENT_TYPE]


@pytest.mark.skipif(find_spec("tensorboard") is None, reason="TensorBoard not installed")
@pytest.mark.parametrize("client_metrics", ["client", "server"])
@pytest.mark.parametrize("existing_route", [False, True])
def test_tracking_export_forwards_only_when_requested_and_preserves_routes(client_metrics, existing_route, tmp_path):
    recipe = CollabRecipe("placement", server=_TrackingApp(), client=_TrackingApp())
    recipe.set_per_site_config({"site-1": {}, "site-2": {}})
    if existing_route:
        recipe._job.to(ConvertToFedEvent([ANALYTIC_EVENT_TYPE]), "site-1", id="existing")
    add_experiment_tracking(recipe, "tensorboard", client_metrics=client_metrics, clients=["site-1"])
    recipe.export(str(tmp_path))

    root = tmp_path / "placement"
    server = json.loads((root / "app_server/config/config_fed_server.json").read_text())
    receivers = [c for c in server["components"] if c["path"].endswith(".TBAnalyticsReceiver")]
    assert len(receivers) == int(client_metrics == "server")

    for site in ("site-1", "site-2"):
        client = json.loads((root / f"app_{site}/config/config_fed_client.json").read_text())
        receivers = [c for c in client["components"] if c["path"].endswith(".TBAnalyticsReceiver")]
        routes = [c for c in client["components"] if c["path"].endswith(".ConvertToFedEvent")]
        assert len(receivers) == int(site == "site-1" and client_metrics == "client")
        assert len(routes) == int(site == "site-1" and (existing_route or client_metrics == "server"))
        if routes:
            assert routes[0]["id"] == ("existing" if existing_route else "event_to_fed")
            assert routes[0]["args"]["events_to_convert"] == [ANALYTIC_EVENT_TYPE]


@pytest.mark.parametrize("tracker", ["mlflow", "wandb"])
def test_explicit_legacy_events_do_not_opt_in_to_server_capture(tracker):
    spec = find_spec(tracker)
    if spec is None or spec.origin is None:
        pytest.skip(f"{tracker} not installed")
    recipe = CollabRecipe("legacy", server=_TrackingApp(), client=_TrackingApp())
    config = {"events": [ANALYTIC_EVENT_TYPE, f"fed.{ANALYTIC_EVENT_TYPE}"]}
    if tracker == "wandb":
        config["wandb_args"] = {"project": "test", "name": "test", "job_type": "train"}
    add_experiment_tracking(recipe, tracker, config)
    receiver = recipe._job._deploy_map["server"].app_config.components["receiver"]
    assert receiver.events == config["events"]
    assert receiver.track_server is False


def test_exported_module_package_imports_in_clean_process(tmp_path, monkeypatch):
    source_root = tmp_path / "source"
    package = source_root / "collab_export_pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "helper.py").write_text("VALUE = 42\n", encoding="utf-8")
    (package / "app.py").write_text(
        "from nvflare.collab import collab\n"
        "from .helper import VALUE\n"
        "@collab.main\n"
        "def run():\n"
        "    return VALUE\n"
        "@collab.publish\n"
        "def train():\n"
        "    return VALUE\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(source_root))
    module = importlib.import_module("collab_export_pkg.app")
    export_root = tmp_path / "export"

    CollabRecipe("package_export_test", server=module, client=module).export(str(export_root))

    custom_dir = export_root / "package_export_test" / "app" / "custom"
    assert (custom_dir / "collab_export_pkg" / "__init__.py").is_file()
    assert (custom_dir / "collab_export_pkg" / "helper.py").is_file()
    assert (custom_dir / "collab_export_pkg" / "app.py").is_file()
    repo_root = Path(__file__).resolve().parents[3]
    code = (
        "import pathlib, sys; "
        "sys.path.insert(0, sys.argv[1]); "
        "sys.path.insert(0, sys.argv[2]); "
        "import collab_export_pkg.app as app; "
        "assert app.VALUE == 42; "
        "assert pathlib.Path(app.__file__).is_relative_to(pathlib.Path(sys.argv[1]))"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(custom_dir), str(repo_root)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
