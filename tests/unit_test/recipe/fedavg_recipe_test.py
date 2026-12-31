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

import importlib.util
import inspect
import json
import sys
import warnings
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from nvflare.apis.dxo import DataKind
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.job_def import ALL_SITES, SERVER_SITE_NAME, JobMetaKey
from nvflare.app_common.abstract.fl_model import FLModel
from nvflare.app_common.abstract.model_locator import ModelLocator
from nvflare.app_common.abstract.model_persistor import ModelPersistor
from nvflare.app_common.aggregators import InTimeAccumulateWeightedAggregator
from nvflare.app_common.aggregators.model_aggregator import ModelAggregator
from nvflare.app_common.app_constant import DefaultCheckpointFileName
from nvflare.app_common.np.recipes import NumpyFedAvgRecipe
from nvflare.app_common.widgets.intime_model_selector import IntimeModelSelector
from nvflare.app_common.widgets.metrics_artifact_writer import MetricsArtifactWriter
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.app_opt.sklearn.recipes import KMeansFedAvgRecipe, SklearnFedAvgRecipe, SVMFedAvgRecipe
from nvflare.client.config import ExchangeFormat, TransferType
from nvflare.fuel.utils.secret_utils import UnsupportedSecretRefWarning
from nvflare.job_config.base_fed_job import BaseFedJob
from nvflare.recipe import set_per_site_config, set_recipe_meta
from nvflare.recipe.fedavg import FedAvgRecipe as BaseFedAvgRecipe

_TF_FEDAVG_RECIPE_MODULE = "_nvflare_tf_fedavg_recipe_for_test"


class SimpleTestModel(nn.Module):
    """A simple PyTorch model for testing purposes."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(10, 10)

    def forward(self, x):
        x = self.lin(x)
        return x


class MyAggregator(ModelAggregator):
    """Custom aggregator for testing FedAvgRecipe with custom aggregator support."""

    def __init__(self):
        super().__init__()
        self.sum = {}
        self.count = 0

    def accept_model(self, model: FLModel):
        """Accept submitted model and add to the sum."""
        self.info(f"##### MyAggregator: Accepting model with {len(model.params)} variables #####")
        for key, value in model.params.items():
            if key not in self.sum:
                self.sum[key] = 0
            self.sum[key] += value
        self.count += 1

    def aggregate_model(self) -> FLModel:
        """Aggregate the collected models."""
        self.info(f"##### MyAggregator: Aggregating {self.count} models #####")

        # compute the average
        for key in self.sum:
            self.sum[key] = self.sum[key] / self.count

        return FLModel(params=self.sum)

    def reset_stats(self):
        """Reset the aggregator state."""
        self.info("##### MyAggregator: Resetting #####")
        # reset the sum and count
        self.sum = {}
        self.count = 0


class InvalidAggregator:
    """Invalid aggregator that doesn't inherit from Aggregator."""

    def __init__(self):
        pass


class CustomMetricSelector(FLComponent):
    def __init__(self, key_metric):
        super().__init__()
        self.key_metric = key_metric


class DummyPersistor(ModelPersistor):
    """Minimal ModelPersistor used to test custom persistor wiring."""

    def load_model(self, fl_ctx):
        return {}

    def save_model(self, model, fl_ctx):
        return None


class DummyLocator(ModelLocator):
    """Minimal ModelLocator used to test explicit locator registration."""

    def get_model_names(self, fl_ctx):
        return []

    def locate_model(self, model_name, fl_ctx):
        return None


@pytest.fixture
def mock_file_system():
    """Mock file system operations for all tests."""
    with patch("os.path.isfile", return_value=True), patch("os.path.exists", return_value=True):
        yield


@pytest.fixture
def custom_aggregator():
    """Create a custom aggregator for testing."""
    return MyAggregator()


@pytest.fixture
def simple_model():
    """Create a simple test model."""
    return SimpleTestModel()


@pytest.fixture
def base_recipe_params():
    """Base parameters for creating FedAvgRecipe instances."""
    return {
        "train_script": "mock_train_script.py",
        "train_args": "--epochs 10",
        "min_clients": 2,
        "num_rounds": 5,
    }


def assert_recipe_basics(recipe, expected_name, expected_params):
    """Helper to assert basic recipe properties."""
    assert recipe.name == expected_name
    assert recipe.train_script == expected_params.get("train_script", "mock_train_script.py")
    assert recipe.train_args == expected_params.get("train_args", "--epochs 10")
    assert recipe.min_clients == expected_params.get("min_clients", 2)
    assert recipe.num_rounds == expected_params.get("num_rounds", 5)
    assert recipe._job is not None
    assert recipe._job.name == expected_name


def get_model_selector(recipe):
    server_app = recipe._job._deploy_map[SERVER_SITE_NAME]
    return server_app.app_config.components.get("model_selector")


def get_server_component(recipe, component_id):
    server_app = recipe._job._deploy_map[SERVER_SITE_NAME]
    return server_app.app_config.components.get(component_id)


def get_server_component_from_job(job, component_id):
    server_app = job._deploy_map[SERVER_SITE_NAME]
    return server_app.app_config.components.get(component_id)


def get_server_controller(recipe):
    server_app = recipe._job._deploy_map[SERVER_SITE_NAME]
    return server_app.app_config.workflows[0].controller


def get_client_executor(recipe, site_name):
    client_app = recipe._job._deploy_map[site_name]
    return client_app.app_config.executors[0].executor


def load_tf_fedavg_recipe(monkeypatch):
    """Load only tf/recipes/fedavg.py so this unit test does not require TensorFlow."""
    fake_tf_model_module = ModuleType("nvflare.app_opt.tf.job_config.model")
    fake_tf_model_module.TFModel = object
    monkeypatch.setitem(sys.modules, "nvflare.app_opt.tf.job_config.model", fake_tf_model_module)

    module_path = Path(__file__).parents[3] / "nvflare" / "app_opt" / "tf" / "recipes" / "fedavg.py"
    spec = importlib.util.spec_from_file_location(_TF_FEDAVG_RECIPE_MODULE, module_path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _TF_FEDAVG_RECIPE_MODULE, module)
    spec.loader.exec_module(module)
    return module.FedAvgRecipe


def _get_train_executor_config(client_config):
    for executor_entry in client_config.get("executors", []):
        executor = executor_entry["executor"]
        if executor.get("path", "").endswith(".ClientAPIExecutor"):
            return executor_entry["executor"]
    raise AssertionError("ClientAPIExecutor not found in exported client config")


class TestFedAvgRecipe:
    def test_class_docstrings_are_preserved(self):
        assert BaseFedAvgRecipe.__doc__
        assert FedAvgRecipe.__doc__

    def test_export_keeps_local_torch_helper_and_omits_installed_torch(self, tmp_path):
        train_script = tmp_path / "train.py"
        train_script.write_text("from torch import LOCAL_VALUE\n")
        helper = tmp_path / "torch.py"
        helper.write_text("LOCAL_VALUE = 1\n")
        recipe = FedAvgRecipe(model=nn.Linear(2, 1), min_clients=2, train_script=str(train_script))
        export_dir = tmp_path / "export"

        recipe.export(str(export_dir))

        app = export_dir / recipe.name / "app"
        custom = app / "custom"
        assert (custom / "torch.py").read_text() == helper.read_text()
        assert {path.name for path in custom.iterdir()} == {"train.py", "torch.py"}
        config = json.loads((app / "config" / "config_fed_server.json").read_text())
        persistor = next(component for component in config["components"] if component["id"] == "persistor")
        assert persistor["args"]["model"]["path"] == "torch.nn.modules.linear.Linear"

    @pytest.mark.parametrize(
        "command",
        [
            "env API_TOKEN=${secret:API_TOKEN} python3 -u",
            ["env", "API_TOKEN=${secret:API_TOKEN}", "python3", "-u"],
        ],
    )
    def test_external_command_secret_ref_is_supported(
        self, mock_file_system, base_recipe_params, simple_model, command
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            recipe = FedAvgRecipe(
                name="command_secret_ref",
                model=simple_model,
                **base_recipe_params,
            )
            set_per_site_config(
                recipe,
                {
                    "site-1": {
                        "launch_external_process": True,
                        "command": command,
                    },
                    "site-2": {},
                },
            )
        assert not any(issubclass(warning.category, UnsupportedSecretRefWarning) for warning in caught)

    def test_pre_tokenized_train_args_with_secret_refs_are_supported(
        self, mock_file_system, base_recipe_params, simple_model
    ):
        params = {**base_recipe_params, "train_args": ["--api-key", "${secret:DEFAULT_API_KEY}"]}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            recipe = FedAvgRecipe(name="argv_secret_ref", model=simple_model, **params)
            set_per_site_config(
                recipe,
                {
                    "site-1": {"train_args": ["--api-key", "${secret:SITE_API_KEY}"]},
                    "site-2": {},
                },
            )
            recipe._ensure_client_apps_prepared()
        assert not any(issubclass(warning.category, UnsupportedSecretRefWarning) for warning in caught)

        assert get_client_executor(recipe, "site-1")._task_script_args == [
            "--api-key",
            "${secret:SITE_API_KEY}",
        ]
        assert get_client_executor(recipe, "site-2")._task_script_args == [
            "--api-key",
            "${secret:DEFAULT_API_KEY}",
        ]

    @pytest.mark.parametrize("bad_args", [("--epochs", "3"), {"--epochs", "3"}, b"--epochs 3"])
    def test_top_level_train_args_rejects_non_list_sequences(
        self, mock_file_system, base_recipe_params, simple_model, bad_args
    ):
        params = {**base_recipe_params, "train_args": bad_args}

        with pytest.raises(ValueError, match="train_args must be a string or list of strings"):
            FedAvgRecipe(name="invalid_argv", model=simple_model, **params)

    def test_top_level_train_args_rejects_non_string_argv_element(
        self, mock_file_system, base_recipe_params, simple_model
    ):
        params = {**base_recipe_params, "train_args": ["--epochs", 3]}

        with pytest.raises(ValueError, match="train_args argv must contain only strings"):
            FedAvgRecipe(name="invalid_argv_element", model=simple_model, **params)

    def test_top_level_command_accepts_argv_and_rejects_tuple(self, mock_file_system, base_recipe_params, simple_model):
        recipe = FedAvgRecipe(
            name="command_argv",
            model=simple_model,
            command=["python3", "-u"],
            **base_recipe_params,
        )

        assert recipe.command == ["python3", "-u"]
        with pytest.raises(ValueError, match="command must be a string or list of strings"):
            FedAvgRecipe(
                name="invalid_command_argv",
                model=simple_model,
                command=("python3", "-u"),
                **base_recipe_params,
            )

    """Test cases for FedAvgRecipe class."""

    def test_default_aggregator_initialization(self, mock_file_system, base_recipe_params, simple_model):
        """Test FedAvgRecipe initialization with default (built-in) aggregation."""
        recipe = FedAvgRecipe(name="test_fedavg", model=simple_model, **base_recipe_params)

        assert_recipe_basics(recipe, "test_fedavg", base_recipe_params)
        assert recipe.model == simple_model
        # When no aggregator is passed, built-in weighted averaging is used
        assert recipe.aggregator is None

    def test_set_per_site_config_prepares_site_runners_before_client_customization(
        self, mock_file_system, base_recipe_params, simple_model
    ):
        recipe = FedAvgRecipe(name="test_helper_per_site", model=simple_model, **base_recipe_params)
        config = {
            "site-1": {"train_args": "--epochs 1"},
            "site-2": {},
        }

        assert recipe._job.clients == []
        set_per_site_config(recipe, config)

        assert recipe.configured_sites() == ["site-1", "site-2"]
        assert recipe._job.clients == []

        recipe.add_client_config({"configured": True})

        assert recipe._job.clients == ["site-1", "site-2"]
        assert ALL_SITES not in recipe._job._deploy_map
        assert get_client_executor(recipe, "site-1")._task_script_args == "--epochs 1"
        assert get_client_executor(recipe, "site-2")._task_script_args == "--epochs 10"

    def test_external_command_fills_explicit_multinode_launcher_block(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "qa_client.py").write_text("# test trainer\n")
        recipe = FedAvgRecipe(
            name="test_multinode_command",
            model={"class_path": "model.SimpleNetwork", "args": {}},
            train_script="qa_client.py",
            min_clients=1,
            num_rounds=1,
            launch_external_process=True,
            command="python3 -m nvflare.app_opt.pt.torchrun_node --nproc-per-node=1",
        )
        launcher_spec = {
            "site-multi": {"slurm": {"nodes": 2, "gpus_per_node": 1}},
            "site-single": {"slurm": {"nodes": 1, "gpus_per_node": 1}},
        }
        set_recipe_meta(recipe, JobMetaKey.JOB_LAUNCHER_SPEC, launcher_spec)

        recipe.export(str(tmp_path / "export"))

        exported_meta = json.loads((tmp_path / "export" / recipe.name / "meta.json").read_text())
        exported_spec = exported_meta[JobMetaKey.JOB_LAUNCHER_SPEC.value]
        assert exported_spec["site-multi"]["slurm"]["additional_node_command"] == (
            "python3 -m nvflare.app_opt.pt.torchrun_node --nproc-per-node=1 custom/qa_client.py"
        )
        assert "additional_node_command" not in exported_spec["site-single"]["slurm"]

    def test_set_per_site_config_snapshots_overrides_before_deferred_preparation(
        self, mock_file_system, base_recipe_params, simple_model
    ):
        recipe = FedAvgRecipe(name="test_helper_snapshot", model=simple_model, **base_recipe_params)
        config = {"site-1": {"train_args": "--epochs 1"}, "site-2": {}}

        set_per_site_config(recipe, config)
        config["site-1"]["train_args"] = "--epochs 99"

        recipe._ensure_client_apps_prepared()

        assert get_client_executor(recipe, "site-1")._task_script_args == "--epochs 1"

    def test_set_per_site_config_snapshots_argv_before_deferred_preparation(
        self, mock_file_system, base_recipe_params, simple_model
    ):
        recipe = FedAvgRecipe(name="test_helper_argv_snapshot", model=simple_model, **base_recipe_params)
        train_args = ["--data-root", "/data/site-1"]

        set_per_site_config(recipe, {"site-1": {"train_args": train_args}, "site-2": {}})
        train_args[-1] = "/changed"
        train_args.append("--leaked")
        recipe._ensure_client_apps_prepared()

        assert get_client_executor(recipe, "site-1")._task_script_args == ["--data-root", "/data/site-1"]

    def test_set_per_site_config_rejects_invalid_argv_immediately(
        self, mock_file_system, base_recipe_params, simple_model
    ):
        recipe = FedAvgRecipe(name="test_invalid_site_argv", model=simple_model, **base_recipe_params)

        with pytest.raises(ValueError, match="train_args argv must contain only strings"):
            set_per_site_config(recipe, {"site-1": {"train_args": ["--epochs", 3]}, "site-2": {}})

    def test_per_site_launch_timeout_none_disables_timeout(self, mock_file_system, base_recipe_params, simple_model):
        recipe = FedAvgRecipe(
            name="test_per_site_launch_timeout",
            model=simple_model,
            launch_external_process=True,
            launch_timeout=120.0,
            **base_recipe_params,
        )
        set_per_site_config(recipe, {"site-1": {"launch_timeout": None}, "site-2": {}})

        recipe._ensure_client_apps_prepared()

        assert get_client_executor(recipe, "site-1")._launch_timeout is None
        assert get_client_executor(recipe, "site-2")._launch_timeout == 120.0

    def test_legacy_constructor_config_delegates_to_helper(self, mock_file_system, base_recipe_params, simple_model):
        config = {"site-1": {"train_args": "--epochs 1"}, "site-2": {}}

        with pytest.warns(FutureWarning, match="set_per_site_config"):
            recipe = FedAvgRecipe(
                name="test_legacy_per_site",
                model=simple_model,
                per_site_config=config,
                **base_recipe_params,
            )

        assert recipe.configured_sites() == ["site-1", "site-2"]
        assert recipe._job.clients == []
        recipe._ensure_client_apps_prepared()
        assert recipe._job.clients == ["site-1", "site-2"]
        assert get_client_executor(recipe, "site-1")._task_script_args == "--epochs 1"

    def test_failed_per_site_config_leaves_topology_unprepared_and_can_retry(
        self, mock_file_system, base_recipe_params, simple_model
    ):
        recipe = FedAvgRecipe(name="test_per_site_rollback", model=simple_model, **base_recipe_params)

        with pytest.raises(ValueError, match="Framework invalid unsupported"):
            set_per_site_config(recipe, {"site-1": {}, "site-2": {"framework": "invalid"}})

        assert recipe._job.clients == []
        assert recipe.configured_sites() == []
        assert recipe.per_site_config is None

        set_per_site_config(recipe, {"site-1": {}, "site-2": {}})
        assert recipe._job.clients == []
        recipe._ensure_client_apps_prepared()
        assert recipe._job.clients == ["site-1", "site-2"]

    def test_pt_constructor_does_not_expose_fedprox_mu(self):
        assert "fedprox_mu" not in inspect.signature(FedAvgRecipe).parameters

    def test_tensor_disk_offload_warns_when_server_format_is_not_pytorch(
        self, mock_file_system, base_recipe_params, simple_model
    ):
        """Tensor disk offload only applies to PyTorch tensor payloads."""
        with pytest.warns(UserWarning, match="only applies to streamed PyTorch tensors"):
            FedAvgRecipe(
                name="test_fedavg_offload_numpy_warning",
                model=simple_model,
                server_expected_format=ExchangeFormat.NUMPY,
                enable_tensor_disk_offload=True,
                **base_recipe_params,
            )

    def test_key_metric_passthrough_pt(self, mock_file_system, base_recipe_params, simple_model):
        key_metric = "val_auc"
        recipe = FedAvgRecipe(
            name="test_fedavg_key_metric", model=simple_model, key_metric=key_metric, **base_recipe_params
        )

        model_selector = get_model_selector(recipe)
        assert isinstance(model_selector, IntimeModelSelector)
        assert model_selector.key_metric == key_metric
        assert model_selector.negate_key_metric is False
        assert recipe.key_metric_mode == "max"
        metrics_writer = get_server_component(recipe, "metrics_artifact_writer")
        assert isinstance(metrics_writer, MetricsArtifactWriter)
        assert not hasattr(metrics_writer, "key_metric")

    def test_key_metric_mode_min_pt(self, mock_file_system, base_recipe_params, simple_model):
        recipe = FedAvgRecipe(
            name="test_fedavg_key_metric_mode_min",
            model=simple_model,
            key_metric="eval_loss",
            key_metric_mode="min",
            **base_recipe_params,
        )

        model_selector = get_model_selector(recipe)
        assert isinstance(model_selector, IntimeModelSelector)
        assert model_selector.key_metric == "eval_loss"
        assert model_selector.negate_key_metric is True
        assert recipe.key_metric_mode == "min"

    def test_key_metric_mode_rejects_invalid_value(self, mock_file_system, base_recipe_params, simple_model):
        with pytest.raises(ValueError, match="key_metric_mode"):
            FedAvgRecipe(
                name="test_fedavg_invalid_key_metric_mode",
                model=simple_model,
                key_metric_mode="median",
                **base_recipe_params,
            )

    def test_key_metric_mode_is_inferred_from_matching_stop_condition(
        self, mock_file_system, base_recipe_params, simple_model
    ):
        recipe = FedAvgRecipe(
            name="test_fedavg_inferred_key_metric_mode",
            model=simple_model,
            key_metric="loss",
            stop_cond="loss <= 0.2",
            **base_recipe_params,
        )

        model_selector = get_model_selector(recipe)
        assert recipe.key_metric_mode == "min"
        assert model_selector.negate_key_metric is True

    def test_matching_stop_condition_rejects_conflicting_key_metric_mode(
        self, mock_file_system, base_recipe_params, simple_model
    ):
        with pytest.raises(ValueError, match="both use metric 'loss'.*implies mode 'min'"):
            FedAvgRecipe(
                name="test_fedavg_conflicting_key_metric_mode",
                model=simple_model,
                key_metric="loss",
                key_metric_mode="max",
                stop_cond="loss <= 0.2",
                **base_recipe_params,
            )

    def test_different_selection_and_stop_metrics_are_supported(
        self, mock_file_system, base_recipe_params, simple_model
    ):
        recipe = FedAvgRecipe(
            name="test_fedavg_different_selection_and_stop_metrics",
            model=simple_model,
            key_metric="accuracy",
            key_metric_mode="max",
            stop_cond="loss <= 0.2",
            **base_recipe_params,
        )

        model_selector = get_model_selector(recipe)
        controller = get_server_controller(recipe)
        assert recipe.key_metric_mode == "max"
        assert model_selector.key_metric == "accuracy"
        assert model_selector.negate_key_metric is False
        assert controller.stop_condition[0] == "loss"

    def test_base_fed_job_rejects_invalid_key_metric_mode(self):
        with pytest.raises(ValueError, match="key_metric_mode must be 'min' or 'max'"):
            BaseFedJob(key_metric_mode="median")

    def test_metrics_writer_does_not_copy_policy_from_custom_selector(self):
        key_metric = "custom_score"
        job = BaseFedJob(
            name="test_custom_selector_policy", min_clients=2, model_selector=CustomMetricSelector(key_metric)
        )

        metrics_writer = get_server_component_from_job(job, "metrics_artifact_writer")
        assert isinstance(metrics_writer, MetricsArtifactWriter)
        assert not hasattr(metrics_writer, "key_metric")

    def test_best_model_filename_passthrough_pt(self, mock_file_system, base_recipe_params, simple_model):
        """best_model_filename should configure the generated PT persistor's best model artifact."""
        recipe = FedAvgRecipe(
            name="test_fedavg_best_filename",
            model=simple_model,
            best_model_filename="custom_best_model.pt",
            **base_recipe_params,
        )

        persistor = get_server_component(recipe, "persistor")
        assert recipe.best_model_filename == "custom_best_model.pt"
        assert recipe.save_filename == "custom_best_model.pt"
        assert persistor.best_global_model_file_name == "custom_best_model.pt"

    def test_default_controller_save_filename_preserved_for_no_persistor(self, mock_file_system, base_recipe_params):
        """The base no-persistor fallback must keep the legacy default save filename."""
        from nvflare.recipe import FedAvgRecipe as UnifiedFedAvgRecipe

        recipe = UnifiedFedAvgRecipe(
            name="test_default_fallback_filename",
            model={"class_path": "model.SimpleNetwork", "args": {}},
            **base_recipe_params,
        )

        controller = get_server_controller(recipe)
        assert recipe.best_model_filename == DefaultCheckpointFileName.BEST_GLOBAL_MODEL
        assert recipe.save_filename == DefaultCheckpointFileName.GLOBAL_MODEL
        assert controller.save_filename == DefaultCheckpointFileName.GLOBAL_MODEL

    def test_best_model_filename_configures_no_persistor_controller_fallback(
        self, mock_file_system, base_recipe_params
    ):
        """Explicit best_model_filename should still affect the controller fallback path."""
        from nvflare.recipe import FedAvgRecipe as UnifiedFedAvgRecipe

        recipe = UnifiedFedAvgRecipe(
            name="test_custom_fallback_filename",
            model={"class_path": "model.SimpleNetwork", "args": {}},
            best_model_filename="custom_best_model.pt",
            **base_recipe_params,
        )

        controller = get_server_controller(recipe)
        assert recipe.best_model_filename == "custom_best_model.pt"
        assert recipe.save_filename == "custom_best_model.pt"
        assert controller.save_filename == "custom_best_model.pt"

    def test_tensorflow_best_model_filename_warns_api_compatibility(self, mock_file_system, base_recipe_params):
        """TF currently accepts best_model_filename without wiring it into the default persistor."""
        from nvflare.fuel.utils.constants import FrameworkType
        from nvflare.recipe import FedAvgRecipe as UnifiedFedAvgRecipe

        with pytest.warns(UserWarning, match="default persistors do not currently create"):
            recipe = UnifiedFedAvgRecipe(
                name="test_tf_best_filename_warning",
                framework=FrameworkType.TENSORFLOW,
                model_persistor=DummyPersistor(),
                best_model_filename="custom_tf_best_model.keras",
                **base_recipe_params,
            )

        assert recipe.best_model_filename == "custom_tf_best_model.keras"
        assert recipe.save_filename == "custom_tf_best_model.keras"

    def test_custom_aggregator_initialization(
        self, mock_file_system, base_recipe_params, custom_aggregator, simple_model
    ):
        """Test FedAvgRecipe initialization with custom aggregator."""
        params = {**base_recipe_params, "min_clients": 1, "num_rounds": 3}
        recipe = FedAvgRecipe(name="test_fedavg_custom", model=simple_model, aggregator=custom_aggregator, **params)

        assert_recipe_basics(recipe, "test_fedavg_custom", params)
        assert recipe.aggregator is custom_aggregator
        assert isinstance(recipe.aggregator, MyAggregator)

    def test_model_configuration(self, mock_file_system, base_recipe_params, custom_aggregator, simple_model):
        """Test FedAvgRecipe with initial model."""
        params = {**base_recipe_params, "min_clients": 1, "num_rounds": 3}
        recipe = FedAvgRecipe(name="test_fedavg_model", model=simple_model, aggregator=custom_aggregator, **params)

        assert_recipe_basics(recipe, "test_fedavg_model", params)
        assert recipe.model == simple_model

    @pytest.mark.parametrize(
        "min_clients,num_rounds,train_args",
        [
            (1, 1, ""),  # Minimum configuration
            (2, 3, "--epochs 5"),  # Standard configuration
            (5, 10, "--lr 0.01 --batch_size 32"),  # Complex configuration
        ],
    )
    def test_recipe_configurations(self, mock_file_system, simple_model, min_clients, num_rounds, train_args):
        """Test various FedAvgRecipe configurations using parametrized tests."""
        recipe = FedAvgRecipe(
            name=f"test_config_{min_clients}_{num_rounds}",
            model=simple_model,
            train_script="mock_train_script.py",
            train_args=train_args,
            min_clients=min_clients,
            num_rounds=num_rounds,
        )

        expected_params = {
            "train_script": "mock_train_script.py",
            "train_args": train_args,
            "min_clients": min_clients,
            "num_rounds": num_rounds,
        }
        assert_recipe_basics(recipe, f"test_config_{min_clients}_{num_rounds}", expected_params)


class TestFedAvgRecipeKeyMetricVariants:
    """Test key_metric passthrough for framework recipe variants."""

    def test_key_metric_passthrough_numpy(self, mock_file_system):
        key_metric = "val_loss"
        recipe = NumpyFedAvgRecipe(
            name="test_numpy_key_metric",
            model=[1.0, 2.0, 3.0],
            min_clients=2,
            train_script="mock_train_script.py",
            key_metric=key_metric,
        )

        model_selector = get_model_selector(recipe)
        assert isinstance(model_selector, IntimeModelSelector)
        assert model_selector.key_metric == key_metric
        assert model_selector.negate_key_metric is False
        assert recipe.key_metric_mode == "max"

    def test_key_metric_mode_min_numpy(self, mock_file_system):
        recipe = NumpyFedAvgRecipe(
            name="test_numpy_key_metric_mode_min",
            model=[1.0, 2.0, 3.0],
            min_clients=2,
            train_script="mock_train_script.py",
            key_metric="val_loss",
            key_metric_mode="min",
        )

        model_selector = get_model_selector(recipe)
        assert isinstance(model_selector, IntimeModelSelector)
        assert model_selector.key_metric == "val_loss"
        assert model_selector.negate_key_metric is True
        assert recipe.key_metric_mode == "min"

    def test_key_metric_mode_min_sklearn(self, mock_file_system):
        recipe = SklearnFedAvgRecipe(
            name="test_sklearn_key_metric_mode_min",
            min_clients=2,
            model_params={"n_classes": 2},
            train_script="mock_train_script.py",
            key_metric="val_loss",
            key_metric_mode="min",
        )

        model_selector = get_model_selector(recipe)
        assert isinstance(model_selector, IntimeModelSelector)
        assert model_selector.key_metric == "val_loss"
        assert model_selector.negate_key_metric is True
        assert recipe.key_metric_mode == "min"

    def test_key_metric_mode_min_kmeans(self, mock_file_system):
        recipe = KMeansFedAvgRecipe(
            name="test_kmeans_key_metric_mode_min",
            min_clients=2,
            n_clusters=3,
            train_script="mock_train_script.py",
            key_metric="inertia",
            key_metric_mode="min",
        )

        model_selector = get_model_selector(recipe)
        assert isinstance(model_selector, IntimeModelSelector)
        assert model_selector.key_metric == "inertia"
        assert model_selector.negate_key_metric is True
        assert recipe.key_metric_mode == "min"

    def test_key_metric_mode_min_svm(self, mock_file_system):
        recipe = SVMFedAvgRecipe(
            name="test_svm_key_metric_mode_min",
            min_clients=2,
            train_script="mock_train_script.py",
            key_metric="hinge_loss",
            key_metric_mode="min",
        )

        model_selector = get_model_selector(recipe)
        assert isinstance(model_selector, IntimeModelSelector)
        assert model_selector.key_metric == "hinge_loss"
        assert model_selector.negate_key_metric is True
        assert recipe.key_metric_mode == "min"

    def test_key_metric_mode_min_tf(self, mock_file_system, monkeypatch):
        TFFedAvgRecipe = load_tf_fedavg_recipe(monkeypatch)
        recipe = TFFedAvgRecipe(
            name="test_tf_key_metric_mode_min",
            min_clients=2,
            train_script="mock_train_script.py",
            model_persistor=DummyPersistor(),
            key_metric="val_loss",
            key_metric_mode="min",
        )

        model_selector = get_model_selector(recipe)
        assert isinstance(model_selector, IntimeModelSelector)
        assert model_selector.key_metric == "val_loss"
        assert model_selector.negate_key_metric is True
        assert recipe.key_metric_mode == "min"


class TestNumpyFedAvgRecipe:
    """Test NumpyFedAvgRecipe with new FedAvg features."""

    def test_numpy_recipe_basic_initialization(self, mock_file_system):
        """Test NumpyFedAvgRecipe basic initialization."""
        recipe = NumpyFedAvgRecipe(
            name="test_numpy",
            model=[[1, 2, 3], [4, 5, 6]],
            min_clients=2,
            num_rounds=3,
            train_script="client.py",
        )

        assert recipe.name == "test_numpy"
        assert recipe.min_clients == 2
        assert recipe.num_rounds == 3
        assert recipe._job is not None

    def test_numpy_recipe_with_early_stopping(self, mock_file_system):
        """Test NumpyFedAvgRecipe with early stopping configuration."""
        recipe = NumpyFedAvgRecipe(
            name="test_numpy_early_stop",
            model=[1.0, 2.0, 3.0],
            min_clients=2,
            num_rounds=10,
            train_script="client.py",
            stop_cond="accuracy >= 95",
            patience=3,
        )

        assert recipe.stop_cond == "accuracy >= 95"
        assert recipe.patience == 3

    def test_numpy_recipe_with_aggregation_weights(self, mock_file_system):
        """Test NumpyFedAvgRecipe with per-client aggregation weights."""
        weights = {"site-1": 2.0, "site-2": 1.0, "site-3": 0.5}
        recipe = NumpyFedAvgRecipe(
            name="test_numpy_weights",
            model=[1.0, 2.0],
            min_clients=3,
            num_rounds=5,
            train_script="client.py",
            aggregation_weights=weights,
        )

        assert recipe.aggregation_weights == weights

    def test_numpy_recipe_with_exclude_vars(self, mock_file_system):
        """Test NumpyFedAvgRecipe with exclude_vars configuration."""
        recipe = NumpyFedAvgRecipe(
            name="test_numpy_exclude",
            model=[1.0, 2.0, 3.0],
            min_clients=2,
            num_rounds=5,
            train_script="client.py",
            exclude_vars="bias.*",
        )

        assert recipe.exclude_vars == "bias.*"

    def test_numpy_recipe_with_save_filename(self, mock_file_system):
        """Test NumpyFedAvgRecipe with custom save filename."""
        with pytest.warns(Warning) as warning_records:
            recipe = NumpyFedAvgRecipe(
                name="test_numpy_save",
                model=[1.0, 2.0, 3.0],
                min_clients=2,
                num_rounds=5,
                train_script="client.py",
                save_filename="numpy_model.pt",
            )

        warning_messages = [str(record.message) for record in warning_records]
        assert any("save_filename is deprecated" in message for message in warning_messages)
        assert any("default persistors do not currently create" in message for message in warning_messages)

        assert recipe.best_model_filename == "numpy_model.pt"
        assert recipe.save_filename == "numpy_model.pt"

    def test_numpy_recipe_with_best_model_filename_warns_api_compatibility(self, mock_file_system):
        """NumPy currently accepts best_model_filename without wiring it into the default persistor."""
        with pytest.warns(UserWarning, match="default persistors do not currently create"):
            recipe = NumpyFedAvgRecipe(
                name="test_numpy_best_filename_warning",
                model=[1.0, 2.0, 3.0],
                min_clients=2,
                train_script="client.py",
                best_model_filename="custom_numpy_best_model.npy",
            )

        assert recipe.best_model_filename == "custom_numpy_best_model.npy"
        assert recipe.save_filename == "custom_numpy_best_model.npy"

    def test_numpy_recipe_with_per_site_config(self, mock_file_system):
        """Test NumpyFedAvgRecipe with per-site configuration."""
        per_site_config = {
            "site-1": {"train_args": "--data /path/to/site1"},
            "site-2": {"train_args": "--data /path/to/site2"},
        }
        with pytest.warns(FutureWarning, match="set_per_site_config"):
            recipe = NumpyFedAvgRecipe(
                name="test_numpy_per_site",
                model=[1.0, 2.0],
                min_clients=2,
                num_rounds=3,
                train_script="client.py",
                per_site_config=per_site_config,
            )

        assert recipe.per_site_config == per_site_config

    def test_numpy_helper_config_preserves_numpy_runner_exchange_format(self, mock_file_system):
        from nvflare.client.config import ExchangeFormat
        from nvflare.fuel.utils.constants import FrameworkType

        recipe = NumpyFedAvgRecipe(
            name="test_numpy_helper_format",
            model=[1.0, 2.0],
            min_clients=2,
            train_script="client.py",
        )
        set_per_site_config(recipe, {"site-1": {}, "site-2": {}})

        # NumPy recipes identify as RAW to Recipe CSE utilities, but their
        # training runners must continue exchanging NumPy parameters.
        assert recipe.framework == FrameworkType.RAW
        recipe._ensure_client_apps_prepared()

        for site in ["site-1", "site-2"]:
            executor = get_client_executor(recipe, site)
            assert executor._params_exchange_format == ExchangeFormat.NUMPY

    def test_numpy_cse_export_preserves_per_site_training_apps(self, tmp_path):
        """Adding CSE must retain each per-site training executor alongside NPValidator."""
        from nvflare.recipe.utils import add_cross_site_evaluation

        train_script = tmp_path / "client.py"
        train_script.write_text("# test client script\n")
        sites = ["site-1", "site-2"]
        recipe = NumpyFedAvgRecipe(
            name="test_numpy_per_site_cse",
            model=[1.0, 2.0],
            min_clients=2,
            train_script=str(train_script),
        )
        set_per_site_config(recipe, {site: {"train_args": f"--site {site}"} for site in sites})

        add_cross_site_evaluation(recipe)
        export_dir = tmp_path / "export"
        recipe.export(job_dir=str(export_dir))

        job_dir = export_dir / recipe.name
        assert not (job_dir / "app").exists()
        for site in sites:
            with open(job_dir / f"app_{site}" / "config" / "config_fed_client.json") as f:
                client_config = json.load(f)

            executors = client_config["executors"]
            assert any("*" in executor["tasks"] for executor in executors)
            assert any(
                "validate" in executor["tasks"] and executor["executor"]["path"].endswith(".NPValidator")
                for executor in executors
            )

    def test_numpy_recipe_with_none_model_raises_error(self, mock_file_system):
        """Test NumpyFedAvgRecipe with no model raises error."""
        with pytest.raises(ValueError, match="Must provide either model"):
            NumpyFedAvgRecipe(
                name="test_numpy_no_model",
                model=None,
                min_clients=2,
                num_rounds=3,
                train_script="client.py",
            )

    def test_numpy_recipe_full_configuration(self, mock_file_system):
        """Test NumpyFedAvgRecipe with all new features."""
        with pytest.warns(Warning) as warning_records:
            recipe = NumpyFedAvgRecipe(
                name="test_numpy_full",
                model=[[1, 2], [3, 4], [5, 6]],
                min_clients=3,
                num_rounds=20,
                train_script="train.py",
                train_args="--epochs 10",
                launch_external_process=True,
                command="python3 -u",
                key_metric="f1_score",
                stop_cond="f1_score >= 0.9",
                patience=5,
                save_filename="best_numpy_model.pt",
                exclude_vars="temp_.*",
                aggregation_weights={"site-1": 1.0, "site-2": 2.0, "site-3": 1.5},
            )

        warning_messages = [str(record.message) for record in warning_records]
        assert any("save_filename is deprecated" in message for message in warning_messages)
        assert any("default persistors do not currently create" in message for message in warning_messages)

        assert recipe.name == "test_numpy_full"
        assert recipe.min_clients == 3
        assert recipe.num_rounds == 20
        assert recipe.train_script == "train.py"
        assert recipe.train_args == "--epochs 10"
        assert recipe.launch_external_process is True
        assert recipe.key_metric == "f1_score"
        assert recipe.stop_cond == "f1_score >= 0.9"
        assert recipe.patience == 5
        assert recipe.best_model_filename == "best_numpy_model.pt"
        assert recipe.save_filename == "best_numpy_model.pt"
        assert recipe.exclude_vars == "temp_.*"
        assert recipe.aggregation_weights == {"site-1": 1.0, "site-2": 2.0, "site-3": 1.5}


class TestFedAvgRecipeEarlyStopping:
    """Test early stopping configuration for FedAvgRecipe."""

    def test_early_stopping_configuration(self, mock_file_system, base_recipe_params, simple_model):
        """Test FedAvgRecipe with early stopping configuration."""
        recipe = FedAvgRecipe(
            name="test_early_stop",
            model=simple_model,
            stop_cond="accuracy >= 80",
            patience=5,
            **base_recipe_params,
        )

        assert_recipe_basics(recipe, "test_early_stop", base_recipe_params)
        assert recipe.stop_cond == "accuracy >= 80"
        assert recipe.patience == 5

    def test_save_filename_configuration(self, mock_file_system, base_recipe_params, simple_model):
        """Test FedAvgRecipe accepts save_filename as a backward-compatible alias."""
        with pytest.warns(FutureWarning, match="save_filename is deprecated"):
            recipe = FedAvgRecipe(
                name="test_save_file",
                model=simple_model,
                save_filename="best_model.pt",
                **base_recipe_params,
            )

        persistor = get_server_component(recipe, "persistor")
        assert recipe.best_model_filename == "best_model.pt"
        assert recipe.save_filename == "best_model.pt"
        assert persistor.best_global_model_file_name == "best_model.pt"

    def test_conflicting_best_model_filename_alias_raises(self, mock_file_system, base_recipe_params, simple_model):
        """best_model_filename and save_filename must not silently disagree."""
        with pytest.raises(ValueError, match="conflicting values"):
            FedAvgRecipe(
                name="test_conflicting_best_file",
                model=simple_model,
                best_model_filename="best_model.pt",
                save_filename="legacy_model.pt",
                **base_recipe_params,
            )

    def test_exclude_vars_configuration(self, mock_file_system, base_recipe_params, simple_model):
        """Test FedAvgRecipe with exclude_vars configuration."""
        recipe = FedAvgRecipe(
            name="test_exclude",
            model=simple_model,
            exclude_vars="bn.*|running_mean|running_var",
            **base_recipe_params,
        )

        assert recipe.exclude_vars == "bn.*|running_mean|running_var"

    def test_aggregation_weights_configuration(self, mock_file_system, base_recipe_params, simple_model):
        """Test FedAvgRecipe with per-client aggregation weights."""
        weights = {"site-1": 2.0, "site-2": 1.0}
        recipe = FedAvgRecipe(
            name="test_weights",
            model=simple_model,
            aggregation_weights=weights,
            **base_recipe_params,
        )

        assert recipe.aggregation_weights == weights


class TestFedAvgRecipeValidation:
    """Test FedAvgRecipe input validation."""

    def test_weight_diff_with_full_transfer_is_valid(self, mock_file_system, base_recipe_params, simple_model):
        recipe = FedAvgRecipe(
            name="test_weight_diff",
            model=simple_model,
            aggregator_data_kind=DataKind.WEIGHT_DIFF,
            params_transfer_type=TransferType.FULL,
            **base_recipe_params,
        )

        assert recipe.aggregator_data_kind == DataKind.WEIGHT_DIFF
        assert recipe.params_transfer_type == TransferType.FULL

    def test_custom_aggregator_declared_data_kind_must_match(self, mock_file_system, base_recipe_params, simple_model):
        aggregator = InTimeAccumulateWeightedAggregator(expected_data_kind=DataKind.WEIGHTS)

        with pytest.raises(ValueError, match="incompatible server aggregation settings"):
            FedAvgRecipe(
                name="test_custom_aggregator_data_kind",
                model=simple_model,
                aggregator=aggregator,
                aggregator_data_kind=DataKind.WEIGHT_DIFF,
                **base_recipe_params,
            )

    def test_invalid_aggregator_type_raises_validation_error(self, mock_file_system, base_recipe_params):
        """Test that invalid aggregator type raises Pydantic validation error."""
        from pydantic import ValidationError

        invalid_aggregator = InvalidAggregator()

        with pytest.raises(ValidationError, match="should be an instance of Aggregator"):
            FedAvgRecipe(
                name="test_invalid_agg",
                aggregator=invalid_aggregator,  # type: ignore[arg-type]
                **base_recipe_params,
            )

    def test_per_site_config_rejects_reserved_server_target(self, mock_file_system, base_recipe_params, simple_model):
        """Reserved target 'server' must not be allowed in per_site_config."""
        recipe = FedAvgRecipe(name="test_reserved_server_target", model=simple_model, **base_recipe_params)

        with pytest.raises(ValueError, match="reserved target name"):
            set_per_site_config(recipe, {"server": {}})

    def test_per_site_config_rejects_reserved_all_sites_target(
        self, mock_file_system, base_recipe_params, simple_model
    ):
        """Reserved target '@ALL' must not be allowed in per_site_config."""
        recipe = FedAvgRecipe(name="test_reserved_all_sites_target", model=simple_model, **base_recipe_params)

        with pytest.raises(ValueError, match="reserved target name"):
            set_per_site_config(recipe, {ALL_SITES: {}})

    @pytest.mark.parametrize(
        ("site_name", "match"),
        [
            ("", "valid target name"),
            ("site/1", "invalid character"),
            ("site@1", "invalid character"),
        ],
    )
    def test_per_site_config_rejects_invalid_target_name(
        self, mock_file_system, base_recipe_params, simple_model, site_name, match
    ):
        recipe = FedAvgRecipe(name="test_invalid_target_name", model=simple_model, **base_recipe_params)

        with pytest.raises(ValueError, match=match):
            set_per_site_config(recipe, {site_name: {}, "site-2": {}})

        assert recipe.configured_sites() == []
        assert recipe._job.clients == []

    def test_per_site_config_requires_at_least_min_clients(self, mock_file_system, base_recipe_params, simple_model):
        recipe = FedAvgRecipe(name="test_per_site_client_count", model=simple_model, **base_recipe_params)

        with pytest.raises(ValueError, match=r"defines 1 site.*min_clients=2"):
            set_per_site_config(recipe, {"site-1": {}})

        assert recipe._job.clients == []

    def test_per_site_config_rejects_after_export(self, tmp_path, base_recipe_params, simple_model):
        train_script = tmp_path / "train.py"
        train_script.write_text("print('training')\n")
        params = dict(base_recipe_params, train_script=str(train_script))
        recipe = FedAvgRecipe(name="test_deployed_per_site", model=simple_model, **params)
        recipe.export(str(tmp_path))
        assert recipe._job.clients == [ALL_SITES]

        with pytest.raises(RuntimeError, match="immediately after recipe construction"):
            set_per_site_config(recipe, {"site-1": {}, "site-2": {}})

    def test_per_site_empty_command_override_is_preserved(self, mock_file_system, base_recipe_params, simple_model):
        """Falsy per-site override values (e.g. command='') must not be replaced by defaults."""
        recipe = FedAvgRecipe(
            name="test_empty_command_override",
            model=simple_model,
            launch_external_process=True,
            **base_recipe_params,
        )
        set_per_site_config(recipe, {"site-1": {"command": ""}, "site-2": {}})
        recipe._ensure_client_apps_prepared()

        site_app = recipe._job._deploy_map.get("site-1")
        assert site_app is not None
        executor = site_app.app_config.executors[0].executor
        assert executor._execution_mode == "external_process"
        assert executor._command[0].startswith("custom/")
        assert "python3" not in executor._command

    def test_custom_model_persistor_tracks_persistor_id(self, mock_file_system, base_recipe_params, simple_model):
        """Custom PT persistor path should persist comp_ids['persistor_id'] for later workflows."""
        recipe = FedAvgRecipe(
            name="test_custom_persistor_comp_id",
            model=simple_model,
            model_persistor=DummyPersistor(),
            **base_recipe_params,
        )

        persistor_id = recipe._job.comp_ids.get("persistor_id", "")
        assert persistor_id
        assert "locator_id" not in recipe._job.comp_ids
        server_app = recipe._job._deploy_map.get(SERVER_SITE_NAME)
        assert server_app is not None
        assert persistor_id in server_app.app_config.components

    def test_custom_model_persistor_with_locator_registers_locator(
        self, mock_file_system, base_recipe_params, simple_model
    ):
        """If custom model_locator is provided, it should be registered even on custom persistor path."""
        locator = DummyLocator()
        recipe = FedAvgRecipe(
            name="test_custom_persistor_with_locator",
            model=simple_model,
            model_persistor=DummyPersistor(),
            model_locator=locator,
            **base_recipe_params,
        )

        assert recipe._job.comp_ids.get("persistor_id", "")
        locator_id = recipe._job.comp_ids.get("locator_id", "")
        assert locator_id
        server_app = recipe._job._deploy_map.get(SERVER_SITE_NAME)
        assert server_app is not None
        assert server_app.app_config.components.get(locator_id) is locator

    def test_dict_config_missing_class_path_or_path_raises_error(self, mock_file_system, base_recipe_params):
        """Test that dict config without 'class_path' or 'path' key raises error."""
        with pytest.raises(ValueError, match="must have 'class_path' or 'path' key"):
            FedAvgRecipe(
                name="test_invalid_dict",
                model={"args": {"input_size": 10}},  # Missing 'class_path'/'path'
                **base_recipe_params,
            )

    def test_dict_config_path_not_string_raises_error(self, mock_file_system, base_recipe_params):
        """Test that dict config with non-string 'class_path' raises error."""
        with pytest.raises(ValueError, match="'class_path' must be a string"):
            FedAvgRecipe(
                name="test_invalid_path_type",
                model={"class_path": 123, "args": {}},  # class_path is not string
                **base_recipe_params,
            )


class TestFedAvgRecipeInitialCkpt:
    """Test initial_ckpt parameter for FedAvgRecipe."""

    def test_initial_ckpt_parameter_accepted(self, mock_file_system, base_recipe_params, simple_model):
        """Test that initial_ckpt parameter is accepted."""
        recipe = FedAvgRecipe(
            name="test_initial_ckpt",
            model=simple_model,
            initial_ckpt="/abs/path/to/model.pt",
            **base_recipe_params,
        )

        assert recipe.initial_ckpt == "/abs/path/to/model.pt"
        assert recipe.model == simple_model

    def test_initial_ckpt_with_none_model_not_allowed_for_pt(self, mock_file_system, base_recipe_params):
        """Test that PT FedAvg rejects initial_ckpt with None model (PT needs architecture)."""
        # PyTorch requires model architecture even when loading from checkpoint
        # TensorFlow can load full models, but PT cannot
        with pytest.raises(ValueError, match="FrameworkType.PYTORCH requires 'model' when using initial_ckpt"):
            FedAvgRecipe(
                name="test_ckpt_no_model",
                model=None,
                initial_ckpt="/abs/path/to/model.pt",
                **base_recipe_params,
            )

    def test_initial_ckpt_must_exist_for_relative_path(self, base_recipe_params, simple_model):
        """Test that non-existent relative paths are rejected."""
        with pytest.raises(ValueError, match="does not exist locally"):
            FedAvgRecipe(
                name="test_relative_path",
                model=simple_model,
                initial_ckpt="relative/path/model.pt",
                **base_recipe_params,
            )

    def test_dict_model_config_accepted(self, mock_file_system, base_recipe_params):
        """Test that dict model config (class_path) is accepted and normalized to path for job API."""
        model_config = {
            "class_path": "my_module.models.SimpleNet",
            "args": {"input_size": 10, "output_size": 5},
        }
        recipe = FedAvgRecipe(
            name="test_dict_config",
            model=model_config,
            **base_recipe_params,
        )

        assert recipe.model["path"] == "my_module.models.SimpleNet"
        assert recipe.model["args"] == {"input_size": 10, "output_size": 5}

    def test_dict_model_config_path_alias_accepted(self, mock_file_system, base_recipe_params):
        """Test that dict model config accepts path as an alias for class_path."""
        model_config = {
            "path": "my_module.models.SimpleNet",
            "args": {"input_size": 10, "output_size": 5},
        }
        recipe = FedAvgRecipe(
            name="test_dict_config_path_alias",
            model=model_config,
            **base_recipe_params,
        )

        assert recipe.model["path"] == "my_module.models.SimpleNet"
        assert recipe.model["args"] == {"input_size": 10, "output_size": 5}

    def test_dict_model_config_class_path_takes_precedence(self, mock_file_system, base_recipe_params):
        """Test that class_path is used when both class_path and path are provided."""
        model_config = {
            "class_path": "my_module.models.ClassPathNet",
            "path": "my_module.models.PathNet",
            "args": {"input_size": 10},
        }
        recipe = FedAvgRecipe(
            name="test_dict_config_class_path_precedence",
            model=model_config,
            **base_recipe_params,
        )

        assert recipe.model["path"] == "my_module.models.ClassPathNet"
        assert recipe.model["args"] == {"input_size": 10}

    def test_dict_model_config_explicit_none_class_path_raises(self, mock_file_system, base_recipe_params):
        """Test that explicit class_path=None does not fall through to path alias."""
        model_config = {
            "class_path": None,
            "path": "my_module.models.PathNet",
            "args": {"input_size": 10},
        }
        with pytest.raises(ValueError, match="'class_path' must be a string"):
            FedAvgRecipe(
                name="test_dict_config_none_class_path",
                model=model_config,
                **base_recipe_params,
            )

    def test_dict_model_config_with_initial_ckpt(self, mock_file_system, base_recipe_params):
        """Test that dict model config (class_path) with initial_ckpt is accepted."""
        model_config = {
            "class_path": "my_module.models.SimpleNet",
            "args": {"input_size": 10},
        }
        recipe = FedAvgRecipe(
            name="test_dict_with_ckpt",
            model=model_config,
            initial_ckpt="/abs/path/to/pretrained.pt",
            **base_recipe_params,
        )

        assert recipe.model["path"] == "my_module.models.SimpleNet"
        assert recipe.model["args"] == {"input_size": 10}
        assert recipe.initial_ckpt == "/abs/path/to/pretrained.pt"

    def test_unified_numpy_initial_ckpt_only(self, mock_file_system, base_recipe_params):
        """Test unified FedAvgRecipe supports NumPy initial_ckpt without a custom persistor."""
        from nvflare.app_common.np.np_model_persistor import NPModelPersistor
        from nvflare.client.config import ExchangeFormat
        from nvflare.fuel.utils.constants import FrameworkType
        from nvflare.recipe import FedAvgRecipe as UnifiedFedAvgRecipe

        recipe = UnifiedFedAvgRecipe(
            name="test_unified_numpy_ckpt",
            model=None,
            initial_ckpt="/abs/path/to/model.npy",
            framework=FrameworkType.NUMPY,
            server_expected_format=ExchangeFormat.NUMPY,
            **base_recipe_params,
        )

        assert recipe.initial_ckpt == "/abs/path/to/model.npy"
        server_app = recipe._job._deploy_map[SERVER_SITE_NAME]
        persistor = server_app.app_config.components.get("persistor")
        assert isinstance(persistor, NPModelPersistor)
        assert persistor.source_ckpt_file_full_name == "/abs/path/to/model.npy"

    def test_unified_numpy_array_model(self, mock_file_system, base_recipe_params):
        """Test unified FedAvgRecipe converts NumPy array models for NPModelPersistor."""
        import numpy as np

        from nvflare.app_common.np.np_model_persistor import NPModelPersistor
        from nvflare.client.config import ExchangeFormat
        from nvflare.fuel.utils.constants import FrameworkType
        from nvflare.recipe import FedAvgRecipe as UnifiedFedAvgRecipe

        recipe = UnifiedFedAvgRecipe(
            name="test_unified_numpy_model",
            model=np.array([1.0, 2.0, 3.0], dtype=np.float32),
            framework=FrameworkType.NUMPY,
            server_expected_format=ExchangeFormat.NUMPY,
            **base_recipe_params,
        )

        server_app = recipe._job._deploy_map[SERVER_SITE_NAME]
        persistor = server_app.app_config.components.get("persistor")
        assert isinstance(persistor, NPModelPersistor)
        assert persistor.model == [1.0, 2.0, 3.0]


class TestFedAvgRecipeDictConfigJobExport:
    """Test that dict model config works end-to-end with job export."""

    def test_dict_config_job_export(self, tmp_path):
        """Test that a recipe with dict config can export a valid job."""
        import os

        # Create a real temp train script (don't use mock_file_system - it breaks os.makedirs)
        train_script = str(tmp_path / "train.py")
        with open(train_script, "w") as f:
            f.write("# Dummy train script\n")

        model_config = {
            "class_path": "model.SimpleNetwork",
            "args": {},
        }
        recipe = FedAvgRecipe(
            name="test_dict_export",
            model=model_config,
            train_script=train_script,
            train_args="--epochs 10",
            min_clients=2,
            num_rounds=5,
        )

        # Export the job - this validates the config is properly processed
        job_dir = str(tmp_path / "exported_job")
        recipe.export(job_dir=job_dir)

        # Verify export created the job directory
        assert os.path.exists(job_dir)
        assert os.path.exists(os.path.join(job_dir, "test_dict_export"))

    def test_dict_config_with_ckpt_job_export(self, tmp_path):
        """Test that a recipe with dict config and initial_ckpt can export a valid job."""
        import os

        # Create a real temp train script (don't use mock_file_system - it breaks os.makedirs)
        train_script = str(tmp_path / "train.py")
        with open(train_script, "w") as f:
            f.write("# Dummy train script\n")

        model_config = {
            "class_path": "model.SimpleNetwork",
            "args": {"num_classes": 10},
        }
        recipe = FedAvgRecipe(
            name="test_dict_ckpt_export",
            model=model_config,
            initial_ckpt="/server/path/to/pretrained.pt",
            train_script=train_script,
            train_args="--epochs 10",
            min_clients=2,
            num_rounds=5,
        )

        # Export the job
        job_dir = str(tmp_path / "exported_job_ckpt")
        recipe.export(job_dir=job_dir)

        # Verify export created the job directory
        assert os.path.exists(job_dir)
        assert os.path.exists(os.path.join(job_dir, "test_dict_ckpt_export"))


class TestFedAvgRecipeExternalProcessStartup:
    """Regression coverage for recipe-based ClientAPIExecutor selection."""

    @pytest.mark.parametrize(
        "launch_external_process,expected_mode",
        [(False, "in_process"), (True, "external_process")],
    )
    def test_exported_recipe_uses_selected_client_api_backend(self, tmp_path, launch_external_process, expected_mode):
        train_script = tmp_path / "train.py"
        train_script.write_text("# Dummy train script\n")
        job_name = f"test_client_api_{expected_mode}"

        recipe = FedAvgRecipe(
            name=job_name,
            model={"class_path": "model.SimpleNetwork", "args": {}},
            train_script=str(train_script),
            train_args=["--epochs", "1"],
            min_clients=2,
            num_rounds=1,
            launch_external_process=launch_external_process,
        )

        export_dir = tmp_path / "exported_job"
        recipe.export(job_dir=str(export_dir))

        config_dir = export_dir / job_name / "app" / "config"
        client_config_path = config_dir / "config_fed_client.json"
        with open(client_config_path, "r") as f:
            client_config = json.load(f)

        train_executor = _get_train_executor_config(client_config)
        train_executor_args = train_executor.get("args", {})

        assert train_executor["path"].endswith(".ClientAPIExecutor")
        assert train_executor_args["execution_mode"] == expected_mode
        component_ids = {component["id"] for component in client_config.get("components", [])}
        assert "launcher" not in component_ids
        assert "pipe" not in component_ids
        if launch_external_process:
            assert train_executor_args["command"][:2] == ["python3", "-u"]
            assert train_executor_args["command"][-2:] == ["--epochs", "1"]
        else:
            # The merged argv contract keeps token boundaries while this PR's
            # packaging contract points the executor at the bundled script.
            assert train_executor_args["task_script_path"] == train_script.name
            assert train_executor_args["task_script_args"] == ["--epochs", "1"]


class TestNumpyFedAvgRecipeInitialCkpt:
    """Test initial_ckpt parameter for NumpyFedAvgRecipe."""

    def test_numpy_initial_ckpt_accepted(self, mock_file_system):
        """Test that initial_ckpt parameter is accepted for NumPy recipe."""
        recipe = NumpyFedAvgRecipe(
            name="test_numpy_ckpt",
            model=[1.0, 2.0, 3.0],
            initial_ckpt="/abs/path/to/model.npy",
            min_clients=2,
            train_script="client.py",
        )

        assert recipe._np_initial_ckpt == "/abs/path/to/model.npy"

    def test_numpy_initial_ckpt_only(self, mock_file_system):
        """Test that NumPy recipe works with initial_ckpt only (no model)."""
        # NumPy can load model from checkpoint without architecture
        recipe = NumpyFedAvgRecipe(
            name="test_numpy_ckpt_only",
            model=None,
            initial_ckpt="/abs/path/to/model.npy",
            min_clients=2,
            train_script="client.py",
        )

        assert recipe._np_initial_ckpt == "/abs/path/to/model.npy"
        assert recipe._np_model is None


@pytest.mark.parametrize("exchange_format", [None, "pytorch", "numpy"])
@pytest.mark.parametrize("conversion", [None, True, False])
def test_supplied_pt_persistor_conversion_survives_export(tmp_path, exchange_format, conversion):
    from nvflare.apis.fl_context import FLContext
    from nvflare.app_common.abstract.model import make_model_learnable
    from nvflare.app_common.app_constant import AppConstants
    from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor

    train_script = tmp_path / "train.py"
    train_script.write_text("# training script\n")
    checkpoint = tmp_path / "initial.pt"
    torch.save({"weight": torch.tensor([1.0, 2.0])}, checkpoint)
    expected_format = exchange_format or ("numpy" if conversion is True else "pytorch")
    expected_conversion = conversion is True
    persistor = PTFileModelPersistor(
        source_ckpt_file_full_name=str(checkpoint),
        load_device="cpu",
        **({} if conversion is None else {"allow_numpy_conversion": conversion}),
    )
    recipe = FedAvgRecipe(
        name="custom_conversion",
        min_clients=1,
        train_script=str(train_script),
        model_persistor=persistor,
        **({"server_expected_format": exchange_format} if exchange_format is not None else {}),
    )
    assert recipe.server_expected_format == expected_format
    recipe.export(str(tmp_path / "export"))
    exported_client = json.loads(next((tmp_path / "export").rglob("config_fed_client.json")).read_text())
    runner_args = exported_client["executors"][0]["executor"]["args"]
    assert runner_args.get("server_expected_format", "pytorch") == expected_format
    config_path = next((tmp_path / "export").rglob("config_fed_server.json"))
    components = json.loads(config_path.read_text())["components"]
    config = next(c for c in components if c["id"] == recipe._job.comp_ids["persistor_id"])
    assert config["args"].get("allow_numpy_conversion", False) is expected_conversion
    # Reconstruct the deployed component from the exported arguments, not the recipe object.
    deployed = PTFileModelPersistor(**config["args"])
    weights = deployed.load_model(FLContext())["weights"]
    assert isinstance(weights["weight"], np.ndarray if expected_conversion else torch.Tensor)
    np.testing.assert_array_equal(weights["weight"], [1.0, 2.0])

    # Simulate an aggregated update in the configured exchange format, then restart.
    update = np.array([3.0, 4.0], dtype=np.float32)
    weights["weight"] = update if expected_format == "numpy" else torch.as_tensor(update)
    saved = tmp_path / "trained.pt"
    deployed._ckpt_save_path = str(saved)
    ctx = FLContext()
    deployed.save_model(make_model_learnable(weights, {}), ctx)
    ctx.set_prop(AppConstants.CURRENT_ROUND, 0)
    deployed.save_model_history(make_model_learnable(weights, {}), ctx)
    history = tmp_path / "model_history" / "round_000001_trained.pt"
    for path in (saved, history):
        checkpoint_weights = torch.load(path, weights_only=True)["model"]
        assert isinstance(checkpoint_weights["weight"], torch.Tensor)
        torch.testing.assert_close(checkpoint_weights["weight"], torch.as_tensor(update))
        reloaded = PTFileModelPersistor(
            source_ckpt_file_full_name=str(path),
            load_device="cpu",
            allow_numpy_conversion=expected_conversion,
        ).load_model(FLContext())["weights"]
        assert isinstance(reloaded["weight"], np.ndarray if expected_conversion else torch.Tensor)
        np.testing.assert_array_equal(reloaded["weight"], update)
    assert deployed.allow_numpy_conversion is expected_conversion
    assert persistor.allow_numpy_conversion is expected_conversion


def test_reused_pt_persistor_keeps_tensor_policy_across_recipe_formats(tmp_path):
    from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor
    from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
    from nvflare.client.config import ExchangeFormat

    script = tmp_path / "train.py"
    script.write_text("# training script\n")
    persistor = PTFileModelPersistor(source_ckpt_file_full_name=str(tmp_path / "initial.pt"))
    for exchange_format in (ExchangeFormat.PYTORCH, ExchangeFormat.NUMPY):
        recipe = FedAvgRecipe(
            name="reused",
            min_clients=1,
            train_script=str(script),
            model_persistor=persistor,
            server_expected_format=exchange_format,
        )
        output = tmp_path / str(exchange_format)
        recipe.export(str(output))
        components = json.loads(next(output.rglob("config_fed_server.json")).read_text())["components"]
        config = next(c for c in components if c["id"] == recipe._job.comp_ids["persistor_id"])
        assert config["args"].get("allow_numpy_conversion", False) is False
        assert persistor.allow_numpy_conversion is False


def test_builtin_pt_model_defaults_to_pytorch_exchange(tmp_path):
    from nvflare.client.config import ExchangeFormat

    script = tmp_path / "train.py"
    script.write_text("# training script\n")
    recipe = FedAvgRecipe(model=nn.Linear(2, 1), min_clients=1, train_script=str(script))
    assert recipe.server_expected_format == ExchangeFormat.PYTORCH
    recipe.export(str(tmp_path / "export"))
    client = json.loads(next((tmp_path / "export").rglob("config_fed_client.json")).read_text())
    assert client["executors"][0]["executor"]["args"]["server_expected_format"] == "pytorch"
    server = json.loads(next((tmp_path / "export").rglob("config_fed_server.json")).read_text())
    persistor = next(c for c in server["components"] if c["id"] == recipe._job.comp_ids["persistor_id"])
    assert persistor["args"].get("allow_numpy_conversion", False) is False


@pytest.mark.parametrize(
    "site_formats, expected",
    [
        (("numpy", None), "numpy.*pytorch"),
        (("numpy", "pytorch"), "numpy.*pytorch"),
        ((ExchangeFormat.RAW, "numpy"), "numpy.*raw"),
        (("raw", None), "pytorch.*raw"),
        (("raw", "keras_layer_weights"), "keras_layer_weights.*raw"),
    ],
)
def test_sites_must_share_one_exchange_format(tmp_path, site_formats, expected):
    script = tmp_path / "train.py"
    script.touch()
    recipe = FedAvgRecipe(model=nn.Linear(2, 1), min_clients=2, train_script=str(script))
    config = {f"site-{i}": {"server_expected_format": f} for i, f in enumerate(site_formats, 1)}
    with pytest.raises(ValueError, match=f"same server_expected_format.*{expected}"):
        set_per_site_config(recipe, config)


@pytest.mark.parametrize("raw_settings", [{}, {"server_expected_format": None}, {"server_expected_format": "pytorch"}])
def test_raw_trainer_requires_an_explicit_common_format(tmp_path, raw_settings):
    script = tmp_path / "train.py"
    script.touch()
    recipe = FedAvgRecipe(model=nn.Linear(2, 1), min_clients=2, train_script=str(script))
    config = {"site-1": {"framework": "raw", **raw_settings}, "site-2": {}}
    with pytest.raises(ValueError, match="raw.*explicit.*server_expected_format"):
        set_per_site_config(recipe, config)

    # A rejected configuration can be corrected before the client apps are built.
    for site in config.values():
        site["server_expected_format"] = "pytorch"
    set_per_site_config(recipe, config)
    recipe._ensure_client_apps_prepared()
    for site in config:
        assert get_client_executor(recipe, site)._server_expected_format == ExchangeFormat.PYTORCH


@pytest.mark.parametrize("recipe_format,site_format", [(None, "numpy"), ("pytorch", "numpy"), ("numpy", "pytorch")])
def test_raw_trainer_cannot_override_initial_weight_format(tmp_path, recipe_format, site_format):
    script = tmp_path / "train.py"
    script.touch()
    recipe = FedAvgRecipe(
        model=nn.Linear(2, 1), min_clients=2, train_script=str(script), server_expected_format=recipe_format
    )
    config = {
        "site-1": {"framework": "raw", "server_expected_format": site_format},
        "site-2": {"server_expected_format": site_format},
    }
    with pytest.raises(ValueError, match="raw.*server_expected_format.*recipe"):
        set_per_site_config(recipe, config)


@pytest.mark.parametrize("conversion,server_format", [(False, "numpy"), (True, "pytorch")])
def test_raw_trainer_requires_matching_supplied_pt_persistor(tmp_path, conversion, server_format):
    from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor

    script = tmp_path / "train.py"
    script.touch()
    persistor = PTFileModelPersistor(model=nn.Linear(2, 1), allow_numpy_conversion=conversion)
    recipe = FedAvgRecipe(
        model_persistor=persistor, min_clients=2, train_script=str(script), server_expected_format=server_format
    )
    with pytest.raises(ValueError, match="raw.*allow_numpy_conversion"):
        set_per_site_config(recipe, {"site-1": {"framework": "raw"}, "site-2": {}})
    assert persistor.allow_numpy_conversion is conversion


@pytest.mark.parametrize("server_format", [ExchangeFormat.NUMPY, ExchangeFormat.PYTORCH])
def test_raw_trainer_can_inherit_an_explicit_recipe_format(tmp_path, server_format):
    from nvflare.apis.fl_context import FLContext
    from nvflare.fuel.utils.constants import FrameworkType

    script = tmp_path / "train.py"
    script.touch()
    recipe = FedAvgRecipe(
        model=nn.Linear(2, 1), min_clients=2, train_script=str(script), server_expected_format=server_format
    )
    set_per_site_config(recipe, {"site-1": {"framework": FrameworkType.RAW}, "site-2": {}})
    recipe._ensure_client_apps_prepared()
    persistor = get_server_component(recipe, recipe._job.comp_ids["persistor_id"])
    weights = persistor.load_model(FLContext())["weights"]
    assert isinstance(weights["weight"], np.ndarray if server_format == ExchangeFormat.NUMPY else torch.Tensor)
    assert get_client_executor(recipe, "site-1")._params_exchange_format == ExchangeFormat.RAW
    assert get_client_executor(recipe, "site-2")._params_exchange_format == ExchangeFormat.PYTORCH
    for site in ("site-1", "site-2"):
        assert get_client_executor(recipe, site)._server_expected_format == server_format


@pytest.mark.parametrize("framework", ["numpy", "tensorflow"])
@pytest.mark.parametrize("supplied_persistor", [False, True])
def test_array_trainer_rejects_numpy_declarations_with_tensor_weights(tmp_path, framework, supplied_persistor):
    from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor

    script = tmp_path / "train.py"
    script.touch()
    model = nn.Linear(2, 1)
    if supplied_persistor:
        recipe = FedAvgRecipe(
            model_persistor=PTFileModelPersistor(model=model),
            server_expected_format=ExchangeFormat.NUMPY,
            min_clients=2,
            train_script=str(script),
        )
    else:
        recipe = FedAvgRecipe(model=model, min_clients=2, train_script=str(script))
    config = {
        "site-1": {"framework": framework, "server_expected_format": "numpy"},
        "site-2": {"server_expected_format": ExchangeFormat.NUMPY},
    }
    with pytest.raises(ValueError, match="NumPy.*server_expected_format.*recipe"):
        set_per_site_config(recipe, config)
    assert recipe.configured_sites() == []


@pytest.mark.parametrize("server_format", [ExchangeFormat.RAW, ExchangeFormat.NUMPY])
def test_sites_can_share_a_server_format_across_trainers(tmp_path, server_format):
    from nvflare.apis.fl_context import FLContext

    script = tmp_path / "train.py"
    script.touch()
    recipe = FedAvgRecipe(
        model=nn.Linear(2, 1), min_clients=2, train_script=str(script), server_expected_format=server_format
    )
    set_per_site_config(
        recipe,
        {
            "site-1": {"server_expected_format": server_format},
            "site-2": {"server_expected_format": server_format.value, "framework": "numpy"},
        },
    )
    recipe._ensure_client_apps_prepared()
    if server_format == ExchangeFormat.NUMPY:
        persistor = get_server_component(recipe, recipe._job.comp_ids["persistor_id"])
        weights = persistor.load_model(FLContext())["weights"]
        assert isinstance(weights["weight"], np.ndarray)
    for site, native in [("site-1", ExchangeFormat.PYTORCH), ("site-2", ExchangeFormat.NUMPY)]:
        executor = get_client_executor(recipe, site)
        assert executor._params_exchange_format == native
        assert executor._server_expected_format == server_format


def test_fedavg_he_loads_numpy_weights_for_pytorch_clients(tmp_path):
    pytest.importorskip("tenseal")
    from nvflare.apis.fl_context import FLContext
    from nvflare.app_opt.pt.recipes.fedavg_he import FedAvgRecipeWithHE

    script = tmp_path / "train.py"
    script.write_text("# training script\n")
    model = nn.Linear(2, 1)
    recipe = FedAvgRecipeWithHE(model=model, min_clients=2, train_script=str(script))
    executor = get_client_executor(recipe, ALL_SITES)
    assert executor._params_exchange_format == ExchangeFormat.PYTORCH
    assert executor._server_expected_format == ExchangeFormat.NUMPY

    persistor = get_server_component(recipe, recipe._job.comp_ids["persistor_id"])
    weights = persistor.load_model(FLContext())["weights"]
    assert isinstance(weights["weight"], np.ndarray)
    np.testing.assert_array_equal(weights["weight"], model.weight.detach().numpy())
