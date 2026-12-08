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

"""Slow integration tests for experiment tracking with recipes.

These are smoke tests to verify that add_experiment_tracking() works with recipes without errors.
Tests verify:
- add_experiment_tracking() can be called successfully
- The job completes and produces a workspace
- The MLflow job creates its job-local SQLite database

Tests do NOT verify:
- TensorBoard event files are created
- Metrics are logged correctly
- Tracking output content or format

These tests use the CIFAR-10 dataset and run real training.

To run manually:
    cd tests/integration_test
    pytest slow/experiment_tracking_recipes_test.py -v
"""

import json
import os
from textwrap import dedent

import pytest

from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv
from nvflare.recipe.utils import add_experiment_tracking
from tests.integration_test.tools.prepare_cifar10 import prepare_cifar10

INTEGRATION_TEST_ROOT = os.path.dirname(os.path.dirname(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(INTEGRATION_TEST_ROOT))


@pytest.fixture(scope="module")
def cifar10_data_root(tmp_path_factory):
    """Prepare CIFAR-10 once so simulated clients do not race on the same download/extract path."""
    data_root = str(tmp_path_factory.mktemp("cifar10_data"))
    prepare_cifar10(data_root)
    return data_root


class TestExperimentTrackingRecipes:
    """Smoke tests for experiment tracking integration with Recipe API.

    These tests verify that experiment tracking can be added to recipes without errors
    and that jobs complete successfully. The MLflow test also checks for its database.
    """

    @property
    def client_script_path(self):
        """Get absolute path to client.py script from tensorboard example."""
        return os.path.join(REPO_ROOT, "examples/advanced/experiment-tracking/tensorboard/client.py")

    @property
    def client_script_dir(self):
        return os.path.dirname(self.client_script_path)

    @property
    def model_path(self):
        return os.path.join(self.client_script_dir, "model.py")

    def _add_model_to_apps(self, recipe):
        recipe.job.add_file_to_server(self.model_path)
        for site_name in ("site-1", "site-2"):
            recipe.job.add_file_to(self.model_path, site_name)

    def _assert_exported_client_configs_have_executors(self, recipe, export_root: str):
        recipe.export(export_root)
        job_root = os.path.join(export_root, recipe.name)
        assert os.path.exists(os.path.join(job_root, "app_server", "custom", "model.py"))
        for site_name in ("site-1", "site-2"):
            client_config_path = os.path.join(job_root, f"app_{site_name}", "config", "config_fed_client.json")
            with open(client_config_path, "r") as f:
                client_config = json.load(f)
            assert client_config.get("executors"), f"{client_config_path} has no executors"
            assert os.path.exists(os.path.join(job_root, f"app_{site_name}", "custom", "model.py"))

    def _per_site_config(self, dataset_path: str, model_dir: str) -> dict[str, dict[str, str]]:
        return {
            site_name: {
                "train_args": (
                    f"--dataset_path {dataset_path} "
                    f"--model_path {os.path.join(model_dir, site_name + '_cifar_net.pth')} "
                    "--batch_size 512 --num_workers 0 --local_epochs 1"
                )
            }
            for site_name in ("site-1", "site-2")
        }

    def test_per_site_export_preserves_client_executors(self, tmp_path):
        """Adding shared model files must not replace per-site client apps."""
        recipe = FedAvgRecipe(
            name="test_export",
            min_clients=2,
            num_rounds=1,
            model={"class_path": "model.SimpleNetwork", "args": {}},
            train_script=self.client_script_path,
            per_site_config=self._per_site_config(str(tmp_path / "data"), str(tmp_path)),
        )
        self._add_model_to_apps(recipe)

        # Exercise the same mutation path as the runtime tests.
        add_experiment_tracking(recipe, "tensorboard")

        self._assert_exported_client_configs_have_executors(recipe, str(tmp_path / "export"))

    def test_tensorboard_tracking_integration(self, cifar10_data_root):
        """Test TensorBoard tracking can be added and job completes."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            env = SimEnv(clients=["site-1", "site-2"], workspace_root=os.path.join(tmpdir, "test_tensorboard"))
            recipe = FedAvgRecipe(
                name="test_tensorboard",
                min_clients=2,
                num_rounds=1,
                model={"class_path": "model.SimpleNetwork", "args": {}},
                train_script=self.client_script_path,
                per_site_config=self._per_site_config(cifar10_data_root, tmpdir),
            )
            self._add_model_to_apps(recipe)

            # Add TensorBoard tracking
            add_experiment_tracking(recipe, "tensorboard")

            # Run and verify completion
            run = recipe.execute(env)
            assert run.get_result() is not None
            assert os.path.exists(run.get_result())

    def test_mlflow_tracking_integration(self, tmp_path):
        """Test MLflow tracking creates a job-local SQLite database."""
        script = tmp_path / "train.py"
        script.write_text(
            dedent(
                """\
                import nvflare.client as flare
                from nvflare.client.tracking import MLflowWriter


                def main():
                    flare.init()
                    model = flare.receive()
                    MLflowWriter().log_metric("accuracy", 1.0, step=0)
                    flare.send(flare.FLModel(params=model.params, metrics={"accuracy": 1.0}))


                if __name__ == "__main__":
                    main()
                """
            )
        )
        env = SimEnv(clients=["site-1", "site-2"], workspace_root=str(tmp_path / "sim"))
        recipe = FedAvgRecipe(
            name="test_mlflow",
            min_clients=2,
            num_rounds=1,
            model={"class_path": "torch.nn.Linear", "args": {"in_features": 1, "out_features": 1}},
            train_script=str(script),
        )
        add_experiment_tracking(recipe, "mlflow")

        run = recipe.execute(env)
        result = run.get_result()
        assert result is not None
        assert os.path.isfile(os.path.join(result, "server", "simulate_job", "mlflow.db"))
