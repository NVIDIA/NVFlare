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

import pytest
import torch

from nvflare.app_common.np.recipes.fedavg import NumpyFedAvgRecipe
from nvflare.app_opt.pt.recipes.cyclic import CyclicRecipe
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.app_opt.pt.recipes.fedopt import FedOptRecipe
from nvflare.app_opt.pt.recipes.fedprox import FedProxRecipe
from nvflare.app_opt.pt.recipes.scaffold import ScaffoldRecipe
from nvflare.app_opt.sklearn.recipes.fedavg import SklearnFedAvgRecipe
from nvflare.recipe import set_per_site_config


@pytest.mark.parametrize("kind", ["fedavg", "fedprox", "fedopt", "scaffold", "cyclic", "numpy", "sklearn"])
@pytest.mark.parametrize("enabled", [False, True])
def test_model_saving_recipes_export_history_policy(tmp_path, kind, enabled):
    script = tmp_path / "train.py"
    script.write_text("# training script\n")
    kwargs = dict(
        name="history", train_script=str(script), min_clients=2, keep_model_history=enabled, model_history_interval=2
    )
    factories = {
        "fedavg": FedAvgRecipe,
        "fedprox": FedProxRecipe,
        "fedopt": FedOptRecipe,
        "scaffold": ScaffoldRecipe,
        "cyclic": CyclicRecipe,
    }
    if kind == "numpy":
        recipe = NumpyFedAvgRecipe(model=[[1.0]], **kwargs)
    elif kind == "sklearn":
        recipe = SklearnFedAvgRecipe(model_params={"n_clusters": 2}, **kwargs)
    else:
        recipe = factories[kind](model=torch.nn.Linear(1, 1), **kwargs)
    recipe.export(str(tmp_path / "export"))
    recipe.export(str(tmp_path / "export"))  # Policy installation must be idempotent.
    configs = list((tmp_path / "export").rglob("config_fed_*.json"))
    assert configs
    for path in configs:
        components = json.loads(path.read_text())["components"]
        policies = [c for c in components if c["id"] == "model_history_policy"]
        assert len(policies) == int(enabled)
        if enabled:
            assert policies[0]["args"]["model_history_interval"] == 2


def test_history_keeps_per_site_topology(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("# training script\n")
    recipe = FedAvgRecipe(model=torch.nn.Linear(1, 1), min_clients=2, train_script=str(script), keep_model_history=True)
    set_per_site_config(recipe, {"site-1": {}, "site-2": {}})
    recipe.export(str(tmp_path / "export"))
    assert sorted(recipe._job.clients) == ["site-1", "site-2"]
    for app in recipe._job._deploy_map.values():
        assert "model_history_policy" in app.app_config.components


def test_unsupported_custom_persistor_is_rejected_before_export(tmp_path):
    from nvflare.app_common.abstract.model_persistor import ModelPersistor

    class UnsupportedPersistor(ModelPersistor):
        def load_model(self, fl_ctx):
            return None

        def save_model(self, model, fl_ctx):
            pass

    script = tmp_path / "train.py"
    script.write_text("# training script\n")
    recipe = FedAvgRecipe(
        min_clients=1, train_script=str(script), model_persistor=UnsupportedPersistor(), keep_model_history=True
    )
    with pytest.raises(ValueError, match="UnsupportedPersistor does not support model history"):
        recipe.export(str(tmp_path / "export"))
    assert not (tmp_path / "export").exists()


def test_history_without_a_persistor_is_rejected_before_export(tmp_path):
    from nvflare.job_config.script_runner import FrameworkType
    from nvflare.recipe.fedavg import FedAvgRecipe as GenericFedAvgRecipe

    script = tmp_path / "train.py"
    script.write_text("# training script\n")
    recipe = GenericFedAvgRecipe(
        model={"class_path": "torch.nn.Linear", "args": {"in_features": 1, "out_features": 1}},
        min_clients=1,
        train_script=str(script),
        framework=FrameworkType.PYTORCH,
        keep_model_history=True,
    )
    with pytest.raises(ValueError, match="requires a model persistor"):
        recipe.export(str(tmp_path / "export"))
    assert not (tmp_path / "export").exists()


def test_history_passes_default_policy_when_server_app_is_not_byoc(tmp_path):
    from nvflare.apis.workspace import Workspace
    from nvflare.app_common.widgets.component_path_authorizer import ComponentPathAuthorizer

    script = tmp_path / "train.py"
    script.write_text("# training script\n")
    recipe = NumpyFedAvgRecipe(
        name="history", model=[[1.0]], train_script=str(script), min_clients=1, keep_model_history=True
    )
    # Per-site apps bundle the script with the clients only, so the server app is still policy-checked.
    set_per_site_config(recipe, {"site-1": {}})
    recipe.export(str(tmp_path / "export"))
    (path,) = (tmp_path / "export").rglob("config_fed_server.json")
    assert not (path.parent.parent / "custom").exists()
    config = json.loads(path.read_text())
    assert "model_history_policy" in [c["id"] for c in config["components"]]
    # A site without its own allow list uses the default, whatever resources this process loaded before.
    site = tmp_path / "site"
    (site / "startup").mkdir(parents=True)
    (site / "local").mkdir()
    (site / "local" / "resources.json").write_text("{}")
    workspace = Workspace(str(site), site_name="server")
    authorizer = ComponentPathAuthorizer()
    for component in config["components"] + config["workflows"]:
        authorizer.authorize_component_config(component, workspace=workspace)  # Raises if the policy rejects it.
