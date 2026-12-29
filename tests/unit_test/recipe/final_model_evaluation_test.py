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
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.app_opt.pt.recipes.fedce import FedCERecipe
from nvflare.app_opt.pt.recipes.fedprox import FedProxRecipe
from nvflare.app_opt.sklearn.recipes.fedavg import SklearnFedAvgRecipe
from nvflare.app_opt.sklearn.recipes.kmeans import KMeansFedAvgRecipe
from nvflare.app_opt.sklearn.recipes.svm import SVMFedAvgRecipe


@pytest.mark.parametrize("kind", ["pt", "fedprox", "fedce", "numpy", "sklearn", "kmeans", "svm"])
def test_final_evaluation_recipe_options_reach_exported_controller(tmp_path, kind):
    script = tmp_path / "train.py"
    script.write_text("# training script\n")
    kwargs = dict(
        name="final_eval",
        min_clients=2,
        train_script=str(script),
        evaluate_final_model=True,
        final_evaluation_timeout=17,
    )
    if kind == "numpy":
        recipe = NumpyFedAvgRecipe(model=[[1.0]], **kwargs)
    elif kind == "sklearn":
        recipe = SklearnFedAvgRecipe(model_params={"n_clusters": 2}, **kwargs)
    elif kind == "kmeans":
        recipe = KMeansFedAvgRecipe(**kwargs)
    elif kind == "svm":
        recipe = SVMFedAvgRecipe(**kwargs)
    else:
        cls = {"pt": FedAvgRecipe, "fedprox": FedProxRecipe, "fedce": FedCERecipe}[kind]
        recipe = cls(model=torch.nn.Linear(1, 1), **kwargs)
    recipe.export(str(tmp_path / "export"))
    path = next((tmp_path / "export").rglob("config_fed_server.json"))
    workflow = json.loads(path.read_text())["workflows"][0]
    assert workflow["args"]["evaluate_final_model"] is True
    assert workflow["args"]["final_evaluation_timeout"] == 17


@pytest.mark.parametrize("timeout", [0, -1, True, 1.5])
def test_final_evaluation_rejects_invalid_timeout(timeout):
    from nvflare.app_common.workflows.fedavg import FedAvg

    with pytest.raises(ValueError, match="positive integer"):
        FedAvg(evaluate_final_model=True, final_evaluation_timeout=timeout)


@pytest.mark.parametrize("enabled", [False, True])
def test_numpy_final_evaluation_is_answered_by_the_client_script(tmp_path, enabled):
    from nvflare.recipe.utils import add_cross_site_evaluation

    script = tmp_path / "train.py"
    script.write_text("# training script\n")
    recipe = NumpyFedAvgRecipe(
        name="final_eval", model=[[1.0]], min_clients=2, train_script=str(script), evaluate_final_model=enabled
    )
    add_cross_site_evaluation(recipe)
    recipe.export(str(tmp_path / "export"))
    path = next((tmp_path / "export").rglob("config_fed_client.json"))
    executors = json.loads(path.read_text())["executors"]
    # An exact "validate" registration takes precedence over the script's wildcard.
    validators = [e for e in executors if "validate" in e["tasks"]]
    assert len(validators) == (0 if enabled else 1)
    assert any(e["tasks"] == ["*"] for e in executors)
