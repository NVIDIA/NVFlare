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

from nvflare.app_common.executors.client_api_executor import ClientAPIExecutor
from nvflare.app_common.np.recipes.fedavg import NumpyFedAvgRecipe
from nvflare.app_common.np.recipes.lr.fedavg import FedAvgLrRecipe
from nvflare.app_opt.pt.recipes.cyclic import CyclicRecipe
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.app_opt.pt.recipes.fedce import FedCERecipe
from nvflare.app_opt.pt.recipes.fedopt import FedOptRecipe
from nvflare.app_opt.pt.recipes.fedprox import FedProxRecipe
from nvflare.app_opt.pt.recipes.scaffold import ScaffoldRecipe
from nvflare.app_opt.sklearn.recipes.fedavg import SklearnFedAvgRecipe
from nvflare.app_opt.sklearn.recipes.kmeans import KMeansFedAvgRecipe
from nvflare.app_opt.sklearn.recipes.svm import SVMFedAvgRecipe
from nvflare.client.config import ConfigKey


@pytest.mark.parametrize(
    "kind",
    [
        "pt",
        "fedopt",
        "fedprox",
        "fedce",
        "numpy",
        "sklearn",
        "kmeans",
        "svm",
        "lr",
        "scaffold",
        "cyclic",
        "tf_fedopt",
        "tf_scaffold",
        "tf_cyclic",
    ],
)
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
    if kind.startswith("tf_"):
        pytest.importorskip("tensorflow")
        from nvflare.app_opt.tf.recipes.cyclic import CyclicRecipe as TFCyclicRecipe
        from nvflare.app_opt.tf.recipes.fedopt import FedOptRecipe as TFFedOptRecipe
        from nvflare.app_opt.tf.recipes.scaffold import ScaffoldRecipe as TFScaffoldRecipe

        cls = {"tf_fedopt": TFFedOptRecipe, "tf_scaffold": TFScaffoldRecipe, "tf_cyclic": TFCyclicRecipe}[kind]
        if kind == "tf_cyclic":
            recipe = cls(initial_ckpt="/server/model.keras", **kwargs)
        else:
            recipe = cls(model={"class_path": "tensorflow.keras.Sequential", "args": {}}, **kwargs)
    elif kind == "lr":
        recipe = FedAvgLrRecipe(**kwargs)
    elif kind == "numpy":
        recipe = NumpyFedAvgRecipe(model=[[1.0]], **kwargs)
    elif kind == "sklearn":
        recipe = SklearnFedAvgRecipe(model_params={"n_clusters": 2}, **kwargs)
    elif kind == "kmeans":
        recipe = KMeansFedAvgRecipe(**kwargs)
    elif kind == "svm":
        recipe = SVMFedAvgRecipe(**kwargs)
    else:
        cls = {
            "pt": FedAvgRecipe,
            "fedopt": FedOptRecipe,
            "fedprox": FedProxRecipe,
            "fedce": FedCERecipe,
            "scaffold": ScaffoldRecipe,
            "cyclic": CyclicRecipe,
        }[kind]
        recipe = cls(model=torch.nn.Linear(1, 1), **kwargs)
    recipe.export(str(tmp_path / "export"))
    path = next((tmp_path / "export").rglob("config_fed_server.json"))
    config = json.loads(path.read_text())
    workflow = config["workflows"][0]
    if kind == "tf_cyclic":
        persistor = next(c for c in config["components"] if c["id"] == "persistor")
        assert persistor["args"]["source_ckpt_file_full_name"] == "/server/model.keras"
    if kind in ("lr", "fedopt", "scaffold", "cyclic", "tf_fedopt", "tf_scaffold", "tf_cyclic"):
        selectors = [c for c in config["components"] if c["id"] == "model_selector"]
        assert len(selectors) == 1
        assert selectors[0]["args"]["key_metric"] == "accuracy"
    assert workflow["args"]["evaluate_final_model"] is True
    assert workflow["args"]["final_evaluation_timeout"] == 17
    if kind == "pt":
        client = json.loads(next(tmp_path.rglob("config_fed_client.json")).read_text())
        assert not client["executors"][0]["executor"]["args"].get("auto_validate", False)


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


@pytest.mark.parametrize(
    "recipe_cls", [FedAvgRecipe, FedProxRecipe, FedOptRecipe, FedCERecipe, ScaffoldRecipe, CyclicRecipe]
)
@pytest.mark.parametrize("external", [False, True])
def test_auto_validate_reaches_client_api_without_requesting_final_evaluation(tmp_path, recipe_cls, external):
    script = tmp_path / "train.py"
    script.write_text("# Lightning client\n")
    recipe = recipe_cls(
        model=torch.nn.Linear(1, 1),
        min_clients=2,
        train_script=str(script),
        launch_external_process=external,
        auto_validate=True,
    )
    recipe.export(str(tmp_path / "export"))
    client = json.loads(next(tmp_path.rglob("config_fed_client.json")).read_text())
    server = json.loads(next(tmp_path.rglob("config_fed_server.json")).read_text())
    args = client["executors"][0]["executor"]["args"]
    assert args["execution_mode"] == ("external_process" if external else "in_process")
    assert args["auto_validate"] is True
    assert "auto_validate" not in server["workflows"][0]["args"]
    assert not server["workflows"][0]["args"].get("evaluate_final_model", False)
    context = ClientAPIExecutor(**args)._build_backend_context()
    exchange = context.build_task_metadata("site-1", "job", "validate")[ConfigKey.TASK_EXCHANGE]
    assert exchange[ConfigKey.AUTO_VALIDATE] is True
    assert exchange[ConfigKey.TRAIN_WITH_EVAL] is False
    assert exchange[ConfigKey.TRAIN_TASK_NAME] == "train"
    assert exchange[ConfigKey.EVAL_TASK_NAME] == "validate"


@pytest.mark.parametrize("recipe_cls", [FedAvgRecipe, CyclicRecipe])
def test_auto_validate_rejects_a_string_at_recipe_construction(tmp_path, recipe_cls):
    script = tmp_path / "train.py"
    script.write_text("# Lightning client\n")
    with pytest.raises(TypeError, match="auto_validate"):
        recipe_cls(model=torch.nn.Linear(1, 1), min_clients=2, train_script=str(script), auto_validate="False")
