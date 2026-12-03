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

import numpy as np
import pytest

from nvflare.app_common.np.recipes.cross_site_eval import NumpyCrossSiteEvalRecipe
from nvflare.fuel.utils.constants import FrameworkType
from nvflare.recipe import add_cross_site_evaluation, set_per_site_config
from nvflare.recipe.fedavg import FedAvgRecipe


def _recipe(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("pass\n")
    return FedAvgRecipe(min_clients=1, framework=FrameworkType.NUMPY, model=np.zeros(2), train_script=str(script))


@pytest.mark.parametrize("selection", ["common_before", "common_after", "per_site", "export_override"])
def test_local_model_submission_rejects_effective_task_lifetime(tmp_path, selection):
    recipe = _recipe(tmp_path)
    if selection == "per_site":
        set_per_site_config(recipe, {"site-1": {}, "site-2": {}})
    if selection == "common_before":
        recipe.add_client_config({"execution_lifetime": "task"})
    add_cross_site_evaluation(recipe)
    if selection == "common_after":
        recipe.add_client_config({"execution_lifetime": "task"})
    elif selection == "per_site":
        recipe.add_client_config({"execution_lifetime": "task"}, clients=["site-1"])
    overrides = {"execution_lifetime": "task"} if selection == "export_override" else None

    with pytest.raises(ValueError, match="local-model submission requires job lifetime"):
        recipe.export(str(tmp_path / "export"), client_exec_params=overrides)
    assert not (tmp_path / "export").exists()


def test_local_model_submission_accepts_effective_job_lifetime_override(tmp_path):
    recipe = _recipe(tmp_path)
    recipe.add_client_config({"execution_lifetime": "task"})
    add_cross_site_evaluation(recipe)

    recipe.export(str(tmp_path / "export"), client_exec_params={"execution_lifetime": "job"})
    config_file = tmp_path / "export" / recipe.name / "app" / "config" / "config_fed_client.json"
    assert json.loads(config_file.read_text())["execution_lifetime"] == "job"
    with pytest.raises(ValueError, match="local-model submission requires job lifetime"):
        recipe.export(str(tmp_path / "task-export"))


def test_standalone_cross_site_eval_rejects_task_lifetime_before_export(tmp_path):
    script = tmp_path / "evaluate.py"
    script.write_text("pass\n")
    recipe = NumpyCrossSiteEvalRecipe(min_clients=1, eval_script=str(script))

    with pytest.raises(ValueError, match="local-model submission requires job lifetime"):
        recipe.export(str(tmp_path / "export"), client_exec_params={"execution_lifetime": "task"})
    assert not (tmp_path / "export").exists()


def test_local_model_submission_allows_task_lifetime_for_nonparticipating_site(tmp_path):
    recipe = _recipe(tmp_path)
    set_per_site_config(recipe, {"site-1": {}, "site-2": {}})
    recipe.add_client_config({"execution_lifetime": "task"}, clients=["site-2"])
    add_cross_site_evaluation(recipe, participating_clients=["site-1"])

    recipe.export(str(tmp_path / "export"))
    config_file = tmp_path / "export" / recipe.name / "app_site-2" / "config" / "config_fed_client.json"
    assert json.loads(config_file.read_text())["execution_lifetime"] == "task"
