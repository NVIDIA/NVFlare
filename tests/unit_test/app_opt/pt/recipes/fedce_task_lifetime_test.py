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

torch = pytest.importorskip("torch")

from nvflare.apis.dxo import DataKind
from nvflare.app_common.aggregators.lazy import LazyAggregator
from nvflare.app_common.executors.client_api_executor import ClientAPIExecutor
from nvflare.app_common.workflows.scatter_and_gather import ScatterAndGather
from nvflare.app_opt.pt.fedce import FedCEModelAggregator
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.app_opt.pt.recipes.fedce import FedCERecipe
from nvflare.client.config import ExchangeFormat, TransferType
from nvflare.job_config.api import FedJob
from nvflare.recipe import set_per_site_config


@pytest.mark.parametrize("selection", ["common", "per_site", "export_override"])
def test_fedce_exports_client_task_lifetime_configuration(tmp_path, selection):
    script = tmp_path / "client.py"
    script.write_text("pass\n")
    recipe = FedCERecipe(model=torch.nn.Linear(2, 1), min_clients=2, train_script=str(script))
    if selection == "export_override":
        kwargs = {"client_exec_params": {"execution_lifetime": "task"}}
    else:
        kwargs = {}
        if selection == "per_site":
            set_per_site_config(recipe, {"site-1": {}, "site-2": {}})
            recipe.add_client_config({"execution_lifetime": "task"}, clients=["site-1"])
        else:
            recipe.add_client_config({"execution_lifetime": "task"})
    recipe.export(str(tmp_path / "export"), **kwargs)
    configs = list((tmp_path / "export" / recipe.name).rglob("config_fed_client.json"))
    assert any(json.loads(config.read_text()).get("execution_lifetime", "job") == "task" for config in configs)


@pytest.mark.parametrize("subclass", [False, True])
def test_fedce_aggregator_allows_task_lifetime_through_fedavg(tmp_path, subclass):
    class CustomFedCEAggregator(FedCEModelAggregator):
        pass

    script = tmp_path / "client.py"
    script.write_text("pass\n")
    aggregator_type = CustomFedCEAggregator if subclass else FedCEModelAggregator
    recipe = FedAvgRecipe(
        model=torch.nn.Linear(2, 1),
        min_clients=2,
        train_script=str(script),
        aggregator=aggregator_type(trainable_param_names=["weight", "bias"]),
        aggregator_data_kind=DataKind.WEIGHT_DIFF,
        server_expected_format=ExchangeFormat.PYTORCH,
        params_transfer_type=TransferType.DIFF,
        execution_lifetime="task",
    )
    recipe.export(str(tmp_path / "export"))
    config = tmp_path / "export" / recipe.name / "app" / "config" / "config_fed_client.json"
    assert json.loads(config.read_text())["execution_lifetime"] == "task"


def test_lazy_fedce_aggregator_allows_task_export(tmp_path):
    job = FedJob(name="lazy-fedce", execution_lifetime="task")
    job.to_server(FedCEModelAggregator(), id="fedce")
    job.to_server(LazyAggregator(aggregator_id="fedce"), id="lazy")
    job.to_server(ScatterAndGather(aggregator_id="lazy"))
    job.to_clients(ClientAPIExecutor(execution_mode="in_process", task_script_path="train.py"))

    job.export_job(str(tmp_path))
    config_dir = tmp_path / job.name / "app" / "config"
    client = json.loads((config_dir / "config_fed_client.json").read_text())
    server = json.loads((config_dir / "config_fed_server.json").read_text())
    assert client["execution_lifetime"] == "task"
    wrapper = next(component for component in server["components"] if component["id"] == "lazy")
    assert wrapper["args"]["aggregator_id"] == "fedce"
