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

from nvflare.apis.fl_component import FLComponent
from nvflare.app_common.aggregators import InTimeAccumulateWeightedAggregator
from nvflare.app_common.aggregators.lazy import LazyAggregator
from nvflare.app_common.executors.client_api_executor import ClientAPIExecutor
from nvflare.app_common.workflows.scatter_and_gather import ScatterAndGather
from nvflare.app_opt.pt.fedce import FedCEModelAggregator
from nvflare.fuel.utils.class_loader import load_class
from nvflare.job_config.api import FedJob
from nvflare.job_config.fed_app_config import ServerAppConfig
from nvflare.job_config.task_workflows import validate_task_workflows
from tests.task_workflows_test_utils import CustomLazyAggregator


@pytest.mark.parametrize("lifetime", ["job", "task"])
@pytest.mark.parametrize("fedce", [False, True])
@pytest.mark.parametrize("subclass", [False, True])
def test_lazy_aggregator_checks_underlying_fedce_at_export(tmp_path, lifetime, fedce, subclass):
    aggregator_type = CustomLazyAggregator if subclass else LazyAggregator
    job = FedJob(name="lazy-fedce", execution_lifetime=lifetime)
    job.to_server(FedCEModelAggregator() if fedce else InTimeAccumulateWeightedAggregator(), id="inner")
    job.to_server(aggregator_type(aggregator_id="inner"), id="lazy")
    job.to_server(ScatterAndGather(aggregator_id="lazy"))
    job.to_clients(ClientAPIExecutor(execution_mode="in_process", task_script_path="train.py"))

    if fedce and lifetime == "task":
        with pytest.raises(ValueError, match="FedCE previous-model and score-history state.*use job lifetime"):
            job.export_job(str(tmp_path))
    else:
        job.export_job(str(tmp_path))
        config_dir = tmp_path / job.name / "app" / "config"
        server = json.loads((config_dir / "config_fed_server.json").read_text())
        client = json.loads((config_dir / "config_fed_client.json").read_text())
        wrapper = next(component for component in server["components"] if component["id"] == "lazy")
        assert server["workflows"][0]["args"]["aggregator_id"] == "lazy"
        assert wrapper["args"]["aggregator_id"] == "inner"
        assert load_class(wrapper["path"]) is aggregator_type
        assert client.get("execution_lifetime", "job") == lifetime


@pytest.mark.parametrize("lifetime", ["job", "task"])
def test_unused_fedce_component_requires_job_lifetime(tmp_path, lifetime):
    job = FedJob(name="unused-fedce", execution_lifetime=lifetime)
    job.to_server(FedCEModelAggregator(), id="unused_fedce")
    job.to_server(InTimeAccumulateWeightedAggregator(), id="weighted")
    job.to_server(ScatterAndGather(aggregator_id="weighted"))
    job.to_clients(ClientAPIExecutor(execution_mode="in_process", task_script_path="train.py"))

    if lifetime == "task":
        with pytest.raises(ValueError, match="FedCEModelAggregator.*FedCE previous-model.*use job lifetime"):
            job.export_job(str(tmp_path))
    else:
        job.export_job(str(tmp_path))
        config_file = tmp_path / job.name / "app" / "config" / "config_fed_server.json"
        config = json.loads(config_file.read_text())
        assert "unused_fedce" in {component["id"] for component in config["components"]}


def test_default_component_declares_no_task_lifetime_restriction():
    assert FLComponent().task_lifetime_unsupported_reason() is None


@pytest.mark.parametrize("placement", ["workflow", "component"])
def test_custom_component_can_declare_task_lifetime_restriction(placement):
    class JobOnlyComponent(FLComponent):
        def task_lifetime_unsupported_reason(self):
            return "custom state requires a resident client"

    class JobOnlyWorkflow(ScatterAndGather):
        def task_lifetime_unsupported_reason(self):
            return "custom state requires a resident client"

    server_app = ServerAppConfig()
    # Server components may also be ordinary Python objects without lifecycle hooks.
    server_app.add_component("plain", object())
    if placement == "workflow":
        server_app.add_workflow("workflow", JobOnlyWorkflow())
    else:
        server_app.add_component("component", JobOnlyComponent())

    with pytest.raises(ValueError, match="does not support task lifetime.*custom state.*use job lifetime"):
        validate_task_workflows(server_app)
