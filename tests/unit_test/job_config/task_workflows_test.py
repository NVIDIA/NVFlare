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

from nvflare.app_common.aggregators import InTimeAccumulateWeightedAggregator
from nvflare.app_common.aggregators.lazy import LazyAggregator
from nvflare.app_common.executors.client_api_executor import ClientAPIExecutor
from nvflare.app_common.workflows.scatter_and_gather import ScatterAndGather
from nvflare.app_opt.pt.fedce import FedCEModelAggregator
from nvflare.job_config.api import FedJob


@pytest.mark.parametrize("lifetime", ["job", "task"])
@pytest.mark.parametrize("fedce", [False, True])
@pytest.mark.parametrize("subclass", [False, True])
def test_lazy_aggregator_checks_underlying_fedce_at_export(tmp_path, lifetime, fedce, subclass):
    class CustomLazyAggregator(LazyAggregator):
        pass

    aggregator_type = CustomLazyAggregator if subclass else LazyAggregator
    job = FedJob(name="lazy-fedce", execution_lifetime=lifetime)
    # An unused FedCE component must not affect an otherwise supported workflow.
    job.to_server(FedCEModelAggregator(), id="unused_fedce")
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
        assert client.get("execution_lifetime", "job") == lifetime
