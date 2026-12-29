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
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from nvflare.recipe.spec import Recipe

JOBS = (
    Path(__file__).resolve().parents[3]
    / "examples/tutorials/self-paced-training/part-5_federated_learning_applications_in_industries"
    / "chapter-12_federated_learning_in_financial_services/12.1_end_to_end_federated_fraud_detection/nvflare"
)


@pytest.mark.parametrize("task", ["enrich", "pre_process", "graph_construct"])
def test_etl_export_assigns_each_bank_its_task_without_pytorch(task, tmp_path, monkeypatch):
    banks = ["ZHSZUS33_Bank_1", "SHSHKHH1_Bank_2"]
    script = f"{task}.py"
    monkeypatch.chdir(JOBS)
    job = runpy.run_path(f"{task}_job.py")
    monkeypatch.setattr(sys, "argv", [f"{task}_job.py", "-co", "-c", *banks, "-p", script, "-w", str(tmp_path)])
    execute = Mock(side_effect=AssertionError("A config-only export must not start the simulator"))
    monkeypatch.setattr(Recipe, "execute", execute)
    job["main"]()

    exported = tmp_path / f"credit_card_{task}_job"
    meta = json.loads((exported / "meta.json").read_text())
    assert meta["min_clients"] == len(banks)
    server = json.loads((exported / "app_server/config/config_fed_server.json").read_text())
    assert server["workflows"][0]["args"]["task_name"] == task
    for bank in banks:
        assert meta["deploy_map"][f"app_{bank}"] == [bank]
        app = exported / f"app_{bank}"
        config = json.loads((app / "config/config_fed_client.json").read_text())
        executor = config["executors"][0]
        assert executor["tasks"] == [task]
        args = executor["executor"]["args"]
        assert args["params_exchange_format"] == "numpy"
        assert args["task_script_path"] == script
        assert (app / "custom" / script).read_bytes() == (JOBS / script).read_bytes()
