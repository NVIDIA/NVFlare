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
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.client.config import ExchangeFormat, TransferType
from nvflare.recipe import add_final_global_evaluation, set_per_site_config
from tests.integration_test.src.utils import stop_site_processes

ROOT = Path(__file__).resolve().parents[3]
AGGREGATOR = ROOT / "examples/advanced/cifar10/pt/cifar10-sim/cifar10_custom_aggr/custom_aggregators.py"

TRAIN = """
import torch
import nvflare.client as flare

flare.init()
net = torch.nn.Sequential(torch.nn.Linear(2, 1), torch.nn.BatchNorm1d(1))
while flare.is_running():
    model = flare.receive()
    net.load_state_dict(model.params)
    if flare.is_evaluate():
        flare.send(flare.FLModel(metrics={"weight": net[0].weight.mean().item()}))
    else:
        step = 1 if flare.get_site_name() == "site-1" else 3
        flare.send(flare.FLModel(params={k: v + step for k, v in net.state_dict().items()}, metrics={"accuracy": 0.5}))
"""

NUMPY_TRAIN = """
import numpy as np
import nvflare.client as flare

flare.init()
while flare.is_running():
    params = flare.receive().params
    assert isinstance(params["0.weight"], np.ndarray)
    assert params["1.num_batches_tracked"].shape == ()
    if flare.is_evaluate():
        flare.send(flare.FLModel(metrics={"weight": params["0.weight"].mean().item()}))
    else:
        step = 1 if flare.get_site_name() == "site-1" else 3
        flare.send(flare.FLModel(params={k: v + step for k, v in params.items()}, metrics={"accuracy": 0.5}))
"""


@pytest.mark.parametrize(
    "exchange_format,transfer_type,numpy_source,inline,numpy_site",
    [
        (ExchangeFormat.PYTORCH, TransferType.FULL, False, False, None),
        (ExchangeFormat.NUMPY, TransferType.FULL, False, False, None),
        (ExchangeFormat.PYTORCH, TransferType.DIFF, True, False, None),
        (ExchangeFormat.NUMPY, TransferType.DIFF, False, True, None),
        pytest.param(None, TransferType.FULL, False, False, "site-1", id="numpy-external"),
        pytest.param(None, TransferType.FULL, False, False, "site-2", id="numpy-in-process"),
    ],
)
def test_numpy_aggregate_reaches_pytorch_trainers(
    tmp_path, monkeypatch, single_threaded_torch, exchange_format, transfer_type, numpy_source, inline, numpy_site
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(ROOT), os.environ.get("PYTHONPATH", ""))))
    monkeypatch.syspath_prepend(str(AGGREGATOR.parent))
    spec = importlib.util.spec_from_file_location(AGGREGATOR.stem, AGGREGATOR)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    (tmp_path / "train.py").write_text(TRAIN)
    checkpoint = tmp_path / "initial.pt"
    model = torch.nn.Sequential(torch.nn.Linear(2, 1), torch.nn.BatchNorm1d(1))
    torch.save({key: torch.zeros_like(value) for key, value in model.state_dict().items()}, checkpoint)
    recipe = FedAvgRecipe(
        name="exchange",
        model_persistor=PTFileModelPersistor(
            source_ckpt_file_full_name=str(checkpoint), allow_numpy_conversion=numpy_source
        ),
        train_script="train.py",
        min_clients=2,
        num_rounds=2,
        # The NumPy-source case must exercise native tensor differences from the default aggregator.
        aggregator=None if numpy_source else module.MedianAggregator(),
        server_expected_format=exchange_format,
        params_transfer_type=transfer_type,
    )
    if inline:
        recipe.add_server_config({"tensor_download_chunk_size": 0})
    sites = {"site-1": {"launch_external_process": True, "command": [sys.executable, "-u"]}, "site-2": {}}
    if numpy_site:
        (tmp_path / "numpy_train.py").write_text(NUMPY_TRAIN)
        sites[numpy_site].update(framework="numpy", train_script="numpy_train.py")
    set_per_site_config(recipe, sites)
    add_final_global_evaluation(recipe, validation_timeout=60)
    recipe.export(str(tmp_path))

    # A decoder regression can leave the client retrying its first download indefinitely.
    workspace = tmp_path / "workspace"
    command = [sys.executable, "-m", "nvflare.private.fed.app.simulator.simulator", "exchange", "-w", str(workspace)]
    log = tmp_path / "simulator.log"
    with log.open("w") as output:
        process = subprocess.Popen(
            [*command, "-c", "site-1,site-2", "-t", "2"],
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            assert process.wait(timeout=180) == 0, log.read_text()[-5000:]
        except subprocess.TimeoutExpired:
            pytest.fail(f"Simulator timed out. Last output\n{log.read_text()[-5000:]}")
        finally:
            stop_site_processes(process, str(workspace))

    run = workspace / "server" / "simulate_job"
    state = torch.load(run / "app_server" / "FL_global_model.pt", weights_only=True)["model"]
    torch.testing.assert_close(state["0.weight"], torch.full((1, 2), 4.0))
    assert state["1.num_batches_tracked"].item() == 4
    results = json.loads((run / "cross_site_val" / "cross_val_results.json").read_text())
    for site in ("site-1", "site-2"):
        assert results[site]["SRV_FL_global_model.pt"]["weight"] == 4.0
