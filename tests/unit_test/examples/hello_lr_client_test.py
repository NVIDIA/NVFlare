# Copyright (c) 2027, NVIDIA CORPORATION.  All rights reserved.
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
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from nvflare.app_common.abstract.fl_model import FLModel
from nvflare.app_common.np.constants import NPConstants
from nvflare.app_common.workflows.lr.fedavg import FedAvgLR

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
CLIENTS = {
    "hello-lr": EXAMPLES / "hello-world/hello-lr/client.py",
    "course": EXAMPLES / "tutorials/self-paced-training/part-1_federated_learning_introduction"
    "/chapter-2_develop_federated_learning_applications/02.4_convert_machine_learning_to_federated_learning"
    "/02.4.1_convert_logistic_regression_to_federated_learning/code/client.py",
}


@pytest.mark.parametrize("example", CLIENTS)
def test_unequal_sites_take_the_newton_step_of_the_pooled_data(monkeypatch, example):
    spec = importlib.util.spec_from_file_location("lr_client_example", CLIENTS[example])
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)

    rng = np.random.default_rng(0)
    sites = []
    for size, shift in ((200, 0.0), (80, 1.0), (30, -1.0)):
        x = rng.normal(shift, size=(size, 2))
        sites.append((x, (rng.random((size, 1)) < 1 / (1 + np.exp(-x[:, :1] - shift))).astype(float)))
    theta = np.array([[0.2], [-0.1], [0.3]])

    results = []
    for x, y in sites:
        flare = Mock()
        flare.is_running.side_effect = [True, False]
        flare.receive.return_value = FLModel(params={NPConstants.NUMPY_KEY: theta.copy()}, current_round=0)
        data = {"train_X": x, "train_y": y, "valid_X": x, "valid_y": y}
        monkeypatch.setattr(client, "flare", flare)
        monkeypatch.setattr(client, "SummaryWriter", Mock())
        monkeypatch.setattr(client, "load_data", Mock(return_value=data))
        monkeypatch.setattr(sys, "argv", ["client.py", "--data_root", "unused"])
        client.main()
        results.append(flare.send.call_args.args[0])

    controller = FedAvgLR(damping_factor=0.8, n_features=2, epsilon=0.0)
    updates = controller.newton_raphson_aggregator_fn(results).params["newton_raphson_updates"]

    x, y = (np.vstack(parts) for parts in zip(*sites))
    x = np.column_stack((np.ones(len(x)), x))
    proba = 1 / (1 + np.exp(-x @ theta))
    pooled_step = np.linalg.solve((x * proba * (1 - proba)).T @ x, x.T @ (y - proba))
    np.testing.assert_allclose(updates, 0.8 * pooled_step, rtol=1e-6)
