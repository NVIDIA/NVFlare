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
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from nvflare.client import FLModel


@pytest.mark.parametrize(
    "path",
    [
        "advanced/multi-gpu/pt/client.py",
        "docker/jobs/pt-ddp-docker/app_site-1/custom/client.py",
        "docker/jobs/pt-ddp-docker/app_site-2/custom/client.py",
    ],
)
@pytest.mark.parametrize("rank", [0, 1])
def test_ddp_client_evaluates_global_weights_and_sends_independent_snapshots(monkeypatch, path, rank):
    pytest.importorskip("torchvision")
    monkeypatch.setitem(sys.modules, "model", SimpleNamespace(Net=Mock()))
    example = Path(__file__).resolve().parents[3] / "examples" / path
    spec = importlib.util.spec_from_file_location("pt_ddp_example", example)
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)

    net = torch.nn.Linear(1, 2, bias=False)
    ddp = SimpleNamespace(module=net)
    flare = Mock(FLModel=FLModel)
    flare.is_running.side_effect = [True, True, False]
    flare.receive.side_effect = [
        FLModel(params={"weight": torch.tensor([[v], [-v]])}, current_round=r) for r, v in enumerate([1.0, -1.0])
    ]
    flags = iter([True, True, False])

    def broadcast_flag(running, src):
        assert src == 0
        expected = next(flags)
        assert running == [expected if rank == 0 else False]
        running[0] = expected

    def sync(model, *, params):
        assert model is ddp
        if rank == 0:
            net.load_state_dict(params)
        else:
            assert params is None

    def train(model, *args):
        assert model is ddp
        net.weight.detach().add_(torch.tensor([[-4.0], [4.0]]))

    client.dist = Mock(broadcast_object_list=broadcast_flag)
    client.dist.get_rank.return_value = rank
    client.flare = flare
    flare.broadcast_model.side_effect = sync
    client.train = Mock(side_effect=train)
    data = [(torch.ones(1, 1), torch.zeros(1, dtype=torch.long))]
    client.run_rounds(ddp, "cpu", data, data, epochs=2)

    assert flare.broadcast_model.call_count == client.train.call_count == 2
    if rank == 0:
        sent = [call.args[0] for call in flare.send.call_args_list]
        assert [model.metrics["accuracy"] for model in sent] == [100.0, 0.0]
        assert [model.params["weight"].tolist() for model in sent] == [[[-3.0], [3.0]], [[-5.0], [5.0]]]
        assert all(model.params["weight"].data_ptr() != net.weight.data_ptr() for model in sent)
        assert all(model.meta["NUM_STEPS_CURRENT_ROUND"] == 2 for model in sent)
    else:
        flare.is_running.assert_not_called()
        flare.receive.assert_not_called()
        flare.send.assert_not_called()
