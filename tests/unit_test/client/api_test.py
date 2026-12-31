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

from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torch import nn

import nvflare.client as flare


@pytest.fixture
def group(monkeypatch):
    for name, result in (("is_initialized", True), ("get_rank", 0), ("get_world_size", 2), ("get_backend", "gloo")):
        monkeypatch.setattr(dist, name, Mock(return_value=result))
    monkeypatch.setattr(dist, "get_backend_config", Mock(return_value="cpu:gloo"))
    for name in ("broadcast_object_list", "all_reduce", "broadcast"):
        monkeypatch.setattr(dist, name, Mock())
    return dist


def test_broadcast_loads_source_and_only_serializes_layout(group):
    model = nn.Linear(2, 3, bias=False)
    params = {"weight": torch.ones(3, 2)}
    ptr = model.weight.data_ptr()
    flare.broadcast_model(model, params=params)

    assert torch.equal(model.weight, params["weight"])
    assert model.weight.data_ptr() == group.broadcast.call_args.args[0].data_ptr() == ptr
    group.broadcast_object_list.assert_called_once_with(
        [{"weight": ((3, 2), torch.float32)}, "cpu", None], src=0, group=None
    )
    assert group.all_reduce.call_args.args[0].item() == 1


@pytest.mark.parametrize("name", ["undefined", "cpu:gloo", "cpu:gloo,cuda:nccl"])
def test_broadcast_uses_cpu_mapping_for_cpu_models(group, name):
    group.get_backend.return_value = name
    group.get_backend_config.return_value = "cpu:gloo,cuda:nccl" if name == "undefined" else name
    model = nn.Linear(2, 1, bias=False)
    flare.broadcast_model(model)
    assert group.broadcast.call_args.args[0].data_ptr() == model.weight.data_ptr()
    assert group.all_reduce.call_args.args[0].device.type == "cpu"


def test_buffer_only_broadcast_ignores_nonpersistent_scratch_device(group):
    model = nn.Module()
    model.register_buffer("scratch", torch.empty(2, device="meta"), persistent=False)
    model.register_buffer("count", torch.tensor(1))
    flare.broadcast_model(model)
    group.broadcast.assert_called_once()
    assert group.broadcast.call_args.args[0].data_ptr() == model.count.data_ptr()


def test_broadcast_rejects_missing_device_backend_before_collectives(group):
    group.get_backend_config.return_value = "mps:gloo"
    with pytest.raises(RuntimeError, match="CPU/Gloo or CUDA/NCCL"):
        flare.broadcast_model(nn.Linear(2, 3))
    group.broadcast_object_list.assert_not_called()
    group.broadcast.assert_not_called()


def test_raw_broadcast_keeps_nonpersistent_metrics_local(group):
    metrics = pytest.importorskip("torchmetrics")
    model = nn.Linear(2, 1)
    model.acc = metrics.Accuracy(task="multiclass", num_classes=2, sync_on_compute=False)
    model.acc.update(torch.tensor([1]), torch.tensor([1]))
    flare.broadcast_model(model, params=model.state_dict())
    assert group.broadcast.call_count == 2
    assert model.acc.compute().item() == 1.0
    group.broadcast.reset_mock()

    params = {**model.state_dict(), "acc.tp": torch.tensor(1)}
    with pytest.raises(RuntimeError, match="acc.tp"):
        flare.broadcast_model(model, params=params)
    group.broadcast.assert_not_called()


def test_preloaded_source_and_nondefault_rank(group):
    model = nn.Linear(2, 1, bias=False)
    group.get_rank.return_value = 1
    flare.broadcast_model(model, src=1)
    assert group.broadcast_object_list.call_args.kwargs["src"] == group.broadcast.call_args.kwargs["src"] == 1
    assert group.broadcast.call_args.args[0].data_ptr() == model.weight.data_ptr()


@pytest.mark.parametrize("reason", ["source_load", "hook", "peer", "peer_params"])
def test_broadcast_stops_on_any_rank_failure(group, reason):
    model = nn.Linear(2, 1, bias=False)
    params = {"weight": torch.ones(1, 2)}
    if reason == "source_load":
        params["weight"] = torch.ones(2)
        message = "size mismatch"
    elif reason == "hook":
        model.register_load_state_dict_post_hook(lambda *_: None)
        message = "load hooks"
    elif reason == "peer":
        group.all_reduce.side_effect = lambda flag, **kwargs: flag.zero_()
        message = "Another DDP rank"
    else:
        group.get_rank.return_value = 1

        def receive_header(header, **kwargs):
            header[:] = [{"weight": ((1, 2), torch.float32)}, "cpu", None]

        group.broadcast_object_list.side_effect = receive_header
        message = "Only the source"
    with pytest.raises(RuntimeError, match=message):
        flare.broadcast_model(model, params=params)
    assert group.all_reduce.call_args.args[0].item() == 0
    group.broadcast.assert_not_called()


def test_source_state_failure_reaches_control_collective(group):
    model = nn.Linear(2, 1)
    model.state_dict = Mock(side_effect=ValueError("state unavailable"))
    with pytest.raises(RuntimeError, match="state unavailable"):
        flare.broadcast_model(model)
    group.broadcast_object_list.assert_called_once_with([None, None, "state unavailable"], src=0, group=None)
    group.broadcast.assert_not_called()


def test_broadcast_requires_process_group(monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="Initialize torch.distributed"):
        flare.broadcast_model(nn.Linear(2, 1))
