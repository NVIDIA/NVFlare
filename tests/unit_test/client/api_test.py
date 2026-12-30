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
    group.broadcast_object_list.assert_called_once_with([{"weight": ((3, 2), torch.float32)}, None], src=0, group=None)
    assert group.all_reduce.call_args.args[0].item() == 1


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
        group.broadcast_object_list.side_effect = lambda header, **kwargs: header.__setitem__(
            0, {"weight": ((1, 2), torch.float32)}
        )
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
    group.broadcast_object_list.assert_called_once_with([None, "state unavailable"], src=0, group=None)
    group.broadcast.assert_not_called()


def test_broadcast_requires_process_group(monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="Initialize torch.distributed"):
        flare.broadcast_model(nn.Linear(2, 1))
