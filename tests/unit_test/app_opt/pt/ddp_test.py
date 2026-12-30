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

from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from nvflare.app_opt.pt.ddp import broadcast_weights, needs_local_load, replica_layout


def test_full_state_uses_source_order_and_original_storage():
    source = nn.Module()
    source.register_buffer("count", torch.tensor(3))
    source.register_buffer("mean", torch.zeros(4))
    peer = nn.Module()
    peer.register_buffer("mean", torch.ones(4))
    peer.register_buffer("count", torch.tensor(0))
    peer.register_buffer("scratch", torch.ones(4), persistent=False)
    layout = replica_layout(source, "cpu")
    with patch("torch.distributed.broadcast") as send:
        broadcast_weights(peer, layout, "cpu", all_ready=lambda ready: ready, full_state=True)
    assert [c.args[0].data_ptr() for c in send.call_args_list] == [peer.count.data_ptr(), peer.mean.data_ptr()]
    assert [c.args[0].nbytes for c in send.call_args_list] == [8, 16]


@pytest.mark.parametrize("change", ["shape", "dtype", "extra", "missing"])
def test_layout_mismatch_signals_failure_before_first_collective(change):
    module = nn.Linear(3, 2)
    layout = replica_layout(module, "cpu")
    if change == "shape":
        module = nn.Linear(2, 2)
    elif change == "dtype":
        module.double()
    elif change == "extra":
        module.register_buffer("extra", torch.tensor(0))
    else:
        module.bias = None
    vote = Mock(side_effect=lambda ready: ready)
    with patch("torch.distributed.broadcast") as send, pytest.raises(RuntimeError, match="matching model"):
        broadcast_weights(module, layout, "cpu", all_ready=vote, full_state=True)
    vote.assert_called_once_with(False)
    send.assert_not_called()


def test_partial_layout_omits_unknown_and_local_keys_and_skips_empty_tensors():
    module = nn.Linear(3, 2)
    module.register_buffer("empty", torch.empty(0))
    layout = replica_layout(module, "cpu", ["unknown", "empty", "weight"])
    assert list(layout) == ["empty", "weight"]
    with patch("torch.distributed.broadcast") as send:
        broadcast_weights(module, layout, "cpu", all_ready=lambda ready: ready)
    send.assert_called_once()
    assert send.call_args.args[0].data_ptr() == module.weight.data_ptr()


def test_noncontiguous_state_requires_local_load():
    module = nn.Module()
    module.register_buffer("matrix", torch.zeros(2, 3).t())
    assert replica_layout(module, "cpu") is None


def test_nonpersistent_torchmetrics_state_stays_local():
    metrics = pytest.importorskip("torchmetrics")
    net = nn.Linear(3, 2)
    net.accuracy = metrics.Accuracy(task="multiclass", num_classes=2)
    net.accuracy.update(torch.tensor([0, 1]), torch.tensor([0, 0]))
    assert not net.accuracy.state_dict()
    assert not needs_local_load(net)

    net.accuracy.persistent(True)
    assert net.accuracy.state_dict()
    assert needs_local_load(net)


def test_empty_custom_loader_still_requires_local_load():
    class TrackLoads(nn.Module):
        def _load_from_state_dict(self, *args, **kwargs):
            self.loaded = True
            super()._load_from_state_dict(*args, **kwargs)

    net = nn.Linear(3, 2)
    net.tracker = TrackLoads()
    assert not net.tracker.state_dict()
    net.load_state_dict(net.state_dict())
    assert net.tracker.loaded
    assert needs_local_load(net)
