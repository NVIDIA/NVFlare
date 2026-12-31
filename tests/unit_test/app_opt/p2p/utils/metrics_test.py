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
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nvflare.apis.dxo import DXO, DataKind
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.signal import Signal
from nvflare.app_opt.p2p.executors import (
    DGDExecutor,
    GTADAMExecutor,
    GTExecutor,
    distributed_gradient_descent,
    gradient_tracking,
)
from nvflare.app_opt.p2p.utils.metrics import compute_loss_over_dataset

CPU = torch.device("cpu")


def _two_batches():
    return DataLoader(TensorDataset(torch.ones(4, 1), torch.zeros(4, 1)), batch_size=2)


class _MergingLinear(nn.Linear):
    """Merges in evaluation mode and undoes it in training mode, like some LoRA layers."""

    merged = False

    def train(self, mode=True):
        self.merged = not mode
        return super().train(mode)


def _model_with_mixed_modes():
    # train() also changes the children, so layers with two parents, like "frozen" and "active", are easy to get wrong.
    frozen, active = _MergingLinear(1, 1).eval(), _MergingLinear(1, 1)
    frozen_block = nn.Sequential(active).eval()
    active.train()
    return nn.Sequential(_MergingLinear(1, 1), frozen, nn.Sequential(frozen), active, frozen_block)


def _modes(model):
    return [(module.training, getattr(module, "merged", None)) for module in model.modules()]


def test_evaluation_restores_the_mode_of_every_module():
    model = _model_with_mixed_modes()
    modes = _modes(model)

    compute_loss_over_dataset(model, nn.MSELoss(), _two_batches(), CPU)

    assert _modes(model) == modes


def test_failed_evaluation_restores_the_mode_of_every_module():
    model = _model_with_mixed_modes()
    modes = _modes(model)

    with pytest.raises(RuntimeError, match="bad batch"):
        compute_loss_over_dataset(model, Mock(side_effect=RuntimeError("bad batch")), _two_batches(), CPU)

    assert _modes(model) == modes


@pytest.mark.parametrize("executor_class", [DGDExecutor, GTExecutor, GTADAMExecutor])
def test_batch_norm_sees_every_training_batch_and_no_evaluation_batch(executor_class, monkeypatch, tmp_path):
    class LocalExecutor(executor_class):
        def __init__(self):
            super().__init__(nn.BatchNorm1d(1), nn.MSELoss(), _two_batches(), _two_batches())

    for module in (distributed_gradient_descent, gradient_tracking):
        monkeypatch.setattr(module, "get_device", lambda: CPU)
    monkeypatch.chdir(tmp_path)  # the executors save their loss curves in the working directory
    executor = LocalExecutor()
    fl_ctx = FLContextManager(engine=Mock()).new_context()
    extra = {"iterations": 3, "stepsize": 0.1, "beta1": 0.9, "beta2": 0.99, "epsilon": 1e-8}

    executor.execute("config", DXO(DataKind.APP_DEFINED, {"neighbors": []}).to_shareable(), fl_ctx, Signal())
    executor.execute("run_algorithm", DXO(DataKind.APP_DEFINED, extra).to_shareable(), fl_ctx, Signal())

    # An epoch has two batches, so the third step runs after the evaluation between epochs.
    assert executor.model.num_batches_tracked.item() == 3
