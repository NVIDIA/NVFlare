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

import pytest
from torch import nn

from nvflare.app_opt.pt.utils import evaluation_mode


def test_evaluation_mode_restores_earlier_layers_if_entering_eval_fails():
    class FailingLayer(nn.Module):
        def train(self, mode=True):
            if not mode:
                raise RuntimeError("cannot enter evaluation mode")
            return super().train(mode)

    dropout = nn.Dropout()
    model = nn.Sequential(dropout, FailingLayer())

    with pytest.raises(RuntimeError, match="cannot enter evaluation mode"):
        with evaluation_mode(model):
            pytest.fail("evaluation must not start")

    assert model.training and dropout.training
