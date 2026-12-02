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
import torch

from nvflare.app_opt.pt.decomposers import TensorDecomposer
from nvflare.fuel.utils import fobs
from tests.pt_tensor_test_utils import TENSOR_LAYOUTS, make_tensor_for_layout


@pytest.mark.parametrize("layout", TENSOR_LAYOUTS)
def test_fobs_round_trip_preserves_tensor_values_and_input_layout(isolated_fobs, layout):
    fobs.register(TensorDecomposer)
    tensor = make_tensor_for_layout(layout)
    assert tensor.is_contiguous() == (layout == "contiguous")
    expected, strides = tensor.clone(), tensor.stride()

    restored = fobs.loads(fobs.dumps({"weight": tensor}))

    torch.testing.assert_close(restored["weight"], expected, rtol=0, atol=0)
    torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
    assert tensor.stride() == strides
