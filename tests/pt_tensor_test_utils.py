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

import torch

TENSOR_LAYOUTS = ("contiguous", "channels_last", "transposed", "strided")


def make_tensor_for_layout(layout):
    tensor = torch.arange(120, dtype=torch.float32).reshape(2, 3, 4, 5)
    if layout == "channels_last":
        return tensor.contiguous(memory_format=torch.channels_last)
    if layout == "transposed":
        return tensor.transpose(0, 1)
    if layout == "strided":
        return tensor[..., ::2]
    if layout == "contiguous":
        return tensor
    raise ValueError(f"Unsupported tensor layout: {layout}")
