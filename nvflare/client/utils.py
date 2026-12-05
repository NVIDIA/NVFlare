# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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

import sys
from typing import Dict

import numpy as np

from .config import ExchangeFormat


def numerical_params_diff(original: Dict, new: Dict) -> Dict:
    """Calculate additive differences for keys shared by the two parameter dictionaries.

    Args:
        original: A dict of numerical values.
        new: A dict of numerical values.

    Returns:
        A dict mapping shared keys to new values minus their original values.
        Unchanged PyTorch boolean tensors and NumPy boolean arrays are omitted.

    Raises:
        ValueError: A shared PyTorch boolean tensor changed, or a pair of shared NumPy boolean arrays differ.
        RuntimeError: There are no parameter differences to send.
    """
    # PyTorch tensor values already require PyTorch to be loaded.
    torch = sys.modules.get("torch")
    torch_tensor = getattr(torch, "Tensor", None)
    diff_dict = {}
    for key, original_value in original.items():
        if key not in new:
            continue
        new_value = new[key]
        if (
            torch_tensor is not None
            and isinstance(original_value, torch_tensor)
            and isinstance(new_value, torch_tensor)
            and torch.bool in (original_value.dtype, new_value.dtype)
        ):
            if original_value.dtype == new_value.dtype and torch.equal(original_value, new_value):
                continue
            raise ValueError(
                f"cannot compute an additive diff for changed PyTorch boolean tensor {key!r}. "
                "Omit this key from the returned parameters if it should be excluded from aggregation."
            )
        if (
            isinstance(original_value, np.ndarray)
            and isinstance(new_value, np.ndarray)
            and original_value.dtype == new_value.dtype == np.bool_
        ):
            if np.array_equal(original_value, new_value):
                continue
            raise ValueError(
                f"cannot compute an additive diff for changed NumPy boolean array {key!r}. "
                "Omit this key from the returned parameters if it should be excluded from aggregation."
            )
        if isinstance(new_value, list) and isinstance(original_value, list):
            diff = [new_value[i] - original_value[i] for i in range(len(new_value))]
        else:
            diff = new_value - original_value

        diff_dict[key] = diff
    if not diff_dict:
        raise RuntimeError("no parameter differences to send: at least one shared key must support subtraction.")
    return diff_dict


DIFF_FUNCS = {
    ExchangeFormat.PYTORCH: numerical_params_diff,
    ExchangeFormat.NUMPY: numerical_params_diff,
    ExchangeFormat.KERAS_LAYER_WEIGHTS: numerical_params_diff,
}
