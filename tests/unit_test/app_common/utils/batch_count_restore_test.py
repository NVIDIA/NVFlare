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

import numpy as np
import pytest

from nvflare.apis.dxo import DXO, DataKind
from nvflare.apis.fl_context import FLContext
from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.app_common.abstract.model import ModelLearnableKey, make_model_learnable
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.ccwf.comps.simple_model_shareable_generator import SimpleModelShareableGenerator
from nvflare.app_common.shareablegenerators.full_model_shareable_generator import FullModelShareableGenerator
from nvflare.app_common.utils.fl_model_utils import FLModelUtils

torch = pytest.importorskip("torch")

COUNTER = "bn.num_batches_tracked"


def _update_model(global_params, params, params_type):
    global_model = FLModel(params=global_params, params_type=ParamsType.FULL)
    return FLModelUtils.update_model(global_model, FLModel(params=params, params_type=params_type)).params


def _generator_update(generator_class):
    def update(global_params, params, params_type):
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, make_model_learnable(global_params, {}), private=True, sticky=True)
        data_kind = DataKind.WEIGHTS if params_type == ParamsType.FULL else DataKind.WEIGHT_DIFF
        shareable = DXO(data_kind=data_kind, data=params).to_shareable()
        return generator_class().shareable_to_learnable(shareable, fl_ctx)[ModelLearnableKey.WEIGHTS]

    return update


@pytest.fixture(
    params=[
        _update_model,
        _generator_update(FullModelShareableGenerator),
        _generator_update(SimpleModelShareableGenerator),
    ],
    ids=["update_model", "full_generator", "simple_generator"],
)
def update(request):
    return request.param


@pytest.mark.parametrize("name", ["num_batches_tracked", COUNTER])
@pytest.mark.parametrize("params_type, value", [(ParamsType.FULL, 70004.75), (ParamsType.DIFF, 3.75)])
def test_counter_keeps_integral_dtype(update, name, params_type, value):
    params = {name: torch.tensor(value)}

    updated = update({name: torch.tensor(70001)}, params, params_type)

    assert updated[name].dtype == torch.int64
    assert updated[name].item() == 70005
    # The caller still has its floating-point aggregate.
    assert params[name].dtype == torch.float32
    assert params[name].item() == value


def test_numpy_counter_keeps_integral_dtype(update):
    # The FP64 average of one counter of 61 with the weight 49. A client that loads it truncates it to 60.
    average = np.float64(61 * 49.0 * (1 / 49.0))
    assert average < 61

    full = update({COUNTER: np.array(60)}, {COUNTER: average}, ParamsType.FULL)[COUNTER]
    difference = update({COUNTER: np.array(60)}, {COUNTER: average - 60}, ParamsType.DIFF)[COUNTER]

    assert full.dtype == difference.dtype == np.int64
    assert full == difference == 61


@pytest.mark.parametrize("to_value", [torch.tensor, np.array], ids=["torch", "numpy"])
@pytest.mark.parametrize(
    "start, difference, expected",
    [
        (70001, 0.5, 70002),
        (70001, 3.5, 70004),
        (70002, 3.5, 70006),
        (70001, 2.5, 70004),
        (70002, 2.5, 70004),
        (70001, -2.5, 69998),
    ],
)
def test_tie_is_rounded_equally_for_full_and_difference(update, to_value, start, difference, expected):
    full = update({COUNTER: to_value(start)}, {COUNTER: to_value(start + difference)}, ParamsType.FULL)
    diff = update({COUNTER: to_value(start)}, {COUNTER: to_value(difference)}, ParamsType.DIFF)

    assert full[COUNTER].item() == expected
    assert diff[COUNTER].item() == expected


def test_average_below_the_counter_is_rounded_not_truncated(update):
    # The FP32 average of two counters of 65505 with the weights 1 and 1001.
    average = torch.tensor(65505.0).mul(1).add_(torch.tensor(65505), alpha=1001).div(1002)
    assert average.item() < 65505

    updated = update({COUNTER: torch.tensor(65505)}, {COUNTER: average}, ParamsType.FULL)

    assert updated[COUNTER].item() == 65505


def test_difference_is_added_without_fp32(update):
    # FP32 cannot represent 2**24 + 1.
    updated = update({COUNTER: torch.tensor(2**24 + 1)}, {COUNTER: torch.tensor(1.0)}, ParamsType.DIFF)

    assert updated[COUNTER].dtype == torch.int64
    assert updated[COUNTER].item() == 2**24 + 2


@pytest.mark.parametrize(
    "start, difference",
    [
        (70001, torch.tensor(2.0**24)),
        (70001, torch.tensor(2.0**24 + 2)),
        (2**24 + 1, torch.tensor(2.0**24)),
        (2**25 + 1, torch.tensor(-(2.0**24) - 2)),
        (70001, torch.tensor(-0.5 + 2.0**-25)),
        (1, torch.tensor(2.0**11, dtype=torch.float16)),
    ],
    ids=["even", "next_even", "large_counter", "negative", "almost_tie", "float16"],
)
def test_difference_is_added_exactly_to_an_odd_counter(update, start, difference):
    # The dtype of each difference cannot represent the difference plus one.
    updated = update({COUNTER: torch.tensor(start)}, {COUNTER: difference}, ParamsType.DIFF)

    assert updated[COUNTER].dtype == torch.int64
    assert updated[COUNTER].item() == start + int(difference)


@pytest.mark.parametrize(
    "name, start, change, expected",
    [
        ("my_num_batches_tracked", torch.tensor(1), torch.tensor(1.5), 1.5),
        ("mask", torch.tensor([True, False]), torch.tensor([0.75, 0.25]), [0.75, 0.25]),
        (COUNTER, torch.tensor(1.0), torch.tensor(1.5), 1.5),
        (COUNTER, torch.tensor([1, 2]), torch.tensor([1.5, 2.5]), [1.5, 2.5]),
        (COUNTER, np.array([1, 2]), np.array([1.5, 2.5]), [1.5, 2.5]),
        ("w", np.array(1), np.array(1.5), 1.5),
        ("mask", np.array([True, False]), np.array([0.75, 0.25]), [0.75, 0.25]),
        (COUNTER, np.array(1.0), np.array(1.5), 1.5),
    ],
    ids=[
        "similar_name",
        "bool_mask",
        "float_counter",
        "vector",
        "numpy_vector",
        "numpy_weight",
        "numpy_bool_mask",
        "numpy_float_counter",
    ],
)
@pytest.mark.parametrize("params_type", [ParamsType.FULL, ParamsType.DIFF])
def test_other_values_stay_floating_point(update, name, start, change, expected, params_type):
    if params_type == ParamsType.DIFF:
        expected = (start + change).tolist()

    updated = update({name: start}, {name: change}, params_type)[name]

    assert updated.dtype in (torch.float32, np.float64)
    assert updated.tolist() == expected


def test_integer_start_weight_is_trained_in_floating_point(update):
    assert update({"w": torch.tensor([1])}, {"w": torch.tensor([1.5])}, ParamsType.FULL)["w"].tolist() == [1.5]
    assert update({"w": torch.tensor([1])}, {"w": torch.tensor([1.5])}, ParamsType.DIFF)["w"].tolist() == [2.5]


@pytest.mark.parametrize("params_type", [ParamsType.FULL, ParamsType.DIFF])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), 2.0**63])
def test_value_that_the_integral_dtype_cannot_hold_is_unchanged(update, value, params_type):
    updated = update({COUNTER: torch.tensor(1)}, {COUNTER: torch.tensor(value)}, params_type)

    assert updated[COUNTER].dtype == torch.float32
    assert torch.equal(updated[COUNTER].nan_to_num(), torch.tensor(value).nan_to_num())

    updated = update({COUNTER: np.array(1)}, {COUNTER: np.array(value)}, params_type)

    assert updated[COUNTER].dtype == np.float64
    np.testing.assert_equal(updated[COUNTER].item(), value)
