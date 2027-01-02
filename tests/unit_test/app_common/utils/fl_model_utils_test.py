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

import numpy as np
import pytest

from nvflare.apis.dxo import DXO, DataKind, from_shareable
from nvflare.app_common.abstract.fl_model import FLModel, FLModelConst, ParamsType
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.utils.fl_model_utils import FLModelUtils

TEST_CASES = [
    ({"hello": 123}, 100, 1),
    ({"cool": 123, "very": 4}, 10, 0),
]

# A run begins its current rounds at start_round, so start_round is at or below
# current_round. These keep the two apart so carrying the wrong one still fails.
START_ROUND_TEST_CASES = [
    ({"hello": 123}, 100, 5, 3),
    ({"cool": 123, "very": 4}, 10, 1, 0),
]

FL_MODEL_TEST_CASES = [
    (FLModel(params={"hello": 123}, params_type=ParamsType.FULL, current_round=0, total_rounds=10), DataKind.WEIGHTS),
    (
        FLModel(params={"hello": 123}, params_type=ParamsType.DIFF, current_round=0, total_rounds=10),
        DataKind.WEIGHT_DIFF,
    ),
    (FLModel(metrics={"loss": 0.79}, current_round=0, total_rounds=10, params_type=None), DataKind.METRICS),
]


class TestFLModelUtils:
    @pytest.mark.parametrize("weights,num_rounds,current_round", TEST_CASES)
    def test_from_shareable(self, weights, num_rounds, current_round):
        dxo = DXO(data_kind=DataKind.WEIGHTS, data=weights, meta={AppConstants.VALIDATE_TYPE: "before_train_validate"})
        shareable = dxo.to_shareable()
        shareable.set_header(AppConstants.NUM_ROUNDS, num_rounds)
        shareable.set_header(AppConstants.CURRENT_ROUND, current_round)
        fl_model = FLModelUtils.from_shareable(shareable=shareable)

        assert fl_model.params == dxo.data
        assert fl_model.params_type == ParamsType.FULL
        assert fl_model.current_round == current_round
        assert fl_model.total_rounds == num_rounds

    @pytest.mark.parametrize("fl_model,expected_data_kind", FL_MODEL_TEST_CASES)
    def test_to_shareable(self, fl_model, expected_data_kind):
        shareable = FLModelUtils.to_shareable(fl_model)
        dxo = from_shareable(shareable)
        assert shareable.get_header(AppConstants.CURRENT_ROUND) == fl_model.current_round
        assert shareable.get_header(AppConstants.NUM_ROUNDS) == fl_model.total_rounds
        assert dxo.data_kind == expected_data_kind
        if expected_data_kind == DataKind.METRICS:
            assert dxo.data == fl_model.metrics
        else:
            assert dxo.data == fl_model.params

    @pytest.mark.parametrize("weights,num_rounds,current_round", TEST_CASES)
    def test_from_to_shareable(self, weights, num_rounds, current_round):
        dxo = DXO(data_kind=DataKind.WEIGHTS, data=weights, meta={AppConstants.VALIDATE_TYPE: "before_train_validate"})
        shareable = dxo.to_shareable()
        shareable.set_header(AppConstants.NUM_ROUNDS, num_rounds)
        shareable.set_header(AppConstants.CURRENT_ROUND, current_round)
        fl_model = FLModelUtils.from_shareable(shareable=shareable)
        result_shareable = FLModelUtils.to_shareable(fl_model)
        assert shareable == result_shareable

    @pytest.mark.parametrize("weights,num_rounds,current_round", TEST_CASES)
    def test_from_dxo(self, weights, num_rounds, current_round):
        dxo = DXO(
            data_kind=DataKind.FL_MODEL,
            data={
                FLModelConst.PARAMS: weights,
                FLModelConst.PARAMS_TYPE: ParamsType.FULL,
                FLModelConst.TOTAL_ROUNDS: num_rounds,
                FLModelConst.CURRENT_ROUND: current_round,
            },
        )
        fl_model = FLModelUtils.from_dxo(dxo)
        assert fl_model.params == weights
        assert fl_model.params_type == ParamsType.FULL
        assert fl_model.current_round == current_round
        assert fl_model.total_rounds == num_rounds

    @pytest.mark.parametrize("weights,num_rounds,current_round", TEST_CASES)
    def test_to_dxo(self, weights, num_rounds, current_round):
        fl_model = FLModel(
            params=weights, params_type=ParamsType.FULL, current_round=current_round, total_rounds=num_rounds
        )
        dxo = FLModelUtils.to_dxo(fl_model)
        assert dxo.data_kind == DataKind.FL_MODEL
        assert dxo.data[FLModelConst.PARAMS] == weights
        assert dxo.data[FLModelConst.PARAMS_TYPE] == ParamsType.FULL
        assert dxo.data[FLModelConst.CURRENT_ROUND] == current_round
        assert dxo.data[FLModelConst.TOTAL_ROUNDS] == num_rounds

    @pytest.mark.parametrize("weights,num_rounds,current_round,start_round", START_ROUND_TEST_CASES)
    def test_to_from_dxo_keeps_start_round(self, weights, num_rounds, current_round, start_round):
        # from_dxo reads start_round back out, so to_dxo has to put it in.
        fl_model = FLModel(
            params=weights,
            params_type=ParamsType.FULL,
            start_round=start_round,
            current_round=current_round,
            total_rounds=num_rounds,
        )
        dxo = FLModelUtils.to_dxo(fl_model)
        assert dxo.data[FLModelConst.START_ROUND] == start_round

        result = FLModelUtils.from_dxo(dxo)
        assert result.start_round == start_round
        assert result.current_round == current_round


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_tensor_diff_updates_numpy_weights(dtype):
    torch = pytest.importorskip("torch")
    model = FLModel(params={"w": np.array([1.0], dtype=np.float32)})
    diff = FLModel(params={"w": torch.tensor([0.5], dtype=getattr(torch, dtype))}, params_type=ParamsType.DIFF)

    updated = FLModelUtils.update_model(model, diff).params["w"]

    assert isinstance(updated, np.ndarray)
    np.testing.assert_array_equal(updated, np.array([1.5], dtype=np.float32))


@pytest.mark.parametrize("numpy_base", [False, True])
@pytest.mark.parametrize("bfloat16", [False, True])
def test_difference_updates_accept_other_representation_without_mutating_inputs(numpy_base, bfloat16):
    import numpy as np

    torch = pytest.importorskip("torch")
    dtype = torch.bfloat16 if bfloat16 else torch.float32
    array = np.array([1.0, 2.0], dtype=np.float32)
    tensor = torch.tensor([1.0, 2.0], dtype=dtype)
    base, delta = (array, tensor) if numpy_base else (tensor, array)
    model = FLModel(params={"w": base})
    updated = FLModelUtils.update_model(model, FLModel(params={"w": delta}, params_type=ParamsType.DIFF))
    assert isinstance(updated.params["w"], np.ndarray if numpy_base else torch.Tensor)
    np.testing.assert_array_equal(
        updated.params["w"].float().numpy() if not numpy_base else updated.params["w"], [2.0, 4.0]
    )
    np.testing.assert_array_equal(array, [1.0, 2.0])
    torch.testing.assert_close(tensor, torch.tensor([1.0, 2.0], dtype=dtype))
