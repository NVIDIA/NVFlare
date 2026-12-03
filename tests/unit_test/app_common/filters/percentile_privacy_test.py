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

from nvflare.apis.dxo import DXO, DataKind, MetaKey
from nvflare.apis.fl_context import FLContext
from nvflare.app_common.filters.percentile_privacy import PercentilePrivacy


def test_percentile_privacy_empty_dxo_data_is_noop():
    dxo = DXO(
        data_kind=DataKind.WEIGHT_DIFF,
        data={},
        meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 0},
    )
    shareable = dxo.to_shareable()
    result = PercentilePrivacy().process_dxo(dxo, shareable, FLContext())
    assert result is dxo
    assert result.data == {}
