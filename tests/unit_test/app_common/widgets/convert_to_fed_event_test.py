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

from nvflare.apis.analytix import (
    ANALYTIC_EVENT_TYPE,
    COLLAB_SCALAR_EVENT,
    AnalyticsData,
    AnalyticsDataType,
    LogWriterName,
)
from nvflare.apis.dxo import from_shareable
from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.fl_context import FLContextManager
from nvflare.app_common.widgets.convert_to_fed_event import ConvertToFedEvent


def _emit(event, record, metrics_only=True):
    engine = Mock()
    ctx = FLContextManager(engine, identity_name="site").new_context()
    data = record.to_dxo().to_shareable()
    data.set_header("private", "local only")
    ctx.set_prop(FLContextKey.EVENT_DATA, data, private=True, sticky=False)
    ConvertToFedEvent([event], metrics_only=metrics_only).handle_event(event, ctx)
    if not engine.fire_event.called:
        return None
    engine.fire_event.assert_called_once_with(f"fed.{event}", ctx)
    return ctx.get_prop(FLContextKey.EVENT_DATA)


@pytest.mark.parametrize(
    "kind, value",
    [
        (AnalyticsDataType.TEXT, "note"),
        (AnalyticsDataType.PARAMETER, 5),
        (AnalyticsDataType.PARAMETERS, {"setting": 4}),
        (AnalyticsDataType.TAG, "label"),
        (AnalyticsDataType.IMAGE, b"image"),
        (AnalyticsDataType.MODEL, {"weight": 1}),
        (AnalyticsDataType.SCALAR, True),
        (AnalyticsDataType.METRICS, {"enabled": False}),
        (AnalyticsDataType.SCALARS, {1: 0.5}),
    ],
)
def test_metric_forwarding_skips_other_records_without_changing_legacy_routes(kind, value):
    record = AnalyticsData("sample", value, kind)
    assert _emit(ANALYTIC_EVENT_TYPE, record) is None
    assert _emit(COLLAB_SCALAR_EVENT, record) is None
    assert _emit(ANALYTIC_EVENT_TYPE, record, metrics_only=False) is not None


@pytest.mark.parametrize(
    "kind,value,writer",
    [
        (AnalyticsDataType.SCALAR, 1, LogWriterName.TORCH_TB),
        (AnalyticsDataType.SCALARS, {"loss": 1}, LogWriterName.TORCH_TB),
        (AnalyticsDataType.METRIC, 1, LogWriterName.MLFLOW),
        (AnalyticsDataType.METRICS, {"loss": 1}, LogWriterName.WANDB),
    ],
)
def test_only_metric_fields_cross_new_routes(kind, value, writer):
    record = AnalyticsData("train", value, kind, writer, global_step=0, path="private", extra="local")
    forwarded = _emit(ANALYTIC_EVENT_TYPE, record)
    assert forwarded.get_header("private") is None
    result = AnalyticsData.from_dxo(from_shareable(forwarded), receiver=writer)
    assert (result.tag, result.value, result.data_type, result.sender) == ("train", value, kind, writer)
    assert result.kwargs == {"global_step": 0}
    assert (_emit(COLLAB_SCALAR_EVENT, record) is not None) == (kind == AnalyticsDataType.SCALAR)
