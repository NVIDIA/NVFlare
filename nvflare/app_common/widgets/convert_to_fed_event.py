# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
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

from typing import List, Optional

from nvflare.apis.analytix import COLLAB_SCALAR_EVENT, AnalyticsData, AnalyticsDataType, LogWriterName, TrackConst
from nvflare.apis.dxo import DataKind, from_shareable
from nvflare.apis.fl_constant import EventScope, FLContextKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.widgets.widget import Widget

FED_EVENT_PREFIX = "fed."


class ConvertToFedEvent(Widget):
    def __init__(self, events_to_convert: List[str], fed_event_prefix=FED_EVENT_PREFIX, *, metrics_only: bool = False):
        """Converts local event to federated events.

        Args:
            events_to_convert (List[str]): A list of event names to be converted.
            fed_event_prefix (str): The prefix that will be added to the converted event's name.
            metrics_only: Forward only numeric analytics records with their names and step.
                Existing converters forward the original event data by default.
        """
        super().__init__()
        self.events_to_convert = events_to_convert
        self.fed_event_prefix = fed_event_prefix
        if not isinstance(metrics_only, bool):
            raise TypeError("metrics_only must be a bool")
        self.metrics_only = metrics_only

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        if event_type in self.events_to_convert:
            event_scope = fl_ctx.get_prop(key=FLContextKey.EVENT_SCOPE, default=EventScope.LOCAL)
            if event_scope == EventScope.FEDERATION:
                # already a fed event
                return
            data = fl_ctx.get_prop(FLContextKey.EVENT_DATA, None)
            if data is None:
                self.log_error(fl_ctx, "Missing event data.")
                return
            if not isinstance(data, Shareable):
                self.log_error(fl_ctx, f"Expect data to be shareable but got {type(data)}")
                return
            if self.metrics_only:
                data = _metric_record(event_type, data)
                if data is None:
                    return
            self.fire_fed_event(self.fed_event_prefix + event_type, data, fl_ctx)


def _metric_record(event_type: str, data: Shareable) -> Optional[Shareable]:
    """Rebuild the metric so unrelated event headers, paths and extra fields stay local."""
    dxo = from_shareable(data)
    kind = dxo.get_meta_prop(TrackConst.DATA_TYPE_KEY)
    if dxo.data_kind != DataKind.ANALYTIC or kind not in (
        AnalyticsDataType.SCALAR,
        AnalyticsDataType.SCALARS,
        AnalyticsDataType.METRIC,
        AnalyticsDataType.METRICS,
    ):
        return None
    if event_type == COLLAB_SCALAR_EVENT and kind != AnalyticsDataType.SCALAR:
        return None
    writer = dxo.get_meta_prop(TrackConst.TRACKER_KEY, LogWriterName.TORCH_TB)
    if not isinstance(writer, LogWriterName):
        return None
    record = AnalyticsData(
        dxo.data[TrackConst.TRACK_KEY],
        dxo.data[TrackConst.TRACK_VALUE],
        kind,
        sender=writer,
        global_step=dxo.data.get(TrackConst.GLOBAL_STEP_KEY),
    )
    if isinstance(record.step, bool) or isinstance(record.value, bool):
        return None
    if isinstance(record.value, dict) and any(
        not isinstance(key, str) or isinstance(value, bool) for key, value in record.value.items()
    ):
        return None
    return record.to_dxo().to_shareable()
