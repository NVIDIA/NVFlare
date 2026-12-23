# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
from functools import partial
from typing import Any, Dict, List

from nvflare.apis.analytix import AnalyticsData, AnalyticsDataType, LogWriterName
from nvflare.apis.fl_context import FLContext
from nvflare.apis.utils.analytix_utils import send_analytic_dxo
from nvflare.collab.api.app import App
from nvflare.collab.api.constants import FL_CONTEXT_PROP
from nvflare.fuel.utils.validation_utils import check_non_empty_str, check_non_negative_int


class CollabAdaptor:

    def __init__(
        self,
        collab_obj_ids: List[str] = None,
        props: Dict[str, Any] = None,
    ):
        if not collab_obj_ids:
            collab_obj_ids = []
        self.props = props
        self.collab_obj_ids = collab_obj_ids

    def process_config(self, app: App, fl_ctx: FLContext):
        app.update_props(self.props)
        # FLContext is a live runtime object and cannot be serialized into the
        # recipe config. Add it after the site app is created so every Collab
        # function at this site can access it through the facade.
        app.set_prop(FL_CONTEXT_PROP, fl_ctx)
        engine = fl_ctx.get_engine()
        app._log_analytics = partial(self._log_analytics, engine) if engine is not None else None
        if self.collab_obj_ids:
            for cid in self.collab_obj_ids:
                obj = engine.get_component(cid)
                if not obj:
                    return f"component {cid} does not exist"

                app.add_collab_object(cid, obj)

        return None

    def _log_analytics(self, engine, key, value, data_type, *, step):
        """Validate the entire call before emitting any records from this site."""
        check_non_empty_str("key", key)
        writer = LogWriterName.MLFLOW
        data = AnalyticsData(key, value, data_type, sender=writer, global_step=step)
        if data_type in (AnalyticsDataType.METRIC, AnalyticsDataType.METRICS):
            check_non_negative_int("step", data.step)
        if data_type in (AnalyticsDataType.METRICS, AnalyticsDataType.PARAMETERS):
            for name in data.value:
                check_non_empty_str("record name", name)

        # A single METRICS event would group the keys under one TensorBoard tag.
        if data_type == AnalyticsDataType.METRICS:
            records = (
                AnalyticsData(name, number, AnalyticsDataType.METRIC, sender=writer, global_step=data.step)
                for name, number in data.value.items()
            )
        else:
            records = (data,)

        # Client and coordinator calls can overlap. Never share their event data.
        for record in records:
            with engine.new_context() as event_ctx:
                send_analytic_dxo(self, record.to_dxo(), event_ctx)
