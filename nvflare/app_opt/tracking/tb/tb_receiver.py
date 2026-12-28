# Copyright (c) 2023-2026, NVIDIA CORPORATION.  All rights reserved.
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

import hashlib
import os
from typing import List, Optional

from nvflare.apis.analytix import AnalyticsData, AnalyticsDataType, LogWriterName
from nvflare.apis.dxo import from_shareable
from nvflare.apis.fl_constant import EventScope, FLContextKey, ProcessType
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.app_common.tracking._tb_args import normalize_scalar_options
from nvflare.app_common.utils.file_utils import resolve_path_under_root
from nvflare.app_common.widgets.streaming import AnalyticsReceiver
from nvflare.app_opt.tracking.tb.tb_event_writer import TensorBoardEventWriter

FUNCTION_MAPPING = {
    AnalyticsDataType.SCALAR: "add_scalar",
    AnalyticsDataType.TEXT: "add_text",
    AnalyticsDataType.IMAGE: "add_image",
    AnalyticsDataType.SCALARS: "add_scalars",
    AnalyticsDataType.METRIC: "add_scalar",
    AnalyticsDataType.METRICS: "add_scalars",
}


def _create_new_data(key, value, sender):
    if isinstance(value, (int, float)):
        data_type = AnalyticsDataType.SCALAR
    elif isinstance(value, str):
        data_type = AnalyticsDataType.TEXT
    else:
        return None

    return AnalyticsData(key=key, value=value, data_type=data_type, sender=sender)


class TBAnalyticsReceiver(AnalyticsReceiver):
    def __init__(self, tb_folder="tb_events", events: Optional[List[str]] = None):
        """Receives analytics data to save to TensorBoard.

        Args:
            tb_folder (str): the folder to store tensorboard files.
            events (optional, List[str]): A list of events to be handled by this receiver.

        .. code-block:: text
            :caption: Folder structure

              - site_workspace
                - job_id1 (already created):
                  - output_dir (default: tb_events):
                    - peer_name_1:
                    - peer_name_2:

                - job_id2 (already created):
                  - output_dir (default: tb_events):
                    - peer_name_1:
                    - peer_name_2:

        """
        super().__init__(events=events)
        self.writers_table = {}
        self.tb_folder = tb_folder
        self.root_log_dir = None

    def initialize(self, fl_ctx: FLContext):
        engine = fl_ctx.get_engine()
        if fl_ctx.get_process_type() == ProcessType.SERVER_JOB:
            self._set_server_record_origin(fl_ctx, [c.name for c in engine.get_clients()])
        workspace = engine.get_workspace()
        run_dir = workspace.get_run_dir(fl_ctx.get_job_id())
        root_log_dir = resolve_path_under_root(run_dir, self.tb_folder, "tb_folder")
        os.makedirs(root_log_dir, exist_ok=True)
        self.root_log_dir = root_log_dir
        self.log_info(
            fl_ctx,
            f"Tensorboard records can be found in {self.root_log_dir} you can view it using `tensorboard --logdir={self.root_log_dir}`",
        )

    def _convert_to_records(self, analytic_data: AnalyticsData, fl_ctx: FLContext) -> List[AnalyticsData]:
        # break dict of stuff to smaller items to support
        # AnalyticsDataType.PARAMETER and AnalyticsDataType.PARAMETERS
        records = []

        if analytic_data.data_type in (AnalyticsDataType.PARAMETER, AnalyticsDataType.PARAMETERS):
            for k, v in (
                analytic_data.value.items()
                if analytic_data.data_type == AnalyticsDataType.PARAMETERS
                else [(analytic_data.tag, analytic_data.value)]
            ):
                new_data = _create_new_data(k, v, analytic_data.sender)
                if new_data is None:
                    self.log_warning(fl_ctx, f"Entry {k} of type {type(v)} is not supported.", fire_event=False)
                else:
                    records.append(new_data)
        else:
            records.append(analytic_data)

        return records

    def save(self, fl_ctx: FLContext, shareable: Shareable, record_origin):
        dxo = from_shareable(shareable)
        analytic_data = AnalyticsData.from_dxo(dxo)
        if not analytic_data:
            return

        case_collision = False
        if fl_ctx.get_prop(FLContextKey.EVENT_SCOPE) == EventScope.FEDERATION:
            if os.path.basename(record_origin) != record_origin or record_origin in ("", ".", ".."):
                raise ValueError("TensorBoard record origin must be a site name")
            local_name = self._server_record_origin or fl_ctx.get_identity_name()
            if record_origin == local_name:
                return
            case_collision = record_origin.casefold() == local_name.casefold()

        writer = self.writers_table.get(record_origin)
        if writer is None:
            folder = record_origin
            if case_collision:
                # Keep the site label while isolating case variants on case-insensitive filesystems.
                site_id = hashlib.sha256(record_origin.encode()).hexdigest()
                folder = os.path.join(f"peer-{site_id}", record_origin)
            peer_log_dir = resolve_path_under_root(self.root_log_dir, folder, "record_origin")
            writer = TensorBoardEventWriter(log_dir=peer_log_dir)
            self.writers_table[record_origin] = writer

        self.log_debug(fl_ctx, f"Saving {analytic_data.data_type} record from {record_origin}", fire_event=False)
        # Each Collab key continues its own series. Other writers can use the tag to group metrics.
        if analytic_data.sender == LogWriterName.COLLAB and analytic_data.data_type == AnalyticsDataType.METRICS:
            for name, value in analytic_data.value.items():
                writer.add_scalar(name, value, analytic_data.step)
            return

        data_records = self._convert_to_records(analytic_data, fl_ctx)

        for data_record in data_records:
            func_name = FUNCTION_MAPPING.get(data_record.data_type, None)
            if func_name is None:
                self.log_warning(fl_ctx, f"The data_type {data_record.data_type} is not supported.", fire_event=False)
                return

            func = getattr(writer, func_name)
            # Forward only supported scalar options, not transport metadata such as global_step.
            option_names = ()
            if func_name == "add_scalar":
                option_names = ("walltime", "new_style", "double_precision")
            elif func_name == "add_scalars":
                option_names = ("walltime",)
            options = {}
            for name in option_names:
                if name not in data_record.kwargs:
                    continue
                try:
                    options.update(normalize_scalar_options(**{name: data_record.kwargs[name]}))
                except (TypeError, ValueError, OverflowError) as e:
                    # Generic APIs and older senders may bypass sender-side validation.
                    self.log_warning(
                        fl_ctx, f"Ignoring invalid TensorBoard {name}: {e}. Using default.", fire_event=False
                    )
            if data_record.step is not None:
                func(data_record.tag, data_record.value, data_record.step, **options)
            else:
                func(data_record.tag, data_record.value, **options)

    def finalize(self, fl_ctx: FLContext):
        for writer in self.writers_table.values():
            writer.flush()
            writer.close()
