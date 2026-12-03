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

from typing import Optional

from nvflare.apis.analytix import ANALYTIC_EVENT_TYPE, AnalyticsDataType, LogWriterName
from nvflare.app_common.tracking._tb_args import UNSET, resolve_argument, validate_scalar_options
from nvflare.app_common.tracking.log_writer import LogWriter


class TBWriter(LogWriter):
    def __init__(self, event_type=ANALYTIC_EVENT_TYPE):
        """Sends experiment tracking data.

        Args:
            event_type (str): event type to fire.
        """
        super().__init__(event_type)

    def get_writer_name(self) -> LogWriterName:
        return LogWriterName.TORCH_TB

    def get_default_metric_data_type(self) -> AnalyticsDataType:
        return AnalyticsDataType.SCALARS

    def add_scalar(
        self,
        tag: str,
        scalar_value: float = UNSET,
        global_step: Optional[int] = None,
        walltime: Optional[float] = None,
        new_style: bool = False,
        double_precision: bool = False,
        **kwargs,
    ):
        """Sends a scalar.

        Args:
            tag (str): Data identifier.
            scalar_value (float): Value to send. The legacy keyword ``scalar`` is also accepted.
            global_step (optional, int): Global step value.
            walltime (optional, int or float): Override the event timestamp in seconds since the epoch.
            new_style (bool): Store the scalar in a tensor summary instead of simple_value.
            double_precision (bool): Use float64 when new_style is True.
            **kwargs: Additional arguments to pass to the receiver side.

        Raises:
            TypeError: walltime must be None or a non-bool int/float, and the format flags must be bools.
        """
        scalar_value = resolve_argument(scalar_value, "scalar_value", "scalar", kwargs)
        validate_scalar_options(walltime, new_style, double_precision)
        if walltime is not None:
            kwargs["walltime"] = walltime
        if new_style:
            kwargs["new_style"] = new_style
        if double_precision:
            kwargs["double_precision"] = double_precision
        self.write(tag=tag, value=scalar_value, data_type=AnalyticsDataType.SCALAR, global_step=global_step, **kwargs)

    def add_scalars(
        self,
        main_tag: str = UNSET,
        tag_scalar_dict: dict = UNSET,
        global_step: Optional[int] = None,
        walltime: Optional[float] = None,
        **kwargs,
    ):
        """Sends scalars.

        Args:
            main_tag (str): The parent name for the tags. The legacy keyword ``tag`` is also accepted.
            tag_scalar_dict (dict): Tag/value pairs. The legacy keyword ``scalars`` is also accepted.
            global_step (optional, int): Global step value.
            walltime (optional, int or float): Override the event timestamp in seconds since the epoch.
            **kwargs: Additional arguments to pass to the receiver side.

        Raises:
            TypeError: walltime must be None or a non-bool int/float.
        """
        main_tag = resolve_argument(main_tag, "main_tag", "tag", kwargs)
        tag_scalar_dict = resolve_argument(tag_scalar_dict, "tag_scalar_dict", "scalars", kwargs)
        validate_scalar_options(walltime)
        if walltime is not None:
            kwargs["walltime"] = walltime
        self.write(
            tag=main_tag, value=tag_scalar_dict, data_type=AnalyticsDataType.SCALARS, global_step=global_step, **kwargs
        )

    def flush(self):
        """Flushes out the message.

        This does nothing, it is defined to mimic the PyTorch SummaryWriter behavior.
        """
        pass
