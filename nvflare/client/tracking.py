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

from threading import Lock
from typing import Dict, Optional

from nvflare.apis.analytix import AnalyticsDataType, LogWriterName
from nvflare.app_common.metrics_exchange.metrics_sender import MetricsSender
from nvflare.app_common.tracking._tb_args import UNSET, resolve_argument, validate_scalar_options

from . import api as client_api
from .api_context import APIContext

_tracking_context_lock = Lock()
_tracking_context = None


def init(rank=None, config_file: Optional[str] = None) -> MetricsSender:
    """Initialize standalone analytics transport for a process without a Client API context.

    This does not initialize Client API task or model exchange. Client API
    applications should call ``nvflare.client.init()`` only; tracking writers
    automatically use that context, so they must not call both initializers.
    """
    with _tracking_context_lock:
        global _tracking_context
        if _tracking_context is None:
            context = MetricsSender(config_file=config_file)
            context.init(rank=rank)
            _tracking_context = context
        return _tracking_context


def shutdown(ctx=None) -> None:
    """Shut down a standalone analytics context, or delegate an explicit Client API context."""
    with _tracking_context_lock:
        global _tracking_context
        context = ctx or _tracking_context
        if isinstance(context, MetricsSender):
            if context is _tracking_context:
                _tracking_context = None
        elif context is None:
            return
        else:
            return client_api.shutdown(context)
    context.shutdown()


def get_context(ctx=None):
    if ctx is not None:
        return ctx
    if _tracking_context is not None:
        return _tracking_context
    return client_api.get_context()


def log(key: str, value, data_type: AnalyticsDataType, ctx=None, **kwargs):
    context = get_context(ctx)
    if isinstance(context, MetricsSender):
        return context.add(tag=key, value=value, data_type=data_type, **kwargs)
    return client_api.log(key, value, data_type, ctx=context, **kwargs)


class _BaseWriter:
    def __init__(self, ctx: Optional[APIContext] = None):
        self.ctx = get_context(ctx)


class SummaryWriter(_BaseWriter):
    """SummaryWriter mimics the usage of Tensorboard's SummaryWriter.

    Users can replace the import of Tensorboard's SummaryWriter with FLARE's SummaryWriter.
    They would then use SummaryWriter the same as before.
    SummaryWriter will send log records to the FLARE system. Before creating a
    writer, initialize either the full Client API with ``nvflare.client.init()``
    or standalone analytics with ``nvflare.client.tracking.init()``, never both.

    For TensorBoard-style time-series plots, pass ``global_step`` explicitly.
    If it is omitted, the receiver writes records at TensorBoard's default step ``0``
    rather than auto-incrementing on the server side.
    """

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
            global_step (optional, int): Global step value. If omitted, TensorBoard records this at step 0.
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
        log(
            key=tag,
            value=scalar_value,
            data_type=AnalyticsDataType.SCALAR,
            global_step=global_step,
            writer=LogWriterName.TORCH_TB,
            ctx=self.ctx,
            **kwargs,
        )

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
            global_step (optional, int): Global step value. If omitted, TensorBoard records these at step 0.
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
        log(
            key=main_tag,
            value=tag_scalar_dict,
            data_type=AnalyticsDataType.SCALARS,
            global_step=global_step,
            writer=LogWriterName.TORCH_TB,
            ctx=self.ctx,
            **kwargs,
        )

    def flush(self):
        """Skip flushing which would normally write the event file to disk"""
        pass


class WandBWriter(_BaseWriter):
    """WandBWriter mimics the usage of weights and biases.

    Users can replace the import of wandb with FLARE's WandBWriter.
    They would then use WandBWriter the same as they would use wandb.
    WandBWriter will send log records to the FLARE system.
    """

    def log(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log multiple metrics for the current run.

        Args:
            metrics (Dict[str, float]): Dictionary of metric_name of type String to Float values.
            step (int, optional): A single integer step at which to log the specified Metrics.
        """
        log(
            key="metrics",
            value=metrics,
            data_type=AnalyticsDataType.METRICS,
            global_step=step,
            writer=LogWriterName.WANDB,
            ctx=self.ctx,
        )


class MLflowWriter(_BaseWriter):
    """MLflowWriter mimics the usage of MLflow.

    Users can replace the import of MLflow with FLARE's MLflowWriter.
    They would then use MLflowWriter the same as they would use MLflow.
    MLflowWriter will send log records to the FLARE system.
    """

    def log_param(self, key: str, value: any) -> None:
        """Log a parameter (e.g. model hyperparameter) under the current run.

        Args:
            key (str): Parameter name. This string may only contain alphanumerics,
                underscores (_), dashes (-), periods (.), spaces ( ), and slashes (/).
                All backend stores support keys up to length 250, but some may
                support larger keys.
            value (any): Parameter value, of type string, but will be string-ified if not.
                All backend stores support values up to length 500, but some
                may support larger values.
        """
        log(key=key, value=value, data_type=AnalyticsDataType.PARAMETER, writer=LogWriterName.MLFLOW, ctx=self.ctx)

    def log_params(self, values: dict) -> None:
        """Log a batch of params for the current run.

        Args:
            values (dict): Dictionary of param_name: String -> value: (String, but will be string-ified if not)
        """
        log(
            key="params",
            value=values,
            data_type=AnalyticsDataType.PARAMETERS,
            writer=LogWriterName.MLFLOW,
            ctx=self.ctx,
        )

    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        """Log a metric under the current run.

        Args:
            key (str): Metric name. This string may only contain alphanumerics, underscores (_), dashes (-),
                periods (.), spaces ( ), and slashes (/). All backend stores will support keys up to length 250,
                but some may support larger keys.
            value (float): Metric value. Note that some special values such as +/- Infinity may be replaced by other
                values depending on the store. For example, the SQLAlchemy store replaces +/- Infinity with
                max / min float values. All backend stores will support values up to length 5000, but some may
                support larger values.
            step (int, optional): Metric step. Defaults to zero if unspecified.
        """
        log(
            key=key,
            value=value,
            data_type=AnalyticsDataType.METRIC,
            global_step=step,
            writer=LogWriterName.MLFLOW,
            ctx=self.ctx,
        )

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Log multiple metrics for the current run.

        Args:
            metrics (dict): Dictionary of metric_name: String -> value: Float. Note that some special values such as +/-
                Infinity may be replaced by other values depending on the store. For example, sql based store
                may replace +/- Infinity with max / min float values.
            step (int, optional): A single integer step at which to log the specified Metrics. If unspecified, each metric is
                logged at step zero.
        """
        log(
            key="metrics",
            value=metrics,
            data_type=AnalyticsDataType.METRICS,
            global_step=step,
            writer=LogWriterName.MLFLOW,
            ctx=self.ctx,
        )

    def log_text(self, text: str, artifact_file_path: str) -> None:
        """Log text as an artifact under the current run.

        Args:
            text (str): String of text to log.
            artifact_file_path (str): The run-relative artifact file path in posixpath format
                to which the text is saved (e.g. “dir/file.txt”).
        """
        log(
            key="text",
            value=text,
            data_type=AnalyticsDataType.TEXT,
            path=artifact_file_path,
            writer=LogWriterName.MLFLOW,
            ctx=self.ctx,
        )

    def set_tag(self, key: str, tag: any) -> None:
        """Set a tag under the current run.

        Args:
            key (str): Name of the tag.
            tag (any): Tag value (string, but will be string-ified if not).
                All backend stores will support values up to length 5000, but some
                may support larger values.
        """
        log(key=key, value=tag, data_type=AnalyticsDataType.TAG, writer=LogWriterName.MLFLOW, ctx=self.ctx)

    def set_tags(self, tags: dict) -> None:
        """Log a batch of tags for the current run.

        Args:
            tags (dict): Dictionary of tag_name: String -> value: (String, but will be string-ified if
                not)
        """
        log(key="tags", value=tags, data_type=AnalyticsDataType.TAGS, writer=LogWriterName.MLFLOW, ctx=self.ctx)
