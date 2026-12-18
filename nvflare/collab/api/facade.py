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

from typing import Optional

from nvflare.apis.analytix import AnalyticsData, AnalyticsDataType, LogWriterName
from nvflare.apis.utils.analytix_utils import send_analytic_dxo
from nvflare.app_common.utils.file_utils import validate_artifact_path
from nvflare.fuel.utils.validation_utils import check_non_empty_str

from .constants import EVENT_EMITTER_PROP, FL_CONTEXT_PROP, ContextKey
from .context import get_call_context as _get_call_context
from .decorators import classproperty
from .decorators import final as dec_final
from .decorators import init as dec_init
from .decorators import main as dec_main
from .decorators import publish as dec_publish
from .proxy_list import ProxyList


def get_call_context():
    """Return the active Collab context with a clear lifecycle error."""
    ctx = _get_call_context()
    if ctx is None:
        raise RuntimeError("Collab context is only available while a Collab function is running")
    return ctx


class Facade:

    publish = dec_publish
    init = dec_init
    final = dec_final
    main = dec_main

    @classproperty
    def context(cls):
        """Get the call context.

        Returns: a context object

        """
        return get_call_context()

    @classproperty
    def fl_ctx(cls):
        """Get the site's live FLContext."""
        ctx = get_call_context()
        return ctx.app.get_prop(FL_CONTEXT_PROP)

    @staticmethod
    def log(key: str, value, data_type: AnalyticsDataType, *, writer=LogWriterName.TORCH_TB, **kwargs) -> None:
        """Emit a standard FLARE analytics record from a live client or coordinator.

        Use the same data types and writer options as the Client API, including
        ``global_step`` for time series. The site supplies the record origin.
        Delivery is best effort. Only log data approved for the configured destinations.
        """
        app = get_call_context().app
        fl_ctx = app.get_prop(FL_CONTEXT_PROP)
        emitter = app.get_prop(EVENT_EMITTER_PROP)
        engine = fl_ctx.get_engine() if fl_ctx is not None else None
        if engine is None or emitter is None:
            raise RuntimeError("Experiment tracking requires a live FLARE site")

        check_non_empty_str("key", key)
        if not isinstance(writer, LogWriterName):
            raise TypeError("writer must be a LogWriterName")
        if data_type == AnalyticsDataType.MODEL:
            raise ValueError("Experiment tracking does not support model payloads")
        data = AnalyticsData(key, value, data_type, sender=writer, **kwargs)
        if data_type == AnalyticsDataType.TEXT and data.path is not None:
            validate_artifact_path(data.path)
        if isinstance(data.step, bool):
            raise TypeError("step must be a nonnegative integer")
        # Check after normalization so bool tensors are rejected too.
        if data_type in (AnalyticsDataType.SCALAR, AnalyticsDataType.METRIC) and isinstance(data.value, bool):
            raise TypeError("value must be a numeric scalar")
        if data_type in (AnalyticsDataType.SCALARS, AnalyticsDataType.METRICS):
            if any(isinstance(number, bool) for number in data.value.values()):
                raise TypeError("metric values must be numeric scalars")
        if data_type in (
            AnalyticsDataType.SCALARS,
            AnalyticsDataType.METRICS,
            AnalyticsDataType.PARAMETERS,
            AnalyticsDataType.TAGS,
        ):
            for name in data.value:
                check_non_empty_str("record name", name)

        # Client and coordinator calls can overlap. Never share their event data.
        with engine.new_context() as event_ctx:
            send_analytic_dxo(emitter, data.to_dxo(), event_ctx)

    @staticmethod
    def log_scalar(tag: str, value, *, step: int) -> None:
        """Log a numeric value at an explicit nonnegative step."""
        if step is None:
            raise TypeError("step must be a nonnegative integer")
        Facade.log(tag, value, AnalyticsDataType.SCALAR, global_step=step)

    @staticmethod
    def log_scalars(main_tag: str, tag_scalar_dict: dict, *, step: int) -> None:
        """Log a TensorBoard group of named scalars at one step."""
        if step is None:
            raise TypeError("step must be a nonnegative integer")
        Facade.log(main_tag, tag_scalar_dict, AnalyticsDataType.SCALARS, global_step=step)

    @staticmethod
    def log_metric(key: str, value: float, step: Optional[int] = None) -> None:
        """Log one metric, optionally specifying the training step."""
        Facade.log(key, value, AnalyticsDataType.METRIC, writer=LogWriterName.MLFLOW, global_step=step)

    @staticmethod
    def log_metrics(metrics: dict, step: Optional[int] = None) -> None:
        """Log a dictionary of metrics together at the same step."""
        Facade.log("metrics", metrics, AnalyticsDataType.METRICS, writer=LogWriterName.MLFLOW, global_step=step)

    @staticmethod
    def log_param(key: str, value) -> None:
        """Log an experiment parameter."""
        Facade.log(key, value, AnalyticsDataType.PARAMETER, writer=LogWriterName.MLFLOW)

    @staticmethod
    def log_params(values: dict) -> None:
        """Log a dictionary of experiment parameters."""
        Facade.log("params", values, AnalyticsDataType.PARAMETERS, writer=LogWriterName.MLFLOW)

    @staticmethod
    def log_text(text: str, artifact_file_path: str) -> None:
        """Log text as an MLflow run-relative artifact or a TensorBoard text summary."""
        Facade.log(
            artifact_file_path, text, AnalyticsDataType.TEXT, writer=LogWriterName.MLFLOW, path=artifact_file_path
        )

    @staticmethod
    def set_tag(key: str, tag) -> None:
        """Set one MLflow run tag."""
        Facade.log(key, tag, AnalyticsDataType.TAG, writer=LogWriterName.MLFLOW)

    @staticmethod
    def set_tags(tags: dict) -> None:
        """Set a dictionary of MLflow run tags."""
        Facade.log("tags", tags, AnalyticsDataType.TAGS, writer=LogWriterName.MLFLOW)

    @classproperty
    def caller(cls):
        """Get the site name of the caller

        Returns: name of the caller

        """
        ctx = get_call_context()
        return ctx.caller

    @classproperty
    def callee(cls):
        """Get the fully qualified collab object name of the invoked object: <site_name>[.<collab_obj_name>]

        Returns: fully qualified collab object name of the invoked object

        """
        ctx = get_call_context()
        return ctx.callee

    @classproperty
    def call_info(cls):
        """Get a string that represents call information

        Returns: a string that represents call information

        The string looks like:

            <current_site_name>:<caller>=><callee>

        """
        ctx = get_call_context()
        return str(ctx)

    @classproperty
    def site_name(cls):
        """Get the current site name, which is the name of the "app" object of the current site.

        Returns: the current site name

        """
        ctx = get_call_context()
        return ctx.app.name

    @classproperty
    def server(cls):
        """Get the server proxy.

        Returns: the server proxy

        """
        ctx = get_call_context()
        return ctx.server

    @classproperty
    def clients(cls):
        """Get all client proxies.

        Returns: all client proxies as a ProxyList

        """
        ctx = get_call_context()
        return ProxyList(ctx.clients)

    @classproperty
    def other_clients(cls):
        """Get all client proxies, excluding the site's own proxy.

        Returns: all client proxies, excluding the site's own proxy

        """
        ctx = get_call_context()

        # Note that ctx.clients returns a copy of client proxies, not the original client proxy list!
        # So it is safe to manipulate the candidates here.
        candidates = ctx.clients
        me = ctx.app.my_site
        if me in candidates:
            candidates.remove(me)
        return ProxyList(candidates)

    @classproperty
    def child_clients(cls):
        """Get all child client proxies.

        Returns: all child client proxies if the site has children. An exception is raised if no children.

        """
        ctx = get_call_context()
        candidates = ctx.app.get_children()
        if not candidates:
            raise RuntimeError(f"app {ctx.app.name} has no child clients")
        return ProxyList(candidates)

    @classproperty
    def has_children(cls):
        """Check whether the site has any child proxies.

        Returns: whether the site has any child proxies

        """
        ctx = get_call_context()
        return ctx.app.has_children()

    @classproperty
    def leaf_clients(cls):
        """Get all leaf client proxies.

        Returns: all leaf client proxies

        """
        ctx = get_call_context()
        candidates = ctx.app.get_leaf_clients()
        if not candidates:
            raise RuntimeError(f"app {ctx.app.name} has no leaf clients")
        return ProxyList(candidates)

    @classmethod
    def get_clients(cls, names: list[str]):
        """Get proxies for specified site names.

        Args:
            names: names of the sites for which to get proxies.

        Returns:

        """
        ctx = get_call_context()
        candidates = ctx.clients
        result = []
        for n in names:
            p = None
            for c in candidates:
                if c.name == n:
                    p = c
                    break
            if not p:
                # no proxy for this name
                raise RuntimeError(f"app {ctx.app.name} has no client '{n}'")
            result.append(p)
        return ProxyList(result)

    @classproperty
    def is_aborted(cls):
        """Check whether the job/experiment has been aborted.

        Returns: whether the job/experiment has been aborted

        """
        ctx = get_call_context()
        return ctx.is_aborted()

    @classproperty
    def workspace(cls):
        """Get the workspace object.

        Returns: the workspace object

        """
        ctx = get_call_context()
        return ctx.workspace

    @staticmethod
    def get_app_prop(name: str, default=None):
        """Get a specified property from the site's app (usually for configuration properties).

        Args:
            name: name of the property.
            default: default value if the property does not exist.

        Returns: value of the specified app property, or default value if the property does not exist

        """
        ctx = get_call_context()
        return ctx.app.get_prop(name, default)

    @staticmethod
    def set_app_prop(name: str, value):
        """Set a specified property into the site's app.
        Properties in app are permanent during the job/experiment execution.

        Args:
            name: name of the property.
            value: value of the property.

        Returns:

        """
        ctx = get_call_context()
        return ctx.app.set_prop(name, value)

    @staticmethod
    def get_prop(name: str, default=None):
        """Get a specified property from the call context. Usually for sharing information during collab function
        processing.

        Args:
            name: name of the property.
            default: default value if the property does not exist.

        Returns:

        """
        ctx = get_call_context()
        return ctx.get_prop(name, default)

    @staticmethod
    def set_prop(name: str, value):
        """Set a specified property into the call context. Usually for sharing information during collab function
        processing.

        Args:
            name: name of the property.
            value: value of the property.

        Returns:

        """
        ctx = get_call_context()
        return ctx.set_prop(name, value)

    @staticmethod
    def get_result(default=None):
        """Get the last main execution result from the call context.

        Args:
            default: the default value if the result does not exist in the call context.

        Returns: the last main execution result from the call context

        """
        return Facade.get_prop(ContextKey.RESULT, default)
