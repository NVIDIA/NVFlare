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

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import MagicMock

import pytest

from nvflare.apis.analytix import ANALYTIC_EVENT_TYPE, AnalyticsData, AnalyticsDataType, LogWriterName
from nvflare.apis.dxo import from_shareable
from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.fl_context import FLContextManager
from nvflare.app_common.widgets.convert_to_fed_event import ConvertToFedEvent
from nvflare.collab import collab
from nvflare.collab.api.app import App
from nvflare.collab.api.context import set_call_context
from nvflare.collab.runtime.executor import CollabExecutor


@pytest.mark.parametrize(
    "accessor",
    [
        lambda: collab.context,
        lambda: collab.fl_ctx,
        lambda: collab.caller,
        lambda: collab.log_metric("loss", 1, step=0),
        lambda: collab.get_prop("missing"),
    ],
)
def test_facade_requires_active_call_context(accessor):
    set_call_context(None)

    with pytest.raises(RuntimeError, match="Collab context is only available"):
        accessor()


@pytest.fixture
def metric_site():
    app = App(object(), "site")
    engine = MagicMock()
    engine.new_context.side_effect = FLContextManager(engine, identity_name="site", job_id="one").new_context
    site_ctx = engine.new_context()
    executor = CollabExecutor(client_obj_id="trainer")
    executor.process_config(app, site_ctx)
    return app, engine, site_ctx


def test_logging_needs_live_site():
    app = App(object(), "site")
    with app.new_context("site", "site"), pytest.raises(RuntimeError, match="live FLARE site"):
        collab.log_metric("loss", 1, step=0)


@pytest.mark.parametrize(
    "emit, kind, key, value, step",
    [
        (lambda: collab.log_metric("loss", 1.0, step=0), AnalyticsDataType.METRIC, "loss", 1.0, 0),
        (
            lambda: collab.log_metrics({"loss": 0.5, "accuracy": 0.9}, step=1),
            AnalyticsDataType.METRICS,
            "metrics",
            {"loss": 0.5, "accuracy": 0.9},
            1,
        ),
        (lambda: collab.log_param("lr", 0.01), AnalyticsDataType.PARAMETER, "lr", 0.01, None),
        (lambda: collab.log_params({"epochs": 2}), AnalyticsDataType.PARAMETERS, "params", {"epochs": 2}, None),
    ],
)
def test_logging_forwards_one_analytics_event_per_call(metric_site, emit, kind, key, value, step):
    app, engine, site_ctx = metric_site
    with app.new_context("server", "site"):
        emit()

    engine.fire_event.assert_called_once()
    event, ctx = engine.fire_event.call_args.args
    assert event == ANALYTIC_EVENT_TYPE
    assert ctx is not site_ctx and ctx.get_identity_name() == "site"
    engine.fire_event.reset_mock()
    ConvertToFedEvent([ANALYTIC_EVENT_TYPE]).handle_event(event, ctx)
    engine.fire_event.assert_called_once_with(f"fed.{ANALYTIC_EVENT_TYPE}", ctx)
    dxo = from_shareable(ctx.get_prop(FLContextKey.EVENT_DATA))
    record = AnalyticsData.from_dxo(dxo)
    assert record.sender == LogWriterName.COLLAB
    assert (record.data_type, record.tag, record.value, record.step) == (kind, key, value, step)


@pytest.mark.parametrize(
    "emit, error",
    [
        (lambda: collab.log_metric("loss", 1), TypeError),
        (lambda: collab.log_metrics({"loss": 1}), TypeError),
        (lambda: collab.log_metric("loss", 1, step=None), TypeError),
        (lambda: collab.log_metrics({"loss": 1}, step=False), TypeError),
        (lambda: collab.log_metric("loss", 1, step=-1), ValueError),
        (lambda: collab.log_metrics({"loss": 0.5, "": 1.0}, step=0), ValueError),
        (lambda: collab.log_metrics({"loss": 0.5, "n": "bad"}, step=0), TypeError),
        (lambda: collab.log_params({1: "epochs"}), TypeError),
    ],
)
def test_invalid_tracking_record_fails_before_dispatch(metric_site, emit, error):
    app, engine, _ = metric_site
    with app.new_context("site", "site"), pytest.raises(error):
        emit()
    engine.fire_event.assert_not_called()


def test_concurrent_metrics_keep_their_own_tag_value_and_step(metric_site):
    app, engine, _ = metric_site
    ready = Barrier(2)
    records = []

    def collect(event, ctx):
        ready.wait(timeout=5)
        record = AnalyticsData.from_dxo(from_shareable(ctx.get_prop(FLContextKey.EVENT_DATA)))
        records.append((record.tag, record.value, record.step))

    def emit(step):
        with app.new_context("server", "site"):
            collab.log_metric(f"loss/{step}", 10 + step, step=step)

    engine.fire_event.side_effect = collect
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(emit, [0, 1]))
    assert sorted(records) == [("loss/0", 10, 0), ("loss/1", 11, 1)]
