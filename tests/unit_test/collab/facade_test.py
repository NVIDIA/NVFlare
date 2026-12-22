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

from nvflare.apis.analytix import ANALYTIC_EVENT_TYPE, AnalyticsData, AnalyticsDataType, LogWriterName, TrackConst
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
        lambda: collab.log_scalar("loss", 1, step=0),
        lambda: collab.get_prop("missing"),
    ],
)
def test_facade_requires_active_call_context(accessor):
    set_call_context(None)

    with pytest.raises(RuntimeError, match="Collab context is only available"):
        accessor()


def test_logging_delegates_to_the_current_app_without_a_flare_context():
    first = App(object(), "log")
    second = App(object(), "other")
    first._log_analytics = MagicMock()
    second._log_analytics = MagicMock()

    with first.new_context("server", "log"):
        with second.new_context("server", "other"):
            collab.log_metrics({"loss": 0.5}, step=0)
        collab.log("score", 2, AnalyticsDataType.SCALAR, global_step=1, walltime=10)

    first._log_analytics.assert_called_once_with(
        "score", 2, AnalyticsDataType.SCALAR, writer=LogWriterName.TORCH_TB, global_step=1, walltime=10
    )
    second._log_analytics.assert_called_once_with(
        "metrics", {"loss": 0.5}, AnalyticsDataType.METRICS, writer=LogWriterName.MLFLOW, global_step=0
    )


@pytest.fixture
def metric_site():
    app = App(object(), "site")
    engine = MagicMock()
    engine.new_context.side_effect = FLContextManager(engine, identity_name="site", job_id="one").new_context
    site_ctx = engine.new_context()
    executor = CollabExecutor(client_obj_id="trainer")
    executor.process_config(app, site_ctx)
    return app, engine, site_ctx


def test_log_scalar_needs_live_site():
    app = App(object(), "site")
    with app.new_context("site", "site"), pytest.raises(RuntimeError, match="live FLARE site"):
        collab.log_scalar("loss", 1, step=0)


def test_log_scalar_only_emits_the_requested_record(metric_site):
    app, engine, site_ctx = metric_site
    previous = object()
    site_ctx.set_prop(FLContextKey.EVENT_DATA, previous, private=True, sticky=False)
    with app.new_context("server", "site"):
        collab.set_app_prop("other", "private site data")
        collab.log_scalar("loss", 0.5, step=0)
    event, ctx = engine.fire_event.call_args.args
    assert event == ANALYTIC_EVENT_TYPE
    assert ctx.get_identity_name() == "site"
    assert site_ctx.get_prop(FLContextKey.EVENT_DATA) is previous
    assert from_shareable(ctx.get_prop(FLContextKey.EVENT_DATA)).data == {
        TrackConst.TRACK_KEY: "loss",
        TrackConst.TRACK_VALUE: 0.5,
        TrackConst.GLOBAL_STEP_KEY: 0,
        TrackConst.KWARGS_KEY: {TrackConst.GLOBAL_STEP_KEY: 0},
    }


def test_log_metrics_preserves_individual_tensorboard_series(metric_site):
    app, engine, _ = metric_site
    with app.new_context("server", "site"):
        collab.log_metric("train/loss", 1.0, step=0)
        collab.log_metrics({"train/loss": 0.5, "train/accuracy": 0.75}, step=1)

    points = []
    for event in engine.fire_event.call_args_list:
        ctx = event.args[1]
        dxo = from_shareable(ctx.get_prop(FLContextKey.EVENT_DATA))
        record = AnalyticsData.from_dxo(dxo, receiver=LogWriterName.TORCH_TB)
        assert record.data_type == AnalyticsDataType.SCALAR
        points.append((record.tag, record.value, record.step))
    assert points == [("train/loss", 1.0, 0), ("train/loss", 0.5, 1), ("train/accuracy", 0.75, 1)]


@pytest.mark.parametrize(
    "emit, kind, key, value, step",
    [
        (lambda: collab.log_metric("loss", 0.5, step=3), AnalyticsDataType.METRIC, "loss", 0.5, 3),
        (
            lambda: collab.log_scalars("scores", {"f1": 0.75}, step=4),
            AnalyticsDataType.SCALARS,
            "scores",
            {"f1": 0.75},
            4,
        ),
        (lambda: collab.log_param("lr", 0.01), AnalyticsDataType.PARAMETER, "lr", 0.01, None),
        (lambda: collab.log_params({"epochs": 2}), AnalyticsDataType.PARAMETERS, "params", {"epochs": 2}, None),
        (lambda: collab.set_tag("split", "test"), AnalyticsDataType.TAG, "split", "test", None),
        (lambda: collab.set_tags({"seed": 2}), AnalyticsDataType.TAGS, "tags", {"seed": 2}, None),
        (lambda: collab.log_text("report", "notes/run.txt"), AnalyticsDataType.TEXT, "notes/run.txt", "report", None),
    ],
)
def test_tracking_uses_standard_analytics_forwarding(metric_site, emit, kind, key, value, step):
    app, engine, _ = metric_site
    with app.new_context("server", "site"):
        emit()

    event, ctx = engine.fire_event.call_args.args
    assert event == ANALYTIC_EVENT_TYPE
    engine.fire_event.reset_mock()
    ConvertToFedEvent([ANALYTIC_EVENT_TYPE]).handle_event(event, ctx)
    engine.fire_event.assert_called_once_with(f"fed.{ANALYTIC_EVENT_TYPE}", ctx)
    writer = LogWriterName.TORCH_TB if kind == AnalyticsDataType.SCALARS else LogWriterName.MLFLOW
    record = AnalyticsData.from_dxo(from_shareable(ctx.get_prop(FLContextKey.EVENT_DATA)), receiver=writer)
    assert (record.sender, record.data_type, record.tag, record.value, record.step) == (writer, kind, key, value, step)
    if kind == AnalyticsDataType.TEXT:
        assert record.path == "notes/run.txt"


@pytest.mark.parametrize(
    "emit, error",
    [
        (lambda: collab.log_scalar(" ", 1, step=0), ValueError),
        (lambda: collab.log_scalar("loss", 1, step=False), TypeError),
        (lambda: collab.log_scalar("loss", 1, step=None), TypeError),
        (lambda: collab.log_metrics({"loss": 0.5, "": 1.0}), ValueError),
        (lambda: collab.log_scalars("scores", {"loss": 1}, step=None), TypeError),
        (lambda: collab.log_params({1: "epochs"}), TypeError),
        (lambda: collab.set_tags({" ": "validation"}), ValueError),
        (lambda: collab.log_text("bad", "../notes.txt"), ValueError),
        (lambda: collab.log("score", 0.5, AnalyticsDataType.METRIC, writer="bad"), TypeError),
        (lambda: collab.log("model", {"w": 2}, AnalyticsDataType.MODEL), ValueError),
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
            collab.log_scalar(f"loss/{step}", 10 + step, step=step)

    engine.fire_event.side_effect = collect
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(emit, [0, 1]))
    assert sorted(records) == [("loss/0", 10, 0), ("loss/1", 11, 1)]
