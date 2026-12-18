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
from importlib.util import find_spec
from threading import Barrier
from unittest.mock import MagicMock

import numpy as np
import pytest

from nvflare.apis.analytix import COLLAB_SCALAR_EVENT, TrackConst
from nvflare.apis.dxo import from_shareable
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.fl_context import FLContextManager
from nvflare.app_common.widgets.streaming import AnalyticsReceiver
from nvflare.collab import collab
from nvflare.collab.api.app import App
from nvflare.collab.api.context import set_call_context
from nvflare.collab.runtime.executor import CollabExecutor

HAS_TENSORBOARD = find_spec("tensorboard") is not None
if HAS_TENSORBOARD:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from nvflare.app_opt.tracking.tb.tb_receiver import TBAnalyticsReceiver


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


@pytest.fixture
def metric_site():
    app = App(object(), "site")
    engine = MagicMock()
    engine.new_context.side_effect = FLContextManager(engine, identity_name="site", job_id="one").new_context
    site_ctx = engine.new_context()
    executor = CollabExecutor(client_obj_id="trainer")
    executor.process_config(app, site_ctx)
    return app, engine, site_ctx


@pytest.mark.parametrize(
    "tag,value,step,error",
    [
        (" ", 1, 0, ValueError),
        (3, 1, 0, TypeError),
        ("loss", {"value": 1}, 0, TypeError),
        ("loss", np.array([1.0]), 0, TypeError),
        ("loss", np.bool_(True), 0, TypeError),
        ("loss", 1, False, TypeError),
        ("loss", 1, None, TypeError),
        ("loss", 1, -1, ValueError),
        ("loss", 1, 1.5, TypeError),
    ],
)
def test_log_scalar_rejects_invalid_record(metric_site, tag, value, step, error):
    app, engine, _ = metric_site
    with app.new_context("site", "site"), pytest.raises(error):
        collab.log_scalar(tag, value, step=step)
    engine.fire_event.assert_not_called()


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
        collab.log_scalar("loss", np.float32(0.5), step=np.int64(0))
    event, ctx = engine.fire_event.call_args.args
    assert event == COLLAB_SCALAR_EVENT
    assert ctx.get_identity_name() == "site"
    assert site_ctx.get_prop(FLContextKey.EVENT_DATA) is previous
    assert from_shareable(ctx.get_prop(FLContextKey.EVENT_DATA)).data == {
        TrackConst.TRACK_KEY: "loss",
        TrackConst.TRACK_VALUE: 0.5,
        TrackConst.GLOBAL_STEP_KEY: 0,
        TrackConst.KWARGS_KEY: {TrackConst.GLOBAL_STEP_KEY: 0},
    }


@pytest.mark.skipif(not HAS_TENSORBOARD, reason="TensorBoard not installed")
def test_concurrent_metrics_keep_their_own_tag_value_and_step(metric_site, tmp_path):
    app, engine, site_ctx = metric_site
    engine.get_workspace.return_value.get_run_dir.return_value = str(tmp_path)
    receiver = TBAnalyticsReceiver(events=[COLLAB_SCALAR_EVENT])
    receiver.handle_event(EventType.START_RUN, site_ctx)
    ready = Barrier(2)

    def collect(event, ctx):
        ready.wait(timeout=5)
        receiver.handle_event(event, ctx)

    def emit(step):
        with app.new_context("server", "site"):
            collab.log_scalar(f"loss/{step}", 10 + step, step=step)

    engine.fire_event.side_effect = collect
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(emit, [0, 1]))
    finally:
        receiver.handle_event(EventType.END_RUN, site_ctx)
    reader = EventAccumulator(str(tmp_path / "tb_events" / "site")).Reload()
    assert sorted(reader.Tags()["scalars"]) == ["loss/0", "loss/1"]
    for step in (0, 1):
        assert [(s.step, s.value) for s in reader.Scalars(f"loss/{step}")] == [(step, 10 + step)]


class _BrokenReceiver(AnalyticsReceiver):
    def initialize(self, fl_ctx):
        pass

    def save(self, fl_ctx, shareable, record_origin):
        raise OSError("storage unavailable")

    def finalize(self, fl_ctx):
        pass


def test_receiver_save_error_is_logged_and_training_can_continue(metric_site, caplog):
    app, engine, site_ctx = metric_site
    receiver = _BrokenReceiver(events=[COLLAB_SCALAR_EVENT])
    receiver.handle_event(EventType.START_RUN, site_ctx)
    engine.fire_event.side_effect = receiver.handle_event
    with app.new_context("site", "site"):
        assert collab.log_scalar("loss", 2, step=3) is None
    assert "Receiver save method failed with storage unavailable" in caplog.text
