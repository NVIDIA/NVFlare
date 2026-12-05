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

from datetime import datetime
from decimal import Decimal
from unittest.mock import MagicMock

import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.compat.proto import types_pb2

from nvflare.apis.analytix import AnalyticsData, AnalyticsDataType
from nvflare.apis.fl_context import FLContext
from nvflare.apis.utils.analytix_utils import create_analytic_dxo
from nvflare.app_common.metrics_exchange.metrics_sender import MetricsSender
from nvflare.app_opt.tracking.tb.tb_receiver import TBAnalyticsReceiver
from nvflare.app_opt.tracking.tb.tb_writer import TBWriter
from nvflare.client.tracking import SummaryWriter


@pytest.fixture(params=["client", "component"])
def writer_and_sender(request):
    sender = MagicMock(spec=MetricsSender)
    if request.param == "client":
        writer = SummaryWriter(ctx=sender)
    else:
        writer = TBWriter()
        writer.sender = sender
    return writer, sender.add


@pytest.mark.parametrize(
    "method,kwargs,data_type,value",
    [
        ("add_scalar", {"tag": "loss", "scalar_value": 0.5}, AnalyticsDataType.SCALAR, 0.5),
        ("add_scalar", {"tag": "loss", "scalar": 0.5}, AnalyticsDataType.SCALAR, 0.5),
        (
            "add_scalars",
            {"main_tag": "loss", "tag_scalar_dict": {"train": 0.5}},
            AnalyticsDataType.SCALARS,
            {"train": 0.5},
        ),
        ("add_scalars", {"tag": "loss", "scalars": {"train": 0.5}}, AnalyticsDataType.SCALARS, {"train": 0.5}),
        ("add_scalars", {"main_tag": "loss", "scalars": {"train": 0.5}}, AnalyticsDataType.SCALARS, {"train": 0.5}),
    ],
)
def test_tensorboard_and_legacy_keywords(writer_and_sender, method, kwargs, data_type, value):
    writer, send = writer_and_sender
    getattr(writer, method)(**kwargs, global_step=0)

    data = AnalyticsData.from_dxo(create_analytic_dxo(**send.call_args.kwargs))
    assert data.tag == "loss"
    assert data.value == value
    assert data.data_type == data_type
    assert data.step == 0


@pytest.mark.parametrize(
    "method,value,options",
    [
        ("add_scalar", 0.5, {}),
        ("add_scalar", 0.5, {"new_style": False}),
        ("add_scalar", 0.5, {"double_precision": False}),
        ("add_scalar", 0.5, {"walltime": None}),
        ("add_scalar", 0.5, {"walltime": None, "new_style": False, "double_precision": False}),
        ("add_scalars", {"train": 0.5}, {}),
        ("add_scalars", {"train": 0.5}, {"walltime": None}),
    ],
)
def test_scalar_metadata_preserves_explicit_defaults(writer_and_sender, method, value, options):
    writer, send = writer_and_sender
    getattr(writer, method)("loss", value, global_step=0, **options)

    data = AnalyticsData.from_dxo(create_analytic_dxo(**send.call_args.kwargs))
    option_names = {"walltime", "new_style", "double_precision"}
    assert {key: value for key, value in data.kwargs.items() if key in option_names} == options
    assert data.step == 0


@pytest.mark.parametrize(
    "method,args,kwargs",
    [
        ("add_scalar", (), {"tag": "loss"}),
        ("add_scalars", (), {"main_tag": "loss"}),
        ("add_scalars", (), {"tag_scalar_dict": {"train": 0.5}}),
        ("add_scalar", ("loss", 0.5), {"scalar": 0.6}),
        ("add_scalar", ("loss", None), {"scalar": 0.6}),
        ("add_scalars", ("loss", {"train": 0.5}), {"tag": "other"}),
        ("add_scalars", ("loss", {"train": 0.5}), {"scalars": {"val": 0.6}}),
    ],
)
def test_missing_or_duplicate_arguments_fail_before_sending(writer_and_sender, method, args, kwargs):
    writer, send = writer_and_sender
    with pytest.raises(TypeError):
        getattr(writer, method)(*args, **kwargs)
    send.assert_not_called()


@pytest.mark.parametrize("method,value", [("add_scalar", 0.5), ("add_scalars", {"train": 0.5})])
@pytest.mark.parametrize("walltime", ["123.0", datetime(2026, 1, 1), np.array(123.0), True, np.bool_(True)])
def test_invalid_walltime_fails_before_sending(writer_and_sender, method, value, walltime):
    writer, send = writer_and_sender
    with pytest.raises(TypeError, match="walltime"):
        getattr(writer, method)("loss", value, walltime=walltime)
    send.assert_not_called()


@pytest.mark.parametrize("option", ["new_style", "double_precision"])
@pytest.mark.parametrize("value", ["False", 0, 1, None, np.array(True)])
def test_invalid_scalar_flags_fail_before_sending(writer_and_sender, option, value):
    writer, send = writer_and_sender
    with pytest.raises(TypeError, match=option):
        writer.add_scalar("loss", 0.5, **{option: value})
    send.assert_not_called()


@pytest.mark.parametrize("method,value", [("add_scalar", 0.5), ("add_scalars", {"train": 0.5})])
@pytest.mark.parametrize(
    "walltime",
    [None, 0, 0.0, 123, 123.5, np.float32(123.25), np.int64(123), pytest.param(Decimal("123.25"), id="decimal")],
)
def test_valid_walltime_is_preserved(writer_and_sender, method, value, walltime):
    writer, send = writer_and_sender
    getattr(writer, method)("loss", value, walltime=walltime)

    send.assert_called_once()
    data = AnalyticsData.from_dxo(create_analytic_dxo(**send.call_args.kwargs))
    assert data.kwargs.get("walltime") == walltime
    if walltime is not None:
        assert type(data.kwargs["walltime"]) is float


@pytest.mark.parametrize("method,value", [("add_scalar", 0.5), ("add_scalars", {"train": 0.5})])
@pytest.mark.parametrize("walltime", [np.float32(123.25), np.int64(123), pytest.param(Decimal("123.25"), id="decimal")])
def test_numeric_walltime_reaches_event_file(writer_and_sender, tmp_path, method, value, walltime):
    writer, send = writer_and_sender
    getattr(writer, method)("loss", value, global_step=0, walltime=walltime)

    accumulator = _receive_and_read(send, tmp_path)
    if method == "add_scalars":
        accumulator = EventAccumulator(str(tmp_path / "tb_events" / "site-1" / "loss_train")).Reload()
    event = accumulator.Scalars("loss")[0]
    assert (event.step, event.wall_time, event.value) == (0, float(walltime), 0.5)


@pytest.mark.parametrize("positional", [False, True])
@pytest.mark.parametrize("new_style,double_precision", [(False, False), (False, True), (True, False), (True, True)])
def test_scalar_options_reach_event_file(writer_and_sender, tmp_path, positional, new_style, double_precision):
    writer, send = writer_and_sender
    value = 1.23456789012345
    if positional:
        writer.add_scalar("loss", value, 0, 0.0, new_style, double_precision)
    else:
        writer.add_scalar(
            tag="loss",
            scalar_value=value,
            global_step=0,
            walltime=0.0,
            new_style=new_style,
            double_precision=double_precision,
        )

    accumulator = _receive_and_read(send, tmp_path)
    if new_style:
        event = accumulator.Tensors("loss")[0]
        tensor = event.tensor_proto
        assert tensor.dtype == (types_pb2.DT_DOUBLE if double_precision else types_pb2.DT_FLOAT)
        actual = tensor.double_val[0] if double_precision else tensor.float_val[0]
        assert actual == pytest.approx(value, rel=1e-14 if double_precision else 1e-6)
    else:
        event = accumulator.Scalars("loss")[0]
        assert event.value == pytest.approx(value)
    assert event.step == 0
    assert event.wall_time == 0.0


@pytest.mark.parametrize("positional", [False, True])
def test_scalars_walltime_reaches_each_event_file(writer_and_sender, tmp_path, positional):
    writer, send = writer_and_sender
    if positional:
        writer.add_scalars("loss", {"train": 0.5, "val": 0.25}, 0, 0.0)
    else:
        writer.add_scalars(main_tag="loss", tag_scalar_dict={"train": 0.5, "val": 0.25}, global_step=0, walltime=0.0)

    _receive_and_read(send, tmp_path)
    for tag, expected in [("train", 0.5), ("val", 0.25)]:
        accumulator = EventAccumulator(str(tmp_path / "tb_events" / "site-1" / f"loss_{tag}")).Reload()
        event = accumulator.Scalars("loss")[0]
        assert (event.step, event.wall_time, event.value) == (0, 0.0, expected)


def test_flush_is_callable(writer_and_sender):
    writer, send = writer_and_sender
    writer.flush()
    send.assert_not_called()


def _receive_and_read(send, run_dir):
    fl_ctx = FLContext()
    fl_ctx.get_engine = MagicMock()
    fl_ctx.get_engine().get_workspace().get_run_dir.return_value = str(run_dir)
    receiver = TBAnalyticsReceiver()
    receiver.initialize(fl_ctx)
    try:
        receiver.save(fl_ctx, create_analytic_dxo(**send.call_args.kwargs).to_shareable(), "site-1")
    finally:
        receiver.finalize(fl_ctx)
    return EventAccumulator(str(run_dir / "tb_events" / "site-1")).Reload()
