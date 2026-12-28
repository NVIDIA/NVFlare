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

import os
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from nvflare.apis.analytix import ANALYTIC_EVENT_TYPE, AnalyticsDataType, LogWriterName
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import EventScope, FLContextKey, ProcessType, ReservedKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.utils.analytix_utils import create_analytic_dxo
from nvflare.app_opt.tracking.tb import tb_event_writer
from nvflare.app_opt.tracking.tb.tb_receiver import TBAnalyticsReceiver
from nvflare.app_opt.tracking.tb.tb_writer import TBWriter


def _make_fl_ctx(run_dir: Path) -> FLContext:
    workspace = Mock()
    workspace.get_run_dir.return_value = str(run_dir)

    engine = Mock()
    engine.get_workspace.return_value = workspace

    fl_ctx = FLContext()
    fl_ctx.get_engine = Mock(return_value=engine)
    fl_ctx.get_job_id = Mock(return_value="job-1")
    return fl_ctx


def _read_accumulator(log_dir: Path) -> EventAccumulator:
    accumulator = EventAccumulator(str(log_dir))
    accumulator.Reload()
    return accumulator


class TestTBAnalyticsReceiver:
    def test_event_overtaken_by_end_run_cannot_open_a_writer(self, tmp_path):
        receiver = TBAnalyticsReceiver()
        fl_ctx = _make_fl_ctx(tmp_path / "run")
        receiver.handle_event(EventType.START_RUN, fl_ctx)
        metric = create_analytic_dxo(tag="loss", value=0.75, data_type=AnalyticsDataType.SCALAR, global_step=1)
        shareable = metric.to_shareable()
        fl_ctx.set_prop(FLContextKey.EVENT_DATA, shareable, private=True, sticky=False)

        # Finish shutdown between admission and the save lock, without relying on a timer.
        def resolve_origin(context, data):
            receiver.handle_event(EventType.END_RUN, fl_ctx)
            return "site-1"

        receiver._get_record_origin = Mock(side_effect=resolve_origin)
        try:
            receiver.handle_event(ANALYTIC_EVENT_TYPE, fl_ctx)
            receiver._get_record_origin.assert_called_once_with(fl_ctx, shareable)
            assert receiver._end
            assert not receiver.writers_table
        finally:
            receiver.finalize(fl_ctx)

    def test_forwarded_text_and_scalar_share_the_standard_event(self, tmp_path, caplog):
        receiver = TBAnalyticsReceiver()
        caplog.set_level("DEBUG", logger=receiver.logger.name)
        ctx = _make_fl_ctx(tmp_path / "run")
        ctx.get_identity_name = Mock(return_value="server")
        ctx.set_prop(FLContextKey.EVENT_SCOPE, EventScope.FEDERATION, private=True, sticky=False)
        receiver.handle_event(EventType.START_RUN, ctx)
        try:
            for tag, value, kind in (
                ("notes/run.txt", "private training note", AnalyticsDataType.TEXT),
                ("loss", 1.0, AnalyticsDataType.SCALAR),
            ):
                data = create_analytic_dxo(tag, value, kind, global_step=2).to_shareable()
                data.set_peer_props({ReservedKey.IDENTITY_NAME: "site-1"})
                ctx.set_prop(FLContextKey.EVENT_DATA, data, private=True, sticky=False)
                receiver.handle_event(f"fed.{ANALYTIC_EVENT_TYPE}", ctx)
        finally:
            receiver.handle_event(EventType.END_RUN, ctx)
        records = _read_accumulator(tmp_path / "run" / "tb_events" / "site-1")
        assert [(e.step, e.value) for e in records.Scalars("loss")] == [(2, 1.0)]
        assert [(e.step, e.tensor_proto.string_val[0]) for e in records.Tensors("notes/run.txt")] == [
            (2, b"private training note")
        ]
        assert "site-1" in caplog.text
        assert "private training note" not in caplog.text

    @pytest.mark.parametrize("project_name", ["server", "site-1"])
    def test_forwarded_metrics_cannot_write_the_coordinator_series(self, tmp_path, project_name):
        receiver = TBAnalyticsReceiver()
        fl_ctx = _make_fl_ctx(tmp_path / "run")
        fl_ctx.get_identity_name = Mock(return_value=project_name)
        fl_ctx.get_process_type = Mock(return_value=ProcessType.SERVER_JOB)
        fl_ctx.get_engine().get_clients.return_value = [SimpleNamespace(name="site-1")]
        receiver.handle_event(EventType.START_RUN, fl_ctx)
        try:
            for step, origin in enumerate((None, "server", "site-1/../server", "site-1", "SERVER", "Server")):
                metric = create_analytic_dxo(
                    tag="loss", value=step, data_type=AnalyticsDataType.SCALAR, global_step=step
                )
                data = metric.to_shareable()
                event = ANALYTIC_EVENT_TYPE
                if origin:
                    event = f"fed.{event}"
                    fl_ctx.set_prop(FLContextKey.EVENT_SCOPE, EventScope.FEDERATION, private=True, sticky=False)
                    data.set_peer_props({ReservedKey.IDENTITY_NAME: origin})
                fl_ctx.set_prop(FLContextKey.EVENT_DATA, data, private=True, sticky=False)
                receiver.handle_event(event, fl_ctx)
        finally:
            receiver.handle_event(EventType.END_RUN, fl_ctx)

        root = tmp_path / "run" / "tb_events"
        for site, expected_step in (("server", 0), ("site-1", 3)):
            events = _read_accumulator(root / site).Scalars("loss")
            assert [event.step for event in events] == [expected_step]

        # Distinct sites can differ from the coordinator only by case.
        # Verify separate event streams even on case-insensitive filesystems.
        aliases = {folder.name: folder for folder in root.glob("*/*") if folder.is_dir()}
        assert set(aliases) == {"SERVER", "Server"}
        assert aliases["SERVER"].parent != aliases["Server"].parent
        for site, expected_step in (("SERVER", 4), ("Server", 5)):
            events = _read_accumulator(aliases[site]).Scalars("loss")
            assert [event.step for event in events] == [expected_step]

    def test_save_scalar_preserves_step_zero(self, tmp_path):
        receiver = TBAnalyticsReceiver()
        fl_ctx = _make_fl_ctx(tmp_path / "run")
        receiver.initialize(fl_ctx)

        shareable = create_analytic_dxo(
            tag="loss",
            value=0.75,
            data_type=AnalyticsDataType.SCALAR,
            global_step=0,
        ).to_shareable()

        receiver.save(fl_ctx, shareable, "site-1")
        receiver.finalize(fl_ctx)

        accumulator = _read_accumulator(tmp_path / "run" / "tb_events" / "site-1")
        assert accumulator.Tags()["scalars"] == ["loss"]
        events = accumulator.Scalars("loss")
        assert [(event.step, event.value) for event in events] == [(0, 0.75)]

    def test_save_text_writes_tensor_summary(self, tmp_path):
        receiver = TBAnalyticsReceiver()
        fl_ctx = _make_fl_ctx(tmp_path / "run")
        receiver.initialize(fl_ctx)

        shareable = create_analytic_dxo(
            tag="debug_msg",
            value="hello world",
            data_type=AnalyticsDataType.TEXT,
            global_step=2,
        ).to_shareable()

        receiver.save(fl_ctx, shareable, "site-1")
        receiver.finalize(fl_ctx)

        accumulator = _read_accumulator(tmp_path / "run" / "tb_events" / "site-1")
        assert accumulator.Tags()["tensors"] == ["debug_msg"]
        event = accumulator.Tensors("debug_msg")[0]
        assert event.step == 2
        assert event.tensor_proto.string_val[0] == b"hello world"

    def test_save_image_writes_image_summary(self, tmp_path):
        receiver = TBAnalyticsReceiver()
        fl_ctx = _make_fl_ctx(tmp_path / "run")
        receiver.initialize(fl_ctx)

        image = np.zeros((2, 2, 3), dtype=np.uint8)
        image[0, 0] = [255, 0, 0]

        shareable = create_analytic_dxo(
            tag="sample_image",
            value=image,
            data_type=AnalyticsDataType.IMAGE,
            global_step=1,
        ).to_shareable()

        receiver.save(fl_ctx, shareable, "site-1")
        receiver.finalize(fl_ctx)

        accumulator = _read_accumulator(tmp_path / "run" / "tb_events" / "site-1")
        assert accumulator.Tags()["images"] == ["sample_image"]
        event = accumulator.Images("sample_image")[0]
        assert event.step == 1
        assert event.width == 2
        assert event.height == 2
        assert event.encoded_image_string

    def test_save_parameters_converts_scalars_and_text(self, tmp_path):
        receiver = TBAnalyticsReceiver()
        fl_ctx = _make_fl_ctx(tmp_path / "run")
        receiver.initialize(fl_ctx)

        shareable = create_analytic_dxo(
            tag="params",
            value={"lr": 0.1, "model": "cnn"},
            data_type=AnalyticsDataType.PARAMETERS,
        ).to_shareable()

        receiver.save(fl_ctx, shareable, "site-1")
        receiver.finalize(fl_ctx)

        accumulator = _read_accumulator(tmp_path / "run" / "tb_events" / "site-1")
        assert accumulator.Scalars("lr")[0].value == pytest.approx(0.1)
        assert accumulator.Tensors("model")[0].tensor_proto.string_val[0] == b"cnn"

    def test_save_metric_alias_writes_scalar_summary(self, tmp_path):
        receiver = TBAnalyticsReceiver()
        fl_ctx = _make_fl_ctx(tmp_path / "run")
        receiver.initialize(fl_ctx)

        shareable = create_analytic_dxo(
            tag="accuracy",
            value=0.92,
            data_type=AnalyticsDataType.METRIC,
            global_step=3,
        ).to_shareable()

        receiver.save(fl_ctx, shareable, "site-1")
        receiver.finalize(fl_ctx)

        accumulator = _read_accumulator(tmp_path / "run" / "tb_events" / "site-1")
        events = accumulator.Scalars("accuracy")
        assert len(events) == 1
        assert events[0].step == 3
        assert events[0].value == pytest.approx(0.92)

    def test_collab_bulk_metrics_continue_individual_series(self, tmp_path):
        receiver = TBAnalyticsReceiver()
        ctx = _make_fl_ctx(tmp_path / "run")
        receiver.initialize(ctx)
        try:
            writer = LogWriterName.COLLAB
            single = create_analytic_dxo("train/loss", 1.0, AnalyticsDataType.METRIC, writer, global_step=0)
            bulk = create_analytic_dxo(
                "metrics", {"train/loss": 0.5, "accuracy": 0.75}, AnalyticsDataType.METRICS, writer, global_step=1
            )
            receiver.save(ctx, single.to_shareable(), "site-1")
            receiver.save(ctx, bulk.to_shareable(), "site-1")
        finally:
            receiver.finalize(ctx)

        events = _read_accumulator(tmp_path / "run" / "tb_events" / "site-1")
        assert [(e.step, e.value) for e in events.Scalars("train/loss")] == [(0, 1.0), (1, 0.5)]
        assert [(e.step, e.value) for e in events.Scalars("accuracy")] == [(1, 0.75)]

    def test_save_scalars_uses_per_series_subdirectories(self, tmp_path):
        receiver = TBAnalyticsReceiver()
        fl_ctx = _make_fl_ctx(tmp_path / "run")
        receiver.initialize(fl_ctx)

        shareable = create_analytic_dxo(
            tag="metrics",
            value={"train": 1.0, "val": 2.0},
            data_type=AnalyticsDataType.SCALARS,
            global_step=7,
        ).to_shareable()

        receiver.save(fl_ctx, shareable, "site-1")
        receiver.finalize(fl_ctx)

        train_accumulator = _read_accumulator(tmp_path / "run" / "tb_events" / "site-1" / "metrics_train")
        val_accumulator = _read_accumulator(tmp_path / "run" / "tb_events" / "site-1" / "metrics_val")

        assert [(event.step, event.value) for event in train_accumulator.Scalars("metrics")] == [(7, 1.0)]
        assert [(event.step, event.value) for event in val_accumulator.Scalars("metrics")] == [(7, 2.0)]

    @pytest.mark.parametrize("writer", [LogWriterName.TORCH_TB, LogWriterName.MLFLOW, LogWriterName.WANDB])
    def test_save_metrics_alias_uses_per_series_subdirectories(self, tmp_path, writer):
        receiver = TBAnalyticsReceiver()
        fl_ctx = _make_fl_ctx(tmp_path / "run")
        receiver.initialize(fl_ctx)

        shareable = create_analytic_dxo(
            tag="eval_metrics",
            value={"precision": 0.8, "recall": 0.7},
            data_type=AnalyticsDataType.METRICS,
            writer=writer,
            global_step=5,
        ).to_shareable()

        receiver.save(fl_ctx, shareable, "site-1")
        receiver.finalize(fl_ctx)

        precision_accumulator = _read_accumulator(tmp_path / "run" / "tb_events" / "site-1" / "eval_metrics_precision")
        recall_accumulator = _read_accumulator(tmp_path / "run" / "tb_events" / "site-1" / "eval_metrics_recall")

        precision_events = precision_accumulator.Scalars("eval_metrics")
        recall_events = recall_accumulator.Scalars("eval_metrics")

        assert len(precision_events) == 1
        assert precision_events[0].step == 5
        assert precision_events[0].value == pytest.approx(0.8)

        assert len(recall_events) == 1
        assert recall_events[0].step == 5
        assert recall_events[0].value == pytest.approx(0.7)

    @pytest.mark.parametrize(
        "data_type",
        [AnalyticsDataType.SCALAR, AnalyticsDataType.SCALARS, AnalyticsDataType.METRIC, AnalyticsDataType.METRICS],
    )
    @pytest.mark.parametrize(
        "walltime", ["123.25", True, np.array(123.25), pytest.param(10**1000, id="overflowing_integer")]
    )
    def test_generic_write_with_invalid_walltime_preserves_metric(self, tmp_path, monkeypatch, data_type, walltime):
        # Isolate the receiver writer's clock without changing the shared time module.
        monkeypatch.setattr(tb_event_writer, "time", SimpleNamespace(time=lambda: 456.0))
        receiver = TBAnalyticsReceiver()
        receiver.log_error = Mock()
        fl_ctx = _make_fl_ctx(tmp_path / "run")
        fl_ctx.get_identity_name = Mock(return_value="site-1")
        receiver.handle_event(EventType.START_RUN, fl_ctx)
        multiple = data_type in (AnalyticsDataType.SCALARS, AnalyticsDataType.METRICS)
        writer = TBWriter()
        writer.sender = Mock()
        try:
            writer.write(
                "loss",
                {"train": 0.75} if multiple else 0.75,
                data_type,
                global_step=0,
                walltime=walltime,
                new_style=True,
                double_precision=True,
            )
            shareable = create_analytic_dxo(**writer.sender.add.call_args.kwargs).to_shareable()
            fl_ctx.set_prop(FLContextKey.EVENT_DATA, shareable, private=True, sticky=False)
            receiver.handle_event(ANALYTIC_EVENT_TYPE, fl_ctx)
        finally:
            receiver.handle_event(EventType.END_RUN, fl_ctx)

        receiver.log_error.assert_not_called()
        log_dir = tmp_path / "run" / "tb_events" / "site-1"
        accumulator = _read_accumulator(log_dir / "loss_train" if multiple else log_dir)
        if multiple:
            event = accumulator.Scalars("loss")[0]
            assert event.value == 0.75
        else:
            event = accumulator.Tensors("loss")[0]
            assert event.tensor_proto.double_val[0] == 0.75
        assert (event.step, event.wall_time) == (0, 456.0)

    @pytest.mark.parametrize(
        "options,tensor_summary",
        [({"new_style": "False"}, False), ({"new_style": True, "double_precision": "yes"}, True)],
    )
    @pytest.mark.parametrize("walltime", [np.float32(123.25), pytest.param(Decimal("123.25"), id="decimal")])
    def test_invalid_scalar_format_keeps_valid_timestamp(self, tmp_path, options, tensor_summary, walltime):
        receiver = TBAnalyticsReceiver()
        fl_ctx = _make_fl_ctx(tmp_path / "run")
        receiver.initialize(fl_ctx)
        try:
            shareable = create_analytic_dxo(
                tag="loss", value=0.75, data_type=AnalyticsDataType.SCALAR, walltime=walltime, **options
            ).to_shareable()
            receiver.save(fl_ctx, shareable, "site-1")
        finally:
            receiver.finalize(fl_ctx)

        accumulator = _read_accumulator(tmp_path / "run" / "tb_events" / "site-1")
        if tensor_summary:
            event = accumulator.Tensors("loss")[0]
            assert event.tensor_proto.float_val[0] == 0.75
        else:
            event = accumulator.Scalars("loss")[0]
            assert event.value == 0.75
        assert event.wall_time == 123.25

    def test_initialize_accepts_relative_tb_folder(self, tmp_path):
        receiver = TBAnalyticsReceiver(tb_folder="tb_events")
        fl_ctx = _make_fl_ctx(tmp_path / "run")

        receiver.initialize(fl_ctx)

        expected = os.path.realpath(str(tmp_path / "run" / "tb_events"))
        assert receiver.root_log_dir == expected
        assert os.path.isdir(expected)

    @pytest.mark.parametrize("tb_folder", ["/tmp/outside_tb_events", "../outside_tb_events"])
    def test_initialize_rejects_escaping_tb_folder(self, tmp_path, tb_folder):
        receiver = TBAnalyticsReceiver(tb_folder=tb_folder)
        fl_ctx = _make_fl_ctx(tmp_path / "run")

        with pytest.raises(ValueError, match="must (be relative|stay inside)"):
            receiver.initialize(fl_ctx)

    @pytest.mark.parametrize("record_origin", ["../outside_peer", "/tmp/outside_peer"])
    def test_save_rejects_escaping_record_origin(self, tmp_path, record_origin):
        receiver = TBAnalyticsReceiver(tb_folder="tb_events")
        fl_ctx = _make_fl_ctx(tmp_path / "run")
        receiver.initialize(fl_ctx)

        shareable = create_analytic_dxo(
            tag="loss", value=0.5, data_type=AnalyticsDataType.SCALAR, global_step=0
        ).to_shareable()

        with pytest.raises(ValueError, match="must (be relative|stay inside)"):
            receiver.save(fl_ctx, shareable, record_origin)
