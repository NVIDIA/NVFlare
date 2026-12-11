# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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

import pickle
from contextlib import nullcontext
from threading import Lock
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from nvflare.apis.fl_constant import ReservedKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.signal import Signal
from nvflare.apis.workspace import Workspace
from nvflare.app_opt.xgboost.histogram_based_v2.adaptors.adaptor import AppAdaptor
from nvflare.app_opt.xgboost.histogram_based_v2.adaptors.grpc_client_adaptor import GrpcClientAdaptor
from nvflare.app_opt.xgboost.histogram_based_v2.csv_data_loader import CSVDataLoader
from nvflare.app_opt.xgboost.histogram_based_v2.defs import Constant
from nvflare.app_opt.xgboost.histogram_based_v2.runners.xgb_client_runner import XGBClientRunner
from nvflare.app_opt.xgboost.histogram_based_v2.runners.xgb_runner import AppRunner


@patch.multiple(AppAdaptor, __abstractmethods__=set())
class TestAppAdaptor:
    def test_set_abort_signal(self):
        app_adaptor = AppAdaptor("_test", True)
        abort_signal = Signal()
        app_adaptor.set_abort_signal(abort_signal)
        abort_signal.trigger("cool")
        assert app_adaptor.abort_signal.triggered

    @patch.multiple(AppRunner, __abstractmethods__=set())
    def test_set_runner(self):
        runner = AppRunner()
        app_adaptor = AppAdaptor("_test", True)

        app_adaptor.set_runner(runner)

        assert app_adaptor.app_runner == runner

    def test_initialized_client_runner_process_target_excludes_client_engine(self, tmp_path):
        (tmp_path / "startup").mkdir()
        (tmp_path / "local").mkdir()
        workspace = Workspace(str(tmp_path), site_name="site-1")
        engine = SimpleNamespace(
            lock=Lock(),
            get_workspace=lambda: workspace,
            get_component=lambda _: CSVDataLoader(str(tmp_path)),
        )
        fl_ctx = FLContext()
        fl_ctx.set_prop(ReservedKey.ENGINE, engine)
        fl_ctx.set_prop(ReservedKey.RUN_NUM, "test-job")
        runner = XGBClientRunner("data", "model.json")
        runner.initialize(fl_ctx)
        adaptor = AppAdaptor("xgb", in_process=False)
        adaptor.set_runner(runner)

        process = Mock()
        with patch("nvflare.app_opt.xgboost.histogram_based_v2.adaptors.adaptor.multiprocessing.Process", process):
            adaptor.start_runner({}, fl_ctx)

        process.assert_called_once()
        pickle.dumps((process.call_args.kwargs["target"], process.call_args.kwargs["args"]))


def test_metrics_writer_failure_stops_the_running_process():
    adaptor = GrpcClientAdaptor(in_process=False)
    adaptor.engine = SimpleNamespace(new_context=lambda: nullcontext(FLContext()))
    process = Mock()
    adaptor.process = process
    adaptor.internal_xgb_server = Mock()
    connection = MagicMock()
    connection.recv.side_effect = [{"tag": "train_metrics"}, EOFError]
    writer = Mock()
    writer.write.side_effect = OSError("metric backend unavailable")

    adaptor._forward_metrics(connection, writer)

    with patch.object(adaptor, "is_runner_stopped", return_value=(False, 0)):
        assert adaptor._is_stopped() == (True, Constant.EXIT_CODE_CANT_START)
    process.kill.assert_called_once_with()
    adaptor.internal_xgb_server.shutdown.assert_called_once_with()
