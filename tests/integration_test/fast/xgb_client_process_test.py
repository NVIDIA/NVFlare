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

import multiprocessing
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nvflare.apis.analytix import AnalyticsDataType
from nvflare.apis.fl_constant import ReservedKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.workspace import Workspace
from nvflare.app_opt.tracking.tb.tb_writer import TBWriter
from tests.timing_utils import PROCESS_STARTUP_TIMEOUT, stop_processes, wait_for

xgboost = pytest.importorskip("xgboost")

from nvflare.app_opt.xgboost.histogram_based_v2.adaptors import adaptor, grpc_client_adaptor
from tests.xgb_client_process_test_utils import LocalDataLoader, LocalTrainingRunner


@pytest.mark.parametrize("start_method", ["spawn", "forkserver"])
@pytest.mark.parametrize("track_metrics", [False, True])
def test_client_runner_trains_in_a_separate_process(start_method, track_metrics, tmp_path, monkeypatch):
    if start_method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"{start_method} multiprocessing context is unavailable")
    ctx = multiprocessing.get_context(start_method)
    monkeypatch.setattr(adaptor, "multiprocessing", ctx)
    monkeypatch.setattr(grpc_client_adaptor, "multiprocessing", ctx)
    job_id = "test-job"
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    (tmp_path / "local" / "log_config.json").write_text('{"version": 1}')
    workspace = Workspace(str(tmp_path), site_name="site-1")
    (tmp_path / job_id).mkdir()

    writer = TBWriter()
    writer.sender = Mock()
    writer.sender.engine = SimpleNamespace(lock=Lock())
    components = {"data": LocalDataLoader(), "metrics": writer}
    engine = SimpleNamespace(lock=Lock(), get_workspace=lambda: workspace, get_component=components.__getitem__)
    fl_ctx = FLContext()
    fl_ctx.set_prop(ReservedKey.RUN_NUM, job_id)
    fl_ctx.set_prop(ReservedKey.ENGINE, engine)
    runner = LocalTrainingRunner("data", "out.json", metrics_writer_id="metrics" if track_metrics else None)
    runner.initialize(fl_ctx)

    client = grpc_client_adaptor.GrpcClientAdaptor(in_process=False)
    client.set_runner(runner)
    client._client_name = workspace.site_name
    client._run_dir = workspace.get_run_dir(job_id)
    client.rank = 0
    client.world_size = 1
    client.num_rounds = 2
    client.xgb_params = {"objective": "binary:logistic", "tree_method": "hist", "nthread": 1}
    client.xgb_options = {}
    client.secure_training = False
    try:
        client._start_client("unused", fl_ctx)
        wait_for(lambda: client._is_stopped()[0], timeout=PROCESS_STARTUP_TIMEOUT)
        assert client._is_stopped() == (True, 0)
        assert xgboost.Booster(model_file=str(tmp_path / job_id / "out.json")).num_boosted_rounds() == 2
        records = [entry.kwargs for entry in writer.sender.add.call_args_list]
        if track_metrics:
            assert [(r["tag"], r["global_step"]) for r in records] == [
                ("eval_metrics", 0),
                ("train_metrics", 0),
                ("eval_metrics", 1),
                ("train_metrics", 1),
            ]
            assert all(r["data_type"] == AnalyticsDataType.SCALARS and "logloss" in r["value"] for r in records)
        else:
            assert not records
    finally:
        stop_processes(client.process, timeout=2.0)
        if client._metrics_thread is not None:
            client._metrics_thread.join(timeout=2.0)
            assert not client._metrics_thread.is_alive()
