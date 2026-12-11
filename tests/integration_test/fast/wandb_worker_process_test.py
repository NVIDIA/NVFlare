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
from types import SimpleNamespace

import pytest

from nvflare.apis.fl_constant import ProcessType, ReservedKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.workspace import Workspace
from tests.timing_utils import PROCESS_STARTUP_TIMEOUT, stop_processes

pytest.importorskip("wandb")

from nvflare.app_opt.tracking.wandb import wandb_receiver


@pytest.mark.parametrize("start_method", ["spawn", "forkserver"])
def test_site_workers_write_offline_runs(start_method, tmp_path, monkeypatch):
    if start_method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"{start_method} multiprocessing context is unavailable")
    ctx = multiprocessing.get_context(start_method)
    monkeypatch.setattr(wandb_receiver, "Process", ctx.Process)
    monkeypatch.setattr(wandb_receiver, "Queue", ctx.Queue)
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("WANDB_CONFIG_DIR", str(tmp_path / "sdk-config"))
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()

    sites = ["site-1", "site-2"]
    fl_ctx = FLContext()
    fl_ctx.set_prop(ReservedKey.RUN_NUM, "test-job")
    fl_ctx.set_prop(ReservedKey.IDENTITY_NAME, "server")
    fl_ctx.set_prop(ReservedKey.PROCESS_TYPE, ProcessType.SERVER_JOB)
    fl_ctx.set_prop(
        ReservedKey.ENGINE,
        SimpleNamespace(
            get_workspace=lambda: Workspace(str(tmp_path)),
            get_clients=lambda: [SimpleNamespace(name=site) for site in sites],
        ),
    )
    receiver = wandb_receiver.WandBReceiver(
        {
            "name": "test-run",
            "project": "test",
            "job_type": "train",
            "dir": str(tmp_path),
            "settings": {"console": "off", "disable_git": True},
        },
        mode="offline",
        process_timeout=PROCESS_STARTUP_TIMEOUT,
    )

    try:
        receiver.initialize(fl_ctx)
        assert set(receiver.processes) == set(sites)
        for index, site in enumerate(sites, start=1):
            queue = receiver.get_task_queue(site)
            queue.put(wandb_receiver.WandBTask(site, "log", {"loss": index / 10}, 0))
            queue.put(wandb_receiver.WandBTask(site, "log", {"loss": index / 20}, 1))
        receiver.finalize(fl_ctx)
        assert [process.exitcode for process in receiver.processes.values()] == [0, 0]

        run_files = list(tmp_path.rglob("*.wandb"))
        assert len(run_files) == len(sites)
        assert all(run_file.stat().st_size > 0 for run_file in run_files)
    finally:
        try:
            stop_processes(*receiver.processes.values(), timeout=2.0)
        finally:
            for queue in receiver.queues.values():
                queue.cancel_join_thread()
                queue.close()
