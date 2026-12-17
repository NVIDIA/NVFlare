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

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import psutil
import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, ReturnCode
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.fl_model import FLModel
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.utils.fl_model_utils import FLModelUtils
from nvflare.client.task_api import read_trainer_result
from nvflare.job_config.task_execution import prepare_task_execution
from nvflare.private.fed.client.task_worker_executor import TaskWorkerExecutor
from nvflare.private.fed.task_worker.artifacts import FileTaskArtifactStore
from nvflare.private.fed.task_worker.protocol import read_bootstrap
from tests.integration_test.src.utils import find_site_processes, stop_site_processes
from tests.task_execution_test_utils import _config
from tests.task_execution_test_utils import native_task as _native_task
from tests.timing_utils import wait_for

native_task = _native_task
CLIENT = Path(__file__).resolve().parents[1] / "data" / "task_ddp" / "client.py"
pytestmark = pytest.mark.timeout(140)


def _make_assignment(index):
    model = FLModel(params={"weight": np.array([[1.0 if index == 1 else 4.0]], dtype=np.float32)})
    data = FLModelUtils.to_shareable(model)
    data.set_header(AppConstants.CURRENT_ROUND, index)
    return data


def _rank_is_alive(pid):
    try:
        return psutil.Process(pid).status() not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD)
    except psutil.NoSuchProcess:
        return False


def _trainer_command(script, *args):
    pytest.importorskip("torch")
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        str(script),
        "--device",
        "cpu",
        *args,
    ]


def _task_adapter(native_task, *args):
    root, custom, context, policy = native_task
    nested = custom / "nested"
    nested.mkdir()
    (nested / "client.py").write_bytes(CLIENT.read_bytes())
    (nested / "ddp_test_sibling.py").write_text('VALUE = "colocated"\n')
    config = _config(
        execution_mode="external_process",
        task_script_path=None,
        command=_trainer_command("custom/nested/client.py", "--check-sibling-import", *args),
        launch_once=False,
        launch_timeout=45,
        stop_grace_period=1.0,
        params_exchange_format="pytorch",
        server_expected_format="numpy",
    )
    plan = prepare_task_execution(config).executors[0]
    adapter = TaskWorkerExecutor(plan.executor, plan.components, replace(policy, worker_timeout=60))
    adapter.handle_event(EventType.START_RUN, context)
    return root, context, adapter


def test_two_assignments_restore_optimizer_and_scheduler_with_fresh_ranks(native_task):
    root, context, adapter = _task_adapter(native_task, "--exit-on-completion")
    results = []
    try:
        for index in (1, 2):
            context.set_prop(FLContextKey.TASK_ID, f"task-{index}")
            context.set_prop(FLContextKey.TASK_ATTEMPT_ID, f"attempt-{index}")
            result = adapter.execute("train", _make_assignment(index), context, Signal())
            assert result.get_return_code() == ReturnCode.OK
            assert result.get_header(AppConstants.CURRENT_ROUND) == index
            model = FLModelUtils.from_shareable(result)
            assert all(not _rank_is_alive(pid) for _, pid, _ in model.metrics["ranks"])
            results.append(model)
        assert len(list(root.rglob("completion.json"))) == 2
        assert context.get_engine().fire_event.call_count == 2
        first, second = results
        assert len(first.metrics["ranks"]) == len(second.metrics["ranks"]) == 2
        assert {item[0] for item in first.metrics["ranks"]}.isdisjoint(item[0] for item in second.metrics["ranks"])
        assert first.metrics["before"] == 1.0 and second.metrics["before"] == 4.0
        assert first.metrics["lr"] == 0.1 and second.metrics["lr"] == 0.05
        np.testing.assert_allclose(first.params["weight"], [[0.5]])
        np.testing.assert_allclose(second.params["weight"], [[2.775]])
    finally:
        adapter.handle_event(EventType.END_RUN, context)


@pytest.mark.parametrize("fault", ["cancel", "rank_failure"])
def test_task_group_settles_without_publishing_early_rank_zero_result(native_task, fault):
    marker = native_task[0] / "rank-zero-sent"
    args = ["--hold", str(marker)]
    if fault == "rank_failure":
        args.append("--fail")
    root, context, adapter = _task_adapter(native_task, *args)
    abort = Signal()
    owned = set()

    def result_staged():
        # Capture the nested process group while it is still discoverable by
        # its script path. The local launcher owns only the worker's group.
        owned.update(find_site_processes(str(root)))
        return marker.exists()

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(adapter.execute, "train", _make_assignment(1), context, abort)
            try:
                wait_for(result_staged, timeout=45)
                if fault == "cancel":
                    abort.trigger("cancel rank group after rank zero sends")
                    assert pending.result(timeout=15).get_return_code() == ReturnCode.TASK_ABORTED
                else:
                    with pytest.raises(RuntimeError, match="external task trainer group failed"):
                        pending.result(timeout=20)
            finally:
                if not pending.done():
                    abort.trigger("test teardown")
        assert len(list(root.rglob("trainer_result.json"))) == 1
        assert not list(root.rglob("completion.json"))
        assert not list(root.rglob("*.checkpoint"))
        # The staged result contains both rank PIDs even though it was never published.
        path = next(root.rglob("trainer_result.json"))
        store = FileTaskArtifactStore(str(path.parent.parent))
        identity = read_bootstrap(str(path.parent / "bootstrap.json")).identity
        staged = store._read_payload(identity, read_trainer_result(store, identity))
        ranks = FLModelUtils.from_shareable(staged).metrics["ranks"]
        assert len(ranks) == 2
        assert all(not _rank_is_alive(pid) for _, pid, _ in ranks)
    finally:
        try:
            adapter.handle_event(EventType.END_RUN, context)
        finally:
            stop_site_processes(None, str(root), known_processes=owned)
