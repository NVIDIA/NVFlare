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

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.process_test_utils import run_owned_process

_ROOT = Path(__file__).resolve().parents[3]
_JOB = _ROOT / "tests" / "integration_test" / "data" / "jobs" / "hello-numpy-sag"
_CLIENT_EXECUTOR = """\
import time
from pathlib import Path

from nvflare.apis.fl_constant import ReturnCode
from nvflare.apis.shareable import make_reply
from nvflare.app_common.np.np_trainer import NPTrainer


class FatalClientTrainer(NPTrainer):
    def execute(self, task_name, shareable, fl_ctx, abort_signal):
        failure = Path(fl_ctx.get_workspace().get_root_dir()).parent / "site-1-failed"
        if fl_ctx.get_identity_name() == "site-1":
            self.system_panic("simulated client task failure", fl_ctx)
            failure.touch()
            return make_reply(ReturnCode.TASK_ABORTED)
        deadline = time.monotonic() + 30
        while not failure.exists():
            if abort_signal.triggered:
                return make_reply(ReturnCode.TASK_ABORTED)
            if time.monotonic() >= deadline:
                raise TimeoutError("site-1 did not reach the injected failure")
            time.sleep(0.05)
        return super().execute(task_name, shareable, fl_ctx, abort_signal)
"""


@pytest.mark.parametrize(
    "job_minimum, broadcast_minimum, expected_error",
    [
        pytest.param(2, 2, "deployment policy violation", id="deployment-minimum"),
        pytest.param(1, 2, "response minimum unreachable for train", id="broadcast-minimum"),
        pytest.param(1, 1, None, id="healthy-site-completes"),
    ],
)
def test_simulator_handles_fatal_client_without_task_timeout(tmp_path, job_minimum, broadcast_minimum, expected_error):
    job_dir = tmp_path / "job"
    shutil.copytree(_JOB, job_dir)
    meta_path = job_dir / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["min_clients"] = job_minimum
    meta_path.write_text(json.dumps(meta))

    app_dir = job_dir / "app"
    custom_dir = app_dir / "custom"
    custom_dir.mkdir()
    (custom_dir / "fatal_client_trainer.py").write_text(_CLIENT_EXECUTOR)

    client_path = app_dir / "config" / "config_fed_client.json"
    client = json.loads(client_path.read_text())
    client["executors"][0]["executor"]["path"] = "fatal_client_trainer.FatalClientTrainer"
    client_path.write_text(json.dumps(client))

    server_path = app_dir / "config" / "config_fed_server.json"
    server = json.loads(server_path.read_text())
    server["workflows"][0]["args"].update(
        min_clients=broadcast_minimum, num_rounds=2, train_timeout=0, wait_time_after_min_received=1
    )
    server_path.write_text(json.dumps(server))

    workspace = tmp_path / "workspace"
    result = run_owned_process(
        [sys.executable, "-m", "nvflare.cli", "simulator", str(job_dir), "-w", str(workspace), "-n", "2", "-t", "2"],
        env={**os.environ, "PYTHONPATH": str(_ROOT), "FL_LOG_LEVEL": "full"},
        cwd=_ROOT,
        timeout=75,
    )
    output = result.stdout + result.stderr
    assert "Client site-1 reported a worker execution or shutdown failure" in output, output
    assert "Client site-1 is deemed disconnected" in output, output
    assert result.returncode == (2 if expected_error else 0), output
    if expected_error:
        assert expected_error in output, output
    else:
        models = list((workspace / "server").rglob("server.npy"))
        assert len(models) == 1
        np.testing.assert_array_equal(np.load(models[0]), np.arange(1, 10).reshape(3, 3) + 2)
