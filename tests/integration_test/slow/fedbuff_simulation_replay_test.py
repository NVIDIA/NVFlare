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

"""Exercise the shipped FedBuff replay through the real simulator."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.process_test_utils import run_owned_process

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "examples/advanced/collab/fedbuff/numpy_async_reproducible"
JOB = "collab_numpy_async_reproducible"


def _read_trace(path):
    assert path.is_file(), f"Missing simulation trace: {path.name}"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _run_replay(tmp_path, workers):
    workspace = tmp_path / f"workers-{workers}"
    env = os.environ.copy()
    # Keep the repository importable, but require simulator workers to load the bundled example.
    env["PYTHONPATH"] = str(ROOT)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["FL_LOG_LEVEL"] = "concise"
    env.pop("NVFLARE_HOME", None)
    env.pop("NVFLARE_SIMULATOR_WORKSPACE_ROOT", None)
    # Launch from a folder with its own job.py and model.py, which must not shadow the example's components.
    launch_dir = tmp_path / f"launch-{workers}"
    launch_dir.mkdir()
    for name in ("job.py", "model.py"):
        (launch_dir / name).write_text("raise ImportError('shadowing module from the launch folder')\n")
    command = [
        sys.executable,
        str(EXAMPLE / "job.py"),
        "--num-clients",
        str(workers),
        "--run-seed",
        "10",
        "--workspace-root",
        str(workspace),
    ]
    try:
        result = run_owned_process(command, cwd=launch_dir, env=env, timeout=180)
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"Replay with {workers} workers timed out:\n{exc.output[-12000:]}\n{exc.stderr[-12000:]}")
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Job status: FINISHED:COMPLETED" in output, output

    run_dir = workspace / JOB / "server" / "simulate_job"
    trace = run_dir / "simulation"
    assignments = _read_trace(trace / "assignments.jsonl")
    accepted = _read_trace(trace / "accepted.jsonl")
    dispatch = _read_trace(trace / "dispatch.jsonl")
    summary = _read_trace(trace / "run.jsonl")

    assert [row["assignment_id"] for row in assignments] == [0, 1, 2, 3]
    assert [row["base_version"] for row in assignments] == [0, 0, 1, 2]
    assert [row["logical_name"] for row in assignments] == ["alice", "bob", "bob", "alice"]
    assert [row["assignment_id"] for row in accepted] == [1, 0, 2, 3]
    assert [row["published_version"] for row in accepted] == [1, 2, 3, 4]
    assert sorted(row["assignment_id"] for row in dispatch) == [0, 1, 2, 3]
    assert len({row["site"] for row in dispatch}) == workers
    assert len(summary) == 1 and summary[0]["logical_trace_verified"] is True
    weights = np.load(run_dir / "final_weights.npy", allow_pickle=False)
    assert weights.shape == (3,)
    assert np.isfinite(weights).all()
    assert np.any(weights != 0), "Replay did not update the initial zero weights"
    return assignments, accepted, weights


def test_fixed_replay_matches_across_physical_worker_pools(tmp_path):
    one = _run_replay(tmp_path, workers=1)
    two = _run_replay(tmp_path, workers=2)
    assert one[:2] == two[:2]
    np.testing.assert_array_equal(one[2], two[2])
