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

import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

APPLICATIONS = (
    Path(__file__).resolve().parents[3]
    / "examples/tutorials/self-paced-training/part-1_federated_learning_introduction"
    / "chapter-2_develop_federated_learning_applications"
)


def load_module(relative_path):
    spec = importlib.util.spec_from_file_location("course_training_example", APPLICATIONS / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("mode,rounds,epochs,samples", [("quick", 2, 1, 1000), ("train", 10, 3, 0)])
def test_lightning_run_modes_configure_distinct_training_budgets(monkeypatch, mode, rounds, epochs, samples, capsys):
    import sys

    monkeypatch.setitem(sys.modules, "model", Mock())
    job = load_module("02.2_convert_torch_lightning_to_federated_learning/code/job.py")
    recipe = Mock()
    monkeypatch.setattr(job, "FedAvgRecipe", recipe)
    monkeypatch.setattr(job, "SimEnv", Mock())
    monkeypatch.setattr(sys, "argv", ["job.py", "--mode", mode])
    job.main()
    kwargs = recipe.call_args.kwargs
    assert kwargs["num_rounds"] == rounds
    assert f"--local_epochs {epochs}" in kwargs["train_args"]
    assert f"--max_samples {samples}" in kwargs["train_args"]
    assert ("Quick communication check" if mode == "quick" else "Longer training experiment") in capsys.readouterr().out


def test_lightning_training_budget_can_be_overridden(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "model", Mock())
    job = load_module("02.2_convert_torch_lightning_to_federated_learning/code/job.py")
    recipe = Mock()
    monkeypatch.setattr(job, "FedAvgRecipe", recipe)
    monkeypatch.setattr(job, "SimEnv", Mock())
    monkeypatch.setattr(
        sys, "argv", ["job.py", "--mode", "train", "--num_rounds", "3", "--local_epochs", "2", "--max_samples", "200"]
    )
    job.main()
    assert recipe.call_args.kwargs["num_rounds"] == 3
    assert recipe.call_args.kwargs["train_args"] == "--num_clients 2 --local_epochs 2 --max_samples 200"


@pytest.mark.parametrize("argument,value", [("--num_rounds", "0"), ("--local_epochs", "0"), ("--max_samples", "-1")])
def test_lightning_invalid_training_budget_fails_before_launch(monkeypatch, argument, value):
    import sys

    monkeypatch.setitem(sys.modules, "model", Mock())
    job = load_module("02.2_convert_torch_lightning_to_federated_learning/code/job.py")
    recipe = Mock()
    monkeypatch.setattr(job, "FedAvgRecipe", recipe)
    monkeypatch.setattr(sys, "argv", ["job.py", argument, value])
    with pytest.raises(SystemExit) as error:
        job.main()
    assert error.value.code == 2
    recipe.assert_not_called()


@pytest.mark.parametrize("limit,train_size,validation_size", [(20, 16, 4), (0, 20, 5)])
def test_lightning_sample_limit_reaches_data_split(monkeypatch, limit, train_size, validation_size):
    import sys

    pytest.importorskip("pytorch_lightning")
    monkeypatch.setitem(sys.modules, "model", Mock())
    client = load_module("02.2_convert_torch_lightning_to_federated_learning/code/client.py")
    monkeypatch.setattr(client.torchvision.datasets, "CIFAR10", lambda **kwargs: list(range(100)))
    data = client.CIFAR10DataModule(0, 4, max_samples=limit)
    data.setup("fit")
    assert len(data.cifar_train) == train_size
    assert len(data.cifar_val) == validation_size


def test_final_logistic_regression_comparison_uses_the_saved_weights(monkeypatch, tmp_path):
    import sys

    import numpy as np

    folder = "02.4_convert_machine_learning_to_federated_learning/02.4.1_convert_logistic_regression_to_federated_learning/code"
    baseline = load_module(folder + "/train_centralized.py")
    monkeypatch.setitem(sys.modules, "train_centralized", baseline)
    evaluation = load_module(folder + "/evaluate.py")
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([[0], [0], [1], [1]])
    for site in range(1, 5):
        for split in ("train", "test"):
            np.save(tmp_path / f"site-{site}.{split}.x.npy", x)
            np.save(tmp_path / f"site-{site}.{split}.y.npy", y)
    path = tmp_path / "weights.npy"
    np.save(path, [[0.0], [1.0]])
    rows = evaluation.compare_models(tmp_path, path)
    assert [row["hospital"] for row in rows] == list(evaluation.HOSPITALS)
    assert all(row["samples"] == 4 and row["final_federated_accuracy"] == 1.0 for row in rows)
    assert all(row["centralized_accuracy"] == 1.0 for row in rows)
    np.save(path, [[0.0], [-1.0]])
    rows = evaluation.compare_models(tmp_path, path)
    assert all(row["final_federated_accuracy"] == 0.0 and row["centralized_accuracy"] == 1.0 for row in rows)


def _setup_logistic_regression_notebook(code_dir):
    import os
    import sys

    path = next(APPLICATIONS.glob("02.4*/02.4.1*/convert_logistic_regression_to_fl.ipynb"))
    cells = {cell["id"]: "".join(cell["source"]) for cell in json.loads(path.read_text())["cells"]}
    namespace = {"os": os, "sys": sys, "Path": Path, "code_dir": code_dir}
    # The setup fragment runs after the notebook enters code_dir, matching the child job's cwd.
    exec(cells["lesson-004"].partition("%cd {code_dir}")[2], namespace)
    return cells, namespace


@pytest.mark.parametrize("workspace", [None, "", "absolute", "relative"])
def test_notebook_uses_effective_workspace_for_results(monkeypatch, tmp_path, workspace, capsys):
    import os
    import warnings

    from nvflare.recipe import SimEnv

    monkeypatch.delenv("NVFL_RESULT_ROOT", raising=False)
    if workspace is None:
        monkeypatch.delenv("NVFLARE_SIMULATOR_WORKSPACE_ROOT", raising=False)
    else:
        value = str(tmp_path / "preserved experiments") if workspace == "absolute" else "relative experiments"
        monkeypatch.setenv("NVFLARE_SIMULATOR_WORKSPACE_ROOT", "" if workspace == "" else value)
    monkeypatch.chdir(tmp_path)
    cells, namespace = _setup_logistic_regression_notebook(tmp_path)
    configured = os.environ.get("NVFLARE_SIMULATOR_WORKSPACE_ROOT") or "/tmp/nvflare/chapter2/lr"
    expected_root = Path(configured).resolve()
    assert namespace["workspace_root"] == expected_root
    expected_run = expected_root / "newton_raphson_fedavg"
    assert namespace["job_workspace"] == expected_run
    # SimEnv uses the same environment precedence as the notebook.
    with warnings.catch_warnings(record=True):
        environment = SimEnv(num_clients=4, workspace_root="/tmp/nvflare/chapter2/lr")
    assert Path(environment.workspace_root).resolve() == expected_root

    exec(cells["run-result-locations"], namespace)
    printed = capsys.readouterr().out
    assert str(expected_run / "server/simulate_job/tb_events") in printed
    for site in range(1, 5):
        assert str(expected_run / f"site-{site}/log.txt") in printed


@pytest.mark.parametrize("result_root", [None, "", "absolute", "relative"])
def test_notebook_comparison_uses_server_result_root(monkeypatch, tmp_path, result_root):
    import os
    import subprocess
    import sys

    monkeypatch.chdir(tmp_path)
    for variable in ("NVFL_LOG_ROOT", "NVFL_AUDIT_ROOT", "NVFL_RESULT_ROOT"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("NVFLARE_SIMULATOR_WORKSPACE_ROOT", "simulation workspace")
    server = tmp_path / "simulation workspace/newton_raphson_fedavg/server"
    (server / "startup").mkdir(parents=True)
    (server / "local").mkdir()
    expected = server / "simulate_job"
    if result_root == "absolute":
        monkeypatch.setenv("NVFL_RESULT_ROOT", str(tmp_path / "saved models"))
        expected = tmp_path / "saved models/server/simulate_job"
    elif result_root == "relative":
        monkeypatch.setenv("NVFL_RESULT_ROOT", "relative models")
        expected = tmp_path / "relative models/server/simulate_job"
    elif result_root == "":
        monkeypatch.setenv("NVFL_RESULT_ROOT", "")

    cells, namespace = _setup_logistic_regression_notebook(tmp_path)
    if result_root == "relative":
        assert os.environ["NVFL_RESULT_ROOT"] == str(tmp_path.resolve() / "relative models")
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    exec(cells["final-model-comparison"], namespace)
    run.assert_called_once_with(
        [sys.executable, "evaluate.py", "--model_path", str(expected.resolve() / "models/weights.npy")],
        cwd=tmp_path,
        check=True,
    )
    assert Path.cwd() == tmp_path.resolve()
