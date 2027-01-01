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

"""Compare the shipped FedCE client's resident and fresh-worker training; requires MONAI."""

import json
import math
import os
import runpy
import shutil
from functools import cache
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

from nvflare.app_opt.pt.fedce import FedCEConstants
from nvflare.app_opt.pt.recipes.fedce import FedCERecipe
from nvflare.job_config import fed_job_config
from nvflare.recipe import SimEnv, add_experiment_tracking
from tests.process_test_utils import OwnedProcesses
from tests.recipe_task_test_utils import RecipeTaskRecorder

ROOT = Path(__file__).resolve().parents[3]
RESEARCH = ROOT / "research/fed-ce/jobs/fedce_prostate"
FIXTURE = ROOT / "tests/integration_test/data/fedce_task/fedce_observer.py"
CLIENTS = ["client_I2CVB", "client_MSD"]


def _equal(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _equal(left[key], right[key])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _equal(a, b)
    else:
        assert left == right


def _site_record(root, site, name):
    paths = [p for p in root.rglob(name) if site in p.parts and p.parent.name == "fedce_evidence"]
    assert len(paths) == 1, (site, name, paths)
    return torch.load(paths[0], map_location="cpu", weights_only=True)


def _synthetic_segmentation_data(root, unequal_steps):
    images = root / "dataset_2D"
    datalists = root / "datalist_2D"
    images.mkdir(parents=True)
    datalists.mkdir()
    rows, cols = np.mgrid[:32, :32]
    rng = np.random.default_rng(173)
    for site_index, site in enumerate(CLIENTS):
        records = []
        for index in range(4):
            label = ((rows - 16) ** 2 + (cols - 15 - site_index) ** 2 < (6 + index) ** 2).astype(np.float32)
            image = np.clip(30 + 170 * label + rng.normal(0, 10, label.shape), 0, 255).astype(np.float32)
            image_name, label_name = f"{site}_{index}_image.npy", f"{site}_{index}_label.npy"
            np.save(images / image_name, image)
            np.save(images / label_name, 255 * label)
            records.append({"image": image_name, "label": label_name})
        # Batch size two gives one step at the first site and two at the second.
        split = 2 + site_index if unequal_steps else 2
        (datalists / f"{site}.json").write_text(
            json.dumps({"training": records[:split], "validation": records[split:]})
        )


@pytest.fixture(autouse=True)
def _worker_environment(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(ROOT), os.environ.get("PYTHONPATH", ""))))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.delenv("NVFLARE_HOME", raising=False)


@pytest.fixture(
    scope="module", params=[("plus", False), ("times", False), ("plus", True)], ids=["plus", "times", "estimate"]
)
def run_resident_job(tmp_path_factory, request):
    # Share one simulator run per mode, and launch it only after the requesting test's fixtures are ready.
    @cache
    def run():
        mode, estimate_only = request.param
        return _run_resident_job(tmp_path_factory.mktemp(f"fedce_{mode}"), mode, estimate_only)

    return run


def _run_resident_job(tmp_path, fedce_mode, estimate_only):
    data = tmp_path / "data"
    _synthetic_segmentation_data(data, unequal_steps=estimate_only)
    model_class = runpy.run_path(str(RESEARCH / "model.py"))["UNet"]
    torch.manual_seed(173)
    model = model_class(in_channels=1, out_channels=1, init_features=4)
    initial = tmp_path / "initial.pt"
    torch.save({"model": model.state_dict()}, initial)
    source = RESEARCH / "client.py"
    script = tmp_path / "shipped_client.py"
    shutil.copy2(source, script)
    observer = tmp_path / "fedce_observer.py"
    shutil.copy2(FIXTURE, observer)
    model_script = tmp_path / "model.py"
    shutil.copy2(RESEARCH / "model.py", model_script)
    recipe = FedCERecipe(
        name=f"fedce_{fedce_mode}_job",
        model={"path": "model.UNet", "args": {"in_channels": 1, "out_channels": 1, "init_features": 4}},
        initial_ckpt=str(initial),
        trainable_param_names=[name for name, _ in model.named_parameters()],
        min_clients=2,
        num_rounds=3,
        train_script=str(observer),
        train_args=[
            "--data-root",
            str(data),
            "--batch-size",
            "2",
            "--cache-rate",
            "0",
            "--local-epochs",
            "1",
            "--num-workers",
            "0",
            "--seed",
            "173",
        ],
        fedce_mode=fedce_mode,
        estimate_only=estimate_only,
        key_metric="dice",
    )
    if estimate_only:
        add_experiment_tracking(recipe, "tensorboard")
    recipe.add_server_file(str(model_script))
    recipe.add_client_file(str(model_script))
    recipe.add_client_file(str(script))
    recipe._add_to_client_apps(RecipeTaskRecorder())
    env = SimEnv(clients=CLIENTS, num_threads=2, workspace_root=str(tmp_path / "simulation"))
    with OwnedProcesses(grace=10) as owner:
        with pytest.MonkeyPatch.context() as launch:
            launch.setattr(fed_job_config, "popen_in_new_session", owner.start)
            run = recipe.execute(env)
            result = run.get_result(clean_up=False)
    assert result is not None and not env.last_run_failed
    root = Path(result)
    deployed = list(root.rglob("shipped_client.py"))
    assert len(deployed) >= 2 and all(p.read_bytes() == source.read_bytes() for p in deployed)
    return recipe, root, model.state_dict()


@pytest.mark.timeout(600)
def test_shipped_fedce_job_preserves_previous_model_and_score_history(run_resident_job):
    recipe, root, initial_state = run_resident_job()
    for site in CLIENTS:
        minus_scores = [0.0]
        estimates = [0.0]
        applied = [0.0]
        pids = set()
        for current_round in range(3):
            incoming = _site_record(root, site, f"{current_round}_input.pt")
            output = _site_record(root, site, f"{current_round}_output.pt")
            pids.add(output["pid"])
            assert len(output["validations"]) == (1 if current_round == 0 else 2)
            assert all(math.isfinite(score) and 0 <= score <= 1 for score in output["validations"])
            assert output["metrics"]["dice"] == output["validations"][0]
            assert any(torch.count_nonzero(value).item() for value in output["params"].values())
            assert all(torch.isfinite(value).all() for value in output["params"].values())
            if current_round > 0:
                weights = incoming["meta"][FedCEConstants.CONTRIBUTION_WEIGHTS]
                assert set(weights) == set(CLIENTS)
                assert sum(weights.values()) == pytest.approx(1.0)
                assert all(0 < weight < 1 for weight in weights.values())
                shares = incoming["meta"][FedCEConstants.AGGREGATION_WEIGHTS]
                if recipe.estimate_only:
                    assert shares == pytest.approx({CLIENTS[0]: 1 / 3, CLIENTS[1]: 2 / 3})
                    # With two clients, removing this site's share must recover the peer's trained model.
                    peer = next(name for name in CLIENTS if name != site)
                    previous = _site_record(root, peer, f"{current_round - 1}_input.pt")["params"]
                    delta = _site_record(root, peer, f"{current_round - 1}_output.pt")["params"]
                    assert output["minus_params"]
                    for name, value in output["minus_params"].items():
                        torch.testing.assert_close(value, previous[name] + delta[name])
                else:
                    assert shares == weights
                estimates.append(weights[site])
                applied.append(shares[site])
                minus_scores.append(output["validations"][1])
            assert output["meta"][FedCEConstants.MINUS_MODEL_SCORE] == pytest.approx(1 - np.mean(minus_scores))
        assert len(pids) == 1
        if recipe.estimate_only:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

            assert estimates != pytest.approx(applied)
            [log_dir] = root.rglob(f"tb_events/{site}")
            events = EventAccumulator(str(log_dir)).Reload()
            for tag, expected in (("FedCE_Coef", estimates), ("Aggregation_Weight", applied)):
                points = events.Scalars(tag)
                assert [point.step for point in points] == [0, 1, 2]
                assert [point.value for point in points] == pytest.approx(expected)

    model_files = list(root.rglob("FL_global_model.pt"))
    assert len(model_files) == 1
    final = torch.load(model_files[0], map_location="cpu", weights_only=True)["model"]
    assert all(torch.isfinite(value).all() for value in final.values())
    assert any(not torch.equal(final[name], value) for name, value in initial_state.items())


@pytest.mark.timeout(600)
def test_shipped_fedce_job_and_task_preserve_client_state(tmp_path, run_resident_job, replay_recipe_tasks):
    recipe, root, _ = run_resident_job()
    recipe.add_client_config({"execution_lifetime": "task"})
    task_root = replay_recipe_tasks(recipe, root, tmp_path / "task", _equal, sites=CLIENTS)
    for site in CLIENTS:
        pids = set()
        for current_round in range(3):
            resident = _site_record(root, site, f"{current_round}_output.pt")
            fresh = _site_record(task_root, site, f"{current_round}_output.pt")
            pids.add(fresh.pop("pid"))
            resident.pop("pid")
            _equal(resident, fresh)
        assert len(pids) == 3
    completions = [json.loads(path.read_text()) for path in task_root.rglob("completion.json")]
    assert len(completions) == 6
    assert all("checkpoint" in item["diagnostics"] for item in completions)
