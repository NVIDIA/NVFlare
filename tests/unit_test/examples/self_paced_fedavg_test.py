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
import math
from pathlib import Path
from unittest.mock import Mock

import pytest

from nvflare.apis.fl_context import FLContext
from nvflare.app_common.abstract.fl_model import FLModel, ParamsType

torch = pytest.importorskip("torch")

TUTORIALS = Path(__file__).resolve().parents[3] / "examples/tutorials/self-paced-training"
PLATFORM = "part-2_federated_learning_system/chapter-3_federated_computing_platform"
SECURITY = "part-3_security_and_privacy/chapter-6_Security_in_federated_compute_system"
CUSTOM_SECURITY = f"{SECURITY}/06.3_customized_site_security"

# Every tutorial copy of the FedAvg controller with early stopping and model selection.
CONTROLLERS = {
    "03.2-deployment": f"{PLATFORM}/03.2_deployment_simulation/code/src/fedavg.py",
    "03.4-monitoring-1": f"{PLATFORM}/03.4_system_monitoring/jobs/setup-1/code/src/server.py",
    "03.4-monitoring-2": f"{PLATFORM}/03.4_system_monitoring/jobs/setup-2/code/src/server.py",
    "06.2-policies": f"{SECURITY}/06.2_site_security_privacy_policy/code/federated-policies/jobs/src/fedavg.py",
    "06.3-auth": f"{CUSTOM_SECURITY}/custom_client_side_auth_system_integration/code/src/fedavg.py",
    "06.3-job-auth": f"{CUSTOM_SECURITY}/custom_client_side_job_level_authorization/code/src/fedavg.py",
}


@pytest.fixture(params=CONTROLLERS.values(), ids=CONTROLLERS.keys())
def run_rounds(request, tmp_path, monkeypatch, isolated_fobs):
    """Run the tutorial's own round loop, aggregation and model saving; only the client exchange is faked.

    Returns a function that takes the metrics both clients report in each round, and returns the number of
    rounds run and the round whose model is in the saved file (None if no model was saved).
    """
    spec = importlib.util.spec_from_file_location("tutorial_fedavg", TUTORIALS / request.param)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.chdir(tmp_path)

    def run(metrics_per_round, stop_cond="accuracy >= 0.99"):
        controller = module.FedAvg(
            stop_cond=stop_cond, num_rounds=len(metrics_per_round), num_clients=2, model=torch.nn.Linear(1, 1)
        )
        controller.fl_ctx = FLContext()
        controller.event = Mock()
        controller.fire_event_with_data = Mock()
        controller.sample_clients = Mock(return_value=["site-1", "site-2"])
        rounds = []

        def train(targets, data, **kwargs):
            rounds.append(data.current_round)
            return [
                FLModel(
                    params={"w": torch.tensor([float(data.current_round)])},
                    params_type=ParamsType.FULL,
                    metrics=metrics_per_round[data.current_round],
                    current_round=data.current_round,
                    meta={"client_name": client},
                )
                for client in targets
            ]

        controller.send_model_and_wait = train
        controller.run()
        saved = tmp_path / "FL_global_model.pt"
        return len(rounds), torch.load(saved)["w"].item() if saved.exists() else None

    return run


FINITE = {"accuracy": 0.5, "loss": 0.5}


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_round_without_finite_target_does_not_stop_or_become_best(run_rounds, value):
    non_finite = {"accuracy": value, "loss": 0.5}
    # First round, so there is no best model to compare with yet.
    assert run_rounds([non_finite]) == (1, None)
    # Last round, after a finite one: the saved model is still the finite round's.
    assert run_rounds([non_finite, FINITE, non_finite]) == (3, 1.0)


def test_round_whose_only_metric_is_non_finite_does_not_become_best(run_rounds):
    # The aggregated metrics are None here rather than a dict without the target.
    assert run_rounds([FINITE, {"accuracy": math.inf}]) == (2, 0.0)


def test_non_finite_keys_do_not_carry_over_to_a_finite_round(run_rounds):
    # The model is updated in place, so round 0's meta must be gone when round 1 is selected and stops the job.
    rounds = [{"accuracy": math.inf, "loss": 0.5}, {"accuracy": 0.995, "loss": 0.5}, FINITE]
    assert run_rounds(rounds) == (2, 1.0)


def test_unreported_target_still_raises(run_rounds):
    # Only "auc" is non-finite. The target was never reported, which is a configuration error.
    with pytest.raises(RuntimeError, match="stop criteria key 'accuracy'"):
        run_rounds([{"loss": 0.5, "auc": math.nan}])


def test_non_finite_metric_is_ignored_without_stop_condition(run_rounds):
    assert run_rounds([FINITE, {"accuracy": math.inf, "loss": 0.5}], stop_cond=None) == (2, 1.0)
