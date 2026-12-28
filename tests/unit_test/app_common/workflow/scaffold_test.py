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

from unittest.mock import patch

import numpy as np

from nvflare.apis.fl_context import FLContext
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.app_common.app_constant import AlgorithmConstants, AppConstants
from nvflare.app_common.app_event_type import AppEventType
from nvflare.app_common.workflows.scaffold import Scaffold


def test_scaffold_controls_reach_next_training_task_but_stay_out_of_checkpoints():
    controller = Scaffold(num_clients=2, num_rounds=2, persistor_id="")
    controller.fl_ctx = FLContext()
    controller.abort_signal = Signal()
    controller.model = FLModel(params={"w": np.array([0.0])})
    controller._global_ctrl_weights = {"w": np.array([0.0])}
    sent_controls = []
    saved = []

    def train(targets, data):
        sent_controls.append(data.meta[AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL]["w"].item())
        # The model selector can save the incoming model just before aggregation.
        assert AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL not in controller.model.meta
        return [
            FLModel(
                params={"w": data.params["w"] + 1},
                meta={"client_name": site, AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"w": np.array([0.5])}},
            )
            for site in targets
        ]

    controller.sample_clients = lambda _: ["site-1", "site-2"]
    controller.send_model_and_wait = train
    controller.save_model = lambda model: saved.append(dict(model.meta))
    with patch.object(controller, "event"), patch.object(controller, "fire_event_with_data"):
        controller._run_rounds()

    assert sent_controls == [0.0, 0.5]
    assert controller._global_ctrl_weights["w"].item() == 1.0
    assert len(saved) == 2
    for meta in saved:
        assert meta["nr_aggregated"] == 2
        assert AlgorithmConstants.SCAFFOLD_CTRL_DIFF not in meta
        assert AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL not in meta


def test_scaffold_publishes_standard_round_start_before_client_work():
    controller = Scaffold(num_clients=2, num_rounds=1, persistor_id="")
    controller.fl_ctx = FLContext()
    controller.abort_signal = Signal()
    controller.model = FLModel(params={"weight": np.array([1.0])}, meta={})
    controller._global_ctrl_weights = {"weight": np.array([0.0])}
    aggregate_result = FLModel(
        params={"weight": np.array([2.0])},
        meta={AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"weight": np.array([0.5])}},
    )
    calls = []

    with (
        patch.object(controller, "info"),
        patch.object(controller, "event", side_effect=lambda event: calls.append(event)),
        patch.object(controller, "sample_clients", return_value=["site-1", "site-2"]),
        patch.object(controller, "send_model_and_wait", side_effect=lambda **_: calls.append("send") or []),
        patch.object(controller, "aggregate", return_value=aggregate_result),
        patch.object(controller, "update_model", return_value=controller.model),
        patch.object(controller, "save_model"),
        patch.object(controller, "_maybe_cleanup_memory"),
    ):
        controller._run_rounds()

    assert calls == [AppEventType.ROUND_STARTED, "send", AppEventType.ROUND_DONE]
    assert controller.fl_ctx.get_prop(AppConstants.CURRENT_ROUND) == 0
    assert controller.fl_ctx.get_prop(AppConstants.NUM_ROUNDS) == 1


def test_scaffold_stops_before_aggregation_when_client_wait_is_aborted():
    controller = Scaffold(num_clients=2, num_rounds=1, persistor_id="")
    controller.fl_ctx = FLContext()
    controller.abort_signal = Signal()
    controller.model = FLModel(params={"weight": np.array([1.0])}, meta={})
    controller._global_ctrl_weights = {"weight": np.array([0.0])}

    def abort_wait(**_kwargs):
        controller.abort_signal.trigger("aborted")
        return [FLModel(params={"weight": np.array([2.0])})]

    with (
        patch.object(controller, "info"),
        patch.object(controller, "event") as event,
        patch.object(controller, "sample_clients", return_value=["site-1", "site-2"]),
        patch.object(controller, "send_model_and_wait", side_effect=abort_wait),
        patch.object(controller, "aggregate") as aggregate,
        patch.object(controller, "save_model") as save_model,
    ):
        controller._run_rounds()

    aggregate.assert_not_called()
    save_model.assert_not_called()
    assert [call.args[0] for call in event.call_args_list] == [AppEventType.ROUND_STARTED]


def test_scaffold_all_zero_step_round_keeps_model_and_control_variates():
    from nvflare.app_common.workflows.base_fedavg import _make_unchanged_model_result

    controller = Scaffold(num_clients=1, num_rounds=1, persistor_id="")
    controller.fl_ctx = FLContext()
    controller.abort_signal = Signal()
    controller.model = FLModel(params={"weight": np.array([1.0])}, params_type=ParamsType.FULL, meta={})
    controller._global_ctrl_weights = {"weight": np.array([0.25])}

    with (
        patch.object(controller, "info"),
        patch.object(controller, "event"),
        patch.object(controller, "sample_clients", return_value=["site-1"]),
        patch.object(controller, "send_model_and_wait", return_value=[]),
        patch.object(controller, "aggregate", return_value=_make_unchanged_model_result(0)),
        patch.object(controller, "save_model"),
        patch.object(controller, "_maybe_cleanup_memory"),
    ):
        controller._run_rounds()

    assert controller.model.params["weight"] == np.array([1.0])
    assert controller._global_ctrl_weights["weight"] == np.array([0.25])
