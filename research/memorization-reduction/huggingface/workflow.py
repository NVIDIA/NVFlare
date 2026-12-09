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

"""Research-only FedAvg extension: select actual global weights by public validation CE."""

import json
from pathlib import Path

import torch
from hf_model import CausalLM, configure, measurement, sha256, tokenizer_for, write_json
from training import evaluate_ce

from nvflare.app_common.workflows.fedavg import FedAvg
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe


class ValidatedFedAvg(FedAvg):
    def __init__(self, *args, assets_dir, output_dir, device="cuda:0", **kwargs):
        super().__init__(*args, **kwargs)
        self.assets_dir, self.output_dir, self.device = assets_dir, output_dir, device
        self.history = []
        self.selected_epoch = None

    def _validate(self, model, epoch):
        configure()
        resources = {}
        with measurement(resources, self.device), torch.no_grad():
            module = CausalLM(self.assets_dir)
            module.load_state_dict({k: torch.as_tensor(v) for k, v in model.params.items()}, strict=True)
            module.to(self.device)
            rows = json.loads((Path(self.assets_dir) / "cohorts.json").read_text())["validation"]
            metrics = evaluate_ce(module, rows, tokenizer_for(self.assets_dir), self.device)
        model.metrics = {"ce": metrics["ce"]}
        self.history.append({"epoch": epoch, **metrics, "resources": resources})
        write_json(Path(self.output_dir) / "validation.json", self.history)
        return model

    def load_model(self):
        model = self._validate(super().load_model(), 0)
        # Initialization is eligible; parent FedAvg then applies patience to each actual aggregate.
        self.best_target_metric_value = model.metrics["ce"]
        self.save_model(model)
        return model

    def update_model(self, model, aggr_result):
        if aggr_result.meta.get("nr_aggregated") != self.num_clients:
            raise RuntimeError("Incomplete client aggregation")
        return self._validate(super().update_model(model, aggr_result), self.current_round + 1)

    def save_model(self, model):
        super().save_model(model)
        # Keep a plainly named state dict for offline evaluation, including epoch zero.
        state = {k: torch.as_tensor(v).detach().cpu().clone() for k, v in model.params.items()}
        torch.save(state, Path(self.output_dir) / "selected.pt")
        self.selected_epoch = self.history[-1]["epoch"]
        write_json(
            Path(self.output_dir) / "selection.json",
            {
                "epoch": self.selected_epoch,
                "validation_ce": model.metrics["ce"],
                "checkpoint_sha256": sha256(Path(self.output_dir) / "selected.pt"),
            },
        )

    def run(self):
        super().run()
        completed = len(self.history) - 1
        if self.abort_signal.triggered or completed < 1:
            raise RuntimeError("Training aborted or no global rounds completed")
        if completed != self.num_rounds and self.num_fl_rounds_without_improvement < self.patience:
            raise RuntimeError("Unexpected early termination")
        write_json(
            Path(self.output_dir) / "training.complete.json",
            {
                "status": "completed",
                "completed_rounds": completed,
                "maximum_rounds": self.num_rounds,
                "selected_epoch": self.selected_epoch,
                "stop_reason": "patience" if completed < self.num_rounds else "epoch_limit",
                "selection_sha256": sha256(Path(self.output_dir) / "selection.json"),
                "validation_sha256": sha256(Path(self.output_dir) / "validation.json"),
            },
        )


class DossierRecipe(FedAvgRecipe):
    def __init__(self, assets_dir, output_dir, **kwargs):
        self.assets_dir, self.output_dir = assets_dir, output_dir
        super().__init__(**kwargs)

    def _create_controller(self, persistor_id, model_params, model_aggregator):
        if model_params is not None or model_aggregator is not None:
            raise ValueError("This walkthrough uses its initial checkpoint and standard FedAvg")
        return ValidatedFedAvg(
            assets_dir=self.assets_dir,
            output_dir=self.output_dir,
            num_clients=self.min_clients,
            num_rounds=self.num_rounds,
            persistor_id=persistor_id,
            stop_cond="ce < 0",
            patience=3,
        )
