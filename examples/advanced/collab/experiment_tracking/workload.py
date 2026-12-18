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

from nvflare.collab import collab


def log_run_info(role, description):
    tracker = collab.get_app_prop("tracker")
    if tracker in ("mlflow", "tensorboard"):
        collab.log_text(description, "notes/method.txt")
    if tracker == "mlflow":
        collab.set_tag("role", role)


class Trainer:
    @collab.publish
    def train(self, prediction, step):
        target = collab.get_app_prop("target_value")
        if step == 0:
            collab.log_params({"objective": "squared_error", "update_fraction": 0.5})
            log_run_info("trainer", "Measure squared error before each update.")
        loss = (prediction - target) ** 2
        collab.log_scalar("train/loss", loss, step=step)
        return (prediction + target) / 2, loss


class Coordinator:
    @collab.main
    def run(self):
        prediction = 0.0
        rounds = 6
        collab.log_param("rounds", rounds)
        log_run_info("coordinator", "Average both clients' predictions with equal weights.")
        for step in range(rounds):
            replies = collab.clients.train(prediction, step)
            updates = [update for _, update in replies]
            if replies.failures or len(updates) != 2:
                raise RuntimeError(f"Expected both training sites at step {step}: {replies.failures}")
            prediction = sum(weight for weight, _ in updates) / len(updates)
            losses = [loss for _, loss in updates]
            collab.log_metric("federated/mean_loss", sum(losses) / len(losses), step=step)
            collab.log_metrics({"min_loss": min(losses), "max_loss": max(losses)}, step=step)
