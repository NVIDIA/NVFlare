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


class Trainer:
    @collab.publish
    def train(self, prediction, step):
        target = collab.get_app_prop("target_value")
        loss = (prediction - target) ** 2
        collab.log_scalar("train/loss", loss, step=step)
        return (prediction + target) / 2, loss


class Coordinator:
    @collab.main
    def run(self):
        prediction = 0.0
        for step in range(6):
            replies = collab.clients.train(prediction, step)
            updates = [update for _, update in replies]
            if replies.failures or len(updates) != 2:
                raise RuntimeError(f"Expected both training sites at step {step}: {replies.failures}")
            prediction = sum(weight for weight, _ in updates) / len(updates)
            mean_loss = sum(loss for _, loss in updates) / len(updates)
            collab.log_scalar("federated/mean_loss", mean_loss, step=step)
