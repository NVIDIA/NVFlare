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

from pathlib import Path

import torch
from model import make_half
from prepare_data import features, labels

from nvflare.collab import collab


class SplitClient:
    @collab.init
    def initialize(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.role = collab.get_app_prop("role")
        self.model = make_half(self.role)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.3)

    @collab.publish
    def train(self):
        if self.role != "features":
            raise RuntimeError("Only the feature site starts training")
        peer = collab.get_clients(["site-2"])[0]
        x = features()
        losses = []
        for _ in range(8):
            self.optimizer.zero_grad()
            activation = self.model(x)
            gradient, loss = peer(timeout=60.0).train_head(activation.detach())
            activation.backward(gradient)
            self.optimizer.step()
            losses.append(loss)
        self.save()
        return losses

    @collab.publish
    def train_head(self, activation):
        if self.role != "labels":
            raise RuntimeError("Only the label site trains the head")
        self.optimizer.zero_grad()
        inputs = activation.detach().requires_grad_()
        loss = torch.nn.functional.cross_entropy(self.model(inputs), labels())
        loss.backward()
        self.optimizer.step()
        self.save()
        return inputs.grad.detach(), loss.item()

    def save(self):
        folder = Path(collab.workspace.get_run_dir(collab.fl_ctx.get_job_id()))
        torch.save(self.model.state_dict(), folder / f"{self.role}.pt")
