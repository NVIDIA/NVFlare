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

import torch
from model import Translator
from prepare_data import batch

import nvflare.client as flare
from nvflare.apis.dxo import MetaKey
from nvflare.app_common.abstract.fl_model import FLModel


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    ids, labels = data
    result = model(ids, labels)
    # The token before the answer predicts the answer.
    predicted = result.logits[:, -2].argmax(dim=-1)
    accuracy = (predicted == labels[:, -1]).float().mean().item()
    return {"accuracy": accuracy, "loss": result.loss.item()}


def main():
    torch.set_num_threads(1)
    flare.init()
    model = Translator()
    train = batch(flare.get_site_name())
    test = batch(flare.get_site_name(), evaluation=True)
    steps = 4

    while flare.is_running():
        incoming = flare.receive()
        model.load_state_dict(incoming.params)
        metrics = evaluate(model, test)
        if flare.is_evaluate():
            flare.send(FLModel(metrics=metrics, meta={"num_eval_samples": len(test[0])}))
            continue

        model.train()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.02)
        for _ in range(steps):
            optimizer.zero_grad()
            model(*train).loss.backward()
            optimizer.step()

        weights = {key: value.clone() for key, value in model.state_dict().items()}
        flare.send(FLModel(params=weights, metrics=metrics, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: steps}))


if __name__ == "__main__":
    main()
