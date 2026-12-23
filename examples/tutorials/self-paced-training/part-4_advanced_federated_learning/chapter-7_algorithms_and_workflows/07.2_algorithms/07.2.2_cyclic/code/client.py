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
from model import create_model
from prepare_data import SyntheticImageDataset, stable_seed
from torch.utils.data import DataLoader

import nvflare.client as flare
from nvflare.apis.dxo import MetaKey
from nvflare.app_common.abstract.fl_model import FLModel


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = sum((model(x).argmax(1) == y).sum().item() for x, y in loader)
    return 100 * correct / len(loader.dataset)


def main():
    torch.set_num_threads(1)
    flare.init()
    model = create_model()
    site = flare.get_site_name()
    train = SyntheticImageDataset(site, "train", 200, skew=True)
    rng = torch.Generator().manual_seed(stable_seed(site, "shuffle"))
    batches = DataLoader(train, batch_size=32, shuffle=True, generator=rng)
    test = DataLoader(SyntheticImageDataset(site, "eval", 100), batch_size=32)

    while flare.is_running():
        incoming = flare.receive()
        model.load_state_dict(incoming.params)
        accuracy = evaluate(model, test)
        if flare.is_evaluate():
            flare.send(FLModel(metrics={"accuracy": accuracy}, meta={"num_eval_samples": len(test.dataset)}))
            continue

        before = model.fc3.bias[0].item()
        model.train()
        lr = 0.1
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        for images, labels in batches:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()

        after = model.fc3.bias[0].item()
        print(f"{site} round {incoming.current_round}: bias {before:.6f} -> {after:.6f}")
        meta = {MetaKey.NUM_STEPS_CURRENT_ROUND: len(batches)}
        params = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        flare.send(FLModel(params=params, metrics={"accuracy": accuracy}, meta=meta))


if __name__ == "__main__":
    main()
