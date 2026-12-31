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

import argparse

import torch
from model import Classifier
from torch.utils.data import DataLoader, TensorDataset

import nvflare.client as flare
from nvflare.apis.dxo import MetaKey


def samples(seed, size=128):
    # Use a dedicated generator for synthetic data, independent of the privacy noise.
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(size, 4, generator=generator)
    return x, (x[:, 0] + x[:, 1] > 0).long()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    flare.init()
    try:
        site = flare.get_site_name()
        loader = DataLoader(TensorDataset(*samples(int(site.split("-")[-1]))), batch_size=32, shuffle=True)
        # Both sites use a separate, public synthetic evaluation set.
        test_x, test_y = samples(100)
        model = Classifier()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        trainer = model
        if args.private:
            from opacus import PrivacyEngine

            # Keep one accountant per client for the entire run.
            engine = PrivacyEngine(accountant="rdp")
            trainer, optimizer, loader = engine.make_private(
                module=model, optimizer=optimizer, data_loader=loader, noise_multiplier=1.2, max_grad_norm=1.0
            )

        while flare.is_running():
            incoming = flare.receive()
            if incoming is None:
                break
            model.load_state_dict(incoming.params)
            model.eval()
            with torch.no_grad():
                accuracy = (model(test_x).argmax(1) == test_y).float().mean().item()
            trainer.train()
            steps = 0
            for x, y in loader:
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(trainer(x), y)
                loss.backward()
                optimizer.step()
                steps += 1
            if args.private:
                print(f"{site} after round {incoming.current_round + 1}: epsilon={engine.get_epsilon(delta=1e-5):.3f}")
            # Send the original parameter names. The Recipe's transfer adapter computes the difference.
            weights = {name: value.clone() for name, value in model.state_dict().items()}
            flare.send(
                flare.FLModel(
                    params=weights, metrics={"accuracy": accuracy}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: steps}
                )
            )
    finally:
        flare.shutdown()


if __name__ == "__main__":
    main()
