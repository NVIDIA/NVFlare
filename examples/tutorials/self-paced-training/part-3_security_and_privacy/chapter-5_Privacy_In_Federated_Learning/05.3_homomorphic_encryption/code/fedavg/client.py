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
from model import Classifier

import nvflare.client as flare
from nvflare.apis.dxo import MetaKey


def samples(site, size=128):
    # Use a dedicated generator for synthetic data, independent of the privacy noise.
    generator = torch.Generator().manual_seed(int(site.split("-")[-1]))
    x = torch.randn(size, 4, generator=generator)
    return x, (x[:, 0] + x[:, 1] > 0).long()


def main():
    flare.init()
    try:
        model = Classifier()
        x, y = samples(flare.get_site_name())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        while flare.is_running():
            incoming = flare.receive()
            if incoming is None:
                break
            model.load_state_dict(incoming.params)
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            weights = {name: value.clone() for name, value in model.state_dict().items()}
            flare.send(flare.FLModel(params=weights, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1}))
    finally:
        flare.shutdown()


if __name__ == "__main__":
    main()
