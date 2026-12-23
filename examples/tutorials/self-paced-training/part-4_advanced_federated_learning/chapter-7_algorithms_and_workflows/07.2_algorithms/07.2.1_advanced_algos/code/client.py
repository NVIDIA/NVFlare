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
from copy import deepcopy

import torch
from model import create_model
from prepare_data import SyntheticImageDataset, stable_seed
from torch.utils.data import DataLoader

import nvflare.client as flare
from nvflare.apis.dxo import MetaKey
from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.app_common.app_constant import AlgorithmConstants
from nvflare.app_common.utils.fedprox_utils import get_fedprox_mu
from nvflare.app_opt.pt.fedproxloss import PTFedProxLoss
from nvflare.app_opt.pt.scaffold import PTScaffoldHelper


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = sum((model(x).argmax(1) == y).sum().item() for x, y in loader)
    return 100 * correct / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", required=True)
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    flare.init()
    model = create_model()
    site = flare.get_site_name()
    train = SyntheticImageDataset(site, "train", 200, skew=not args.balanced)
    rng = torch.Generator().manual_seed(stable_seed(site, "shuffle"))
    batches = DataLoader(train, batch_size=32, shuffle=True, generator=rng)
    test = DataLoader(SyntheticImageDataset(site, "eval", 100), batch_size=32)
    # Client controls persist across rounds, even though each round starts with fresh SGD.
    controls = None
    if args.algorithm == "scaffold":
        controls = PTScaffoldHelper()
        controls.init(model)

    while flare.is_running():
        incoming = flare.receive()
        model.load_state_dict(incoming.params)
        accuracy = evaluate(model, test)
        if flare.is_evaluate():
            flare.send(FLModel(metrics={"accuracy": accuracy}, meta={"num_eval_samples": len(test.dataset)}))
            continue
        reference = deepcopy(model).requires_grad_(False)
        penalty = PTFedProxLoss(get_fedprox_mu(incoming)) if args.algorithm == "fedprox" else None
        if controls:
            controls.load_global_controls(incoming.meta[AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL])
            global_c, local_c = controls.get_params()

        model.train()
        lr = 0.1
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        for images, labels in batches:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(images), labels)
            if penalty:
                loss = loss + penalty(model, reference)
            loss.backward()
            optimizer.step()
            if controls:
                controls.model_update(model, lr, global_c, local_c)

        print(f"{site} round {incoming.current_round}: incoming {accuracy:.1f}%, local {evaluate(model, test):.1f}%")
        meta = {MetaKey.NUM_STEPS_CURRENT_ROUND: len(batches)}
        params = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        kind = ParamsType.FULL
        if controls:
            controls.terms_update(model, lr, global_c, local_c, reference)
            meta[AlgorithmConstants.SCAFFOLD_CTRL_DIFF] = controls.get_delta_controls()
        if args.algorithm in ("fedopt", "scaffold"):
            kind = ParamsType.DIFF
            initial = reference.state_dict()
            params = {key: value - initial[key] for key, value in params.items()}
        flare.send(FLModel(params=params, params_type=kind, metrics={"accuracy": accuracy}, meta=meta))


if __name__ == "__main__":
    main()
