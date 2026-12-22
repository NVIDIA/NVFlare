# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse

import torch
from model import SimpleNetwork
from torch.utils.data import DataLoader, TensorDataset
from train import train_one_epoch

import nvflare.client as flare
from nvflare.app_common.abstract.fl_model import MetaKey


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    flare.init()
    site_name = flare.get_site_name()
    site = int(site_name.split("-")[-1])
    generator = torch.Generator().manual_seed(site)
    features = torch.randn(64, 4, generator=generator)
    labels = torch.randint(0, 2, (64,), generator=generator)
    loader = DataLoader(TensorDataset(features, labels), batch_size=args.batch_size)
    model = SimpleNetwork()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    loss_fn = torch.nn.CrossEntropyLoss()
    while flare.is_running():
        received = flare.receive()
        model.load_state_dict(received.params)
        train_one_epoch(model, loader, optimizer, loss_fn)
        print(
            f"{site_name} round={received.current_round} batch_size={loader.batch_size} "
            f"momentum={optimizer.param_groups[0]['momentum']} steps={len(loader)}"
        )
        flare.send(flare.FLModel(params=model.state_dict(), meta={MetaKey.NUM_STEPS_CURRENT_ROUND: len(loader)}))


if __name__ == "__main__":
    main()
