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
    site = int(flare.system_info()["site_name"].split("-")[-1])
    generator = torch.Generator().manual_seed(site)
    features = torch.randn(64, 4, generator=generator)
    labels = torch.randint(0, 2, (64,), generator=generator)
    loader = DataLoader(TensorDataset(features, labels), batch_size=args.batch_size)
    model = SimpleNetwork()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    while flare.is_running():
        model.load_state_dict(flare.receive().params)
        train_one_epoch(model, loader, optimizer, torch.nn.CrossEntropyLoss())
        flare.send(flare.FLModel(params=model.state_dict(), meta={MetaKey.NUM_STEPS_CURRENT_ROUND: len(loader)}))


if __name__ == "__main__":
    main()
