# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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
import os

import filelock
import torch
import torchvision
import torchvision.transforms as transforms
from model import LitNet
from pytorch_lightning import LightningDataModule, Trainer, seed_everything
from torch.utils.data import DataLoader, Subset, random_split

# (1) import nvflare lightning client API
import nvflare.client.lightning as flare

seed_everything(7)


DATASET_PATH = "/tmp/nvflare/data/cifar10"

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])


class CIFAR10DataModule(LightningDataModule):
    def __init__(self, site_index, num_clients, data_dir: str = DATASET_PATH, batch_size: int = 64, max_samples=1000):
        super().__init__()
        self.site_index = site_index
        self.num_clients = num_clients
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.max_samples = max_samples

    def prepare_data(self):
        # Add file lock to prevent multiple simultaneous downloads
        os.makedirs(self.data_dir, exist_ok=True)
        lock_file = os.path.join(self.data_dir, "cifar10.lock")
        with filelock.FileLock(lock_file):
            torchvision.datasets.CIFAR10(root=self.data_dir, train=True, download=True, transform=transform)
            torchvision.datasets.CIFAR10(root=self.data_dir, train=False, download=True, transform=transform)

    def setup(self, stage: str):
        # Assign train/val datasets for use in dataloaders
        if stage == "fit" or stage == "validate":
            cifar_full = torchvision.datasets.CIFAR10(
                root=self.data_dir, train=True, download=False, transform=transform
            )
            local_data = Subset(cifar_full, range(self.site_index, len(cifar_full), self.num_clients))
            if self.max_samples:
                local_data = Subset(local_data, range(min(self.max_samples, len(local_data))))
            self.cifar_train, self.cifar_val = random_split(
                local_data, [0.8, 0.2], generator=torch.Generator().manual_seed(7)
            )

        # Assign test dataset for use in dataloader(s)
        if stage == "test" or stage == "predict":
            self.cifar_test = torchvision.datasets.CIFAR10(
                root=self.data_dir, train=False, download=False, transform=transform
            )

    def train_dataloader(self):
        return DataLoader(self.cifar_train, batch_size=self.batch_size)

    def val_dataloader(self):
        return DataLoader(self.cifar_val, batch_size=self.batch_size)

    def test_dataloader(self):
        return DataLoader(self.cifar_test, batch_size=self.batch_size)

    def predict_dataloader(self):
        return DataLoader(self.cifar_test, batch_size=self.batch_size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_clients", type=int, default=2)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument(
        "--max_samples", type=int, default=1000, help="Examples per site before the 80/20 split; 0 uses all"
    )
    args = parser.parse_args()
    if args.num_clients <= 0 or args.local_epochs <= 0 or args.max_samples < 0 or 0 < args.max_samples < 5:
        parser.error("Use positive client/epoch counts and max_samples of at least 5, or 0 for all examples")
    model = LitNet()
    trainer = Trainer(
        max_epochs=args.local_epochs,
        devices=1,
        accelerator="cpu",
        enable_progress_bar=False,
        enable_checkpointing=False,
    )

    # (2) patch the lightning trainer
    flare.patch(trainer)
    site_index = int(flare.get_site_name().split("-")[-1]) - 1
    cifar10_dm = CIFAR10DataModule(site_index, args.num_clients, max_samples=args.max_samples)

    while flare.is_running():
        # (3) receives FLModel from NVFlare
        # Note that we don't need to pass this input_model to trainer
        # because after flare.patch the trainer.fit/validate will get the
        # global model internally
        input_model = flare.receive()
        if input_model is None:
            break
        print(f"\n[Current Round={input_model.current_round}, Site = {flare.get_site_name()}]\n")

        # (4) evaluate the current global model to allow server-side model selection
        print("--- validate global model ---")
        trainer.validate(model, datamodule=cifar10_dm)

        # perform local training starting with the received global model
        print("--- train new model ---")
        trainer.fit(model, datamodule=cifar10_dm)


if __name__ == "__main__":
    main()
