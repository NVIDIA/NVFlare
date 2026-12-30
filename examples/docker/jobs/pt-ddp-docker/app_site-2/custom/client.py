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

"""
PyTorch DDP (DistributedDataParallel) client for multi-GPU federated learning.

Launch with:
    python -m torch.distributed.run --nnodes=1 --nproc_per_node=2 --master_port=7777 client.py
"""

import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from model import Net
from torch.nn.parallel import DistributedDataParallel as DDP

import nvflare.client as flare

DATASET_PATH = "/var/tmp/nvflare/data"


@torch.no_grad()
def evaluate(net, device, dataloader):
    """Score the incoming global weights before local training changes them."""
    net.eval()
    correct = 0
    total = 0
    for images, labels in dataloader:
        predicted = net(images.to(device)).argmax(dim=1)
        total += labels.size(0)
        correct += (predicted == labels.to(device)).sum().item()

    accuracy = 100 * correct / total
    print(f"Accuracy: {accuracy}%")
    return accuracy


def get_data_loaders():
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    batch_size = 4

    trainset = torchvision.datasets.CIFAR10(root=DATASET_PATH, train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root=DATASET_PATH, train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    return trainloader, testloader


def train(ddp_model, device, trainloader, epochs, global_rank):
    ddp_model.train()
    optimizer = optim.SGD(ddp_model.parameters(), lr=0.001, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)

            optimizer.zero_grad()
            outputs = ddp_model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if global_rank == 0 and i % 2000 == 1999:
                print(f"[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 2000:.3f}")
                running_loss = 0.0

    optimizer.zero_grad(set_to_none=True)


def run_rounds(ddp_model, device, trainloader, testloader, epochs):
    global_rank = dist.get_rank()
    net = ddp_model.module
    while True:
        # Only rank 0 communicates with the server. All ranks must exit together.
        input_model = flare.receive() if global_rank == 0 and flare.is_running() else None
        running = [input_model is not None]
        dist.broadcast_object_list(running, src=0)
        if not running[0]:
            break

        # A missing state on rank 0 should fail the strict load on all ranks.
        params = (input_model.params or {}) if global_rank == 0 else None
        flare.broadcast_model(ddp_model, params=params)
        del params
        if global_rank == 0:
            print(f"\n[Round={input_model.current_round}, Site={flare.get_site_name()}]")
            # Use the underlying module for rank-zero evaluation to avoid DDP collectives.
            accuracy = evaluate(net, device, testloader)

        del input_model
        train(ddp_model, device, trainloader, epochs, global_rank)
        if global_rank == 0:
            # Snapshot the result without moving the live DDP replica off its GPU.
            flare.send(
                flare.FLModel(
                    params={k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()},
                    metrics={"accuracy": accuracy},
                    meta={"NUM_STEPS_CURRENT_ROUND": epochs * len(trainloader)},
                )
            )


def main():
    if "LOCAL_RANK" not in os.environ:
        raise RuntimeError("LOCAL_RANK is required for torchrun/DDP GPU training. Launch with torchrun.")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    try:
        flare.init(rank=dist.get_rank())
        device = f"cuda:{local_rank}"
        trainloader, testloader = get_data_loaders()
        # Keep the same DDP wrapper and parameter storage across all FL rounds.
        ddp_model = DDP(Net().to(device), device_ids=[local_rank])
        run_rounds(ddp_model, device, trainloader, testloader, epochs=2)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
