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

"""Tiny checkpoint-aware workload shared by the job and task DDP regressions."""

import argparse
import importlib
import os
import sys
import time
import uuid
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

import nvflare.client as flare
from nvflare.apis.analytix import AnalyticsDataType


def broadcast(value, device):
    values = [value]
    dist.broadcast_object_list(values, src=0, device=device)
    return values[0]


def train(args):
    if args.check_sibling_import:
        assert importlib.import_module("ddp_test_sibling").VALUE == "colocated"
    gpu = args.device == "cuda"
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}" if gpu else "cpu")
    if gpu:
        torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl" if gpu else "gloo", timeout=timedelta(seconds=90))
    try:
        rank = dist.get_rank()
        flare.init(rank=rank)
        if rank != 0:
            assert flare.receive() is None
        model = DistributedDataParallel(
            torch.nn.Linear(1, 1, bias=False, device=device),
            device_ids=[local_rank] if gpu else None,
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        checkpoint = flare.system_info().get("task_checkpoint") if rank == 0 else None
        state = (
            torch.load(checkpoint["input"], map_location="cpu", weights_only=True)
            if checkpoint and checkpoint["input"]
            else None
        )
        state = broadcast(state, device)
        if state:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
        instance = [None] * dist.get_world_size()
        dist.all_gather_object(instance, (uuid.uuid4().hex, os.getpid(), str(device)))

        while True:
            assignment = flare.receive() if rank == 0 and flare.is_running() else None
            assignment = broadcast(assignment, device)
            if assignment is None:
                break
            # Reinitialize weights from this round's global model on every rank.
            model.module.load_state_dict(assignment.params)
            weight_before = float(model.module.weight.detach().item())
            lr_before = optimizer.param_groups[0]["lr"]
            optimizer.zero_grad()
            model(torch.tensor([[float(rank + 1)]], device=device)).square().mean().backward()
            optimizer.step()
            scheduler.step()
            if rank == 0:
                if checkpoint:
                    torch.save(
                        {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
                        checkpoint["output"],
                    )
                flare.log("lr", lr_before, AnalyticsDataType.SCALAR, global_step=assignment.current_round)
                flare.send(
                    flare.FLModel(
                        params={name: tensor.detach().cpu() for name, tensor in model.module.state_dict().items()},
                        metrics={"ranks": instance, "before": weight_before, "lr": lr_before},
                    )
                )
                if args.hold:
                    Path(args.hold).write_text("result staged")
            if args.hold:
                marker = Path(args.hold)
                while not marker.exists():
                    time.sleep(0.05)
                if rank == 1 and args.fail:
                    raise RuntimeError("injected nonzero rank failure after rank zero sent its result")
                time.sleep(90)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--check-sibling-import", action="store_true")
    parser.add_argument("--exit-on-completion", action="store_true")
    parser.add_argument("--hold")
    parser.add_argument("--fail", action="store_true")
    args = parser.parse_args()
    train(args)
    if args.exit_on_completion:
        sys.exit()
