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
"""Compare eager and disk-backed Collab replies with two CPU trainers."""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter, sleep

import psutil
import torch

from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper
from nvflare.collab import CollabRecipe, collab
from nvflare.recipe import SimEnv

SITES = {"site-1": {"steps": 1}, "site-2": {"steps": 3}}


class Trainer:
    @collab.publish
    def train(self, weights):
        assert all(isinstance(value, torch.Tensor) for value in weights.values())
        steps = collab.get_app_prop("steps")
        return {
            "weights": {name: value + 2 * steps for name, value in weights.items()},
            "control_delta": {name: torch.full_like(value, -steps) for name, value in weights.items()},
            "num_steps": steps,
        }


def aggregate(replies):
    weights = WeightedAggregationHelper()
    controls = WeightedAggregationHelper()
    for site, row in replies:
        weights.add(row["weights"], weight=row["num_steps"], contributor_name=site, contribution_round=0)
        controls.add(row["control_delta"], weight=1, contributor_name=site, contribution_round=0)
    return weights.get_result(), controls.get_result()


def check_pulled_tensor(ref, expected):
    path = Path(ref.file_path)
    assert path.is_file()
    torch.testing.assert_close(ref.materialize(), torch.tensor([expected]))
    print(f"{collab.site_name} received {type(ref).__name__} with value {expected}", flush=True)
    return path


def wait_for_scratch_removal(paths, timeout=5.0):
    """Measure files still present after the delivery workers release their replies."""
    gc.collect()
    deadline = perf_counter() + timeout
    while True:
        remaining = {}
        for path in paths:
            try:
                remaining[path] = path.stat().st_size
            except FileNotFoundError:
                continue
        seconds_left = deadline - perf_counter()
        if not remaining or seconds_left <= 0:
            return remaining
        sleep(min(0.02, seconds_left))


def require_scratch_removed(remaining):
    if remaining:
        raise RuntimeError(f"{collab.site_name} retained {sum(remaining.values())} scratch bytes in {list(remaining)}")


class Checkpoint:
    @collab.publish
    def pull(self):
        return torch.tensor([collab.get_app_prop("steps")])

    @collab.publish
    def relay_server_checkpoint(self):
        return collab.server(enable_tensor_disk_offload=True).checkpoint()

    @collab.publish
    def check_remote_pulls(self):
        server = collab.server(enable_tensor_disk_offload=True).checkpoint()
        peer = collab.other_clients[0](target="checkpoint", enable_tensor_disk_offload=True).pull()
        paths = [check_pulled_tensor(server, 42), check_pulled_tensor(peer, 3)]
        del server, peer
        require_scratch_removed(wait_for_scratch_removal(paths))
        return "client-to-server and client-to-client pull files removed"


class Coordinator:
    def __init__(self, mode, elements):
        self.mode = mode
        self.elements = elements

    @collab.publish
    def checkpoint(self):
        return torch.tensor([42])

    def collect(self, weights, offload):
        process = psutil.Process()
        before = process.memory_info().rss
        started = perf_counter()
        replies = collab.clients(enable_tensor_disk_offload=offload).train(weights)
        receive_seconds = perf_counter() - started
        received = process.memory_info().rss
        if replies.failures or len(replies) != len(SITES):
            raise RuntimeError(f"Incomplete round {replies.failures}")

        paths = set()
        types = set()
        payload_bytes = 0
        for site, row in replies:
            assert row["num_steps"] == SITES[site]["steps"]
            for field in ("weights", "control_delta"):
                value = row[field]["weight"]
                types.add(type(value).__name__)
                if offload:
                    path = Path(value.file_path)
                    assert path.is_file()
                    paths.add(path)
                    payload_bytes += value.get_metadata().nbytes
                else:
                    assert isinstance(value, torch.Tensor)
                    payload_bytes += value.nbytes
        del row, value
        scratch_bytes = sum(path.stat().st_size for path in paths)

        started = perf_counter()
        averaged, control = aggregate(replies)
        aggregate_seconds = perf_counter() - started
        aggregated = process.memory_info().rss
        del replies
        remaining = wait_for_scratch_removal(paths)
        print(
            json.dumps(
                {
                    "mode": "offload" if offload else "eager",
                    "reply_types": sorted(types),
                    "tensor_payload_bytes": payload_bytes,
                    "scratch_files": len(paths),
                    "scratch_bytes": scratch_bytes,
                    "scratch_bytes_after_drop": sum(remaining.values()),
                    "receiver_rss_bytes": {
                        "before": before,
                        "received": received,
                        "aggregated": aggregated,
                        "released": process.memory_info().rss,
                    },
                    "receive_seconds": round(receive_seconds, 3),
                    "aggregate_seconds": round(aggregate_seconds, 3),
                }
            ),
            flush=True,
        )
        require_scratch_removed(remaining)
        torch.testing.assert_close(averaged["weight"], torch.full_like(weights["weight"], 15.0))
        torch.testing.assert_close(control["weight"], torch.full_like(weights["weight"], -2.0))
        return averaged["weight"], control["weight"]

    @collab.main
    def run(self):
        torch.set_num_threads(1)
        weights = {"weight": torch.full((self.elements,), 10.0)}
        if self.mode == "compare":
            eager = self.collect(weights, offload=False)
            offloaded = self.collect(weights, offload=True)
            torch.testing.assert_close(offloaded, eager)
            print("Eager and offloaded aggregation agree", flush=True)
        else:
            self.collect(weights, offload=self.mode == "offload")
        if self.mode != "eager":
            selected = collab.get_clients(["site-1"])
            checks = selected(target="checkpoint").check_remote_pulls()
            if checks.failures or len(checks) != 1:
                raise RuntimeError(f"Checkpoint pull failed {checks.failures}")
            print(next(iter(checks))[1], flush=True)

            relay = selected[0](target="checkpoint", enable_tensor_disk_offload=True).relay_server_checkpoint()
            path = check_pulled_tensor(relay, 42)
            del relay
            require_scratch_removed(wait_for_scratch_removal([path]))
            print("Forwarded file-backed reply arrived and its backing file was removed", flush=True)


def make_recipe(mode, elements):
    recipe = CollabRecipe(
        job_name=f"collab_reply_{mode}",
        server=Coordinator(mode, elements),
        client=Trainer(),
        client_objects={"checkpoint": Checkpoint()},
        min_clients=len(SITES),
    )
    recipe.set_per_site_config(SITES)
    return recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default="/tmp/nvflare/collab/reply_offload")
    parser.add_argument("--mode", choices=("compare", "eager", "offload"), default="compare")
    parser.add_argument("--elements", type=int, default=65536, help="Number of float32 elements per tensor")
    args = parser.parse_args()
    if args.elements < 1:
        parser.error("--elements must be positive")
    recipe = make_recipe(args.mode, args.elements)
    run = recipe.execute(SimEnv(clients=recipe.configured_sites(), workspace_root=args.workspace))
    print("Job Status", run.get_status())
    print("Results at", run.get_result())
    if run.get_status() != "FINISHED:COMPLETED":
        raise RuntimeError(f"Simulation ended with {run.get_status()}")


if __name__ == "__main__":
    main()
