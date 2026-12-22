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

"""Compare local memory boundaries in a two-client Collab training job."""

import argparse
import json
import time
from pathlib import Path

import torch

from nvflare.collab import CollabRecipe, collab
from nvflare.recipe import SimEnv

INPUTS = 1024
HIDDEN = 2048
OUTPUTS = 32
BATCH_SIZE = 32
SAMPLES_PER_SITE = 64
LEARNING_RATE = 0.02
MOMENTUM = 0.9
ROUNDS = 8
SITE_CONFIG = {"site-1": {"data_seed": 2001}, "site-2": {"data_seed": 2002}}


def make_model():
    return torch.nn.Sequential(torch.nn.Linear(INPUTS, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, OUTPUTS))


class Trainer:
    def __init__(self, cleanup_client: bool):
        self.cleanup_client = cleanup_client

    @collab.init
    def initialize(self):
        torch.set_num_threads(1)
        self.model = make_model()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)
        rng = torch.Generator().manual_seed(collab.get_app_prop("data_seed"))
        self.inputs = torch.randn(SAMPLES_PER_SITE, INPUTS, generator=rng)
        self.targets = self.inputs[:, :OUTPUTS] * 0.25

    def _train(self):
        self.model.train()
        for inputs, targets in zip(self.inputs.split(BATCH_SIZE), self.targets.split(BATCH_SIZE)):
            self.optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(self.model(inputs), targets)
            loss.backward()
            self.optimizer.step()
        return loss.item()

    @collab.publish
    def train(self, weights, round_number):
        self.model.load_state_dict(weights)
        loss = self._train()

        # The batch loop has returned. The model and optimizer are reused next round.
        reply = {name: value.clone() for name, value in self.model.state_dict().items()}
        tag = f"{collab.site_name} round={round_number}"
        collab.log_rss(f"{tag} after local training")
        if self.cleanup_client:
            started = time.perf_counter()
            collab.cleanup_memory()
            print(f"{tag} cleanup_ms={(time.perf_counter() - started) * 1000:.1f}", flush=True)
        collab.log_rss(f"{tag} before returning reply")
        return reply, loss


def aggregate(results):
    if results.failures:
        raise next(iter(results.failures.values()))

    # Both sites perform the same number of steps on equally sized shards.
    (_, (first, first_loss)), (_, (second, second_loss)) = sorted(results)
    weights = {name: (value + second[name]) * 0.5 for name, value in first.items()}
    return weights, (first_loss + second_loss) * 0.5


class Coordinator:
    def __init__(self, rounds: int, mode: str):
        self.rounds = rounds
        self.mode = mode

    @collab.main
    def run(self):
        torch.set_num_threads(1)
        torch.manual_seed(1100)
        weights = make_model().state_dict()
        history = []

        for round_number in range(1, self.rounds + 1):
            started = time.perf_counter()
            tag = f"server round={round_number}"
            collab.log_rss(f"{tag} before training call")
            results = collab.clients.train(weights, round_number)
            weights, loss = aggregate(results)
            collab.log_rss(f"{tag} after aggregation")
            if self.mode != "ordinary":
                del results
            collab.log_rss(f"{tag} after release point")
            cleanup_ms = 0.0
            if self.mode == "cleanup":
                cleanup_started = time.perf_counter()
                collab.cleanup_memory()
                cleanup_ms = (time.perf_counter() - cleanup_started) * 1000
            collab.log_rss(f"{tag} after cleanup point")

            round_ms = (time.perf_counter() - started) * 1000
            history.append(dict(round=round_number, loss=loss, round_ms=round_ms, cleanup_ms=cleanup_ms))
            print(f"{tag} loss={loss:.6f} round_ms={round_ms:.1f} cleanup_ms={cleanup_ms:.1f}", flush=True)

        output = Path(collab.workspace.get_run_dir(collab.fl_ctx.get_job_id()))
        torch.save(weights, output / "model.pt")
        (output / "rounds.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        return weights


def make_recipe(rounds: int, mode: str, cleanup_client: bool):
    suffix = "_client" if cleanup_client else ""
    recipe = CollabRecipe(
        job_name=f"collab_memory_{mode}{suffix}",
        server=Coordinator(rounds, mode),
        client=Trainer(cleanup_client),
        min_clients=len(SITE_CONFIG),
    )
    recipe.set_per_site_config(SITE_CONFIG)
    return recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--mode", choices=("ordinary", "drop", "cleanup"), default="drop")
    parser.add_argument("--cleanup-client", action="store_true", help="Also clean up at the local trainer boundary")
    parser.add_argument("--workspace-root", default="/tmp/nvflare/collab/manual_memory")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")

    recipe = make_recipe(args.rounds, args.mode, args.cleanup_client)
    started = time.perf_counter()
    run = recipe.execute(SimEnv(clients=recipe.configured_sites(), workspace_root=args.workspace_root))
    print("Job Status:", run.get_status())
    print("Results at:", run.get_result())
    print(f"Simulation seconds: {time.perf_counter() - started:.2f}")


if __name__ == "__main__":
    main()
