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

"""Run two clients on one GPU; use --export for a deployable job configuration."""

import argparse
import json
import math
from pathlib import Path

from hf_model import ROUNDS, DossierAuditor, sha256, write_json

from nvflare.app_common.filters.memorization_audit_filter import AuditSnapshotFilter, MemorizationAuditFilter
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trap-weight", type=float, default=0.5, help="TRAP penalty weight; 0 uses CE only")
    parser.add_argument("--rounds", type=int, default=ROUNDS, help="FedAvg rounds; use 2 for a short smoke run")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if not math.isfinite(args.trap_weight) or args.trap_weight < 0:
        parser.error("--trap-weight must be finite and nonnegative")
    assets = str(Path(args.assets).resolve())
    manifest = json.loads((Path(assets) / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if sha256(Path(assets) / name) != expected:
            raise ValueError(f"Prepared asset changed: {name}")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    measurements = output / "measurements"
    measurements.mkdir()
    write_json(
        output / "run-config.json",
        {
            "trap_weight": args.trap_weight,
            "seed": 17,
            "rounds": args.rounds,
            "assets_manifest_sha256": sha256(Path(assets) / "manifest.json"),
            "source_sha256": {
                name: sha256(Path(__file__).with_name(name)) for name in ("client.py", "hf_model.py", "job.py")
            },
        },
    )
    recipe = FedAvgRecipe(
        name="memorization-hf",
        min_clients=2,
        num_rounds=args.rounds,
        model={"path": "hf_model.CausalLM", "args": {"assets_dir": assets}},
        initial_ckpt=str(Path(assets) / "initial.pt"),
        train_script="client.py",
        train_args=["--assets", assets, "--measurements", str(measurements), "--trap-weight", str(args.trap_weight)],
        key_metric="ce",
        key_metric_mode="min",
    )
    recipe.add_client_input_filter(AuditSnapshotFilter(), tasks=["train"])
    recipe.add_client_output_filter(MemorizationAuditFilter(auditor=DossierAuditor(assets)), tasks=["train"])
    run = recipe.execute(
        SimEnv(num_clients=2, num_threads=2, gpu_config="0", workspace_root=str(output / "simulation"))
    )
    print("Artifacts:", run.get_result())


if __name__ == "__main__":
    main()
