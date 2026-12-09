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
from pathlib import Path

from dossier_data import SEED
from hf_model import AUDIT_FREQUENCY, ROUNDS, DossierAuditor, sha256, trap_weight, write_json
from workflow import DossierRecipe

from nvflare.app_common.filters.memorization_audit_filter import AuditSnapshotFilter, MemorizationAuditFilter
from nvflare.recipe import SimEnv


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Recipe options: --export writes a job without running it; --export-dir DIR chooses its destination. "
        "NVFlare consumes these options before this script's argument parser.",
    )
    parser.add_argument("--assets", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--trap-weight",
        type=trap_weight,
        default=4.0,
        help="TRAP penalty weight; 0 uses CE only",
    )
    parser.add_argument("--rounds", type=int, default=ROUNDS, help="FedAvg rounds; use 2 for a short smoke run")
    args = parser.parse_args()
    if not 1 <= args.rounds <= ROUNDS:
        parser.error("--rounds must be between 1 and 40")
    assets = str(Path(args.assets).resolve())
    manifest = json.loads((Path(assets) / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if sha256(Path(assets) / name) != expected:
            raise ValueError(f"Prepared asset changed: {name}")
    output = Path(args.output).resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output already exists: {output}. Use a fresh --output; existing results are preserved.")
    measurements = output / "measurements"
    measurements.mkdir()
    write_json(
        output / "run-config.json",
        {
            "trap_weight": args.trap_weight,
            "seed": SEED,
            "rounds": args.rounds,
            "audit_frequency": AUDIT_FREQUENCY,
            "task_check_timeout": 60.0,
            "assets_manifest_sha256": sha256(Path(assets) / "manifest.json"),
            "source_sha256": {
                name: sha256(Path(__file__).with_name(name))
                for name in ("client.py", "hf_model.py", "job.py", "dossier_data.py", "training.py", "workflow.py")
            },
        },
    )
    recipe = DossierRecipe(
        assets_dir=assets,
        output_dir=str(output),
        name="memorization-hf",
        min_clients=2,
        num_rounds=args.rounds,
        model={"path": "hf_model.CausalLM", "args": {"assets_dir": assets}},
        initial_ckpt=str(Path(assets) / "initial.pt"),
        train_script=str(Path(__file__).resolve().with_name("client.py")),
        train_args=["--assets", assets, "--measurements", str(measurements), "--trap-weight", str(args.trap_weight)],
        # Clients send weights only; ValidatedFedAvg selects by global validation CE.
        key_metric="",
    )
    # Full-state transfer/global validation can outlast the default five-second
    # status probe. Keep this bound local to the exported research job.
    recipe.add_client_config({"task_check_timeout": 60.0})
    recipe.add_client_input_filter(AuditSnapshotFilter(frequency=AUDIT_FREQUENCY), tasks=["train"])
    recipe.add_client_output_filter(
        MemorizationAuditFilter(auditor=DossierAuditor(assets, save_evidence=True), frequency=AUDIT_FREQUENCY),
        tasks=["train"],
    )
    # Both clients inherit CUDA_VISIBLE_DEVICES and use logical cuda:0.
    run = recipe.execute(SimEnv(num_clients=2, num_threads=2, workspace_root=str(output / "simulation")))
    if not (output / "training.complete.json").is_file():
        raise RuntimeError("Simulation did not complete global validation and checkpoint selection")
    print("Artifacts:", run.get_result())


if __name__ == "__main__":
    main()
