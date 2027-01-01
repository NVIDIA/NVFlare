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

"""Prepare synthetic cohorts and a validation-selected, disjoint frozen reference."""

import argparse
from pathlib import Path

import torch
from dossier_data import SEED, make_cohorts
from hf_model import MODEL_ID, REVISION, ROUNDS, CausalLM, configure, measurement, sha256, write_json
from training import TrainingSession, evaluate_ce
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=ROUNDS, help="Maximum reference epochs; 2 for a wiring smoke")
    args = parser.parse_args()
    if not 1 <= args.epochs <= ROUNDS:
        parser.error("--epochs must be between 1 and 40")
    assets = Path(args.assets).resolve()
    if assets.exists():
        parser.error(f"Assets already exist: {assets}. Use a fresh --assets; existing results are preserved.")
    # Detect an unavailable/invalid device before creating assets or downloading weights.
    try:
        torch.empty(0, device=args.device)
    except (RuntimeError, ValueError, AssertionError) as error:
        parser.error(f"Cannot use device {args.device} before asset preparation: {error}")
    configure()
    try:
        assets.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Assets already exist: {assets}. Use a fresh --assets; existing results are preserved.")
    data = make_cohorts()
    write_json(assets / "cohorts.json", data)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=False)
    pretrained = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.float32, attn_implementation="eager", trust_remote_code=False
    )
    pretrained.save_pretrained(assets / "base")
    tokenizer.save_pretrained(assets / "base")
    module = CausalLM(assets)
    module.model.load_state_dict(pretrained.state_dict(), strict=True)
    del pretrained
    torch.save(module.state_dict(), assets / "initial.pt")
    resources, history = {}, []
    with measurement(resources, args.device):
        module.to(args.device)
        session = TrainingSession(module, data["reference"], tokenizer, args.device, SEED, lr=1e-5)
        best, stale, selected = float("inf"), 0, 0
        for epoch in range(args.epochs + 1):
            if epoch:
                session.epoch()
            metrics = evaluate_ce(module, data["validation"], tokenizer, args.device)
            history.append({"epoch": epoch, **metrics})
            write_json(assets / "reference-validation.json", history)
            if metrics["ce"] < best:
                best, stale, selected = metrics["ce"], 0, epoch
                torch.save({k: v.detach().cpu() for k, v in module.state_dict().items()}, assets / "reference.pt")
            else:
                stale += 1
            print(f"Reference epoch={epoch}, validation CE={metrics['ce']:.6f}, selected={selected}", flush=True)
            if stale >= 3:
                break
    files = {str(p.relative_to(assets)): sha256(p) for p in sorted(assets.rglob("*")) if p.is_file()}
    write_json(
        assets / "manifest.json",
        {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "seed": SEED,
            "task": "mixed-dossier-v1",
            "reference_maximum_epochs": args.epochs,
            "reference_completed_epochs": epoch,
            "reference_selected_epoch": selected,
            "reference_selected_ce": best,
            "reference_steps": session.steps,
            "reference_resources": resources,
            "files": files,
        },
    )


if __name__ == "__main__":
    main()
