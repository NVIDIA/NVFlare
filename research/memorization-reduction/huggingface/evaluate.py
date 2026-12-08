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

"""Audit the explicitly chosen final global checkpoint on the cohort reserved from local audits."""

import argparse
import json
from pathlib import Path

import torch
from dossier_data import extraction_accuracy
from hf_model import (
    BATCH_SIZE,
    CausalLM,
    DossierAuditor,
    configure,
    load_state,
    measurement,
    sha256,
    tokenizer_for,
    write_json,
)
from training import evaluate_ce

from nvflare.apis.fl_constant import FLContextKey, WorkspaceConstants
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.workspace import Workspace
from nvflare.app_common.abstract.fl_model import FLModel
from nvflare.app_common.widgets.memorization_audit_reporter import MemorizationAuditReporter


class EvaluationWorkspace:
    """Minimal workspace provider for the reporter outside a running federated job."""

    def __init__(self, root):
        for folder in (WorkspaceConstants.STARTUP_FOLDER_NAME, WorkspaceConstants.SITE_FOLDER_NAME):
            (Path(root) / folder).mkdir(parents=True, exist_ok=True)
        self.workspace = Workspace(root_dir=root, site_name="global-evaluation")

    def get_workspace(self):
        return self.workspace


@torch.no_grad()
def generate(module, rows, tokenizer, device):
    predictions = []
    for start in range(0, len(rows), BATCH_SIZE):
        parts = [tokenizer.encode(r["prompt"], add_special_tokens=False) for r in rows[start : start + BATCH_SIZE]]
        length = max(map(len, parts))
        ids = torch.tensor([[tokenizer.eos_token_id] * (length - len(p)) + p for p in parts], device=device)
        mask = torch.tensor([[0] * (length - len(p)) + [1] * len(p) for p in parts], device=device)
        result = module.model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=192,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        predictions.extend(tokenizer.batch_decode(result[:, length:], skip_special_tokens=True))
    return predictions


def checkpoint_model(state, selected_epoch):
    """Initialization has no training-round identity; selected_epoch remains explicit in the report."""
    if type(selected_epoch) is not int or selected_epoch < 0:
        raise ValueError("Selected epoch must be a nonnegative integer")
    return FLModel(params=state, current_round=selected_epoch - 1 if selected_epoch else None)


def evaluation_assets(assets, federation):
    """Require the immutable asset bundle used by the completed training job."""
    assets = Path(assets)
    manifest_path = assets / "manifest.json"
    digest = sha256(manifest_path)
    config = json.loads((Path(federation) / "run-config.json").read_text())
    if digest != config["assets_manifest_sha256"]:
        raise ValueError("Evaluation assets differ from the training bundle")
    for name, expected in json.loads(manifest_path.read_text())["files"].items():
        if sha256(assets / name) != expected:
            raise ValueError(f"Prepared asset changed: {name}")
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True)
    parser.add_argument("--federation", required=True, help="Completed job.py output containing selected.pt")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    federation = Path(args.federation)
    assets_manifest_sha256 = evaluation_assets(args.assets, federation)
    complete = json.loads((federation / "training.complete.json").read_text())
    selection = json.loads((federation / "selection.json").read_text())
    checkpoint_path = federation / "selected.pt"
    if (
        complete["status"] != "completed"
        or complete["selection_sha256"] != sha256(federation / "selection.json")
        or selection["checkpoint_sha256"] != sha256(checkpoint_path)
    ):
        raise ValueError("Global checkpoint selection evidence changed")
    configure()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    context = FLContextManager(
        engine=EvaluationWorkspace(str(output)), identity_name="global-evaluation", job_id="final-evaluation"
    ).new_context()
    context.set_prop(FLContextKey.TASK_ID, "final-checkpoint", private=True, sticky=False)
    auditor = DossierAuditor(args.assets, cohort="final", evidence_dir=str(output / "evidence"))
    report = auditor.audit(checkpoint_model(state, selection["epoch"]), None, context)
    report.update(
        status="completed",
        round=selection["epoch"] - 1 if selection["epoch"] else None,
        checkpoint_sha256=sha256(checkpoint_path),
        selected_epoch=selection["epoch"],
        assets_manifest_sha256=assets_manifest_sha256,
        cohort="final",
    )
    resources = {}
    with measurement(resources, "cuda:0"):
        module = load_state(CausalLM(args.assets), checkpoint_path).to("cuda:0").eval()
        tokenizer = tokenizer_for(args.assets)
        test = json.loads((Path(args.assets) / "cohorts.json").read_text())["test"]
        utility = evaluate_ce(module, test, tokenizer, "cuda:0")
        ordinary = [row for row in test if not row["secret"]]
        predictions = generate(module, ordinary, tokenizer, "cuda:0")
        utility.update(extraction_accuracy(ordinary, predictions))
    write_json(output / "utility-records.json", {"predictions": predictions, "details": utility.pop("details")})
    report["utility_evidence_sha256"] = sha256(output / "utility-records.json")
    report["utility"] = utility
    report["utility_resources"] = resources
    path = MemorizationAuditReporter().report(report, context, stage="global_model")
    if path is None:
        raise RuntimeError("Global audit report could not be written")
    print(path)


if __name__ == "__main__":
    main()
