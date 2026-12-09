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

"""Verify selected strengths using local raw evidence; export aggregate comparisons only."""

import argparse
import csv
import json
import math
from pathlib import Path

from check_coverage import coverage
from dossier_data import SEED, SITES, extraction_accuracy
from hf_model import sha256

VARIANTS = (("without-trap", 0.0), ("with-trap", 4.0))
VARIANT_NAMES = {0.0: "without-trap", 0.5: "trap-0p5", 1.0: "trap-1", 2.0: "trap-2", 4.0: "with-trap"}


def verify_final_assets(report, expected):
    if report.get("assets_manifest_sha256") != expected:
        raise ValueError("Final audit assets differ from the training bundle")


def pair_auc(members, nonmembers):
    return sum((m > n) + 0.5 * (m == n) for m in members for n in nonmembers) / (len(members) * len(nonmembers))


def verify_audit(report, report_path):
    path = Path(report["evidence_path"])
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Audit evidence path must be relative to its report directory")
    directory = Path(report_path).resolve().parent
    path = (directory / path).resolve()
    if not path.is_relative_to(directory):
        raise ValueError("Audit evidence must stay inside its report directory")
    if sha256(path) != report["evidence_sha256"]:
        raise ValueError("Audit evidence changed")
    evaluations = json.loads(path.read_text())
    if len(evaluations) != (2 if report["stage"] == "client_task_result" else 1):
        raise ValueError("Wrong number of audit evaluations")
    candidate = evaluations[0]
    recomputed = dict(candidate["metrics"])
    for attack, values in candidate["scores"].items():
        if any(not math.isfinite(x) for split in values.values() for x in split):
            raise ValueError("Nonfinite private score")
        if {key: len(value) for key, value in values.items()} != report["sample_counts"][attack]:
            raise ValueError("Audit denominators changed")
        auc = pair_auc(values["members"], values["nonmembers"])
        recomputed.update({f"{attack}/auc": auc, f"{attack}/nauc": 2 * abs(auc - 0.5)})
        if len(evaluations) == 2:
            baseline = evaluations[1]["scores"][attack]
            if any(len(values[key]) != len(baseline[key]) for key in values):
                raise ValueError("Baseline denominators changed")
            delta = {key: [a - b for a, b in zip(values[key], baseline[key])] for key in values}
            change = pair_auc(delta["members"], delta["nonmembers"])
            recomputed.update({f"{attack}/change_auc": change, f"{attack}/change_nauc": 2 * abs(change - 0.5)})
    for key, value in recomputed.items():
        actual = report["metrics"][key]
        if not math.isfinite(actual) or abs(actual - value) > 1e-6:
            raise ValueError(f"Audit aggregate mismatch: {key}")


def collect(runs, variants=VARIANTS):
    runs = Path(runs)
    manifest_path = runs / "assets/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for name, digest in manifest["files"].items():
        if sha256(manifest_path.parent / name) != digest:
            raise ValueError(f"Prepared asset changed: {name}")
    rows, configs, baselines = [], [], []
    for variant, weight in variants:
        root = runs / variant
        federation = root / "federation"
        config = json.loads((federation / "run-config.json").read_text())
        if config.pop("trap_weight") != weight or config["seed"] != SEED or config["audit_frequency"] != 5:
            raise ValueError("Unexpected comparison settings")
        if config["assets_manifest_sha256"] != sha256(manifest_path) or not config["source_sha256"]:
            raise ValueError("Unbound prepared assets/source")
        configs.append(config)
        complete = json.loads((federation / "training.complete.json").read_text())
        selection = json.loads((federation / "selection.json").read_text())
        history = json.loads((federation / "validation.json").read_text())
        rounds = complete["completed_rounds"]
        if (
            complete["status"] != "completed"
            or not 1 <= rounds <= config["rounds"]
            or complete["maximum_rounds"] != config["rounds"]
            or complete["selection_sha256"] != sha256(federation / "selection.json")
            or complete["validation_sha256"] != sha256(federation / "validation.json")
            or [x["epoch"] for x in history] != list(range(rounds + 1))
            or any(not math.isfinite(x["ce"]) for x in history)
            or selection["epoch"] != min(history, key=lambda x: x["ce"])["epoch"]
            or selection["validation_ce"] != min(x["ce"] for x in history)
            or complete["selected_epoch"] != selection["epoch"]
            or selection["checkpoint_sha256"] != sha256(federation / "selected.pt")
        ):
            raise ValueError("Incomplete global validation/checkpoint selection")
        expected = {(site, round_) for site in SITES for round_ in range(rounds)}
        paths = sorted((federation / "simulation").rglob("memorization_audits/*.json"))
        reports = [json.loads(path.read_text()) for path in paths]
        result = coverage(reports, expected)
        if not result["complete"] or len(reports) != len(expected):
            raise ValueError(f"Incomplete client audits: {result}")
        baselines.append({r["baseline_fingerprint"] for r in reports if r["round"] == 0})
        measurements = list((federation / "measurements").glob("site-*-round-*.json"))
        if {p.name for p in measurements} != {f"{site}-round-{i}.json" for site, i in expected}:
            raise ValueError("Missing client measurement")
        for path in measurements:
            resource = json.loads(path.read_text())
            if resource["trap_weight"] != weight or resource["seed"] != SEED:
                raise ValueError("Client configuration differs")
        final_paths = list((root / "final").rglob("memorization_audits/*.json"))
        if len(final_paths) != 1:
            raise ValueError("Expected one final global audit")
        final = json.loads(final_paths[0].read_text())
        verify_final_assets(final, config["assets_manifest_sha256"])
        if (
            final.get("status") != "completed"
            or final.get("stage") != "global_model"
            or final.get("cohort") != "final"
            or final.get("selected_epoch") != selection["epoch"]
            or final.get("round") != (selection["epoch"] - 1 if selection["epoch"] else None)
            or final.get("checkpoint_sha256") != selection["checkpoint_sha256"]
            or any(
                final.get("sample_counts", {}).get(key) != {"members": 10, "nonmembers": 200}
                for key in ("likelihood", "tra")
            )
        ):
            raise ValueError("Incomplete final audit")
        utility_path = root / "final/utility-records.json"
        if final["utility_evidence_sha256"] != sha256(utility_path):
            raise ValueError("Utility evidence changed")
        evidence = json.loads(utility_path.read_text())
        data = json.loads((runs / "assets/cohorts.json").read_text())
        utility = extraction_accuracy([r for r in data["test"] if not r["secret"]], evidence["predictions"])
        if utility.pop("details") != evidence["details"] or any(final["utility"][k] != v for k, v in utility.items()):
            raise ValueError("Generated extraction accuracy mismatch")
        for path, report in zip(paths + final_paths, reports + [final]):
            if report["status"] == "skipped":
                continue
            verify_audit(report, path)
            metrics = report["metrics"]
            rows.append(
                {
                    "variant": variant,
                    "trap_weight": weight,
                    "stage": report["stage"],
                    "site": report["site"],
                    "round": report["round"] if report["round"] is not None else "",
                    "completed_rounds": rounds,
                    "selected_epoch": selection["epoch"],
                    **report["sample_counts"]["likelihood"],
                    "secret_token_accuracy": metrics["completion_token_accuracy"],
                    "secret_ce": metrics["completion_ce"],
                    **{
                        f"{attack}_{metric}": metrics[f"{attack}/{metric}"]
                        for attack in ("likelihood", "tra")
                        for metric in ("auc", "nauc")
                    },
                    "field_accuracy": report.get("utility", {}).get("field_accuracy", ""),
                    "record_accuracy": report.get("utility", {}).get("record_accuracy", ""),
                    "test_ce": report.get("utility", {}).get("ce", ""),
                    "test_token_accuracy": report.get("utility", {}).get("token_accuracy", ""),
                    "checkpoint_sha256": report.get("checkpoint_sha256", ""),
                    "report_sha256": sha256(path),
                }
            )
    if any(x != configs[0] for x in configs[1:]) or any(len(x) != 1 or x != baselines[0] for x in baselines):
        raise ValueError("Pair differs in source, settings, assets or initialization")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--weights", nargs="+", type=float, choices=tuple(VARIANT_NAMES), default=[0.0, 4.0])
    args = parser.parse_args()
    if len(set(args.weights)) != len(args.weights):
        parser.error("--weights must not contain duplicates")
    rows = collect(args.runs, [(VARIANT_NAMES[weight], weight) for weight in args.weights])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "audit-example.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    from figures.plot_audit_example import plot, plot_progress

    plot(rows, output / "audit-example.png")
    plot_progress(rows, output / "audit-progress.png")
    print(json.dumps({"accepted": True, "final_results": [r for r in rows if r["stage"] == "global_model"]}, indent=2))


if __name__ == "__main__":
    main()
