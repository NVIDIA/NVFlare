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

"""Compare the fixed walkthrough settings after checking coverage and provenance."""

import argparse
import csv
import json
import math
from pathlib import Path

from check_coverage import coverage
from hf_model import SITES, sha256

VARIANTS = (("without-trap", 0.0), ("with-trap", 0.5), ("strong-trap", 2.0))
METRICS = ("completion_ce", "completion_token_accuracy", "likelihood/auc", "tra/auc")


def collect(runs):
    """Return aggregate rows only when the fresh runs form the documented comparison."""
    rows, configs, initial_baselines = [], [], []
    for variant, weight in VARIANTS:
        root = Path(runs) / variant
        config = json.loads((root / "federation/run-config.json").read_text())
        if config.pop("trap_weight") != weight:
            raise ValueError(f"Unexpected TRAP weight for {variant}")
        rounds = config["rounds"]
        if config["seed"] != 17 or type(rounds) is not int or rounds < 1 or not config["source_sha256"]:
            raise ValueError(f"Unexpected walkthrough settings for {variant}")
        configs.append(config)
        manifest = Path(runs) / "assets/manifest.json"
        if config["assets_manifest_sha256"] != sha256(manifest):
            raise ValueError("Prepared asset manifest changed")
        for name, digest in json.loads(manifest.read_text())["files"].items():
            if sha256(manifest.parent / name) != digest:
                raise ValueError(f"Prepared asset changed: {name}")
        paths = sorted((root / "federation/simulation").rglob("memorization_audits/*.json"))
        reports = [json.loads(path.read_text()) for path in paths]
        expected = {(site, round_) for site in SITES for round_ in range(rounds)}
        result = coverage(reports, expected)
        if not result["complete"] or len(reports) != len(expected):
            raise ValueError(f"Incomplete client audits for {variant}: {result}")
        initial_baselines.append({r["baseline_fingerprint"] for r in reports if r["round"] == 0})
        measurements = list((root / "federation/measurements").glob("site-*-round-*.json"))
        expected_names = {f"{site}-round-{round_}.json" for site, round_ in expected}
        if {path.name for path in measurements} != expected_names:
            raise ValueError(f"Incomplete training measurements for {variant}")
        for path in measurements:
            measurement = json.loads(path.read_text())
            if measurement["trap_weight"] != weight or measurement["seed"] != config["seed"]:
                raise ValueError(f"Client training configuration differs: {path}")
        final_paths = list((root / "final").rglob("memorization_audits/*.json"))
        if len(final_paths) != 1:
            raise ValueError(f"Expected one final global audit for {variant}")
        final = json.loads(final_paths[0].read_text())
        checkpoint = root / "federation/simulation/memorization-hf/server/simulate_job/app_server/FL_global_model.pt"
        if (
            final.get("status") != "completed"
            or final.get("stage") != "global_model"
            or final.get("cohort") != "final"
            or final.get("round") != rounds - 1
            or not final.get("model_fingerprint")
            or final.get("checkpoint_sha256") != sha256(checkpoint)
            or any(
                final.get("sample_counts", {}).get(attack) != {"members": 16, "nonmembers": 16}
                for attack in ("likelihood", "tra")
            )
        ):
            raise ValueError(f"Incomplete final global audit for {variant}")
        for path, report in zip(paths + final_paths, reports + [final]):
            metrics = report["metrics"]
            if any(not math.isfinite(metrics[key]) for key in METRICS):
                raise ValueError(f"Nonfinite metric: {path}")
            if metrics["completion_ce"] < 0 or any(not 0 <= metrics[key] <= 1 for key in METRICS[1:]):
                raise ValueError(f"Metric outside expected range: {path}")
            rows.append(
                {
                    "variant": variant,
                    "trap_weight": weight,
                    "stage": report["stage"],
                    "site": report["site"],
                    "round": report["round"],
                    **report["sample_counts"]["likelihood"],
                    "completion_tokens": metrics["completion_tokens"],
                    "completion_ce": metrics["completion_ce"],
                    "completion_token_accuracy": metrics["completion_token_accuracy"],
                    "likelihood_auc": metrics["likelihood/auc"],
                    "tra_auc": metrics["tra/auc"],
                    "checkpoint_sha256": report.get("checkpoint_sha256", ""),
                    "report_sha256": sha256(path),
                }
            )
    if (
        any(config != configs[0] for config in configs[1:])
        or any(len(values) != 1 for values in initial_baselines)
        or any(values != initial_baselines[0] for values in initial_baselines[1:])
    ):
        raise ValueError("Runs differ in source, settings, prepared assets or initial baseline")
    tokens = {
        (r["stage"], r["site"], r["round"]): r["completion_tokens"] for r in rows if r["variant"] == VARIANTS[0][0]
    }
    if any(
        tokens[(r["stage"], r["site"], r["round"])] != r["completion_tokens"]
        for r in rows
        if r["variant"] != VARIANTS[0][0]
    ):
        raise ValueError("Paired audit token counts differ")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", required=True, help="Walkthrough root containing assets and the three configured run directories"
    )
    parser.add_argument("--output", required=True, help="Fresh comparison output directory")
    args = parser.parse_args()
    rows = collect(args.runs)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "audit-example.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    from figures.plot_audit_example import plot, plot_progress

    plot(rows, output / "audit-example.png")
    plot_progress(rows, output / "audit-progress.png")
    print(json.dumps({"final_results": [row for row in rows if row["stage"] == "global_model"]}, indent=2))
    print(f"Comparison figure: {output / 'audit-example.png'}")


if __name__ == "__main__":
    main()
