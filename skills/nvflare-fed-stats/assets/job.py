# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run default FedStats on inspected, pre-split CSVs with one file per site.

Copy this job beside the tabular client template, saved as client.py. Supply
the inspected site names and numeric feature names using the CLI. The job reads
the configured local CSVs and uses NVFLARE's standard privacy filters. Local
simulation creates a run workspace and retains its logs and statistics JSON.
Use --check-only to construct the recipe without running the simulator.
"""

import argparse
import json
import math
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

from client import TabularStatistics, resolve_site_csv

from nvflare.recipe import SimEnv
from nvflare.recipe.fedstats import FedStatsRecipe

OUTPUT_FILENAME = "statistics.json"
DEFAULT_STATISTICS = ("count", "sum", "mean", "stddev", "histogram")


def build_recipe(args: argparse.Namespace) -> FedStatsRecipe:
    """Check the selected site paths and construct the local statistics recipe."""
    if len(set(args.sites)) != len(args.sites) or any(
        site.casefold() in {"server", "global", "@all"} for site in args.sites
    ):
        raise ValueError("Site names must be unique and cannot use reserved NVFLARE or result names.")
    if args.bins <= 0:
        raise ValueError("Histogram bins must be positive.")
    for site in args.sites:
        resolve_site_csv(str(args.data_root), site, args.filename)

    statistic_configs = {name: {} for name in DEFAULT_STATISTICS}
    statistic_configs["histogram"] = {"*": {"bins": args.bins}}
    return FedStatsRecipe(
        name=f"fedstats-{uuid4().hex}",
        stats_output_path=OUTPUT_FILENAME,
        sites=args.sites,
        statistic_configs=statistic_configs,
        stats_generator=TabularStatistics(
            filename=args.filename, data_root_dir=str(args.data_root), feature_names=args.feature_names
        ),
    )


def verify_output(path: Path, expected_features: list[str], sites: list[str]) -> None:
    """Require a result for every expected feature, statistic, and site."""
    with path.open(encoding="utf-8") as stream:
        output = json.load(stream)
    if not isinstance(output, dict):
        raise ValueError(f"Expected a statistics object in {path}.")
    if set(output) != set(expected_features):
        missing = sorted(set(expected_features) - output.keys())
        extra = sorted(output.keys() - set(expected_features))
        raise ValueError(f"Unexpected features in {path}. Missing {missing!r}. Extra {extra!r}.")
    for feature in expected_features:
        for statistic in DEFAULT_STATISTICS:
            for site in [*sites, "Global"]:
                try:
                    value = output[feature][statistic][site]["data"]
                except (KeyError, TypeError):
                    value = None
                if statistic == "histogram":
                    valid = isinstance(value, list) and bool(value)
                else:
                    valid = type(value) in (int, float) and math.isfinite(value)
                if not valid:
                    raise ValueError(
                        f"Missing or invalid {statistic!r} for feature {feature!r}, site {site!r}, dataset 'data' in {path}. "
                        "Check the site data and privacy filter logs."
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--data-root", required=True, type=Path, help="Inspected dataset root with per-site directories"
    )
    parser.add_argument("--sites", required=True, nargs="+", help="Site names reported by inspection")
    parser.add_argument("--expected-features", required=True, nargs="+", help="Expected numeric features in the output")
    parser.add_argument("--filename", default="data.csv", help="CSV path relative to each site directory")
    parser.add_argument("--feature-names", nargs="+", help="Ordered user-supplied names for headerless CSVs")
    parser.add_argument("--bins", type=int, default=20, help="Histogram bins selected for the inspected site sizes")
    parser.add_argument(
        "--workspace-root", type=Path, help="Workspace root. The default creates a retained temp directory"
    )
    parser.add_argument("--check-only", action="store_true", help="Construct the recipe without running the simulator")
    args = parser.parse_args()

    args.data_root = args.data_root.resolve()
    recipe = build_recipe(args)
    if args.check_only:
        print("FedStats recipe constructed successfully.")
        return

    workspace = args.workspace_root or Path(mkdtemp(prefix="nvflare-fedstats-"))
    env = SimEnv(clients=args.sites, workspace_root=str(workspace.resolve()))
    print(f"Running local FedStats. Logs and results will be retained under {env.workspace_root}.", flush=True)
    run = recipe.execute(env)
    job_dir = run.get_result(clean_up=False)
    if job_dir is None:
        raise RuntimeError(f"FedStats returned no completed run workspace. Status: {run.get_status()}.")
    result = Path(job_dir) / "server" / "simulate_job" / OUTPUT_FILENAME
    verify_output(result, args.expected_features, args.sites)
    print(f"Verified statistics JSON: {result}")


if __name__ == "__main__":
    main()
