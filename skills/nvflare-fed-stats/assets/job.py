# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run default FedStats on inspected, pre-split CSVs with one file per site.

Disk writes and retention
By default, simulation creates a workspace under the system temporary
directory. It writes logs and statistics.json to disk and keeps them after
the command exits. The JSON can contain sensitive site and global statistics
derived from the datasets. Use --workspace-root to choose an access-controlled
directory. A non-empty NVFLARE_SIMULATOR_WORKSPACE_ROOT takes precedence.
Use --clean with an automatically created workspace to delete it and its
contents after verification or an error.

Copy this job beside the tabular client template, saved as client.py. Supply
the inspected site names and numeric feature names using the CLI. The job reads
the configured local CSVs and uses NVFLARE's standard privacy filters. Use
--check-only to construct the recipe without simulation.
"""

import argparse
import json
import math
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from uuid import uuid4

from client import TabularStatistics, resolve_site_csv

from nvflare.recipe import SimEnv
from nvflare.recipe.fedstats import FedStatsRecipe

OUTPUT_FILENAME = "statistics.json"
DEFAULT_STATISTICS = ("count", "sum", "mean", "stddev", "histogram")
DEFAULT_BINS = 20
MIN_COUNT = 10
MAX_BINS_PERCENT = 10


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
            filename=args.filename,
            data_root_dir=str(args.data_root),
            feature_names=args.feature_names,
            selected_features=args.expected_features,
        ),
        min_count=MIN_COUNT,
        max_bins_percent=MAX_BINS_PERCENT,
    )


def _verify_value(statistics, statistic, site, feature, path, withholding=None):
    rows = statistics.get(statistic, {})
    if isinstance(rows, dict) and site not in rows and withholding:
        return None
    row = rows.get(site) if isinstance(rows, dict) else None
    value = row["data"] if isinstance(row, dict) and row.keys() == {"data"} else None
    if statistic == "count":
        valid = type(value) is int and value >= 0
    elif statistic == "histogram":
        valid = (
            isinstance(value, list)
            and bool(value)
            and all(
                isinstance(bucket, list)
                and len(bucket) == 3
                and all(type(bound) is int or (type(bound) is float and math.isfinite(bound)) for bound in bucket[:2])
                and bucket[0] <= bucket[1]
                and type(bucket[2]) is int
                and bucket[2] >= 0
                for bucket in value
            )
        )
    else:
        valid = type(value) is int or (type(value) is float and math.isfinite(value))
    detail = f"{statistic!r} for feature {feature!r}, site {site!r}, dataset 'data' in {path}"
    if not valid:
        raise ValueError(f"Missing or invalid {detail}. Check the site data and privacy filter logs.")
    if withholding:
        raise ValueError(f"Unexpected published {detail}. The configured privacy filters should withhold it.")
    return value


def verify_output(path: Path, expected_features: list[str], sites: list[str], *, bins: int) -> list[str]:
    """Verify result coverage and report omissions explained by the CSV job's privacy filters."""
    with path.open(encoding="utf-8") as stream:
        output = json.load(stream)
    if not isinstance(output, dict):
        raise ValueError(f"Expected a statistics object in {path}.")
    if set(output) != set(expected_features):
        missing = sorted(set(expected_features) - output.keys())
        extra = sorted(output.keys() - set(expected_features))
        raise ValueError(f"Unexpected features in {path}. Missing {missing!r}. Extra {extra!r}.")
    expected_sites = {*sites, "Global"}
    withheld = []
    for feature in expected_features:
        statistics = output[feature]
        if not isinstance(statistics, dict):
            raise ValueError(f"Expected a statistics object for feature {feature!r} in {path}.")
        for statistic, rows in statistics.items():
            if isinstance(rows, dict) and (extra_sites := rows.keys() - expected_sites):
                raise ValueError(f"Unexpected sites {sorted(extra_sites)!r} for {statistic!r}, feature {feature!r}.")

        # The CSV client counts non-null values and inherits a zero failure count.
        # Site counts stay visible below MIN_COUNT. Global count covers only
        # sites that contribute to the corresponding sum and mean.
        counts = {site: _verify_value(statistics, "count", site, feature, path) for site in sites}
        for statistic in DEFAULT_STATISTICS:
            omitted_sites = 0
            for site, count in counts.items():
                reason = None
                if count < MIN_COUNT:
                    reason = f"non-null count {count} is below min_count={MIN_COUNT}"
                elif statistic == "histogram" and bins >= round(count * MAX_BINS_PERCENT / 100):
                    reason = f"{bins} bins reach the privacy limit for max_bins_percent={MAX_BINS_PERCENT}"
                if statistic != "count":
                    _verify_value(statistics, statistic, site, feature, path, reason)
                if reason:
                    omitted_sites += 1
                    if statistic != "count":
                        withheld.append(f"{feature!r}, {statistic!r}, site {site!r}: {reason}")

            reason = "no site passed the privacy filters for this statistic" if omitted_sites == len(sites) else None
            _verify_value(statistics, statistic, "Global", feature, path, reason)
            if reason:
                withheld.append(f"{feature!r}, {statistic!r}, Global: {reason}")
    return withheld


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument(
        "--data-root", required=True, type=Path, help="Inspected dataset root with per-site directories"
    )
    parser.add_argument("--sites", required=True, nargs="+", help="Site names reported by inspection")
    parser.add_argument("--expected-features", required=True, nargs="+", help="Inspected numeric features to aggregate")
    parser.add_argument("--filename", default="data.csv", help="CSV path relative to each site directory")
    parser.add_argument("--feature-names", nargs="+", help="Ordered user-supplied names for headerless CSVs")
    parser.add_argument(
        "--bins", type=int, default=DEFAULT_BINS, help="Histogram bins selected for the inspected site sizes"
    )
    parser.add_argument("--workspace-root", type=Path, help="Directory for retained logs and statistics JSON")
    parser.add_argument(
        "--clean", action="store_true", help="Remove the runner-created temporary workspace and outputs on exit"
    )
    parser.add_argument("--check-only", action="store_true", help="Construct the recipe without running the simulator")
    args = parser.parse_args()

    workspace_override = os.environ.get("NVFLARE_SIMULATOR_WORKSPACE_ROOT")
    if args.clean and (args.workspace_root is not None or workspace_override):
        parser.error(
            "--clean requires an automatic workspace. "
            "--workspace-root and NVFLARE_SIMULATOR_WORKSPACE_ROOT select a persistent workspace."
        )

    args.data_root = args.data_root.resolve()
    recipe = build_recipe(args)
    if args.check_only:
        print("FedStats recipe constructed successfully.")
        return

    if args.clean:
        workspace_context = TemporaryDirectory(prefix="nvflare-fedstats-")
    else:
        workspace_context = nullcontext(
            workspace_override or args.workspace_root or mkdtemp(prefix="nvflare-fedstats-")
        )

    with workspace_context as workspace:
        env = SimEnv(clients=args.sites, workspace_root=workspace_override or str(Path(workspace).resolve()))
        if args.clean:
            notice = f"Logs and results under {env.workspace_root} will be removed on exit."
        else:
            notice = f"Logs and results will be retained under {env.workspace_root}."
        print(f"Running local FedStats. {notice}", flush=True)
        run = recipe.execute(env)
        job_dir = run.get_result(clean_up=False)
        if job_dir is None:
            raise RuntimeError(f"FedStats returned no completed run workspace. Status: {run.get_status()}.")
        result = Path(job_dir) / "server" / "simulate_job" / OUTPUT_FILENAME
        withheld = verify_output(result, args.expected_features, args.sites, bins=args.bins)
        for entry in withheld:
            print(f"Withheld by privacy policy: {entry}")

    if args.clean:
        print("Verified statistics JSON and removed the temporary workspace.")
    else:
        print(f"Verified statistics JSON: {result}")


if __name__ == "__main__":
    main()
