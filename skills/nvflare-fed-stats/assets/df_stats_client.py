# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-site CSV client template for the tabular path of an NVFLARE FedStatsRecipe.

Each site loads its local CSV into a DataFrame. ``DFStatisticsCore`` computes
statistics chosen in the job's ``statistic_configs``.

Adapt this template when generating the client:
- read the user's data inside ``load_data()``: reuse their loading logic when
  a script provides it, otherwise use this CSV loader. For headerless data,
  pass user-supplied ``feature_names`` in source column order;
- porting boundary: population-defining prep (cohort filters, derived
  columns, splits, missing-value encodings) is ported — report imputation,
  it shifts every statistic; summary computation (describe/agg/groupby
  aggregations, histogram/quantile/variance math) is deleted;
- return one DataFrame per dataset name (for example ``train`` and ``test``);
  the data-first default is one entry;
- parameterize the data location by site identity; do not hardcode one
  site's absolute path;
- do not port statistic computations from any script: ``DFStatisticsCore``
  computes every supported statistic from the returned DataFrames;
- return the DataFrame as loaded, including non-numeric columns: the
  product's executor filters to numeric features itself — never drop
  columns here.
"""

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from nvflare.apis.fl_context import FLContext
from nvflare.app_opt.statistics.df.df_core_statistics import DFStatisticsCore


def resolve_site_csv(data_root_dir: str, site_name: str, filename: str) -> Path:
    """Resolve a CSV scoped to the named site's directory under the selected data root."""
    if site_name in ("", ".", "..") or Path(site_name).name != site_name:
        raise ValueError(f"Invalid site name {site_name!r}.")
    site_dir = Path(data_root_dir).resolve() / site_name
    relative_file = Path(filename)
    if relative_file.is_absolute() or ".." in relative_file.parts:
        raise ValueError(f"CSV {filename!r} must be relative to site {site_name!r}.")
    data_path = (site_dir / relative_file).resolve()
    if site_dir.resolve() != site_dir or not data_path.is_relative_to(site_dir):
        raise ValueError(f"CSV {filename!r} must resolve within site {site_name!r}.")
    if not data_path.is_file():
        raise FileNotFoundError(f"CSV {filename!r} is missing for site {site_name!r}.")
    return data_path


class TabularStatistics(DFStatisticsCore):
    def __init__(self, filename: str, data_root_dir: str, *, feature_names: Optional[list[str]] = None):
        """Local statistics generator for tabular data.

        Args:
            filename: per-site data file name under the site's data directory.
            data_root_dir: root directory holding one subdirectory per site.
            feature_names: Ordered names for headerless CSVs. Check their count
                against the inspected column count at each site before building the job.
        """
        super().__init__()
        self.filename = filename
        self.data_root_dir = data_root_dir
        self.feature_names = list(feature_names) if feature_names is not None else None
        if self.feature_names is not None and (
            not self.feature_names
            or any(not isinstance(name, str) or not name.strip() for name in self.feature_names)
            or len(set(self.feature_names)) != len(self.feature_names)
        ):
            raise ValueError("Feature names must be non-empty and unique.")
        self.data: Optional[Dict[str, pd.DataFrame]] = None

    def load_data(self, fl_ctx: FLContext) -> Dict[str, pd.DataFrame]:
        """Read the site's configured CSV from disk for local statistics.

        The CSV may contain sensitive data. Before running the job, verify that
        each site points to its intended dataset and that file permissions and
        data handling follow the site's policy.
        """
        site_name = fl_ctx.get_identity_name()
        site_file = f"{site_name}/{self.filename}"
        data_path = resolve_site_csv(self.data_root_dir, site_name, self.filename)
        self.log_info(
            fl_ctx,
            f"Reading local CSV {site_file!r} relative to the configured data root. It may contain sensitive data.",
        )

        # ADAPTATION POINT: use the user's own loading logic when a script
        # provides it (their read_csv/read_parquet options, cleaning, and
        # dataset split); otherwise read the configured CSV.
        if self.feature_names is None:
            df = pd.read_csv(data_path)
        else:
            df = pd.read_csv(data_path, header=None)
            if len(df.columns) != len(self.feature_names):
                raise ValueError(
                    f"Site {site_name!r} has {len(df.columns)} CSV columns and {len(self.feature_names)} supplied names."
                )
            df.columns = self.feature_names

        # ADAPTATION POINT: preserve a script's dataset split when it has
        # one; the data-first default returns {"data": df}.
        return {"data": df}

    def initialize(self, fl_ctx: FLContext):
        self.data = self.load_data(fl_ctx)
