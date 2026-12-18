# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Template for a tabular federated statistics client.

When a site runs it inside a FedStatsRecipe job, this component reads the site's local
CSV and supplies the DataFrame for the recipe's statistics workflow.
This file implements only CSV loading. Image decoding and histograms are
implemented in ``image_stats_client.py``; recipe configuration and validation
are documented in the skill's separate reference guides.

Adapt this template when generating the client:
- read the user's data inside ``load_data()`` using a plain pandas read within
  the requested scope unless the user authorizes adapting source loading;
  headerless data needs explicit user-supplied feature names via ``names=``;
- port only authorized preparation (cohort filters, derived columns, splits,
  missing-value handling), and report imputation because it affects statistics;
- return one DataFrame per dataset name (for example ``train`` and ``test``);
  the data-first default is one entry;
- preserve the site boundary when adapting the loader. Read regular files
  beneath the site's directory and apply the inspector's symlink exclusions;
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


class TabularStatistics(DFStatisticsCore):
    def __init__(self, filename: str, data_root_dir: str):
        """Local statistics generator for tabular data.

        Args:
            filename: relative path to a regular CSV within the site's data directory.
            data_root_dir: root directory holding one subdirectory per site.
        """
        super().__init__()
        self.filename = filename
        self.data_root_dir = data_root_dir
        self.data: Optional[Dict[str, pd.DataFrame]] = None

    def load_data(self, fl_ctx: FLContext) -> Dict[str, pd.DataFrame]:
        site_name = fl_ctx.get_identity_name()
        if not site_name or site_name in (".", "..") or Path(site_name).name != site_name:
            raise ValueError(f"Invalid site name {site_name!r}")

        data_root = Path(self.data_root_dir).expanduser().resolve()
        site_dir = data_root / site_name
        if site_dir.is_symlink() or site_dir.resolve() != site_dir or not site_dir.is_dir():
            raise ValueError(f"Tabular site {site_name!r} must be a non-symlink directory under the data root")

        relative_file = Path(self.filename)
        if relative_file.anchor or ".." in relative_file.parts:
            raise ValueError(f"CSV {self.filename!r} must be relative to site {site_name!r}")
        data_path = site_dir / relative_file
        if data_path.is_symlink() or data_path.resolve() != data_path:
            raise ValueError(f"CSV {self.filename!r} must resolve within site {site_name!r} without symlinks")
        if not data_path.is_file():
            raise FileNotFoundError(f"CSV {self.filename!r} must be a regular file in site {site_name!r}")

        self.log_info(fl_ctx, f"loading data for site {site_name}")

        # ADAPTATION POINT: adapt source loading or cleaning only when the
        # user authorizes it within the requested data scope. Headerless data requires
        # user-supplied names: pd.read_csv(data_path, names=feature_names).
        df: pd.DataFrame = pd.read_csv(data_path)

        # ADAPTATION POINT: return separate entries for authorized source splits.
        # The data-first default returns {"data": df}.
        return {"data": df}

    def initialize(self, fl_ctx: FLContext):
        self.data = self.load_data(fl_ctx)
