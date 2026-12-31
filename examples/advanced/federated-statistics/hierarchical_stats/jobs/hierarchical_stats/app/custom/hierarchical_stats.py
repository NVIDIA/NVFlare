# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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

from pathlib import Path

import pandas as pd

from nvflare.apis.fl_context import FLContext
from nvflare.app_opt.statistics.df.df_core_statistics import DFStatisticsCore


class HierarchicalStats(DFStatisticsCore):
    """Load one university's records and use the standard DataFrame statistics."""

    def __init__(self):
        super().__init__()
        self.data_root_dir = "/tmp/nvflare/data/hierarchical_stats/"

    def load_data(self, fl_ctx: FLContext) -> dict[str, pd.DataFrame]:
        client_name = fl_ctx.get_identity_name()
        self.log_info(fl_ctx, f"Load data for client {client_name}")
        csv_file = Path(self.data_root_dir) / client_name / f"{client_name}.csv"
        df = pd.read_csv(csv_file, sep=r"\s*,\s*", engine="python", na_values="?")
        return {"default_set": df}

    def initialize(self, fl_ctx: FLContext):
        self.data = self.load_data(fl_ctx)
