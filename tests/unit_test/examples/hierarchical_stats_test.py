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

import runpy
from pathlib import Path

import pytest

from nvflare.apis.fl_constant import ReservedKey
from nvflare.apis.fl_context import FLContext

EXAMPLE = Path(__file__).resolve().parents[3] / "examples/advanced/federated-statistics/hierarchical_stats"


def test_binary_counts_include_zeros_and_exclude_missing_scores(tmp_path):
    generator = runpy.run_path(str(EXAMPLE / "jobs/hierarchical_stats/app/custom/hierarchical_stats.py"))
    stats = generator["HierarchicalStats"]()
    stats.data_root_dir = str(tmp_path)
    site = "university-1"
    (tmp_path / site).mkdir()
    (tmp_path / site / f"{site}.csv").write_text(
        "Pass,Fail,Percentage\n1,0,75\n1,0,65\n0,1,43\n?,?,?\n", encoding="utf-8"
    )
    ctx = FLContext()
    ctx.set_prop(ReservedKey.IDENTITY_NAME, site, private=True, sticky=False)
    stats.initialize(ctx)

    for feature, total in (("Pass", 2), ("Fail", 1)):
        count = stats.count("default_set", feature)
        assert count == 3
        assert stats.sum("default_set", feature) == total
        assert stats.mean("default_set", feature) == pytest.approx(total / count)
        bins = stats.histogram("default_set", feature, 2, 0, 1).bins
        assert [b.sample_count for b in bins] == [count - total, total]
