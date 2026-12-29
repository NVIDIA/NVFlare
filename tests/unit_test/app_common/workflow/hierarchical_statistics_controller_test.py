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

import pandas as pd
import pytest

from nvflare.apis.fl_context import FLContext
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.statistics_spec import Bin, Histogram, HistogramType
from nvflare.app_common.app_constant import StatisticsConstants as StC
from nvflare.app_common.executors.statistics.statistics_task_handler import StatisticsTaskHandler
from nvflare.app_common.statistics.hierarchical_numeric_stats import get_global_stats
from nvflare.app_common.workflows.hierarchical_statistics_controller import HierarchicalStatisticsController
from nvflare.app_opt.statistics.df.df_core_statistics import DFStatisticsCore
from nvflare.fuel.utils import fobs


def _target_names(statistic_configs: dict, statistic_task: str) -> list:
    controller = HierarchicalStatisticsController(
        statistic_configs=statistic_configs, writer_id="stats_writer", hierarchy_config="hierarchy_config.json"
    )
    controller.global_statistics = {
        StC.GLOBAL: {
            StC.STATS_COUNT: {"ds": {"f": 10}},
            StC.STATS_MEAN: {"ds": {"f": 1.5}},
        }
    }
    inputs = controller._prepare_inputs(statistic_task)
    return [t.name for t in fobs.loads(inputs[StC.STATS_TARGET_STATISTICS])]


class TestHierarchicalStatisticsController:
    @pytest.mark.parametrize(
        "statistic_configs",
        [
            {"count": {}, "sum": {}, "mean": {}, "var": {}},
            {"count": {}, "sum": {}, "mean": {}, "stddev": {}},
            {"count": {}, "sum": {}, "mean": {}, "var": {}, "stddev": {}},
        ],
    )
    def test_2nd_round_requests_var_and_stddev(self, statistic_configs):
        names = _target_names(statistic_configs, StC.STATS_2nd_STATISTICS)
        assert StC.STATS_VAR in names
        assert names.count(StC.STATS_STDDEV) == 1

    def test_stddev_not_added_in_1st_round_or_without_var(self):
        statistic_configs = {"count": {}, "sum": {}, "mean": {}, "var": {}}
        assert StC.STATS_STDDEV not in _target_names(statistic_configs, StC.STATS_1st_STATISTICS)
        assert StC.STATS_STDDEV not in _target_names({"count": {}, "sum": {}}, StC.STATS_2nd_STATISTICS)

    def test_variance_uses_unrounded_site_stddev(self, isolated_fobs):
        config = {"count": {}, "sum": {}, "mean": {}, "var": {}, "stddev": {}}
        controller = HierarchicalStatisticsController(config, writer_id="writer", precision=1)
        handler = StatisticsTaskHandler("generator", precision=1)
        handler.stats_generator = DFStatisticsCore()
        handler.stats_generator.data = {"train": pd.DataFrame({"x": [0.0, 4.0]})}
        for task in (StC.STATS_1st_STATISTICS, StC.STATS_2nd_STATISTICS):
            result = handler.execute_task(StC.FED_STATS_TASK, controller._prepare_inputs(task), FLContext(), Signal())
            for name, values in fobs.loads(result[task]).items():
                controller.client_statistics[name] = {"A": values}
            controller.global_statistics = get_global_stats(
                controller.global_statistics, controller.client_statistics, task, {"Devices": ["A"]}
            )

        # Squaring the displayed 2.8 would give 7.84 instead of the sample variance of 8.
        report = controller._combine_all_statistics()
        for level in (report["Devices"][0][StC.LOCAL], report[StC.GLOBAL]):
            assert level["var"]["train"]["x"] == 8.0
            assert level["stddev"]["train"]["x"] == 2.8

    def test_local_and_global_histograms_share_precision_across_levels_and_datasets(self):
        controller = HierarchicalStatisticsController(
            {StC.STATS_HISTOGRAM: {"x": {"bins": 2, "range": [0.0, 0.01]}}}, writer_id="writer", precision=2
        )
        sites = {}
        extended = [Bin(0.0, 0.005, 3), Bin(0.005, float("inf"), 4)]
        for site, upper in (("A", 0.01), ("B", float("inf"))):
            bins = [Bin(0.0, 0.005, 1), Bin(0.005, upper, 2)]
            sites[site] = {
                "train": {"x": Histogram(HistogramType.STANDARD, bins)},
                "test": {"x": Histogram(HistogramType.STANDARD, extended)},
            }
        controller.global_statistics = get_global_stats(
            {}, {StC.STATS_HISTOGRAM: sites}, StC.STATS_2nd_STATISTICS, {"Devices": ["A", "B"]}
        )

        report = controller._combine_all_statistics()
        for device in report["Devices"]:
            assert device[StC.LOCAL][StC.STATS_HISTOGRAM]["train"]["x"][0] == Bin(0.0, 0.005, 1)
            assert device[StC.LOCAL][StC.STATS_HISTOGRAM]["test"]["x"] == extended
        assert report[StC.GLOBAL][StC.STATS_HISTOGRAM]["train"]["x"] == [
            Bin(0.0, 0.005, 2),
            Bin(0.005, float("inf"), 4),
        ]
        assert report[StC.GLOBAL][StC.STATS_HISTOGRAM]["test"]["x"] == [
            Bin(0.0, 0.005, 6),
            Bin(0.005, float("inf"), 8),
        ]
