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

import logging

import numpy as np
import pandas as pd
import pytest

from nvflare.apis.dxo import DXO, DataKind
from nvflare.apis.fl_context import FLContext
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.statistics_spec import Bin
from nvflare.app_common.app_constant import StatisticsConstants as StC
from nvflare.app_common.executors.statistics.statistics_task_handler import StatisticsTaskHandler
from nvflare.app_common.filters.statistics_privacy_filter import StatisticsPrivacyFilter
from nvflare.app_common.statistics.histogram_bins_cleanser import HistogramBinsCleanser
from nvflare.app_common.statistics.min_count_cleanser import MinCountCleanser
from nvflare.app_common.statistics.min_max_cleanser import AddNoiseToMinMax
from nvflare.app_common.statistics.numeric_stats import get_global_stats
from nvflare.app_common.workflows.statistics_controller import StatisticsController
from nvflare.app_opt.statistics.df.df_core_statistics import DFStatisticsCore
from nvflare.fuel.utils import fobs


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("explicit_bounds", [None, "first", "last"])
def test_histogram_estimation_uses_only_finite_samples(isolated_fobs, reverse, explicit_bounds):
    config = {"count": {}, "histogram": {"*": {"bins": 2}, "fixed": {"bins": 1, "range": [-1, 1]}}}
    if explicit_bounds:
        bounds = {"min": {}, "max": {}}
        config = bounds | config if explicit_bounds == "first" else config | bounds
    controller = StatisticsController(config, writer_id="writer")
    # Fix the noise level so the first round must expand [-2, 2] to [-2.5, 2.5].
    cleansers = [MinCountCleanser(10), AddNoiseToMinMax(0.25, 0.25), HistogramBinsCleanser(10)]
    handlers = {}
    for site, values in (("infinite", [-np.inf, np.inf]), ("mixed", [-np.inf, -2, np.nan, 2, np.inf])):
        generator = DFStatisticsCore()
        generator.data = {
            "train": pd.DataFrame({"x": values * 20, "unbounded": np.inf, "fixed": np.inf}),
            "test": pd.DataFrame({"x": [-np.inf, np.inf] * 20}),
            "small": pd.DataFrame({"x": [np.inf]}),
        }
        handlers[site] = StatisticsTaskHandler("stats")
        handlers[site].stats_generator = generator

    _run_histogram_rounds(controller, handlers, cleansers, reverse)

    stats = controller.global_statistics
    for metric, expected in (("min", -2.5), ("max", 2.5)):
        assert stats[metric]["train"]["x"] == expected
        assert "x" not in controller.client_statistics[metric]["infinite"]["train"]
        assert "unbounded" not in stats[metric]["train"]
        assert "x" not in stats[metric]["small"]
    assert stats["count"]["train"]["x"] == 120
    histograms = stats["histogram"]["train"]
    assert histograms["x"].bins == [Bin(-np.inf, 0, 60), Bin(0, np.inf, 60)]
    assert stats["histogram"]["test"]["x"].bins == [Bin(-np.inf, 0, 40), Bin(0, np.inf, 40)]
    assert histograms["unbounded"].bins == []
    assert histograms["fixed"].bins == [Bin(-1, np.inf, 140)]
    if explicit_bounds:
        report = controller._combine_all_statistics()
        assert report["fixed"]["min"][StC.GLOBAL]["train"] == -1.25
        assert report["fixed"]["max"][StC.GLOBAL]["train"] == 1.25
        assert "min" not in report["unbounded"] and "max" not in report["unbounded"]
        first_round = controller._prepare_inputs(StC.STATS_1st_STATISTICS)
        names = [t.name for t in fobs.loads(first_round[StC.STATS_TARGET_STATISTICS])]
        assert names.count("min") == names.count("max") == 1


def _run_histogram_rounds(controller, handlers, cleansers, reverse=False):
    privacy = StatisticsPrivacyFilter([])
    for task in (StC.STATS_1st_STATISTICS, StC.STATS_2nd_STATISTICS):
        inputs = controller._prepare_inputs(task)
        for site in reversed(handlers) if reverse else handlers:
            result = handlers[site].execute_task(StC.FED_STATS_TASK, inputs, FLContext(), Signal())
            filtered = privacy.filter_stats_statistics(DXO(DataKind.STATISTICS, result), site, cleansers)
            withheld = filtered.data.get(StC.STATS_WITHHELD_FEATURES)
            controller.withheld_features[site] = fobs.loads(withheld) if withheld else {}
            for metric, entries in fobs.loads(filtered.data[task]).items():
                controller.client_statistics.setdefault(metric, {})[site] = entries
        controller.global_statistics = get_global_stats(
            controller.global_statistics,
            controller.client_statistics,
            task,
            controller.statistic_configs,
            withheld_features=controller.withheld_features,
        )


@pytest.mark.parametrize("dtype", ["Float32", "Float64"])
def test_nullable_histogram_uses_non_nan_count_for_privacy(isolated_fobs, dtype):
    values = pd.Series([0] * 99 + [1], dtype=dtype)
    generator = DFStatisticsCore()
    generator.data = {
        "train": pd.DataFrame({"sparse": values / values}),
        "test": pd.DataFrame({"mixed": pd.Series([-np.inf, -2, pd.NA, 2, np.inf] * 25, dtype=dtype)}),
    }
    handler = StatisticsTaskHandler("stats")
    handler.stats_generator = generator
    controller = StatisticsController({"count": {}, "histogram": {"*": {"bins": 2}}}, writer_id="writer")
    cleansers = [MinCountCleanser(10), AddNoiseToMinMax(0.25, 0.25), HistogramBinsCleanser(10)]
    _run_histogram_rounds(controller, {"site": handler}, cleansers)

    stats = controller.client_statistics
    assert stats["count"]["site"]["train"]["sparse"] == 1
    assert controller.withheld_features["site"]["train"] == ["sparse"]
    for metric in ("min", "max", "histogram"):
        assert "sparse" not in stats[metric]["site"]["train"]
    assert stats["count"]["site"]["test"]["mixed"] == 100
    assert stats["histogram"]["site"]["test"]["mixed"].bins == [Bin(-np.inf, 0, 50), Bin(0, np.inf, 50)]


def test_explicit_bounds_explain_missing_estimates(isolated_fobs, caplog):
    generator = DFStatisticsCore()
    generator.data = {"train": pd.DataFrame({"missing": [np.nan, np.nan], "infinite": [-np.inf, np.inf], "x": [1, 2]})}
    handler = StatisticsTaskHandler("stats")
    handler.stats_generator = generator
    controller = StatisticsController({"min": {}, "max": {}}, writer_id="writer")
    inputs = controller._prepare_inputs(StC.STATS_1st_STATISTICS)
    with caplog.at_level(logging.INFO):
        result = handler.execute_task(StC.FED_STATS_TASK, inputs, FLContext(), Signal())
    stats = fobs.loads(result[StC.STATS_1st_STATISTICS])
    assert stats["min"]["train"] == {"x": 1}
    assert stats["max"]["train"] == {"x": 2}
    for name in ("missing", "infinite"):
        for metric in ("min", "max"):
            assert f"Skipping {metric} for dataset 'train', feature '{name}' because no finite bound" in caplog.text


@pytest.mark.parametrize("values", [[np.nan], [np.inf], [-np.inf], [-np.inf, np.nan, np.inf]])
def test_no_finite_samples_supply_no_bounds(values):
    generator = DFStatisticsCore()
    generator.data = {"train": pd.DataFrame({"x": values})}
    assert generator.min_value("train", "x") is None
    assert generator.max_value("train", "x") is None
    np.testing.assert_array_equal(generator.data["train"]["x"], values)


def test_nullable_arithmetic_nan_does_not_hide_a_finite_sample():
    # Arithmetic can produce an IEEE NaN outside pandas' missing-value mask.
    values = pd.Series([0, 1, 2], dtype="Float64") / pd.Series([0, 1, 0], dtype="Float64")
    generator = DFStatisticsCore()
    generator.data = {"train": pd.DataFrame({"x": values})}
    assert generator.min_value("train", "x") == 1.0
    assert generator.max_value("train", "x") == 1.0
