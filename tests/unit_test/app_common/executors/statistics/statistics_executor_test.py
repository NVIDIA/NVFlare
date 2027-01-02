# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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


from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.apis.utils.event import fire_event_to_components
from nvflare.app_common.abstract.statistics_spec import Bin, Feature, Histogram, HistogramType, StatisticConfig
from nvflare.app_common.app_constant import StatisticsConstants as StC
from nvflare.app_common.executors.statistics.statistics_executor import StatisticsExecutor
from nvflare.app_common.executors.statistics.statistics_task_handler import StatisticsTaskHandler
from nvflare.app_common.statistics.numeric_stats import get_global_stats
from nvflare.app_common.workflows.statistics_controller import StatisticsController
from nvflare.app_opt.statistics.df.df_core_statistics import DFStatisticsCore
from nvflare.fuel.utils import fobs
from tests.unit_test.app_common.executors.statistics.mock_df_stats_executor import MockDFStatistics


class MockStatsExecutor(StatisticsTaskHandler):
    def __init__(self):
        super().__init__(generator_id="")
        self.stats_generator = None

    def initialize(self, fl_ctx: FLContext):
        self.stats_generator = MockDFStatistics(data_path="")
        self.stats_generator.initialize(None)


class TestStatisticsExecutor:
    @classmethod
    def setup_class(cls):
        print("starting class: {} execution".format(cls.__name__))
        cls.stats_executor = MockStatsExecutor()
        cls.stats_executor.initialize(None)

    def test_get_numeric_features(self):
        features: dict[str, list[Feature]] = self.stats_executor.get_numeric_features()
        assert len(features["train"]) == 1
        assert features["train"][0].feature_name == "Age"
        assert len(features["test"]) == 1

    def test_execute_task_does_not_duplicate_configured_failure_count(self):
        inputs = Shareable()
        inputs[StC.STATISTICS_TASK_KEY] = StC.STATS_1st_STATISTICS
        inputs[StC.STATS_TARGET_STATISTICS] = fobs.dumps(
            [StatisticConfig(StC.STATS_COUNT, {}), StatisticConfig(StC.STATS_FAILURE_COUNT, {})]
        )

        with (
            patch.object(self.stats_executor.stats_generator, "count", return_value=10),
            patch.object(
                self.stats_executor.stats_generator,
                "failure_count",
                wraps=self.stats_executor.stats_generator.failure_count,
            ) as failure_count,
        ):
            self.stats_executor.execute_task(StC.FED_STATS_TASK, inputs, FLContext(), Signal())

        assert failure_count.call_count == 2

    def test_execute_task_adds_missing_failure_count(self):
        inputs = Shareable()
        inputs[StC.STATISTICS_TASK_KEY] = StC.STATS_1st_STATISTICS
        inputs[StC.STATS_TARGET_STATISTICS] = fobs.dumps([StatisticConfig(StC.STATS_COUNT, {})])

        with (
            patch.object(self.stats_executor.stats_generator, "count", return_value=10),
            patch.object(
                self.stats_executor.stats_generator,
                "failure_count",
                wraps=self.stats_executor.stats_generator.failure_count,
            ) as failure_count,
        ):
            self.stats_executor.execute_task(StC.FED_STATS_TASK, inputs, FLContext(), Signal())

        assert failure_count.call_count == 2

    def test_second_round_failure_count_includes_histogram_failures(self):
        histogram_config = {"*": {"bins": 1}}
        statistic_configs = {
            StC.STATS_COUNT: {},
            StC.STATS_FAILURE_COUNT: {},
            StC.STATS_HISTOGRAM: histogram_config,
        }
        target_statistics = StatisticsController._get_target_statistics(
            statistic_configs, StC.ordered_statistics[StC.STATS_2nd_STATISTICS]
        )
        inputs = Shareable()
        inputs[StC.STATISTICS_TASK_KEY] = StC.STATS_2nd_STATISTICS
        inputs[StC.STATS_TARGET_STATISTICS] = fobs.dumps(target_statistics)
        inputs[StC.STATS_MIN] = {"train": {"Age": 0}, "test": {"Age": 0}}
        inputs[StC.STATS_MAX] = {"train": {"Age": 10}, "test": {"Age": 10}}
        failures = {"train": 0, "test": 0}

        def get_failure_count(dataset_name, feature_name):
            return failures[dataset_name]

        def get_histogram(dataset_name, feature_name, num_of_bins, min_value, max_value):
            if dataset_name == "train":
                failures[dataset_name] += 1
            return Histogram(HistogramType.STANDARD, [Bin(min_value, max_value, 3)])

        with (
            patch.object(self.stats_executor.stats_generator, "count", return_value=4),
            patch.object(self.stats_executor.stats_generator, "failure_count", side_effect=get_failure_count),
            patch.object(self.stats_executor.stats_generator, "histogram", side_effect=get_histogram),
        ):
            result = self.stats_executor.execute_task(StC.FED_STATS_TASK, inputs, FLContext(), Signal())

        statistics = fobs.loads(result[StC.STATS_2nd_STATISTICS])
        assert statistics[StC.STATS_FAILURE_COUNT]["train"]["Age"] == 1

        client_statistics = {
            StC.STATS_COUNT: {
                "site-1": statistics[StC.STATS_COUNT],
                "site-2": {"train": {"Age": 4}},
            },
            StC.STATS_FAILURE_COUNT: {
                "site-1": statistics[StC.STATS_FAILURE_COUNT],
                "site-2": {"train": {"Age": 0}},
            },
            StC.STATS_HISTOGRAM: {
                "site-1": statistics[StC.STATS_HISTOGRAM],
                "site-2": {"train": {"Age": Histogram(HistogramType.STANDARD, [Bin(0, 10, 4)])}},
            },
        }
        global_statistics = get_global_stats({}, client_statistics, StC.STATS_1st_STATISTICS, statistic_configs)
        global_statistics = get_global_stats(
            global_statistics, client_statistics, StC.STATS_2nd_STATISTICS, statistic_configs
        )

        assert global_statistics[StC.STATS_COUNT]["train"]["Age"] == 8
        assert global_statistics[StC.STATS_FAILURE_COUNT]["train"]["Age"] == 1
        assert global_statistics[StC.STATS_HISTOGRAM]["train"]["Age"].bins == [Bin(0, 10, 7)]

    def test_second_round_failure_count_includes_implicit_count_failures(self):
        inputs = Shareable()
        inputs[StC.STATISTICS_TASK_KEY] = StC.STATS_2nd_STATISTICS
        inputs[StC.STATS_TARGET_STATISTICS] = fobs.dumps([])
        failures = {"train": 0, "test": 0}

        def get_count(dataset_name, feature_name):
            failures[dataset_name] += 1
            return 4

        def get_failure_count(dataset_name, feature_name):
            return failures[dataset_name]

        with (
            patch.object(self.stats_executor.stats_generator, "count", side_effect=get_count),
            patch.object(self.stats_executor.stats_generator, "failure_count", side_effect=get_failure_count),
        ):
            result = self.stats_executor.execute_task(StC.FED_STATS_TASK, inputs, FLContext(), Signal())

        statistics = fobs.loads(result[StC.STATS_2nd_STATISTICS])
        assert statistics[StC.STATS_FAILURE_COUNT]["train"]["Age"] == 1
        assert statistics[StC.STATS_FAILURE_COUNT]["test"]["Age"] == 1

    def test_method_implementation(self):
        with pytest.raises(NotImplementedError):
            r = self.stats_executor.get_sum("train", "Age", StatisticConfig("sum", {}), None, None)

    def test_histogram_num_of_bins(self):
        hist_config = {"Age": {"bins": 5}}
        print(hist_config["Age"]["bins"])
        bins = self.stats_executor.get_number_of_bins("Age", hist_config)
        assert bins == 5
        hist_config = {"*": {"bins": 5}}
        bins = self.stats_executor.get_number_of_bins("Age", hist_config)
        assert bins == 5
        hist_config = {"Age": {"bins": 6}, "*": {"bins": 10}}
        bins = self.stats_executor.get_number_of_bins("Edu", hist_config)
        assert bins == 10
        bins = self.stats_executor.get_number_of_bins("Age", hist_config)
        assert bins == 6

        with pytest.raises(Exception) as e:
            hist_config = {}
            bins = self.stats_executor.get_number_of_bins("Age", hist_config)
        assert str(e.value) == "feature name = 'Age': missing required 'bins' config in histogram config = {}"

        with pytest.raises(Exception) as e:
            hist_config = {"Age": {"bin": 5}}
            bins = self.stats_executor.get_number_of_bins("Age", hist_config)
        assert (
            str(e.value)
            == "feature name = 'Age': missing required 'bins' config in histogram config = {'Age': {'bin': 5}}"
        )

    def test_histogram_bin_range(self):
        hist_config = {"Age": {"bins": 5, "range": [0, 120]}}
        bin_range = self.stats_executor.get_bin_range("Age", 0, 100, hist_config)
        assert bin_range == [0, 120]

        hist_config = {"*": {"bins": 5, "range": [0, 120]}}
        bin_range = self.stats_executor.get_bin_range("Age", 0, 50, hist_config)
        assert bin_range == [0, 120]

        hist_config = {"*": {"bins": 5}}
        bin_range = self.stats_executor.get_bin_range("Age", 0, 50, hist_config)
        assert bin_range == [0, 50]
        hist_config = {"*": {"bins": 5}, "Age": {"bins": 10}}
        bin_range = self.stats_executor.get_bin_range("Age", 0, 50, hist_config)
        assert bin_range == [0, 50]

    def test_histogram(self):
        hist_config = {"*": {"bins": 3}}
        inputs = Shareable()
        inputs["min"] = {"train": {"Age": 0}}
        inputs["max"] = {"train": {"Age": 50}}
        inputs["statistic_config"] = hist_config

        statistic_config = StatisticConfig("histogram", hist_config)
        histogram = self.stats_executor.get_histogram("train", "Age", statistic_config, inputs, None)
        assert histogram.hist_type == HistogramType.STANDARD
        assert len(histogram.bins) == 3


@pytest.mark.parametrize(
    "config, bounds, expected",
    [
        ({"Age": {"bins": 2, "range": [0, 1]}}, (2, 4), [0.0, 0.5, 1.0]),
        ({"*": {"bins": 2}}, (2, 4), [2.0, 3.0, 4.0]),
        ({"*": {"bins": 2}}, (2, 2), [1.5, 2.0, 2.5]),
    ],
)
def test_executor_supplies_shared_edges(config, bounds, expected):
    class Generator(MockDFStatistics):
        def histogram(self, dataset, feature, count, low, high, *, bin_edges):
            assert bin_edges.dtype == np.float64
            np.testing.assert_array_equal(bin_edges, expected)
            return Histogram(HistogramType.STANDARD, [Bin(a, b, 1) for a, b in zip(bin_edges, bin_edges[1:])])

    handler = StatisticsTaskHandler("")
    handler.stats_generator = Generator(data_path="")
    inputs = {StC.STATS_MIN: {"train": {"Age": bounds[0]}}, StC.STATS_MAX: {"train": {"Age": bounds[1]}}}
    target = StatisticConfig(StC.STATS_HISTOGRAM, config)
    result = handler.get_histogram("train", "Age", target, inputs, None)
    stats = {StC.STATS_HISTOGRAM: {"site": {"train": {"Age": result}}}}
    merged = get_global_stats(inputs, stats, StC.STATS_2nd_STATISTICS, {target.name: config})
    assert merged[StC.STATS_HISTOGRAM]["train"]["Age"].bins == result.bins


def test_executor_preserves_legacy_histogram_override_and_original_bounds():
    class Legacy(DFStatisticsCore):
        def histogram(self, dataset, feature, count, low, high):
            assert (dataset, feature, count, low, high) == ("train", "Age", 2, 2, 2)
            return Histogram(HistogramType.STANDARD, [])

    handler = StatisticsTaskHandler("")
    handler.stats_generator = Legacy()
    inputs = {StC.STATS_MIN: {"train": {"Age": 2}}, StC.STATS_MAX: {"train": {"Age": 2}}}
    target = StatisticConfig(StC.STATS_HISTOGRAM, {"*": {"bins": 2}})
    assert handler.get_histogram("train", "Age", target, inputs, None).bins == []


def test_executor_preserves_positional_only_histogram_override():
    class Legacy(DFStatisticsCore):
        def histogram(self, dataset, feature, count, low, high, bin_edges=None, /):
            assert bin_edges is None
            return Histogram(HistogramType.STANDARD, [Bin(low, high, 3)])

    handler = StatisticsTaskHandler("")
    handler.stats_generator = Legacy()
    inputs = {"min": {"train": {"Age": 1}}, "max": {"train": {"Age": 4}}}
    target = StatisticConfig("histogram", {"*": {"bins": 1}})
    assert handler.get_histogram("train", "Age", target, inputs, None).bins == [Bin(1, 4, 3)]


@pytest.mark.parametrize("inputs", [{}, {"min": {"train": {"Age": 1}}, "max": {"train": {}}}])
def test_executor_skips_counting_without_an_estimated_range(inputs):
    handler = StatisticsTaskHandler("")
    handler.stats_generator = Mock()
    target = StatisticConfig("histogram", {"*": {"bins": 2}})
    assert handler.get_histogram("train", "Age", target, inputs, None) == Histogram(HistogramType.STANDARD, [])
    handler.stats_generator.histogram.assert_not_called()


def test_executor_does_not_retry_generator_errors_without_edges():
    calls = []

    class Generator(MockDFStatistics):
        def histogram(self, dataset, feature, count, low, high, *, bin_edges=None):
            calls.append(bin_edges)
            raise TypeError("generator error")

    handler = StatisticsTaskHandler("")
    handler.stats_generator = Generator(data_path="")
    inputs = {StC.STATS_MIN: {"train": {"Age": 0}}, StC.STATS_MAX: {"train": {"Age": 1}}}
    target = StatisticConfig(StC.STATS_HISTOGRAM, {"*": {"bins": 2}})
    with pytest.raises(TypeError, match="generator error"):
        handler.get_histogram("train", "Age", target, inputs, None)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], [0.0, 0.5, 1.0])


def test_dataframe_generator_counts_on_supplied_edges():
    generator = DFStatisticsCore()
    generator.data = {"train": pd.DataFrame({"x": [0.25, 0.6, 1.0, np.inf]})}
    edges = np.array([0.0, 0.75, 1.0])
    result = generator.histogram("train", "x", 2, 0.0, 1.0, bin_edges=edges)
    assert result.bins == [Bin(0.0, 0.75, 2), Bin(0.75, np.inf, 2)]
    np.testing.assert_array_equal(edges, [0.0, 0.75, 1.0])


def test_job_event_dispatch_records_statistics_finalization_failure():
    executor = StatisticsExecutor("statistics")
    executor.task_handler = Mock()
    error = ValueError("statistics cleanup failed")
    executor.task_handler.finalize.side_effect = error
    context = FLContext()
    fire_event_to_components(EventType.END_RUN, [executor], context)
    executor.task_handler.finalize.assert_called_once_with(context)
    assert context.get_prop(FLContextKey.EXCEPTIONS)[executor.name] is error
