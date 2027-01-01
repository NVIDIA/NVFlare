# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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

import inspect
from math import isfinite, isnan
from typing import Dict, List, Optional

from nvflare.apis.fl_constant import ReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.statistics_spec import Feature, Histogram, HistogramType, StatisticConfig, Statistics
from nvflare.app_common.abstract.task_handler import TaskHandler
from nvflare.app_common.app_constant import StatisticsConstants as StC
from nvflare.app_common.statistics.numeric_stats import filter_numeric_features
from nvflare.app_common.statistics.statisitcs_objects_decomposer import fobs_registration
from nvflare.app_common.statistics.statistics_config_utils import (
    get_feature_bin_range,
    get_feature_num_bins,
    get_histogram_edges,
    get_target_quantiles,
    native_scalar,
    round_statistic,
)
from nvflare.fuel.utils import fobs
from nvflare.security.logging import secure_format_exception


def _accepts_bin_edges(histogram, args) -> bool:
    """Opt in only when the generator declares bin_edges alongside the five existing arguments."""
    try:
        signature = inspect.signature(histogram)
        if "bin_edges" not in signature.parameters:
            return False
        signature.bind(*args, bin_edges=None)
    except (TypeError, ValueError):
        return False
    return True


class StatisticsTaskHandler(TaskHandler):
    """
    StatisticsTaskHandler is to be used together with StatisticsExecutor.

    StatisticsExecutor is client-side executor that perform local statistics generation and communication to
    FL Server global statistics controller. The actual local statistics calculation would delegate to
    Statistics spec implementor.

    """

    def __init__(self, generator_id: str, precision: int = StC.DEFAULT_PRECISION):
        super().__init__(generator_id, Statistics)
        self.stats_generator: Optional[Statistics] = None
        self.precision = precision
        fobs_registration()

    def initialize(self, fl_ctx: FLContext):
        super().initialize(fl_ctx)
        self.stats_generator = self.local_comp

    def execute_task(self, task_name: str, shareable: Shareable, fl_ctx: FLContext, abort_signal: Signal) -> Shareable:
        client_name = fl_ctx.get_identity_name()
        self.log_info(fl_ctx, f"Executing task '{task_name}' for client: '{client_name}'")
        result = Shareable()
        statistics_result = {}
        if task_name == StC.FED_STATS_PRE_RUN:
            # initial handshake
            target_statistics: List[StatisticConfig] = fobs.loads(shareable.get(StC.STATS_TARGET_STATISTICS))
            return self.pre_run(target_statistics)

        elif task_name == StC.FED_STATS_TASK:
            ds_features = self.get_numeric_features()
            statistics_task = shareable.get(StC.STATISTICS_TASK_KEY)
            target_statistics: List[StatisticConfig] = fobs.loads(shareable.get(StC.STATS_TARGET_STATISTICS))
            target_statistic_names = [t.name for t in target_statistics]
            if StC.STATS_COUNT not in target_statistic_names:
                target_statistics.append(StatisticConfig(StC.STATS_COUNT, {}))
            if StC.STATS_FAILURE_COUNT not in target_statistic_names:
                target_statistics.append(StatisticConfig(StC.STATS_FAILURE_COUNT, {}))
            target_statistics.sort(key=lambda t: t.name == StC.STATS_FAILURE_COUNT)

            for tm in target_statistics:
                fn = self.statistic_functions()[tm.name]
                statistics_result[tm.name] = {}
                self._populate_result_statistics(statistics_result, ds_features, tm, shareable, fl_ctx, fn)

            result[StC.STATISTICS_TASK_KEY] = statistics_task
            if statistics_task == StC.STATS_1st_STATISTICS:
                result[StC.STATS_FEATURES] = fobs.dumps(ds_features)
            result[statistics_task] = fobs.dumps(statistics_result)
            return result
        else:
            raise RuntimeError(ReturnCode.TASK_UNKNOWN)

    def statistic_functions(self) -> dict:
        return {
            StC.STATS_COUNT: self.get_count,
            StC.STATS_FAILURE_COUNT: self.get_failure_count,
            StC.STATS_SUM: self.get_sum,
            StC.STATS_MEAN: self.get_mean,
            StC.STATS_STDDEV: self.get_stddev,
            StC.STATS_VAR: self.get_variance_with_mean,
            StC.STATS_HISTOGRAM: self.get_histogram,
            StC.STATS_MAX: self.get_max_value,
            StC.STATS_MIN: self.get_min_value,
            StC.STATS_QUANTILE: self.get_quantiles_and_centroids,
        }

    def _populate_result_statistics(self, statistics_result, ds_features, tm: StatisticConfig, shareable, fl_ctx, fn):
        for ds_name in ds_features:
            statistics_result[tm.name][ds_name] = {}
            features: List[Feature] = ds_features[ds_name]
            for feature in features:
                try:
                    value = fn(ds_name, feature.feature_name, tm, shareable, fl_ctx)
                    # A site without a finite bound can still count on the grid supplied in round two.
                    if value is None and tm.name in (StC.STATS_MIN, StC.STATS_MAX):
                        self.log_info(
                            fl_ctx,
                            f"Skipping {tm.name} for dataset '{ds_name}', feature '{feature.feature_name}' "
                            "because no finite bound is available.",
                        )
                        continue
                    statistics_result[tm.name][ds_name][feature.feature_name] = value
                except Exception as e:
                    self.log_exception(
                        fl_ctx,
                        f"Failed to populate result  statistics of dataset {ds_name}"
                        f" and feature {feature.feature_name} with exception: {secure_format_exception(e)}",
                    )

    def get_numeric_features(self) -> Dict[str, List[Feature]]:
        ds_features: Dict[str, List[Feature]] = self.stats_generator.features()
        return filter_numeric_features(ds_features)

    def pre_run(self, target_statistics: List[StatisticConfig]):
        feature_num_of_bins = None
        feature_bin_ranges = None
        target_statistic_keys = []
        for mc in target_statistics:
            target_statistic_keys.append(mc.name)
            if mc.name == StC.STATS_HISTOGRAM:
                hist_config = mc.config
                feature_num_of_bins = {}
                feature_bin_ranges = {}
                for feature_name in hist_config:
                    num_of_bins: int = self.get_number_of_bins(feature_name, hist_config)
                    feature_num_of_bins[feature_name] = num_of_bins
                    bin_range = get_feature_bin_range(feature_name, hist_config)
                    feature_bin_ranges[feature_name] = bin_range

        return self.stats_generator.pre_run(target_statistic_keys, feature_num_of_bins, feature_bin_ranges)

    def get_count(
        self,
        dataset_name: str,
        feature_name: str,
        statistic_configs: StatisticConfig,
        inputs: Shareable,
        fl_ctx: FLContext,
    ) -> int:

        result = self.stats_generator.count(dataset_name, feature_name)
        return result

    def get_failure_count(
        self,
        dataset_name: str,
        feature_name: str,
        statistic_configs: StatisticConfig,
        inputs: Shareable,
        fl_ctx: FLContext,
    ) -> int:

        result = self.stats_generator.failure_count(dataset_name, feature_name)
        return result

    def get_sum(
        self,
        dataset_name: str,
        feature_name: str,
        statistic_configs: StatisticConfig,
        inputs: Shareable,
        fl_ctx: FLContext,
    ) -> float:

        result = self.stats_generator.sum(dataset_name, feature_name)
        return result

    def get_mean(
        self,
        dataset_name: str,
        feature_name: str,
        statistic_configs: StatisticConfig,
        inputs: Shareable,
        fl_ctx: FLContext,
    ) -> float:
        count = self.stats_generator.count(dataset_name, feature_name)
        sum_value = self.stats_generator.sum(dataset_name, feature_name)
        if count is not None and sum_value is not None:
            mean = sum_value / count
        else:
            mean = self.stats_generator.mean(dataset_name, feature_name)
        return round_statistic(mean, self.precision)

    def get_stddev(
        self,
        dataset_name: str,
        feature_name: str,
        statistic_configs: StatisticConfig,
        inputs: Shareable,
        fl_ctx: FLContext,
    ) -> float:

        # Hierarchical variance uses the square of this value. Round only in the final report.
        return native_scalar(self.stats_generator.stddev(dataset_name, feature_name))

    def get_variance_with_mean(
        self,
        dataset_name: str,
        feature_name: str,
        statistic_configs: StatisticConfig,
        inputs: Shareable,
        fl_ctx: FLContext,
    ) -> float:
        result = None
        if StC.STATS_GLOBAL_MEAN in inputs and StC.STATS_GLOBAL_COUNT in inputs:
            global_mean = self._get_global_value_from_input(StC.STATS_GLOBAL_MEAN, dataset_name, feature_name, inputs)
            global_count = self._get_global_value_from_input(StC.STATS_GLOBAL_COUNT, dataset_name, feature_name, inputs)
            if global_mean is not None and global_count is not None:
                result = self.stats_generator.variance_with_mean(dataset_name, feature_name, global_mean, global_count)

        return result

    def get_histogram(
        self,
        dataset_name: str,
        feature_name: str,
        statistic_configs: StatisticConfig,
        inputs: Shareable,
        fl_ctx: FLContext,
    ) -> Histogram:

        if StC.STATS_MIN not in inputs or StC.STATS_MAX not in inputs:
            return Histogram(HistogramType.STANDARD, [])

        low = self._get_global_value_from_input(StC.STATS_MIN, dataset_name, feature_name, inputs)
        high = self._get_global_value_from_input(StC.STATS_MAX, dataset_name, feature_name, inputs)
        if low is None or high is None:
            return Histogram(HistogramType.STANDARD, [])

        config = statistic_configs.config
        if (isnan(low) or isnan(high)) and get_feature_bin_range(feature_name, config) is None:
            # No site supplied an estimated range. Do not invent bins for an empty feature.
            return Histogram(HistogramType.STANDARD, [])
        num_bins = self.get_number_of_bins(feature_name, config)
        bounds = self.get_bin_range(feature_name, low, high, config)
        histogram = self.stats_generator.histogram
        args = (dataset_name, feature_name, num_bins, bounds[0], bounds[1])
        if _accepts_bin_edges(histogram, args) and all(isfinite(end) for end in bounds):
            return histogram(*args, bin_edges=get_histogram_edges(num_bins, bounds))
        return histogram(*args)

    def get_max_value(
        self,
        dataset_name: str,
        feature_name: str,
        statistic_configs: StatisticConfig,
        inputs: Shareable,
        fl_ctx: FLContext,
    ) -> Optional[float]:
        """Return the configured maximum or the site's estimate before privacy filtering."""
        hist_config: dict = statistic_configs.config
        feature_bin_range = get_feature_bin_range(feature_name, hist_config)
        if feature_bin_range is not None:
            return feature_bin_range[1]
        return native_scalar(self.stats_generator.max_value(dataset_name, feature_name))

    def get_min_value(
        self,
        dataset_name: str,
        feature_name: str,
        statistic_configs: StatisticConfig,
        inputs: Shareable,
        fl_ctx: FLContext,
    ) -> Optional[float]:
        """Return the configured minimum or the site's estimate before privacy filtering."""
        hist_config: dict = statistic_configs.config
        feature_bin_range = get_feature_bin_range(feature_name, hist_config)
        if feature_bin_range is not None:
            return feature_bin_range[0]
        return native_scalar(self.stats_generator.min_value(dataset_name, feature_name))

    def get_number_of_bins(self, feature_name: str, hist_config: dict) -> int:
        num_bins = get_feature_num_bins(feature_name, hist_config)
        if not num_bins:
            raise ValueError(
                f"feature name = '{feature_name}': "
                f"missing required '{StC.STATS_BINS}' config in histogram config = {hist_config}"
            )
        return num_bins

    def get_bin_range(
        self, feature_name: str, global_min_value: float, global_max_value: float, hist_config: dict
    ) -> List[float]:

        bin_range = get_feature_bin_range(feature_name, hist_config)
        return bin_range if bin_range is not None else [global_min_value, global_max_value]

    def get_quantiles_and_centroids(
        self,
        dataset_name: str,
        feature_name: str,
        statistic_configs: StatisticConfig,
        inputs: Shareable,
        fl_ctx: FLContext,
    ) -> dict:
        percentile_config = statistic_configs.config
        target_percents = get_target_quantiles(percentile_config, feature_name)
        result = self.stats_generator.quantiles(dataset_name, feature_name, target_percents)
        if result and StC.STATS_QUANTILE in result:
            # The server merges the original digest, independently of the displayed site quantiles.
            quantiles = {p: round_statistic(v, self.precision) for p, v in result[StC.STATS_QUANTILE].items()}
            return {**result, StC.STATS_QUANTILE: quantiles}
        return result

    def _get_global_value_from_input(self, statistic_key: str, dataset_name: str, feature_name: str, inputs):
        global_value = None
        if dataset_name in inputs[statistic_key]:
            if feature_name in inputs[statistic_key][dataset_name]:
                global_value = inputs[statistic_key][dataset_name][feature_name]
            elif "*" in inputs[StC.STATS_MIN][dataset_name]:
                global_value = inputs[statistic_key][dataset_name][feature_name]

        return global_value
