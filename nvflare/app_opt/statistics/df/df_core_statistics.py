# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
from abc import ABC
from math import sqrt
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from pandas.core.series import Series

from nvflare.app_common.abstract.statistics_spec import BinRange, Feature, Histogram, HistogramType, Statistics
from nvflare.app_common.app_constant import StatisticsConstants
from nvflare.app_common.statistics.numpy_utils import dtype_to_data_type, get_std_histogram_buckets
from nvflare.fuel.utils.import_utils import optional_import


def _to_python_scalar(value):
    # Nullable reductions can return pd.NA. FOBS and the aggregators expect a numeric scalar.
    if pd.isna(value):
        return float("nan")
    return value.item() if isinstance(value, np.generic) else value


def _for_reduction(series):
    # Subtracting a Python float from a low-precision Series can round the
    # global mean before centering. Widen before the arithmetic, not after it.
    dtype = getattr(series, "dtype", None)
    if isinstance(dtype, pd.SparseDtype):
        if dtype.subtype.kind == "f" and dtype.subtype.itemsize < 8:
            return series.astype(pd.SparseDtype(np.float64, dtype.fill_value))
    elif pd.api.types.is_float_dtype(dtype) and getattr(dtype, "itemsize", 8) < 8:
        return series.astype(np.float64)
    return series


def _normalize_nullable_float(series: Series) -> Series:
    # Older pandas can miss arithmetic NaNs in the nullable mask and export object arrays.
    # Use the native float dtype so the privacy count and histogram see the same samples.
    if isinstance(series.dtype, (pd.Float32Dtype, pd.Float64Dtype)):
        return series.astype(series.dtype.numpy_dtype)
    return series


def _histogram_bound(values: Series, reduce) -> Optional[float]:
    """Retry a nonfinite or missing reduction on finite samples, including nullable columns."""
    bound = reduce(values)
    if pd.isna(bound) or np.isinf(bound):
        finite = values[np.isfinite(values)]
        if finite.empty:
            return None
        bound = reduce(finite)
    return _to_python_scalar(bound)


class DFStatisticsCore(Statistics, ABC):
    def __init__(self, max_bin=None):
        # assumption: the data can be loaded and cached in the memory
        self.data: Optional[Dict[str, pd.DataFrame]] = None
        super(DFStatisticsCore, self).__init__()
        self.max_bin = max_bin

    def features(self) -> Dict[str, List[Feature]]:
        results: Dict[str, List[Feature]] = {}
        for ds_name in self.data:
            df = self.data[ds_name]
            results[ds_name] = []
            for feature_name in df:
                data_type = dtype_to_data_type(df[feature_name].dtype)
                results[ds_name].append(Feature(feature_name, data_type))

        return results

    def count(self, dataset_name: str, feature_name: str) -> int:
        df: pd.DataFrame = self.data[dataset_name]
        return _normalize_nullable_float(df[feature_name]).count()

    def sum(self, dataset_name: str, feature_name: str) -> float:
        df: pd.DataFrame = self.data[dataset_name]
        return _to_python_scalar(_for_reduction(df[feature_name]).sum())

    def mean(self, dataset_name: str, feature_name: str) -> float:

        count: int = self.count(dataset_name, feature_name)
        sum_value: float = self.sum(dataset_name, feature_name)
        return sum_value / count

    def stddev(self, dataset_name: str, feature_name: str) -> float:
        df = self.data[dataset_name]
        return _to_python_scalar(_for_reduction(df[feature_name]).std())

    def variance_with_mean(
        self, dataset_name: str, feature_name: str, global_mean: float, global_count: float
    ) -> float:
        df = self.data[dataset_name]
        centered = _for_reduction(df[feature_name]) - global_mean
        variance = (centered * centered).sum() / (global_count - 1)
        return _to_python_scalar(variance)

    def histogram(
        self,
        dataset_name: str,
        feature_name: str,
        num_of_bins: int,
        global_min_value: float,
        global_max_value: float,
        *,
        bin_edges: Optional[np.ndarray] = None,
    ) -> Histogram:

        df = self.data[dataset_name]
        feature: Series = df[feature_name]
        flattened = _normalize_nullable_float(feature).to_numpy()
        flattened = flattened[flattened != np.array(None)]
        buckets = get_std_histogram_buckets(
            flattened, num_of_bins, BinRange(global_min_value, global_max_value), bin_edges=bin_edges
        )
        return Histogram(HistogramType.STANDARD, buckets)

    def max_value(self, dataset_name: str, feature_name: str) -> Optional[float]:
        """Return the largest finite sample for range estimation, if any."""
        return _histogram_bound(self.data[dataset_name][feature_name], Series.max)

    def min_value(self, dataset_name: str, feature_name: str) -> Optional[float]:
        """Return the smallest finite sample for range estimation, if any."""
        return _histogram_bound(self.data[dataset_name][feature_name], Series.min)

    def quantiles(self, dataset_name: str, feature_name: str, percents: List) -> Dict:
        TDigest, flag = optional_import("fastdigest", name="TDigest")
        results = {}
        if not flag:
            results[StatisticsConstants.STATS_QUANTILE] = {}
            return results

        df = self.data[dataset_name]
        # Skip missing values like the other statistics do. TDigest panics on NaN, which ends the whole task.
        data = _normalize_nullable_float(df[feature_name]).dropna()
        if data.empty:
            # The server skips an empty digest when it computes the global quantiles.
            results[StatisticsConstants.STATS_QUANTILE] = {}
            results[StatisticsConstants.STATS_DIGEST_COORD] = {}
            return results

        max_bin = self.max_bin if self.max_bin else round(sqrt(len(data)))
        digest = TDigest(data)
        digest.compress(max_bin)

        results[StatisticsConstants.STATS_QUANTILE] = {p: digest.quantile(p) for p in percents}

        # Extract the Q-Digest into a dictionary
        results[StatisticsConstants.STATS_DIGEST_COORD] = digest.to_dict()
        return results
