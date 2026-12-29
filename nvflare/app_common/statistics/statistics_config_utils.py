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

from typing import List, Optional, Sequence

import numpy as np

from nvflare.app_common.app_constant import StatisticsConstants as StC

DEFAULT_PRECISION = 4


def native_scalar(value):
    """Convert NumPy scalars to Python values without casting integer counts or edges to floats."""
    return value.item() if isinstance(value, np.generic) else value


def round_statistic(value, precision: int):
    """Use Python rounding for both NumPy and native scalars at the requested report precision."""
    return round(native_scalar(value), precision)


def get_histogram_edges(num_bins: int, bin_range: Sequence[float]) -> np.ndarray:
    """Derive the same grid on the server and executor regardless of the site's sample dtype."""
    return np.histogram_bin_edges(np.empty(0, dtype=np.float64), bins=num_bins, range=tuple(bin_range))


def validate_histogram_edges(bin_edges: np.ndarray, num_bins: int) -> np.ndarray:
    """Return the counting grid after checking it, before extending outer edges to infinity."""
    bin_edges = np.asarray(bin_edges)
    if (
        num_bins < 1
        or bin_edges.shape != (num_bins + 1,)
        or not np.all(np.isfinite(bin_edges))
        or not np.all(bin_edges[1:] > bin_edges[:-1])
    ):
        raise ValueError(f"Expected {num_bins + 1} finite, strictly increasing histogram edges")
    return bin_edges


def get_feature_bin_range(feature_name: str, hist_config: dict) -> Optional[List[float]]:
    """A feature-specific configuration takes precedence over the wildcard."""
    return hist_config.get(feature_name, hist_config.get("*", {})).get(StC.STATS_BIN_RANGE)


def get_feature_num_bins(feature_name: str, hist_config: dict) -> Optional[int]:
    """Return the configured number of bins, or None for an unconfigured feature."""
    return hist_config.get(feature_name, hist_config.get("*", {})).get(StC.STATS_BINS)


def get_target_quantiles(percentile_config: dict, feature_name: str) -> list:
    if feature_name in percentile_config:
        percents = percentile_config.get(feature_name)
    elif "*" in percentile_config:
        percents = percentile_config.get("*")
    else:
        percents = []

    return percents
