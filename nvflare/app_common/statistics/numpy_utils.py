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

import json
from typing import List, Optional

import numpy as np
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_float_dtype, is_integer_dtype

from nvflare.app_common.abstract.statistics_spec import Bin, BinRange, DataType
from nvflare.app_common.statistics.statistics_config_utils import get_histogram_edges, validate_histogram_edges


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)


def dtype_to_data_type(dtype) -> DataType:
    # Use pandas type-checking functions so that both numpy dtypes and pandas
    # nullable ExtensionDtypes (Int64Dtype, Float64Dtype, BooleanDtype, StringDtype, …)
    # are classified correctly.
    if is_float_dtype(dtype):
        return DataType.FLOAT
    elif is_bool_dtype(dtype):
        # is_bool must be checked before is_integer because BooleanDtype satisfies both
        return DataType.INT
    elif is_integer_dtype(dtype):
        return DataType.INT
    elif is_datetime64_any_dtype(dtype) or (
        hasattr(dtype, "kind") and dtype.kind == "m"  # np.timedelta64 has kind "m"
    ):
        return DataType.DATETIME
    else:
        return DataType.STRING


def get_std_histogram_buckets(
    nums: np.ndarray, num_bins: int = 10, br: Optional[BinRange] = None, *, bin_edges: Optional[np.ndarray] = None
):
    """Count on the executor's grid, or derive it from the range for direct callers."""
    if bin_edges is not None:
        bin_edges = validate_histogram_edges(bin_edges, num_bins)
        if br is None:
            br = BinRange(bin_edges[0], bin_edges[-1])
    num_posinf = len(nums[np.isposinf(nums)])
    num_neginf = len(nums[np.isneginf(nums)])
    if br:
        buckets = bin_edges if bin_edges is not None else get_histogram_edges(num_bins, br)
        equal_width = nums.dtype == np.dtype(np.float64) and isinstance(num_bins, (int, np.integer))
        if equal_width:
            low, high = float(br.min_value), float(br.max_value)
            span = high - low
            # Subnormal steps can round enough to put the computed index several bins off.
            # NumPy scalar bounds can also give linspace a different working precision.
            equal_width = (
                np.isfinite(span)
                and span / int(num_bins) >= np.finfo(np.float64).tiny
                and buckets.dtype == np.float64
                and np.all(buckets[1:] > buckets[:-1])
                and np.array_equal(buckets, np.linspace(low, high, int(num_bins) + 1))
            )
        if equal_width:
            # A normalized sample position can underflow to zero within the first bin.
            with np.errstate(under="ignore"):
                counts, _ = np.histogram(nums, bins=num_bins, range=(low, high))
        else:
            counts, _ = np.histogram(nums, bins=buckets)
    else:
        counts, buckets = np.histogram(nums, bins=num_bins)

    histogram_buckets: List[Bin] = []
    for bucket_count in range(len(counts)):
        # Add any negative or positive infinities to the first and last
        # buckets in the histogram.
        bucket_low_value = buckets[bucket_count]
        bucket_high_value = buckets[bucket_count + 1]
        bucket_sample_count = counts[bucket_count]
        if bucket_count == 0 and num_neginf > 0:
            bucket_low_value = float("-inf")
            bucket_sample_count += num_neginf
        if bucket_count == len(counts) - 1 and num_posinf > 0:
            bucket_high_value = float("inf")
            bucket_sample_count += num_posinf

        histogram_buckets.append(
            Bin(low_value=bucket_low_value, high_value=bucket_high_value, sample_count=bucket_sample_count)
        )

    return histogram_buckets
