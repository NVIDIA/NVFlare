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

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from nvflare.app_common.abstract.statistics_spec import Bin, BinRange, DataType
from nvflare.app_common.statistics.numeric_stats import accumulate_hists
from nvflare.app_common.statistics.numpy_utils import dtype_to_data_type, get_std_histogram_buckets
from nvflare.app_opt.statistics.df.df_core_statistics import DFStatisticsCore


class TestDtypeToDataType:
    @pytest.mark.parametrize("dtype", [np.dtype("float32"), np.dtype("float64")])
    def test_float_dtypes(self, dtype):
        assert dtype_to_data_type(dtype) == DataType.FLOAT

    @pytest.mark.parametrize("dtype", [np.dtype("int32"), np.dtype("int64"), np.dtype("uint8")])
    def test_int_dtypes(self, dtype):
        assert dtype_to_data_type(dtype) == DataType.INT

    def test_bool_dtype(self):
        assert dtype_to_data_type(np.dtype("bool")) == DataType.INT

    def test_datetime_dtype(self):
        assert dtype_to_data_type(np.dtype("datetime64[ns]")) == DataType.DATETIME

    def test_timedelta_dtype(self):
        assert dtype_to_data_type(np.dtype("timedelta64[ns]")) == DataType.DATETIME

    def test_object_dtype(self):
        assert dtype_to_data_type(np.dtype("object")) == DataType.STRING

    def test_pandas_string_dtype(self):
        # pd.StringDtype has no .char attribute — this is the pandas 3.0 breaking case
        assert dtype_to_data_type(pd.StringDtype()) == DataType.STRING

    def test_pandas_string_dtype_inferred_from_series(self):
        # Simulate pandas 3.0 behavior where read_csv infers string columns as StringDtype
        s = pd.array(["a", "b", "c"], dtype=pd.StringDtype())
        assert dtype_to_data_type(s.dtype) == DataType.STRING

    def test_pandas_nullable_int_dtype(self):
        # pd.Int64Dtype is a nullable ExtensionDtype — must map to INT, not STRING
        assert dtype_to_data_type(pd.Int64Dtype()) == DataType.INT

    def test_pandas_nullable_float_dtype(self):
        # pd.Float64Dtype is a nullable ExtensionDtype — must map to FLOAT, not STRING
        assert dtype_to_data_type(pd.Float64Dtype()) == DataType.FLOAT

    def test_pandas_nullable_bool_dtype(self):
        # pd.BooleanDtype is a nullable ExtensionDtype — must map to INT, not STRING
        assert dtype_to_data_type(pd.BooleanDtype()) == DataType.INT


class TestSharedHistogramGrid:
    def test_explicit_edges_define_the_range_without_separate_bounds(self):
        edges = np.array([0.0, 0.75, 1.0])
        values = np.array([-1.0, 0.6, 0.75, 1.0, 2.0])
        buckets = get_std_histogram_buckets(values, num_bins=2, bin_edges=edges)
        assert buckets == [Bin(0.0, 0.75, 1), Bin(0.75, 1.0, 2)]

    @pytest.mark.parametrize(
        "num_bins,br",
        [
            (1, BinRange(-1, 1)),
            (3, BinRange(-1, 1)),
            (64, BinRange(-1, 1)),
            (64, BinRange(0, 64 * np.finfo(float).tiny)),
        ],
    )
    def test_float64_uses_equal_width_counting(self, num_bins, br):
        edges = np.histogram_bin_edges(np.empty(0), bins=num_bins, range=br)
        nums = np.concatenate((np.nextafter(edges, -np.inf), edges, np.nextafter(edges, np.inf)))
        counts, _ = np.histogram(nums, bins=edges)

        with patch.object(np, "histogram", wraps=np.histogram) as histogram:
            buckets = get_std_histogram_buckets(nums, num_bins, br)
        histogram.assert_called_once()
        kwargs = histogram.call_args.kwargs
        assert isinstance(kwargs["bins"], (int, np.integer)) and kwargs["bins"] == num_bins
        assert kwargs["range"] == br
        assert all(type(bound) is float for bound in kwargs["range"])
        np.testing.assert_array_equal([b.sample_count for b in buckets], counts)
        assert np.asarray([b.low_value for b in buckets]).tobytes() == edges[:-1].tobytes()
        assert np.asarray([b.high_value for b in buckets]).tobytes() == edges[1:].tobytes()

    def test_sample_position_underflow_preserves_histogram(self):
        nums = np.array([0.0, 1e-300, 1.0, 1e100])
        stats = DFStatisticsCore()
        stats.data = {"train": pd.DataFrame({"value": nums})}
        with np.errstate(under="raise"):
            policy = np.geterr()
            edges = np.histogram_bin_edges(np.empty(0), bins=2, range=(0.0, 1e100))
            counts, _ = np.histogram(nums, bins=edges)
            buckets = stats.histogram("train", "value", 2, 0.0, 1e100).bins
            assert np.geterr() == policy
        np.testing.assert_array_equal([b.sample_count for b in buckets], counts)
        assert np.asarray([b.low_value for b in buckets]).tobytes() == edges[:-1].tobytes()
        assert np.asarray([b.high_value for b in buckets]).tobytes() == edges[1:].tobytes()

    @pytest.mark.parametrize(
        "dtype,br,num_bins",
        [
            (np.float32, BinRange(-1, 1), 3),
            (np.int64, BinRange(-1, 1), 3),
            (np.dtype("f8").newbyteorder("S"), BinRange(-1, 1), 3),
            (np.float64, BinRange(1, 1), 3),
            (np.float64, BinRange(-1e308, 1e308), 1),
            (np.float64, BinRange(1, np.nextafter(1.0, np.inf)), 3),
            (np.float64, BinRange(0, 90 * np.nextafter(0.0, 1.0)), 64),
        ],
    )
    def test_explicit_grid_fallback(self, dtype, br, num_bins):
        nums = np.array([br.min_value, -1 / 3, 0, br.max_value], dtype=dtype)
        with np.errstate(over="ignore", invalid="ignore"):
            try:
                edges = np.histogram_bin_edges(np.empty(0), bins=num_bins, range=br)
            except ValueError:
                # Newer NumPy rejects repeated edges during grid construction.
                with patch.object(np, "histogram", wraps=np.histogram) as histogram, pytest.raises(ValueError):
                    get_std_histogram_buckets(nums, num_bins, br)
                histogram.assert_not_called()
                return
            counts, _ = np.histogram(nums, bins=edges)
            with patch.object(np, "histogram", wraps=np.histogram) as histogram:
                buckets = get_std_histogram_buckets(nums, num_bins, br)
        histogram.assert_called_once()
        np.testing.assert_array_equal(histogram.call_args.kwargs["bins"], edges)
        np.testing.assert_array_equal([b.sample_count for b in buckets], counts)
        np.testing.assert_array_equal([b.low_value for b in buckets], edges[:-1])
        np.testing.assert_array_equal([b.high_value for b in buckets], edges[1:])

    def test_float32_bounds_preserve_shared_grid(self):
        br = BinRange(np.float32(-1), np.float32(1))
        edges = np.histogram_bin_edges(np.empty(0), bins=3, range=br)
        nums = np.nextafter(edges, -np.inf)
        counts, _ = np.histogram(nums, bins=edges)
        buckets = get_std_histogram_buckets(nums, 3, br)
        np.testing.assert_array_equal([b.sample_count for b in buckets], counts)
        np.testing.assert_array_equal([b.high_value for b in buckets], edges[1:])

    @pytest.mark.parametrize(
        "br,num_bins", [(BinRange(-np.inf, 1), 3), (BinRange(0, np.nan), 3), (BinRange(2, 1), 3), (BinRange(0, 1), 0)]
    )
    def test_invalid_shared_grid_rejected_before_counting(self, br, num_bins):
        with patch.object(np, "histogram", wraps=np.histogram) as histogram, pytest.raises(ValueError):
            get_std_histogram_buckets(np.empty(0), num_bins, br)
        histogram.assert_not_called()


class TestHistogramInfinityCounts:
    @pytest.mark.parametrize(
        "values,num_bins",
        [
            ([-1.0, 0.0, 1.0], 3),
            ([-np.inf, -np.inf, 0.0], 3),
            ([0.0, np.inf, np.inf], 3),
            ([-np.inf, 0.0, np.inf], 3),
            ([-np.inf, 0.0, np.inf], 1),
            ([-np.inf, np.inf], 1),
            ([np.nan, -np.inf, 0.0, np.inf], 3),
            ([-2.0, -1.0, 0.0, 1.0, 2.0], 3),
            ([], 3),
        ],
    )
    def test_infinities_counted_once_in_edge_buckets(self, values, num_bins):
        # A read-only strided view verifies that input data is not modified.
        backing = np.repeat(np.asarray(values, dtype=np.float64), 2)
        nums = backing[::2]
        nums.setflags(write=False)
        counts, edges = np.histogram(nums[np.isfinite(nums)], bins=num_bins, range=(-1.0, 1.0))
        counts[0] += np.isneginf(nums).sum()
        counts[-1] += np.isposinf(nums).sum()
        expected_edges = edges.copy()
        if np.isneginf(nums).any():
            expected_edges[0] = -np.inf
        if np.isposinf(nums).any():
            expected_edges[-1] = np.inf

        buckets = get_std_histogram_buckets(nums, num_bins, BinRange(-1.0, 1.0))
        assert len(buckets) == num_bins
        np.testing.assert_array_equal([b.sample_count for b in buckets], counts)
        np.testing.assert_array_equal([b.low_value for b in buckets], expected_edges[:-1])
        np.testing.assert_array_equal([b.high_value for b in buckets], expected_edges[1:])
        assert sum(b.sample_count for b in buckets) == sum(counts)
        np.testing.assert_array_equal(nums, values)

    @pytest.mark.parametrize("num_bins", [1, 3])
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize(
        "client_values",
        [
            ([-np.inf, 0.0], [-np.inf, 0.0, np.inf]),
            ([-1.0, 0.0, 1.0], [-np.inf, 0.0, np.inf]),
            ([0.0, np.inf], [-np.inf, 0.0]),
        ],
    )
    def test_global_histogram_with_mixed_infinite_boundaries(self, num_bins, reverse, client_values):
        # Clients may emit different outer boundaries for the same explicit
        # range, depending on which signs of infinity occur locally.
        clients = list(reversed(client_values)) if reverse else client_values
        global_histograms = {}
        expected_counts = np.zeros(num_bins, dtype=np.int64)
        for values in clients:
            stats = DFStatisticsCore()
            stats.data = {"train": pd.DataFrame({"value": values})}
            local_hist = stats.histogram("train", "value", num_bins, -1.0, 1.0)
            global_histograms = accumulate_hists({"train": {"value": local_hist}}, global_histograms)

            nums = np.asarray(values)
            counts = np.histogram(nums[np.isfinite(nums)], bins=num_bins, range=(-1.0, 1.0))[0]
            counts[0] += np.isneginf(nums).sum()
            counts[-1] += np.isposinf(nums).sum()
            expected_counts += counts

        bins = global_histograms["train"]["value"].bins
        assert len(bins) == num_bins
        np.testing.assert_array_equal([b.sample_count for b in bins], expected_counts)
        assert sum(b.sample_count for b in bins) == sum(len(v) for v in clients)
        if any(-np.inf in v for v in clients):
            assert bins[0].low_value == -np.inf
        if any(np.inf in v for v in clients):
            assert bins[-1].high_value == np.inf

    def test_dataframe_and_global_histogram_preserve_sample_count(self):
        global_histograms = {}
        expected_count = 0
        for values in ([-np.inf, 0.0, np.inf], [-np.inf, -0.5, 0.5, np.inf, np.nan]):
            statistics = DFStatisticsCore()
            statistics.data = {"train": pd.DataFrame({"value": values})}
            original = statistics.data["train"].copy(deep=True)
            histogram = statistics.histogram("train", "value", 3, -1.0, 1.0)
            expected_count += statistics.count("train", "value")
            global_histograms = accumulate_hists({"train": {"value": histogram}}, global_histograms)
            pd.testing.assert_frame_equal(statistics.data["train"], original)

        buckets = global_histograms["train"]["value"].bins
        assert len(buckets) == 3
        assert sum(b.sample_count for b in buckets) == expected_count == 7
        assert [b.sample_count for b in buckets] == [3, 1, 3]
