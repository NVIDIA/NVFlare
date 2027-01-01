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
import copy
import itertools
import json
import sys
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from nvflare.apis.fl_context import FLContext
from nvflare.app_common.abstract.statistics_spec import StatisticConfig
from nvflare.app_common.app_constant import StatisticsConstants
from nvflare.app_common.executors.statistics.statistics_task_handler import StatisticsTaskHandler
from nvflare.app_opt.statistics import quantile_stats
from nvflare.app_opt.statistics.df import df_core_statistics
from nvflare.app_opt.statistics.df.df_core_statistics import DFStatisticsCore
from nvflare.app_opt.statistics.quantile_stats import compute_quantiles, get_quantiles, merge_quantiles

try:
    from fastdigest import TDigest

    TDIGEST_AVAILABLE = True
except ImportError:
    TDIGEST_AVAILABLE = False

TDIGEST_AVAILABLE = TDIGEST_AVAILABLE and sys.platform != "darwin"


class MockDFStats(DFStatisticsCore):
    def __init__(self, given_median: int):
        super().__init__()
        self.median = given_median
        self.data = {"train": None}

    def initialize(self, fl_ctx: FLContext):
        self.load_data()

    def load_data(self):
        data = np.concatenate(
            (np.arange(0, self.median), [self.median], np.arange(self.median + 1, self.median * 2 + 1))
        )

        # Shuffle the data to make it unordered
        np.random.shuffle(data)

        # Create the DataFrame
        df = pd.DataFrame(data, columns=["Feature"])
        self.data = {"train": df}


class MockDFStats2(DFStatisticsCore):
    def __init__(self, data_array: list[int]):
        super().__init__()
        self.raw_data = data_array
        self.data = {"train": None}

    def initialize(self, fl_ctx: FLContext):
        self.load_data()

    def load_data(self):
        # Create the DataFrame
        df = pd.DataFrame(self.raw_data, columns=["Feature"])
        self.data = {"train": df}


class TestQuantile:
    @pytest.mark.parametrize("value, precision, expected", [(0.015, 2, 0.01), (1.23456789, 6, 1.234568)])
    def test_site_and_global_quantiles_use_configured_precision(self, monkeypatch, value, precision, expected):
        digest = Mock()
        digest.quantile.return_value = np.float64(value)
        digest.to_dict.return_value = {"mean": value}
        monkeypatch.setattr(df_core_statistics, "optional_import", lambda *a, **kw: (Mock(return_value=digest), True))
        monkeypatch.setattr(quantile_stats, "TDIGEST_AVAILABLE", True)
        handler = StatisticsTaskHandler("generator", precision=precision)
        handler.stats_generator = MockDFStats2([value])
        handler.stats_generator.load_data()
        config = StatisticConfig(StatisticsConstants.STATS_QUANTILE, {"Feature": [0.5]})
        site = handler.get_quantiles_and_centroids("train", "Feature", config, None, None)
        aggregated = compute_quantiles({"train": {"Feature": digest}}, config.config, precision)

        assert site[StatisticsConstants.STATS_QUANTILE][0.5] == aggregated["train"]["Feature"][0.5] == expected
        assert site[StatisticsConstants.STATS_DIGEST_COORD] == {"mean": value}

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest is not installed")
    @pytest.mark.parametrize("client_order", list(itertools.permutations(("low", "empty", "high"))))
    def test_empty_client_preserves_global_quantiles(self, client_order):
        digest_key = StatisticsConstants.STATS_DIGEST_COORD
        clients = {
            "low": {"train": {"Feature": {digest_key: TDigest([1, 2, 3]).to_dict()}}},
            "empty": {"train": {"Feature": {digest_key: {}}}},
            "high": {"train": {"Feature": {digest_key: TDigest([4, 5, 6]).to_dict()}}},
        }
        stats = {client: clients[client] for client in client_order}
        original = copy.deepcopy(stats)
        config = {StatisticsConstants.STATS_QUANTILE: {"Feature": [0.0, 0.5, 1.0]}}

        result = get_quantiles(stats, config, precision=4)

        assert result == {"train": {"Feature": {0.0: 1.0, 0.5: 3.5, 1.0: 6.0}}}
        assert stats == original

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest is not installed")
    def test_all_empty_clients_keep_unavailable_quantiles(self):
        empty = {"train": {"Feature": {StatisticsConstants.STATS_DIGEST_COORD: {}}}}
        config = {StatisticsConstants.STATS_QUANTILE: {"Feature": [0.5]}}

        assert get_quantiles({"a": empty, "b": empty}, config, precision=4) == {"train": {"Feature": {0.5: None}}}

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest is not installed")
    @pytest.mark.parametrize("dtype", ["float32", "float64", "Float64", "Int64"])
    def test_missing_values_are_skipped(self, dtype):
        complete = MockDFStats2(pd.array([1, 2, 3, 4, 5], dtype=dtype))
        missing = MockDFStats2(pd.array([None, 1, 2, None, 3, 4, 5, None], dtype=dtype))
        config = StatisticConfig(StatisticsConstants.STATS_QUANTILE, {"Feature": [0.25, 0.5, 0.75]})
        sites = []
        for generator in (complete, missing):
            generator.load_data()
            handler = StatisticsTaskHandler("generator")
            handler.stats_generator = generator
            sites.append(handler.get_quantiles_and_centroids("train", "Feature", config, None, None))

        assert sites[0] == sites[1]
        assert sites[1][StatisticsConstants.STATS_QUANTILE] == {0.25: 2.0, 0.5: 3.0, 0.75: 4.0}

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest is not installed")
    @pytest.mark.parametrize("dtype", ["float64", "Float64", "Int64"])
    def test_site_with_only_missing_values_is_ignored(self, dtype):
        config = StatisticConfig(StatisticsConstants.STATS_QUANTILE, {"Feature": [0.5]})
        stats = {}
        for site, data in {"site-1": [1, 2, 3], "site-2": [None, None]}.items():
            generator = MockDFStats2(pd.array(data, dtype=dtype))
            generator.load_data()
            handler = StatisticsTaskHandler("generator")
            handler.stats_generator = generator
            stats[site] = {
                "train": {"Feature": handler.get_quantiles_and_centroids("train", "Feature", config, None, None)}
            }

        assert stats["site-2"]["train"]["Feature"] == {
            StatisticsConstants.STATS_QUANTILE: {},
            StatisticsConstants.STATS_DIGEST_COORD: {},
        }
        assert get_quantiles(stats, {config.name: config.config}, precision=4) == {"train": {"Feature": {0.5: 2.0}}}

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest is not installed")
    def test_tdigest1(self):
        # Small dataset
        data = [1, 2, 3, 4, 5]
        fd = TDigest(data)

        # Insert values
        np_data = pd.Series(data)

        assert fd.quantile(0.25) == np_data.quantile(0.25)
        assert fd.quantile(0.5) == np_data.quantile(0.5)
        assert fd.quantile(0.75) == np_data.quantile(0.75)

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest is not installed")
    def test_tdigest2(self):
        # Small dataset
        data = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
        fd = TDigest(data)
        # Insert values
        np_data = pd.Series(data)

        assert fd.quantile(0.25) == np_data.quantile(0.25)
        assert fd.quantile(0.5) == np_data.quantile(0.5)
        assert fd.quantile(0.75) == np_data.quantile(0.75)

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest is not installed")
    def test_tdigest3(self):
        # Small dataset
        data = [-50.0, -40.4, -30.3, -20.3, -10.1, 0, 1.1, 2.2, 3.3, 4.4, 5.5]
        fd = TDigest(data)

        np_data = pd.Series(data)

        assert round(fd.quantile(0.25), 2) == np_data.quantile(0.25)
        assert round(fd.quantile(0.5), 2) == np_data.quantile(0.5)
        assert round(fd.quantile(0.75), 2) == np_data.quantile(0.75)

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest is not installed")
    def test_tdigest4(self):
        # Small dataset
        data = [-5, -4, -3, -2, -1, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        fd = TDigest(data)

        np_data = pd.Series(data)

        assert round(fd.quantile(0.25), 2) == np_data.quantile(0.25)
        assert round(fd.quantile(0.5), 2) == np_data.quantile(0.5)
        assert round(fd.quantile(0.75), 2) == np_data.quantile(0.75)

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest is not installed")
    def test_tdigest5(self):
        # Small dataset
        data1 = [x for x in range(-5, 0)]
        data2 = [x * 1.0 for x in range(0, 6)]
        data = data1 + data2
        fd = TDigest(data)

        assert fd.quantile(0.5) == 0
        assert fd.quantile(0.1) == -4
        assert fd.quantile(0.9) == 4

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest is not installed")
    def test_tdigest6(self):
        # Small dataset
        data1 = [x for x in range(-10000, 0)]
        data2 = [x * 1.0 for x in range(0, 10000 + 1)]
        fd = TDigest(data1)
        merged_fd = fd.merge(TDigest(data2))

        fdx = TDigest(data1 + data2)

        np_data = pd.Series(data1 + data2)

        assert fdx.quantile(0.5) == np_data.quantile(0.5)
        assert merged_fd.quantile(0.5) == np_data.quantile(0.5)

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest is not installed")
    def test_tdigest7(self):
        median = 10
        data = np.concatenate((np.arange(0, median), [median], np.arange(median + 1, median * 2 + 1)))
        # Shuffle the data to make it unordered
        np.random.shuffle(data)

        fd = TDigest(data)

        v = fd.quantile(0.5)

        print(sorted(data), v, median)

        assert v == median

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest is not installed")
    def test_tdigest8(self):

        median = 10
        data = np.concatenate((np.arange(0, median), [median], np.arange(median + 1, median * 2 + 1)))
        # Shuffle the data to make it unordered
        np.random.shuffle(data)
        data1 = [0, 1, 2, 3, 4, 5]
        data2 = [100, 110, 120, 130, 140, 150]

        fd1 = TDigest(data1)
        fd2 = TDigest(data2)

        fd = TDigest(data)

        fd.merge(fd1)
        fd.merge(fd2)

        v = fd.quantile(0.5)

        print(sorted(data), v, median)

        assert v == median

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest is not installed")
    def test_tdigest_merge_serde(self):

        median = 10
        data = np.concatenate((np.arange(0, median), [median], np.arange(median + 1, median * 2 + 1)))
        # Shuffle the data to make it unordered
        np.random.shuffle(data)
        data1 = [0, 1, 2, 3, 4, 5]
        data2 = [100, 110, 120, 130, 140, 150]

        fd1 = TDigest(data1)
        fd2 = TDigest(data2)

        fd = TDigest(data)

        fd.merge(fd1.from_dict(fd1.to_dict()))
        fd.merge(fd2.from_dict(fd2.to_dict()))

        v = fd.quantile(0.5)

        print(sorted(data), v, median)

        assert v == median

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest is not installed")
    def test_tdigest_compress(self):

        digest = TDigest(range(101))
        print(f"Before: {len(digest)} centroids")

        before_median = digest.quantile(0.5)
        before_25 = digest.quantile(0.25)
        before_75 = digest.quantile(0.75)

        digest.compress(10)  # compress to 10 (or fewer) centroids

        print(f" After: {len(digest)} centroids")

        print(json.dumps(digest.to_dict(), indent=2))

        after_median = digest.quantile(0.5)
        after_25 = digest.quantile(0.25)
        after_75 = digest.quantile(0.75)

        assert before_median == after_median
        assert before_25 == after_25
        assert before_75 == after_75
        assert len(digest) == 10

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest is not installed")
    def test_percentile_metrics(self):
        stats_generator = MockDFStats(given_median=100)
        stats_generator.load_data()
        percentiles = stats_generator.quantiles("train", "Feature", percents=[0.5])
        result = percentiles.get(StatisticsConstants.STATS_QUANTILE)
        digest_dict = percentiles.get(StatisticsConstants.STATS_DIGEST_COORD)
        assert digest_dict is not None
        assert result is not None
        print(sorted(stats_generator.data["train"]["Feature"]))

        assert result.get(0.5) == stats_generator.median

    @pytest.mark.skipif(not TDIGEST_AVAILABLE, reason="fastdigest package not installed")
    def test_percentile_metrics_aggregation(self):
        stats_generators = [
            MockDFStats2(data_array=[0, 1, 2, 3, 4, 5, 6]),
            MockDFStats(given_median=10),
            MockDFStats2(data_array=[100, 110, 120, 130, 140, 150, 160]),
        ]
        global_digest = {}
        for g in stats_generators:  # each site/client
            g.load_data()
            local_quantiles = g.quantiles("train", "Feature", percents=[0.5])
            local_metrics = {"train": {"Feature": local_quantiles}}
            global_digest = merge_quantiles(local_metrics, global_digest)

        result = compute_quantiles(global_digest, {"Feature": [0.5]}, 2)

        expected_median = 10
        assert result["train"]["Feature"].get(0.5) == expected_median
