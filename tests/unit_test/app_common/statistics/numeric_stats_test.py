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


import numpy as np
import pandas as pd
import pytest

from nvflare.app_common.abstract.statistics_spec import Bin, Histogram, HistogramType
from nvflare.app_common.app_constant import StatisticsConstants as StC
from nvflare.app_common.statistics.min_count_cleanser import MinCountCleanser
from nvflare.app_common.statistics.numeric_stats import (
    accumulate_hists,
    exclude_withheld_features,
    get_global_stats,
    get_min_or_max_values,
)
from nvflare.app_opt.statistics.df.df_core_statistics import DFStatisticsCore

TEST_CASE_1 = [
    (
        {
            "site-1": {
                "train": {
                    "Age": 630,
                    "fnlwgt": 3673746,
                    "Education-Num": 177,
                    "Capital Gain": 16258,
                    "Capital Loss": 0,
                    "Hours per week": 631,
                },
            }
        },
        {
            "train": {
                "Age": 630,
                "fnlwgt": 3673746,
                "Education-Num": 177,
                "Capital Gain": 16258,
                "Capital Loss": 0,
                "Hours per week": 631,
            }
        },
    )
]


class TestNumericStats:
    @pytest.mark.parametrize("client_stats, expected_global_stats", TEST_CASE_1)
    def test_accumulate_metrics(self, client_stats, expected_global_stats):
        from nvflare.app_common.statistics.numeric_stats import accumulate_metrics

        global_stats = {}
        for client_name in client_stats:
            global_stats = accumulate_metrics(
                metrics=client_stats[client_name], global_metrics=global_stats, precision=4
            )

        assert global_stats.keys() == expected_global_stats.keys()
        assert global_stats == expected_global_stats

    def test_get_min_or_max_values(self):
        client_statistics = {
            "site-1": {"train": {"Age": 0}, "test": {"Age": 2}},
            "site-2": {"train": {"Age": 1}, "test": {"Age": 3}},
        }

        global_statistics: dict[str, dict[str, int]] = {}
        for client in client_statistics:
            statistics = client_statistics[client]
            print("get_min_or_max_values =", global_statistics)
            global_statistics = get_min_or_max_values(statistics, global_statistics, min)

        assert global_statistics == {"test": {"Age": 0}, "train": {"Age": 0}}

        global_statistics: dict[str, dict[str, int]] = {}
        for client in client_statistics:
            statistics = client_statistics[client]
            print("get_min_or_max_values =", global_statistics)
            global_statistics = get_min_or_max_values(statistics, global_statistics, max)

        assert global_statistics == {"test": {"Age": 3}, "train": {"Age": 3}}

    @pytest.mark.parametrize(
        "edges, client_counts, expected_counts",
        [
            ([0.0, 2.5, 5.0, 7.5, 10.0], [[1, 2, 3, 4], [5, 6, 7, 8]], [6, 8, 10, 12]),
            # all edges round to 0.0 at the default precision
            ([0.0, 0.00001, 0.00002, 0.00003, 0.00004], [[0, 206, 0, 0], [0, 0, 206, 0]], [0, 206, 206, 0]),
            # same edges, both site orders
            ([0.0, 0.00002, 0.00004], [[4, 6], [1, 2]], [5, 8]),
            ([0.0, 0.00002, 0.00004], [[1, 2], [4, 6]], [5, 8]),
        ],
    )
    def test_accumulate_hists(self, edges, client_counts, expected_counts):
        global_hists = {}
        for counts in client_counts:
            bins = [Bin(low, high, count) for low, high, count in zip(edges, edges[1:], counts)]
            global_hists = accumulate_hists({"train": {"x": Histogram(HistogramType.STANDARD, bins)}}, global_hists)

        bins = global_hists["train"]["x"].bins
        assert [b.sample_count for b in bins] == expected_counts
        assert [b.low_value for b in bins] == edges[:-1]
        assert [b.high_value for b in bins] == edges[1:]

    @pytest.mark.parametrize(
        "value_range, n_bins, infinite_low, infinite_high",
        [
            ((0.1, 0.9), 4, (), ()),
            ((37.7, 37.82), 100, (), ()),
            ((0.1, 0.9), 4, ("float32",), ()),
            ((0.1, 0.9), 4, ("float32", "float64"), ()),
            ((0.1, 0.7), 2, ("float32", "float64"), ()),
            ((0.1, 0.9), 4, (), ("float64",)),
            ((0.1, 0.9), 4, ("float32",), ("float64",)),
            # float32 bins of unequal width near 1000
            ((1000.0, 1000.0002), 2, (), ()),
        ],
    )
    def test_accumulate_hists_with_float32_and_float64_edges(self, value_range, n_bins, infinite_low, infinite_high):
        edges64 = np.histogram_bin_edges(np.empty(0, dtype=np.float64), bins=n_bins, range=value_range).tolist()
        edges32 = np.histogram_bin_edges(np.empty(0, dtype=np.float32), bins=n_bins, range=value_range).tolist()
        assert edges32 != edges64
        if "float32" in infinite_low:
            edges32[0] = float("-inf")
        if "float64" in infinite_low:
            edges64[0] = float("-inf")
        if "float32" in infinite_high:
            edges32[-1] = float("inf")
        if "float64" in infinite_high:
            edges64[-1] = float("inf")
        site64 = [Bin(low, high, 1) for low, high in zip(edges64, edges64[1:])]
        site32 = [Bin(low, high, 2) for low, high in zip(edges32, edges32[1:])]
        for first, second in ((site64, site32), (site32, site64)):
            global_hists = {}
            for bins in (first, second):
                global_hists = accumulate_hists({"train": {"x": Histogram(HistogramType.STANDARD, bins)}}, global_hists)

            bins = global_hists["train"]["x"].bins
            expected_lows = [b.low_value for b in first]
            expected_highs = [b.high_value for b in first]
            if infinite_low:
                expected_lows[0] = float("-inf")
            if infinite_high:
                expected_highs[-1] = float("inf")
            assert [b.sample_count for b in bins] == [3] * n_bins
            assert [b.low_value for b in bins] == expected_lows
            assert [b.high_value for b in bins] == expected_highs

    def test_accumulate_hists_keeps_ranges_of_different_grids(self):
        site1 = [Bin(1000.0, 1000.004, 2), Bin(1000.004, 1000.008, 3)]
        site2 = [Bin(1000.0009, 1000.0049, 4), Bin(1000.0049, 1000.0089, 5)]
        for first, second in ((site1, site2), (site2, site1)):
            global_hists = {}
            for bins in (first, second):
                global_hists = accumulate_hists({"train": {"x": Histogram(HistogramType.STANDARD, bins)}}, global_hists)

            bins = global_hists["train"]["x"].bins
            assert [(b.low_value, b.high_value, b.sample_count) for b in bins] == [
                (1000.0, 1000.004, 2),
                (1000.0009, 1000.0049, 4),
                (1000.004, 1000.008, 3),
                (1000.0049, 1000.0089, 5),
            ]

    def test_accumulate_hists_with_infinite_low_edge(self):
        edges = [0.0, 0.00001, 0.00002, 0.00003, 0.00004]
        global_hists = {}
        for low, counts in ((0.0, [1, 2, 0, 0]), (float("-inf"), [3, 0, 4, 0]), (float("-inf"), [5, 0, 0, 6])):
            client_edges = [low] + edges[1:]
            bins = [Bin(lo, hi, count) for lo, hi, count in zip(client_edges, client_edges[1:], counts)]
            global_hists = accumulate_hists({"train": {"x": Histogram(HistogramType.STANDARD, bins)}}, global_hists)

        bins = global_hists["train"]["x"].bins
        assert [b.sample_count for b in bins] == [9, 2, 4, 6]
        assert [b.low_value for b in bins] == [float("-inf")] + edges[1:-1]
        assert [b.high_value for b in bins] == edges[1:]


def _client_first_round(values, min_count=10):
    """First-round statistics of one client after the privacy cleanser, and the features it reports as withheld."""
    count = len(values)
    total = float(sum(values))
    statistics = {
        StC.STATS_COUNT: {"train": {"x": count}},
        StC.STATS_FAILURE_COUNT: {"train": {"x": 0}},
        StC.STATS_SUM: {"train": {"x": total}},
        StC.STATS_MEAN: {"train": {"x": total / count}},
    }
    cleanser = MinCountCleanser(min_count=min_count)
    withheld = cleanser.withheld_features(statistics, "site")
    cleansed, _ = cleanser.apply(statistics, "site")
    return cleansed, {ds: set(features) for ds, features in withheld.items()}


def _aggregate(clients, use_marker=True):
    client_metrics = {
        m: {name: stats[m] for name, (stats, _) in clients.items()} for m in next(iter(clients.values()))[0]
    }
    withheld = {name: marker for name, (_, marker) in clients.items() if marker} if use_marker else None
    return get_global_stats({}, client_metrics, StC.STATS_1st_STATISTICS, {}, withheld_features=withheld)


class TestWithheldFeatures:
    def test_exclude_withheld_features(self):
        metrics = {"train": {"a": 5, "b": 1}, "test": {"a": 2}}

        assert exclude_withheld_features(metrics, {"train": {"b"}}) == {"train": {"a": 5}, "test": {"a": 2}}
        assert exclude_withheld_features(metrics, {"other": {"a"}}) == metrics
        assert exclude_withheld_features(metrics, None) is metrics

    def test_global_mean_ignores_site_withheld_by_min_count(self):
        clients = {
            "site-1": _client_first_round([11.0]),
            "site-2": _client_first_round([9.0] * 40),
            "site-3": _client_first_round([11.0] * 60),
        }
        assert clients["site-1"][1] == {"train": {"x"}}

        result = _aggregate(clients)

        assert result[StC.STATS_COUNT]["train"]["x"] == 100
        assert result[StC.STATS_SUM]["train"]["x"] == 1020.0
        assert result[StC.STATS_MEAN]["train"]["x"] == 10.2

    def test_second_round_variance_and_stddev_use_only_contributing_sites(self):
        values = {
            "site-1": [11.0],
            "site-2": list(9.0 + np.linspace(-1.0, 1.0, 40)),
            "site-3": list(11.0 + np.linspace(-2.0, 2.0, 60)),
        }
        first_round = {name: _client_first_round(v) for name, v in values.items()}
        global_stats = _aggregate(first_round)
        global_count = global_stats[StC.STATS_COUNT]["train"]["x"]
        global_mean = global_stats[StC.STATS_MEAN]["train"]["x"]
        assert global_count == 100

        # Second round as a client computes it from the global count and mean, then the privacy filter.
        cleanser = MinCountCleanser(min_count=10)
        second_round, withheld = {}, {}
        for name, v in values.items():
            core = DFStatisticsCore()
            core.data = {"train": pd.DataFrame({"x": v})}
            statistics = {
                StC.STATS_COUNT: {"train": {"x": len(v)}},
                StC.STATS_FAILURE_COUNT: {"train": {"x": 0}},
                StC.STATS_VAR: {"train": {"x": core.variance_with_mean("train", "x", global_mean, global_count)}},
                StC.STATS_STDDEV: {"train": {"x": core.stddev("train", "x")}},
            }
            marker = cleanser.withheld_features(statistics, name)
            if marker:
                withheld[name] = {ds: set(features) for ds, features in marker.items()}
            second_round[name], _ = cleanser.apply(statistics, name)
        assert withheld == {"site-1": {"train": {"x"}}}
        client_metrics = {m: {name: stats[m] for name, stats in second_round.items()} for m in second_round["site-1"]}

        result = get_global_stats(
            global_stats, client_metrics, StC.STATS_2nd_STATISTICS, {}, withheld_features=withheld
        )

        contributing = np.array(values["site-2"] + values["site-3"])
        assert result[StC.STATS_VAR]["train"]["x"] == pytest.approx(contributing.var(ddof=1), abs=1e-3)
        assert result[StC.STATS_STDDEV]["train"]["x"] == pytest.approx(contributing.std(ddof=1), abs=1e-3)

    def test_failure_count_ignores_withheld_site_too(self):
        clients = {"site-1": _client_first_round([11.0]), "site-2": _client_first_round([9.0] * 40)}
        client_metrics = {m: {name: stats[m] for name, (stats, _) in clients.items()} for m in clients["site-1"][0]}
        client_metrics[StC.STATS_FAILURE_COUNT]["site-1"]["train"]["x"] = 1
        client_metrics[StC.STATS_FAILURE_COUNT]["site-2"]["train"]["x"] = 2

        result = get_global_stats(
            {}, client_metrics, StC.STATS_2nd_STATISTICS, {}, withheld_features={"site-1": {"train": {"x"}}}
        )

        assert result[StC.STATS_FAILURE_COUNT]["train"]["x"] == 2

    def test_only_reported_features_are_excluded(self):
        # Excluding is driven by the reported marker, not by a missing sum.
        site_1, _ = _client_first_round([11.0])
        site_2, _ = _client_first_round([9.0] * 40)

        result = _aggregate({"site-1": (site_1, set()), "site-2": (site_2, set())}, use_marker=True)

        assert result[StC.STATS_COUNT]["train"]["x"] == 41

    def test_count_only_job_also_excludes_the_withheld_site(self):
        clients = {"site-1": _client_first_round([11.0]), "site-2": _client_first_round([9.0] * 40)}
        count_only = {StC.STATS_COUNT: {name: stats[StC.STATS_COUNT] for name, (stats, _) in clients.items()}}

        result = get_global_stats(
            {}, count_only, StC.STATS_1st_STATISTICS, {}, withheld_features={"site-1": {"train": {"x"}}}
        )

        assert result[StC.STATS_COUNT]["train"]["x"] == 40

    def test_global_mean_when_no_site_is_withheld(self):
        clients = {"site-1": _client_first_round([11.0] * 10), "site-2": _client_first_round([9.0] * 40)}

        result = _aggregate(clients)

        assert result[StC.STATS_COUNT]["train"]["x"] == 50
        assert result[StC.STATS_MEAN]["train"]["x"] == 9.4
