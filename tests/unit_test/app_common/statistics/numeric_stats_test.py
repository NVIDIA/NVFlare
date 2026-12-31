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

from nvflare.app_common.abstract.statistics_spec import Bin, BinRange, Histogram, HistogramType
from nvflare.app_common.app_constant import StatisticsConstants as StC
from nvflare.app_common.statistics.min_count_cleanser import MinCountCleanser
from nvflare.app_common.statistics.numeric_stats import (
    accumulate_hists,
    exclude_withheld_features,
    get_global_stats,
    get_min_or_max_values,
)
from nvflare.app_common.statistics.numpy_utils import get_std_histogram_buckets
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
            global_stats = accumulate_metrics(metrics=client_stats[client_name], global_metrics=global_stats)

        assert global_stats.keys() == expected_global_stats.keys()
        assert global_stats == expected_global_stats

    @pytest.mark.parametrize("op", [min, max])
    def test_nan_dataset_cannot_mask_another_datasets_bound(self, op):
        metrics = {"train": {"x": np.nan}, "test": {"x": 0}}
        assert get_min_or_max_values(metrics, {}, op) == {"train": {"x": 0}, "test": {"x": 0}}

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


HIST_CONFIG = {StC.STATS_HISTOGRAM: {"x": {StC.STATS_BINS: 2, StC.STATS_BIN_RANGE: [0, 2]}}}
WIDE_HIST_CONFIG = {StC.STATS_HISTOGRAM: {"x": {StC.STATS_BINS: 20, StC.STATS_BIN_RANGE: [0, 256]}}}


def _histogram(counts, edges):
    return Histogram(
        HistogramType.STANDARD,
        [Bin(float(edges[index]), float(edges[index + 1]), counts[index]) for index in range(len(counts))],
    )


def _site_bins(values, num_bins, bin_range):
    """Bin the samples the way a site does, with the generator the handler calls."""
    return Histogram(HistogramType.STANDARD, get_std_histogram_buckets(values, num_bins, BinRange(*bin_range)))


def _aggregate_sites(hist_config, sites, global_min=None, global_max=None):
    """Aggregate the sites in the order they are given, the way the controller does."""
    global_metrics = {}
    if global_min is not None:
        global_metrics[StC.STATS_MIN] = global_min
    if global_max is not None:
        global_metrics[StC.STATS_MAX] = global_max
    return get_global_stats(global_metrics, {StC.STATS_HISTOGRAM: sites}, StC.STATS_2nd_STATISTICS, hist_config)[
        StC.STATS_HISTOGRAM
    ]


def _boundaries(bins):
    return [bins[0].low_value] + [bucket.high_value for bucket in bins]


def _assert_shared_edges(bins):
    boundaries = _boundaries(bins)
    assert boundaries == sorted(set(boundaries)), f"the boundaries {boundaries} are not increasing"
    for bucket, next_bucket in zip(bins, bins[1:]):
        assert bucket.high_value == next_bucket.low_value, f"{bucket} and {next_bucket} do not share an edge"


class TestAggregateByBinPosition:
    """The controller asks every site for one grid, and the sites answer it in any order."""

    @pytest.mark.parametrize("float32_first", [True, False])
    def test_keeps_two_contiguous_bins_of_a_float32_and_a_float64_site(self, float32_first):
        # the range is narrower than a float32 ulp; the generator bins both dtypes on the
        # range the controller sent, so both report the same edges and summing by position
        # keeps the two bins the controller asked for, in either order
        bin_range = (1024.0, 1024.00019)
        sites = {}
        for dtype in (np.float32, np.float64):
            values = np.array([1024.0, 1024.0001220703125] * 200, dtype=dtype)
            sites[dtype.__name__] = {"train": {"x": _site_bins(values, 2, bin_range)}}

        order = ["float32", "float64"] if float32_first else ["float64", "float32"]
        hist_config = {StC.STATS_HISTOGRAM: {"x": {StC.STATS_BINS: 2, StC.STATS_BIN_RANGE: list(bin_range)}}}
        merged = _aggregate_sites(hist_config, {f"site-{index}": sites[name] for index, name in enumerate(order)})

        assert [bucket.sample_count for bucket in merged["train"]["x"].bins] == [400, 400]
        _assert_shared_edges(merged["train"]["x"].bins)
        np.testing.assert_array_equal(_boundaries(merged["train"]["x"].bins), np.linspace(*bin_range, 3))

    def test_keeps_every_edge_of_twenty_mixed_precision_bins(self):
        # both sites bin the same range whatever their dtype, so all 20 bins share every
        # edge, the counts add up by position, and the site order does not matter
        bin_range = (0.0, 256.0)
        sites = {}
        counts_by_site = {}
        for dtype in (np.float32, np.float64):
            values = np.linspace(0.0, 256.0, 4001).astype(dtype)
            sites[dtype.__name__] = {"train": {"x": _site_bins(values, 20, bin_range)}}
            counts_by_site[dtype.__name__] = [b.sample_count for b in sites[dtype.__name__]["train"]["x"].bins]

        forward = _aggregate_sites(WIDE_HIST_CONFIG, {"site-A": sites["float32"], "site-B": sites["float64"]})
        backward = _aggregate_sites(WIDE_HIST_CONFIG, {"site-B": sites["float64"], "site-A": sites["float32"]})

        expected = [one + two for one, two in zip(counts_by_site["float32"], counts_by_site["float64"])]
        for merged in (forward, backward):
            bins = merged["train"]["x"].bins
            assert len(bins) == 20
            assert [bucket.sample_count for bucket in bins] == expected
            _assert_shared_edges(bins)

        assert _boundaries(forward["train"]["x"].bins) == _boundaries(backward["train"]["x"].bins)

    def test_rejects_a_range_shifted_by_one_bin(self):
        # the requested range is one unit wide, so a site that reports the neighbouring
        # unit answers another grid; summing it would publish a range nobody reported
        hist_config = {StC.STATS_HISTOGRAM: {"x": {StC.STATS_BINS: 1, StC.STATS_BIN_RANGE: [1000000, 1000001]}}}
        sites = {"site-A": {"train": {"x": _histogram([5], [1000001.0, 1000002.0])}}}

        with pytest.raises(ValueError, match=r"site-A / train / x: expected 1 bin with boundaries \[1000000.0"):
            _aggregate_sites(hist_config, sites)

    def test_rejects_a_range_shifted_by_one_bin_at_ten_millions(self):
        # a tolerance that grows with the boundary accepts this one: 1e-6 of 1e7 is wider
        # than the one-unit bin, so only an exact comparison rejects it
        hist_config = {StC.STATS_HISTOGRAM: {"x": {StC.STATS_BINS: 1, StC.STATS_BIN_RANGE: [10000000, 10000001]}}}
        sites = {"site-A": {"train": {"x": _histogram([5], [10000001.0, 10000002.0])}}}

        with pytest.raises(ValueError, match="site-A / train / x"):
            _aggregate_sites(hist_config, sites)

    def test_rejects_a_gap_between_adjacent_bins(self):
        # the first bin ends at 1.0000001 and the second starts at 1.0: a relative
        # tolerance cannot see a gap that narrow, but the two bins still do not share the
        # boundary between them, so their counts cannot be summed by position
        sites = {
            "site-A": {"train": {"x": Histogram(HistogramType.STANDARD, [Bin(0.0, 1.0000001, 5), Bin(1.0, 2.0, 5)])}}
        }

        with pytest.raises(ValueError, match="site-A / train / x"):
            _aggregate_sites(HIST_CONFIG, sites)

    def test_rejects_a_reversed_interval(self):
        # the second bin reports its edges the other way round, so it spans no range
        bin_range = (1024.0, 1024.00019)
        hist_config = {StC.STATS_HISTOGRAM: {"x": {StC.STATS_BINS: 2, StC.STATS_BIN_RANGE: list(bin_range)}}}
        edges = np.linspace(*bin_range, 3)
        sites = {
            "site-A": {
                "train": {
                    "x": Histogram(HistogramType.STANDARD, [Bin(edges[0], edges[1], 5), Bin(edges[2], edges[1], 5)])
                }
            }
        }

        with pytest.raises(ValueError, match="site-A / train / x"):
            _aggregate_sites(hist_config, sites)

    def test_rejects_edges_the_site_rounded_to_float32_itself(self):
        # a site that derives its own float32 grid answers another grid than the one it was
        # asked for; the supported generator bins the range on a float64 array instead, so
        # this one is rejected rather than summed into the requested bins
        bin_range = (1024.0, 1024.00019)
        hist_config = {StC.STATS_HISTOGRAM: {"x": {StC.STATS_BINS: 2, StC.STATS_BIN_RANGE: list(bin_range)}}}
        rounded = [float(edge) for edge in np.histogram_bin_edges(np.empty(0, dtype=np.float32), 2, range=bin_range)]
        sites = {"site-A": {"train": {"x": _histogram([200, 200], rounded)}}}

        with pytest.raises(ValueError, match="site-A / train / x"):
            _aggregate_sites(hist_config, sites)

    def test_numpy_scalar_edges_must_match_the_float64_grid(self):
        # NumPy can downcast a Python float to float32 during comparison.
        config = {StC.STATS_HISTOGRAM: {"x": {"bins": 2, "range": [0.0, 0.2]}}}
        mid = np.float32(0.1)
        site = Histogram(HistogramType.STANDARD, [Bin(0.0, mid, 1), Bin(mid, 0.2, 2)])

        with pytest.raises(ValueError, match="site-A / train / x"):
            _aggregate_sites(config, {"site-A": {"train": {"x": site}}})

    def test_integer_edge_one_unit_off_the_grid_is_rejected(self):
        mid = 2**53
        config = {StC.STATS_HISTOGRAM: {"x": {"bins": 2, "range": [mid - 4, mid + 4]}}}
        site = Histogram(HistogramType.STANDARD, [Bin(mid - 4, mid + 1, 1), Bin(mid + 1, mid + 4, 2)])

        with pytest.raises(ValueError, match="site-A / train / x"):
            _aggregate_sites(config, {"site-A": {"train": {"x": site}}})

    def test_rejects_a_nan_lower_edge(self):
        sites = {"site-A": {"train": {"x": _histogram([5, 5], [float("nan"), 1.0, 2.0])}}}

        with pytest.raises(ValueError, match="site-A / train / x"):
            _aggregate_sites(HIST_CONFIG, sites)

    def test_rejects_a_positive_infinite_lower_edge(self):
        # only the first lower edge may leave the grid, and only downwards
        sites = {"site-A": {"train": {"x": _histogram([5, 5], [float("inf"), 1.0, 2.0])}}}

        with pytest.raises(ValueError, match="site-A / train / x"):
            _aggregate_sites(HIST_CONFIG, sites)

    def test_accepts_the_infinite_outer_edges_of_a_site(self):
        # a site that saw an infinity extends the outer edge it reports; its samples
        # belong to the bin the controller asked for, so the counts are summed there
        sites = {
            "site-A": {"train": {"x": _histogram([50, 50], [0.0, 1.0, 2.0])}},
            "site-B": {"train": {"x": _histogram([5, 7], [float("-inf"), 1.0, float("inf")])}},
        }

        merged = _aggregate_sites(HIST_CONFIG, sites)["train"]["x"].bins

        assert [(bucket.low_value, bucket.high_value, bucket.sample_count) for bucket in merged] == [
            (float("-inf"), 1.0, 55),
            (1.0, float("inf"), 57),
        ]

    def test_rejects_the_same_site_whichever_order_it_answers_in(self):
        good = {"train": {"x": _histogram([50, 50], [0.0, 1.0, 2.0])}}
        wrong = {"train": {"x": _histogram([40, 60], [0.0, 0.5, 2.0])}}

        for sites in ({"site-A": good, "site-B": wrong}, {"site-B": wrong, "site-A": good}):
            with pytest.raises(ValueError, match="site-B / train / x"):
                _aggregate_sites(HIST_CONFIG, sites)

    def test_uses_the_range_sent_to_the_sites_when_only_the_bin_count_is_configured(self):
        hist_config = {StC.STATS_HISTOGRAM: {"x": {StC.STATS_BINS: 2}}}
        sites = {"site-A": {"train": {"x": _histogram([5, 5], [0.0, 1.0, 2.0])}}}

        merged = _aggregate_sites(hist_config, sites, {"train": {"x": 0.0}}, {"train": {"x": 2.0}})

        assert _boundaries(merged["train"]["x"].bins) == [0.0, 1.0, 2.0]

    def test_widens_a_range_whose_sent_bounds_are_equal(self):
        # numpy widens [1, 1] to [0.5, 1.5] for every site, so the expected edges are
        # the widened ones instead of no check at all
        hist_config = {StC.STATS_HISTOGRAM: {"x": {StC.STATS_BINS: 2}}}
        sites = {"site-A": {"train": {"x": _histogram([5, 5], [0.5, 1.0, 1.5])}}}

        merged = _aggregate_sites(hist_config, sites, {"train": {"x": 1.0}}, {"train": {"x": 1.0}})

        assert _boundaries(merged["train"]["x"].bins) == [0.5, 1.0, 1.5]

    @pytest.mark.parametrize(
        "counts, edges",
        [([100], [0.0, 2.0]), ([40, 30, 30], [0.0, 0.5, 1.0, 2.0])],
        ids=["one_bin", "three_bins"],
    )
    def test_rejects_a_wrong_bin_count(self, counts, edges):
        sites = {"site-B": {"train": {"x": _histogram(counts, edges)}}}

        with pytest.raises(ValueError, match=r"site-B / train / x: expected 2 bins with boundaries \[0.0, 1.0, 2.0\]"):
            _aggregate_sites(HIST_CONFIG, sites)

    def test_rejects_a_lower_edge_off_the_shared_grid(self):
        sites = {"site-B": {"train": {"x": _histogram([40, 60], [0.0, 0.5, 2.0])}}}

        with pytest.raises(ValueError, match=r"received 2 bins with boundaries \[0.0, 0.5, 2.0\]"):
            _aggregate_sites(HIST_CONFIG, sites)

    def test_keeps_the_range_union_of_a_feature_without_a_grid(self):
        # the server did not configure this feature, so there is no grid to derive and
        # the bins the sites reported are kept as the union of their ranges
        sites = {
            "site-A": {"train": {"y": _histogram([5, 3], [0.0, 1.0, 2.0])}},
            "site-B": {"train": {"y": _histogram([2, 1, 4], [0.0, 1.0, 2.0, 3.0])}},
        }

        merged = _aggregate_sites(HIST_CONFIG, sites)["train"]["y"].bins

        assert [(bucket.low_value, bucket.high_value, bucket.sample_count) for bucket in merged] == [
            (0.0, 1.0, 7),
            (1.0, 2.0, 4),
            (2.0, 3.0, 4),
        ]

    def test_keeps_the_global_histogram_unpublished_for_a_rejected_site(self):
        good = {"train": {"x": _histogram([50, 50], [0.0, 1.0, 2.0])}}
        wrong = {"train": {"x": _histogram([100], [0.0, 2.0])}}
        global_metrics = {}

        with pytest.raises(ValueError, match="site-B"):
            get_global_stats(
                global_metrics,
                {StC.STATS_HISTOGRAM: {"site-A": good, "site-B": wrong}},
                StC.STATS_2nd_STATISTICS,
                HIST_CONFIG,
            )

        # the valid site is not merged either, so nothing of the global histogram is published
        assert not global_metrics.get(StC.STATS_HISTOGRAM)


class TestAccumulateHists:
    def test_keeps_ranges_only_later_clients_contributed(self):
        # each site bins its own data, so a later site can report a range the
        # earlier ones never produced
        first = Histogram(HistogramType.STANDARD, [Bin(0.0, 1.0, 5), Bin(1.0, 2.0, 3)])
        second = Histogram(HistogramType.STANDARD, [Bin(0.0, 1.0, 2), Bin(1.0, 2.0, 1), Bin(2.0, 3.0, 4)])

        merged = accumulate_hists({"train": {"x": first}}, {})
        merged = accumulate_hists({"train": {"x": second}}, merged)

        assert [(b.low_value, b.high_value, b.sample_count) for b in merged["train"]["x"].bins] == [
            (0.0, 1.0, 7),
            (1.0, 2.0, 4),
            (2.0, 3.0, 4),
        ]

    def test_total_count_survives_misaligned_bins(self):
        hists = [
            Histogram(HistogramType.STANDARD, [Bin(0.0, 1.0, 4), Bin(1.0, 2.0, 2)]),
            Histogram(HistogramType.STANDARD, [Bin(1.0, 2.0, 3), Bin(2.0, 3.0, 5)]),
            Histogram(HistogramType.STANDARD, [Bin(0.0, 1.0, 1), Bin(2.0, 3.0, 6)]),
        ]

        merged = {}
        for hist in hists:
            merged = accumulate_hists({"train": {"x": hist}}, merged)

        expected = sum(b.sample_count for hist in hists for b in hist.bins)
        assert sum(b.sample_count for b in merged["train"]["x"].bins) == expected

    def test_keeps_counts_from_clients_after_one_that_reported_no_bins(self):
        # a site where the feature is all NaN sends no bins at all, so the
        # samples from the sites that follow are the only ones there are
        empty = Histogram(HistogramType.STANDARD, [])
        later = Histogram(HistogramType.STANDARD, [Bin(0.0, 1.0, 2), Bin(1.0, 2.0, 1)])

        merged = accumulate_hists({"train": {"x": empty}}, {})
        merged = accumulate_hists({"train": {"x": later}}, merged)

        assert [(b.low_value, b.high_value, b.sample_count) for b in merged["train"]["x"].bins] == [
            (0.0, 1.0, 2),
            (1.0, 2.0, 1),
        ]

    def test_preserves_distinct_ranges_that_round_together_in_the_first_client(self):
        # narrow bins round to the same range at the default precision, and the
        # rebuild reads the accumulated bins back through a dict, so merging them
        # would report one range and hide the other bin the site reported
        narrow = Histogram(HistogramType.STANDARD, [Bin(0.00001, 0.00002, 5), Bin(0.00002, 0.00003, 5)])
        empty = Histogram(HistogramType.STANDARD, [])

        merged = accumulate_hists({"train": {"x": narrow}}, {})
        merged = accumulate_hists({"train": {"x": empty}}, merged)

        assert [(b.low_value, b.high_value, b.sample_count) for b in merged["train"]["x"].bins] == [
            (0.00001, 0.00002, 5),
            (0.00002, 0.00003, 5),
        ]

    @pytest.mark.parametrize("infinity", [1, -1])
    @pytest.mark.parametrize("narrow_first", [True, False])
    def test_narrow_bins_stay_apart_whichever_client_comes_first(self, infinity, narrow_first):
        # two sites bin the same narrow range, and one of them also saw an
        # infinity, so its outer edge is unbounded; the order in which the sites
        # arrive must not move a sample into the neighbouring bin
        narrow = Histogram(HistogramType.STANDARD, [Bin(0.0, 0.00002, 1), Bin(0.00002, 0.00004, 1)])
        if infinity > 0:
            extended = Histogram(HistogramType.STANDARD, [Bin(0.0, 0.00002, 1), Bin(0.00002, float("inf"), 2)])
            expected = [(0.0, 0.00002, 2), (0.00002, float("inf"), 3)]
        else:
            extended = Histogram(HistogramType.STANDARD, [Bin(float("-inf"), 0.00002, 2), Bin(0.00002, 0.00004, 1)])
            expected = [(float("-inf"), 0.00002, 3), (0.00002, 0.00004, 2)]

        merged = {}
        for hist in ([narrow, extended] if narrow_first else [extended, narrow]):
            merged = accumulate_hists({"train": {"x": hist}}, merged)

        assert [(b.low_value, b.high_value, b.sample_count) for b in merged["train"]["x"].bins] == expected

    @pytest.mark.parametrize("infinity", [1, -1])
    @pytest.mark.parametrize("float32_first", [True, False])
    def test_float32_edges_share_the_grid_of_an_infinite_outer_edge(self, infinity, float32_first):
        # the image statistics bin float32 data, so their edges carry the float32 rounding
        # of the value, while a site that also saw an infinity extends an outer edge. Both
        # answer the grid the controller asked for, so the counts belong to the same bins
        # and the order in which the sites arrive must not produce extra ranges
        edges = [
            float(edge) for edge in np.histogram_bin_edges(np.empty(0, dtype=np.float64), bins=3, range=(0.0, 1.0))
        ]
        exact = [(edges[0], edges[1]), (edges[1], edges[2]), (edges[2], edges[3])]
        rounded = [float(np.float32(edge)) for edge in edges]
        extended = [(rounded[0], rounded[1]), (rounded[1], rounded[2]), (rounded[2], rounded[3])]
        if infinity > 0:
            extended[-1] = (rounded[2], float("inf"))
        else:
            extended[0] = (float("-inf"), rounded[1])

        expected = [(min(one[0], two[0]), max(one[1], two[1]), 3) for one, two in zip(exact, extended)]
        exact_hist = Histogram(HistogramType.STANDARD, [Bin(low, high, 1) for low, high in exact])
        extended_hist = Histogram(HistogramType.STANDARD, [Bin(low, high, 2) for low, high in extended])

        merged = {}
        for hist in ([exact_hist, extended_hist] if float32_first else [extended_hist, exact_hist]):
            merged = accumulate_hists({"train": {"x": hist}}, merged)

        assert [(b.low_value, b.high_value, b.sample_count) for b in merged["train"]["x"].bins] == expected

    def test_neighbouring_bins_of_a_large_range_stay_apart(self):
        # a tolerance relative to the edge alone calls these two one-bin histograms the
        # same grid and sums their counts into [1000000, 1000002], a range neither site
        # reported; the two bins are one unit wide, so they have to stay apart
        left = Histogram(HistogramType.STANDARD, [Bin(1000000.0, 1000001.0, 1)])
        right = Histogram(HistogramType.STANDARD, [Bin(1000001.0, 1000002.0, 2)])

        merged = accumulate_hists({"train": {"x": left}}, {})
        merged = accumulate_hists({"train": {"x": right}}, merged)

        assert [(b.low_value, b.high_value, b.sample_count) for b in merged["train"]["x"].bins] == [
            (1000000.0, 1000001.0, 1),
            (1000001.0, 1000002.0, 2),
        ]
