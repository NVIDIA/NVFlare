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

import numpy as np
import pandas as pd
import pytest

from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.statistics_spec import Bin, Histogram, HistogramType, StatisticConfig
from nvflare.app_common.app_constant import StatisticsConstants as StC
from nvflare.app_common.decomposers.numpy_decomposers import (
    Float32ScalarDecomposer,
    Float64ScalarDecomposer,
    Int64ScalarDecomposer,
)
from nvflare.app_common.executors.statistics.statistics_task_handler import StatisticsTaskHandler
from nvflare.app_common.statistics.hierarchical_numeric_stats import get_global_stats
from nvflare.app_common.statistics.numeric_stats import accumulate_hists
from nvflare.app_common.statistics.numeric_stats import get_global_stats as get_standard_stats
from nvflare.app_common.workflows.hierarchical_statistics_controller import HierarchicalStatisticsController
from nvflare.app_common.workflows.statistics_controller import StatisticsController
from nvflare.app_opt.statistics.df.df_core_statistics import DFStatisticsCore
from nvflare.fuel.utils import fobs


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
def test_hierarchical_histograms_keep_mixed_infinity_samples(num_bins, reverse, client_values):
    """Root, organization and local bins retain every client's finite/infinite samples."""
    clients = list(reversed(client_values)) if reverse else client_values
    metrics = {}
    expected_counts = np.zeros(num_bins, dtype=np.int64)
    local_histograms = {}
    for i, values in enumerate(clients, 1):
        statistics = DFStatisticsCore()
        statistics.data = {"train": pd.DataFrame({"value": values})}
        histogram = statistics.histogram("train", "value", num_bins, -1.0, 1.0)
        name = f"Site-{i}"
        metrics[name] = {"train": {"value": histogram}}
        local_histograms[name] = histogram
        finite = np.asarray(values)[np.isfinite(values)]
        counts = np.histogram(finite, bins=num_bins, range=(-1.0, 1.0))[0]
        counts[0] += np.isneginf(values).sum()
        counts[-1] += np.isposinf(values).sum()
        expected_counts += counts

    hierarchy = {"Orgs": [{"Name": "Org-1", "Sites": list(metrics)}]}
    result = get_global_stats({}, {StC.STATS_HISTOGRAM: metrics}, StC.STATS_2nd_STATISTICS, hierarchy)
    organization = result["Orgs"][0]
    for level in (result, organization):
        bins = level[StC.GLOBAL][StC.STATS_HISTOGRAM]["train"]["value"].bins
        assert len(bins) == num_bins
        np.testing.assert_array_equal([b.sample_count for b in bins], expected_counts)
        assert sum(b.sample_count for b in bins) == sum(len(v) for v in clients)
        if any(np.isneginf(values).any() for values in clients):
            assert bins[0].low_value == -np.inf
        if any(np.isposinf(values).any() for values in clients):
            assert bins[-1].high_value == np.inf

    for site in organization["Sites"]:
        name = site[StC.NAME]
        assert site[StC.LOCAL][StC.STATS_HISTOGRAM]["train"]["value"] == local_histograms[name]


def test_hierarchical_histograms_preserve_exact_finite_edges():
    """Hierarchical mode retains original boundaries rather than rounding to four places."""
    hist = Histogram(HistogramType.STANDARD, [Bin(0.123456789, 0.654321987, 3)])
    metrics = {name: {"train": {"value": hist}} for name in ("Site-1", "Site-2")}
    hierarchy = {"Orgs": [{"Name": "Org-1", "Sites": list(metrics)}]}
    result = get_global_stats({}, {StC.STATS_HISTOGRAM: metrics}, StC.STATS_2nd_STATISTICS, hierarchy)
    assert result[StC.GLOBAL][StC.STATS_HISTOGRAM]["train"]["value"].bins == [Bin(0.123456789, 0.654321987, 6)]


@pytest.mark.parametrize("bounds", [(-0.5, 1.0), (-1.0, 0.5), (-1.0, 1.5)])
def test_hierarchical_histograms_reject_unrelated_grids(bounds):
    """Do not silently discard clients with a genuinely different finite grid."""
    hist_a = Histogram(HistogramType.STANDARD, [Bin(-1.0, 1.0, 2)])
    hist_b = Histogram(HistogramType.STANDARD, [Bin(*bounds, 3)])
    metrics = {
        "Site-1": {"train": {"value": hist_a}},
        "Site-2": {"train": {"value": hist_b}},
    }
    hierarchy = {"Orgs": [{"Name": "Org-1", "Sites": list(metrics)}]}
    with pytest.raises(ValueError, match="incompatible histogram bin grids"):
        get_global_stats({}, {StC.STATS_HISTOGRAM: metrics}, StC.STATS_2nd_STATISTICS, hierarchy)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("upper", [0.09, np.inf])
def test_hierarchical_histograms_reject_distinct_float32_midpoints(reverse, upper):
    # NumPy can cast the Python midpoint to float32 for equality, even though
    # the two values round to 0.04 and 0.05 in the report.
    def histogram(midpoint, end):
        return Histogram(HistogramType.STANDARD, [Bin(0.0, midpoint, 1), Bin(midpoint, end, 2)])

    sites = {"A": histogram(0.045, 0.09), "B": histogram(np.float32(0.045), upper)}
    metrics = {site: {"train": {"x": sites[site]}} for site in (reversed(sites) if reverse else sites)}
    with pytest.raises(ValueError, match="incompatible histogram bin grids"):
        get_global_stats({}, {StC.STATS_HISTOGRAM: metrics}, StC.STATS_2nd_STATISTICS, {"Sites": ["A", "B"]})


def test_hierarchical_histograms_keep_separate_organization_totals():
    """A mixed-infinity organization merge must not absorb or lose other sites."""
    values_by_site = {
        "Site-1": [-np.inf, 0.0],
        "Site-2": [-np.inf, 0.0, np.inf],
        "Site-3": [0.0, np.inf],
    }
    metrics = {}
    for name, values in values_by_site.items():
        statistics = DFStatisticsCore()
        statistics.data = {"train": pd.DataFrame({"value": values})}
        metrics[name] = {"train": {"value": statistics.histogram("train", "value", 1, -1.0, 1.0)}}

    hierarchy = {
        "Orgs": [
            {"Name": "Org-1", "Sites": ["Site-1", "Site-2"]},
            {"Name": "Org-2", "Sites": ["Site-3"]},
        ]
    }
    result = get_global_stats({}, {StC.STATS_HISTOGRAM: metrics}, StC.STATS_2nd_STATISTICS, hierarchy)

    def hist(node, level):
        return node[level][StC.STATS_HISTOGRAM]["train"]["value"]

    assert sum(bucket.sample_count for bucket in hist(result, StC.GLOBAL).bins) == 7
    assert sum(bucket.sample_count for bucket in hist(result["Orgs"][0], StC.GLOBAL).bins) == 5
    assert sum(bucket.sample_count for bucket in hist(result["Orgs"][1], StC.GLOBAL).bins) == 2
    assert hist(result["Orgs"][0]["Sites"][0], StC.LOCAL) == metrics["Site-1"]["train"]["value"]
    assert hist(result["Orgs"][1]["Sites"][0], StC.LOCAL) == metrics["Site-3"]["train"]["value"]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("include_infinity", [False, True])
def test_shared_histogram_grid_is_independent_of_local_dtype(reverse, include_infinity):
    """Real statistics handlers and serialization preserve a common grid across sample dtypes."""
    edges = np.linspace(-1.0, 1.0, 4, dtype=np.float64)
    boundary = edges[1]
    low32 = np.float32(boundary)
    high32 = np.nextafter(low32, np.float32(np.inf))
    sites = [
        np.array([-1.0, low32, high32, 1.0], dtype=np.float32),
        np.array([-1.0, np.nextafter(boundary, -np.inf), boundary, 1.0], dtype=np.float64),
    ]
    if include_infinity:
        sites[0][0] = -np.inf
    if reverse:
        sites.reverse()

    # The application registers NumPy scalar decomposers during startup.
    # Register the same ones here for an independent in-process test.
    for decomposer in (Float32ScalarDecomposer, Float64ScalarDecomposer, Int64ScalarDecomposer):
        fobs.register(decomposer)
    ctx = FLContext()
    inputs = Shareable()
    inputs[StC.STATS_MIN] = {"train": {"value": -1.0}}
    inputs[StC.STATS_MAX] = {"train": {"value": 1.0}}
    config = StatisticConfig(StC.STATS_HISTOGRAM, {"value": {StC.STATS_BINS: 3}})
    metrics = {}
    standard = {}
    expected_counts = np.zeros(3, dtype=np.int64)
    for i, values in enumerate(sites, 1):
        stats = DFStatisticsCore()
        stats.data = {"train": pd.DataFrame({"value": values})}
        handler = StatisticsTaskHandler("stats")
        handler.stats_generator = stats
        histogram = handler.get_histogram("train", "value", config, inputs, ctx)
        histogram = fobs.loads(fobs.dumps(histogram))
        metrics[f"Site-{i}"] = {"train": {"value": histogram}}
        standard = accumulate_hists({"train": {"value": histogram}}, standard)

        # Count against the shared float64 boundaries, not a dtype-dependent
        # histogram. A float32 sample can lie just below a float64 bin edge.
        local_counts = [0, 0, 0]
        for value in values:
            value = float(value)
            if value < edges[1]:
                local_counts[0] += 1
            elif value < edges[2]:
                local_counts[1] += 1
            else:
                local_counts[2] += 1
        expected_counts += local_counts
        np.testing.assert_array_equal([b.sample_count for b in histogram.bins], local_counts)
        np.testing.assert_array_equal([b.high_value for b in histogram.bins[:-1]], edges[1:-1])

    hierarchy = {"Orgs": [{"Name": "Org-1", "Sites": list(metrics)}]}
    hierarchical = get_global_stats({}, {StC.STATS_HISTOGRAM: metrics}, StC.STATS_2nd_STATISTICS, hierarchy)
    for histogram in (
        standard["train"]["value"],
        hierarchical[StC.GLOBAL][StC.STATS_HISTOGRAM]["train"]["value"],
        hierarchical["Orgs"][0][StC.GLOBAL][StC.STATS_HISTOGRAM]["train"]["value"],
    ):
        assert len(histogram.bins) == 3
        np.testing.assert_array_equal([b.sample_count for b in histogram.bins], expected_counts)
        assert sum(b.sample_count for b in histogram.bins) == 8
        assert histogram.bins[0].low_value == (-np.inf if include_infinity else -1.0)


@pytest.mark.parametrize("hierarchical", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("dtype", ["float64", "Int64", "Float64"])
def test_estimated_histograms_ignore_nan_bounds(isolated_fobs, hierarchical, reverse, dtype):
    """An empty site cannot mask a valid range, and an entirely empty feature has no bins."""
    config = {"count": {}, "histogram": {"*": {"bins": 2}}}
    sites = {"empty": [np.nan, np.nan], "populated": [-2.0, 4.0]}
    hierarchy = {"Orgs": [{"Name": "org", "Sites": list(sites)}]}
    controller_cls = HierarchicalStatisticsController if hierarchical else StatisticsController
    controller = controller_cls(config, writer_id="writer")
    handlers = {}
    for site, values in sites.items():
        generator = DFStatisticsCore()
        generator.data = {"train": pd.DataFrame({"mixed": values, "empty": [np.nan, np.nan]}, dtype=dtype)}
        handlers[site] = StatisticsTaskHandler("stats")
        handlers[site].stats_generator = generator

    for task in (StC.STATS_1st_STATISTICS, StC.STATS_2nd_STATISTICS):
        inputs = controller._prepare_inputs(task)
        for site in reversed(sites) if reverse else sites:
            result = handlers[site].execute_task(StC.FED_STATS_TASK, inputs, FLContext(), Signal())
            for metric, entries in fobs.loads(result[task]).items():
                controller.client_statistics.setdefault(metric, {})[site] = entries
        args = (controller.global_statistics, controller.client_statistics, task)
        controller.global_statistics = (
            get_global_stats(*args, hierarchy) if hierarchical else get_standard_stats(*args, config)
        )

    stats = controller.global_statistics
    levels = (stats[StC.GLOBAL], stats["Orgs"][0][StC.GLOBAL]) if hierarchical else (stats,)
    for level in levels:
        assert level["min"]["train"]["mixed"] == -2.0
        assert level["max"]["train"]["mixed"] == 4.0
        # Preserve a reported NaN, but never invent a bound if every generator omitted it.
        for metric in ("min", "max"):
            if any("empty" in site["train"] for site in controller.client_statistics[metric].values()):
                assert np.isnan(level[metric]["train"]["empty"])
            else:
                assert "empty" not in level[metric]["train"]
        histograms = level["histogram"]["train"]
        assert histograms["mixed"].bins == [Bin(-2.0, 1.0, 1), Bin(1.0, 4.0, 1)]
        assert histograms["empty"].bins == []
