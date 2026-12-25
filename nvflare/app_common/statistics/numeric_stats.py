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

from math import isfinite, sqrt
from typing import Dict, List, Optional, Set, TypeVar

import numpy as np

from nvflare.app_common.abstract.statistics_spec import Bin, BinRange, DataType, Feature, Histogram, HistogramType
from nvflare.app_common.app_constant import StatisticsConstants as StC
from nvflare.app_common.statistics.statistics_config_utils import get_feature_bin_range, get_feature_num_bins
from nvflare.app_opt.statistics.quantile_stats import get_quantiles
from nvflare.fuel.utils.log_utils import get_module_logger

T = TypeVar("T")

logger = get_module_logger(name=__name__)


def get_global_feature_data_types(
    client_feature_dts: Dict[str, Dict[str, List[Feature]]],
) -> Dict[str, Dict[str, DataType]]:
    """Return reported feature types for every dataset without discarding earlier clients."""
    global_feature_data_types = {}
    for client_name in client_feature_dts:
        ds_features: Dict[str, List[Feature]] = client_feature_dts[client_name]
        for ds_name in ds_features:
            if ds_name not in global_feature_data_types:
                global_feature_data_types[ds_name] = {}
            features = ds_features[ds_name]
            for f in features:
                if f.feature_name not in global_feature_data_types[ds_name]:
                    global_feature_data_types[ds_name][f.feature_name] = f.data_type

    return global_feature_data_types


def get_global_stats(
    global_metrics: dict,
    client_metrics: dict,
    metric_task: str,
    statistic_configs: Dict[str, dict],
    precision: int = 4,
    withheld_features: Optional[Dict[str, Dict[str, Set[str]]]] = None,
) -> dict:
    """Combine the client statistics into global statistics.

    ``withheld_features`` maps a client name to the features ``{dataset: {feature, ...}}`` whose statistics the
    client's privacy filter withheld. Such a client keeps only its count for the feature, which must not enter the
    global count: it would no longer match the global sum, mean and variance of the same feature.

    Values are not rounded here, because the second round uses the first round's mean, min and max. The controller
    rounds them when it writes the report.
    """
    withheld_features = withheld_features or {}
    # we need to calculate the metrics in specified order
    ordered_target_metrics = StC.ordered_statistics[metric_task]
    ordered_metrics = [metric for metric in ordered_target_metrics if metric in client_metrics]

    for metric in ordered_metrics:
        if metric not in global_metrics:
            global_metrics[metric] = {}

        stats = client_metrics[metric]
        if metric == StC.STATS_COUNT or metric == StC.STATS_FAILURE_COUNT:
            for client_name in stats:
                client_counts = exclude_withheld_features(stats[client_name], withheld_features.get(client_name))
                global_metrics[metric] = accumulate_metrics(client_counts, global_metrics[metric])
        elif metric == StC.STATS_SUM:
            for client_name in stats:
                global_metrics[metric] = accumulate_metrics(stats[client_name], global_metrics[metric])
        elif metric == StC.STATS_MEAN:
            global_metrics[metric] = get_means(global_metrics[StC.STATS_SUM], global_metrics[StC.STATS_COUNT])
        elif metric in (StC.STATS_MIN, StC.STATS_MAX):
            op = min if metric == StC.STATS_MIN else max
            bounds = global_metrics[metric]
            for values in stats.values():
                get_min_or_max_values(values, bounds, op)
            # Standard statistics share a feature's range across datasets. A dataset with only
            # infinities still needs that range, but withheld features have no eligible count.
            shared = {name: value for dataset in bounds.values() for name, value in dataset.items()}
            for ds_name, counts in global_metrics.get(StC.STATS_COUNT, {}).items():
                for name, count in counts.items():
                    if count and name in shared:
                        bounds.setdefault(ds_name, {})[name] = shared[name]
        elif metric == StC.STATS_HISTOGRAM:
            hist_config = statistic_configs.get(StC.STATS_HISTOGRAM, {})
            # the estimated min/max the controller sent to the sites come from the
            # metrics calculated before the histograms, so they are already global here
            global_metrics[metric] = accumulate_hists_by_position(
                stats,
                hist_config,
                global_metrics.get(StC.STATS_MIN),
                global_metrics.get(StC.STATS_MAX),
            )
        elif metric == StC.STATS_VAR:
            for client_name in stats:
                global_metrics[metric] = accumulate_metrics(stats[client_name], global_metrics[metric])
        elif metric == StC.STATS_STDDEV:
            ds_vars = global_metrics[StC.STATS_VAR]
            ds_stddev = {}
            for ds_name in ds_vars:
                ds_stddev[ds_name] = {}
                feature_vars = ds_vars[ds_name]
                for feature in feature_vars:
                    ds_stddev[ds_name][feature] = sqrt(feature_vars[feature])

                global_metrics[StC.STATS_STDDEV] = ds_stddev
        elif metric == StC.STATS_QUANTILE:
            global_metrics[metric] = get_quantiles(stats, statistic_configs, precision)

    return global_metrics


def accumulate_hists_by_position(
    stats: Dict[str, Dict[str, Dict[str, Histogram]]],
    hist_config: dict,
    global_min: Optional[dict] = None,
    global_max: Optional[dict] = None,
) -> Dict[str, Dict[str, Histogram]]:
    """Sum the site histograms by bin position on one grid per dataset and feature.

    Every site is asked for the same bins, so the grid is derived once here, from the
    configured range or from the estimated min/max the controller sent, and then only
    reused: each site is validated against that grid and its counts are added to the
    bin they were reported for. Deriving the grid once is what keeps the result the
    same in both site orders, and what keeps two neighbouring bins from being summed
    into a range neither site reported.

    A feature without a derivable grid keeps the range union of ``accumulate_hists``,
    for the callers that report bins the controller did not ask for.

    ``global_min``/``global_max`` are the estimated global min/max the controller sent
    to the sites, ``{dataset: {feature: value}}``. They give the expected edges when the
    configuration fixes only the number of bins.
    """
    site_hists: Dict[tuple, List[tuple]] = {}
    for client_name in stats:
        for ds_name, features in stats[client_name].items():
            for feature_name, hist in features.items():
                site_hists.setdefault((ds_name, feature_name), []).append((client_name, hist))

    result: Dict[str, Dict[str, Histogram]] = {}
    for (ds_name, feature_name), hists in site_hists.items():
        edges = _requested_edges(ds_name, feature_name, hist_config, global_min, global_max)
        if edges is None:
            unioned: Dict[str, Dict[str, Histogram]] = {}
            for _, hist in hists:
                unioned = accumulate_hists({ds_name: {feature_name: hist}}, unioned)
            result.setdefault(ds_name, {})[feature_name] = unioned[ds_name][feature_name]
            continue
        result.setdefault(ds_name, {})[feature_name] = _sum_by_position(ds_name, feature_name, hists, edges)
    return result


def _sum_by_position(ds_name: str, feature_name: str, site_hists: List[tuple], edges: List[float]) -> Histogram:
    """Add every site count to the bin it was reported for, and report the shared edges."""
    counts = [0] * (len(edges) - 1)
    has_neg_inf = False
    has_pos_inf = False
    for client_name, hist in site_hists:
        # a site where the feature is all NaN sends no bins at all
        if not hist.bins:
            continue
        _check_site_histogram(f"{client_name} / {ds_name} / {feature_name}", hist.bins, edges)
        for index, bucket in enumerate(hist.bins):
            counts[index] += bucket.sample_count
        has_neg_inf = has_neg_inf or hist.bins[0].low_value == float("-inf")
        has_pos_inf = has_pos_inf or hist.bins[-1].high_value == float("inf")

    bins = [Bin(edges[index], edges[index + 1], counts[index]) for index in range(len(counts))]
    # a site that saw an infinity extends an outer edge, and the samples of that bin
    # still belong to the bin the controller asked for
    bins[0] = Bin(float("-inf") if has_neg_inf else edges[0], bins[0].high_value, counts[0])
    bins[-1] = Bin(bins[-1].low_value, float("inf") if has_pos_inf else edges[-1], counts[-1])
    return Histogram(HistogramType.STANDARD, bins)


def _check_site_histogram(where: str, bins: List[Bin], edges: List[float]) -> None:
    """Reject a site histogram that does not answer the bins the server asked for.

    Every site is asked for the same bins, so a site that reports another number of
    bins, another boundary, a gap or an overlap cannot be summed by position: the server
    has no way to tell which side of a boundary its samples belong on. The boundaries are
    compared exactly. Every supported generator bins the range the controller sent with
    ``np.histogram_bin_edges`` on a float64 array, so it gives back these edges bit for
    bit whatever dtype its samples have, and only a site that bins another grid is
    rejected. Only the two outer edges may leave the grid, and only outwards, which is
    what a site that saw an infinity reports. Reporting the site, dataset, feature and
    both boundary sets keeps the failure diagnosable, and raising keeps a misleading
    global histogram from being published.
    """
    expected = len(edges) - 1
    boundaries = [bucket.low_value for bucket in bins] + ([bins[-1].high_value] if bins else [])
    mismatch = (
        f"{where}: expected {expected} bin{'' if expected == 1 else 's'} with boundaries {edges}, "
        f"received {len(bins)} bin{'' if len(bins) == 1 else 's'} with boundaries {boundaries}"
    )
    # a site that answers another number of bins has no boundary to compare, so it is
    # rejected before the loop can read past the grid
    if len(bins) != expected:
        raise ValueError(mismatch)
    for index, bucket in enumerate(bins):
        first = index == 0
        last = index == len(bins) - 1
        # every bin spans a range, and neighbouring bins share the boundary between them,
        # which is what rejects a gap, an overlap and a reversed interval
        contiguous = first or bucket.low_value == bins[index - 1].high_value
        low_ok = (first and bucket.low_value == float("-inf")) or bucket.low_value == edges[index]
        high_ok = (last and bucket.high_value == float("inf")) or bucket.high_value == edges[index + 1]
        if not (contiguous and low_ok and high_ok and bucket.low_value < bucket.high_value):
            raise ValueError(mismatch)


def _sent_bin_range(global_min: Optional[dict], global_max: Optional[dict], ds_name: str, feature_name: str):
    """Return the range the controller sent to the sites, or None when it is not known."""
    if not global_min or not global_max:
        return None
    low = global_min.get(ds_name, {}).get(feature_name)
    high = global_max.get(ds_name, {}).get(feature_name)
    if low is None or high is None:
        return None
    # an equal pair is returned as is: np.histogram_bin_edges widens such a range to
    # [low - 0.5, high + 0.5], so the sites bin it and report it back, and the caller
    # can derive the edges to expect instead of skipping the check
    return [low, high]


def _requested_edges(
    ds_name: str, feature_name: str, hist_config: dict, global_min: Optional[dict], global_max: Optional[dict]
) -> Optional[List[float]]:
    """Return the edges the controller asks every site for, or None when none are known."""
    num_bins = get_feature_num_bins(feature_name, hist_config)
    if num_bins is None:
        return None
    bin_range = get_feature_bin_range(feature_name, hist_config)
    if bin_range is None:
        bin_range = _sent_bin_range(global_min, global_max, ds_name, feature_name)
    if bin_range is None:
        return None
    # a range with an infinite end gives no grid to derive, so the sites keep the
    # range union their own bins describe
    if not all(isfinite(float(end)) for end in bin_range):
        return None
    return _shared_edges(num_bins, bin_range)


def _shared_edges(num_bins: int, bin_range: List[float]) -> List[float]:
    """Return the edges of the shared grid, derived from the range alone.

    The sites bin with ``np.histogram_bin_edges`` on the range alone, so the same call
    gives the edges to expect; it also widens a range whose endpoints are equal, which
    the sites do too.
    """
    return [
        float(edge)
        for edge in np.histogram_bin_edges(
            np.empty(0, dtype=np.float64), bins=num_bins, range=(bin_range[0], bin_range[1])
        )
    ]


def _same_bin_grid(left: List[Bin], right: List[Bin]) -> bool:
    """Return True when two histograms hold the same bins, in the same order.

    The tolerance is capped by the width of the bin: a relative tolerance alone takes two
    neighbouring bins of a large range, [1000000, 1000001] and [1000001, 1000002], for the
    same bin and sums their counts into a range twice as wide.
    """
    if not left or not right or len(left) != len(right):
        return False
    last = len(left) - 1
    for index, (left_bin, right_bin) in enumerate(zip(left, right)):
        width = left_bin.high_value - left_bin.low_value
        if not _same_edge(left_bin.low_value, right_bin.low_value, width, outer=index == 0):
            return False
        if not _same_edge(left_bin.high_value, right_bin.high_value, width, outer=index == last):
            return False
    return True


def _same_edge(want: float, got: float, width: float, outer: bool = False) -> bool:
    """Compare two bin boundaries within a tolerance that never reaches the bin width.

    ``outer`` marks the first and the last boundary: a site that saw an infinity extends
    it, while the sites that did not keep the finite edge the controller sent. Both pass
    the boundary check, so they describe the same bin and have to be summed, not kept
    apart as two ranges.
    """
    if not isfinite(want) or not isfinite(got):
        return outer or want == got
    tolerance = min(1e-6 * max(abs(want), abs(got)), abs(width) / 2)
    return abs(want - got) <= tolerance


def accumulate_metrics(metrics: dict, global_metrics: dict) -> dict:
    for ds_name in metrics:
        if ds_name not in global_metrics:
            global_metrics[ds_name] = {}

        feature_metrics = metrics[ds_name]
        for feature_name in feature_metrics:
            if feature_metrics[feature_name] is not None:
                if feature_name not in global_metrics[ds_name]:
                    global_metrics[ds_name][feature_name] = feature_metrics[feature_name]
                else:
                    global_metrics[ds_name][feature_name] += feature_metrics[feature_name]

    return global_metrics


def exclude_withheld_features(metrics: dict, withheld: Optional[Dict[str, Set[str]]]) -> dict:
    """Return a client's metric values without the features its privacy filter withheld.

    Args:
        metrics: the client's metric values, ``{dataset: {feature: value}}``
        withheld: the client's withheld features, ``{dataset: {feature, ...}}``, or None

    Returns:
        the metric values of the other features, in the same layout as ``metrics``
    """
    if not withheld:
        return metrics

    return {
        ds_name: {f: v for f, v in features.items() if f not in withheld.get(ds_name, ())}
        for ds_name, features in metrics.items()
    }


def get_min_or_max_values(metrics: dict, global_metrics: dict, fn2) -> dict:
    """Use 2 argument function to calculate fn2(global, client), for example, min or max.

    .. note::

        The global min/max values are min/max of all clients and all datasets.

    Args:
        metrics: client's metric
        global_metrics: global metrics
        fn2: two-argument function such as min or max

    Returns: Dict[dataset, Dict[feature, int]]

    """
    for ds_name in metrics:
        if ds_name not in global_metrics:
            global_metrics[ds_name] = {}

        feature_metrics = metrics[ds_name]
        for feature_name in feature_metrics:
            if feature_name not in global_metrics[ds_name]:
                global_metrics[ds_name][feature_name] = feature_metrics[feature_name]
            else:
                global_metrics[ds_name][feature_name] = fn2(
                    global_metrics[ds_name][feature_name], feature_metrics[feature_name]
                )

    results = {}
    for ds_name in global_metrics:
        for feature_name in global_metrics[ds_name]:
            if feature_name not in results:
                results[feature_name] = global_metrics[ds_name][feature_name]
            else:
                results[feature_name] = fn2(results[feature_name], global_metrics[ds_name][feature_name])

    for ds_name in global_metrics:
        for feature_name in global_metrics[ds_name]:
            global_metrics[ds_name][feature_name] = results[feature_name]

    return global_metrics


def bins_to_dict(bins: List[Bin]) -> Dict[BinRange, float]:
    buckets = {}
    for bucket in bins:
        bucket_range = BinRange(bucket.low_value, bucket.high_value)
        buckets[bucket_range] = bucket.sample_count
    return buckets


def _merge_matching_histogram_infinity_edges(
    existing: Histogram, incoming: Histogram, precision: Optional[int]
) -> Optional[Histogram]:
    """Align standard histograms differing only by infinite outer edges.

    A client with an infinity extends the first/last bucket, while a client
    without it retains the configured finite edge. Their counts belong to
    the same bin grid; matching solely by the resulting edge pair drops the
    second client's counts. Do not align different interior grids or any
    finite-to-finite endpoint differences. The edges are compared as reported,
    because rounding them can make two distinct bins look like one.
    """
    if (
        existing.hist_type != HistogramType.STANDARD
        or incoming.hist_type != HistogramType.STANDARD
        or not existing.bins
        or len(existing.bins) != len(incoming.bins)
    ):
        return None

    merged = []
    extended = False
    last_index = len(existing.bins) - 1
    for index, (old, new) in enumerate(zip(existing.bins, incoming.bins)):
        if precision is None:
            old_low, old_high = old.low_value, old.high_value
            new_low, new_high = new.low_value, new.high_value
        else:
            old_low, old_high = round(old.low_value, precision), round(old.high_value, precision)
            new_low, new_high = round(new.low_value, precision), round(new.high_value, precision)
        low, high = min(old_low, new_low), max(old_high, new_high)

        if old_low != new_low:
            if index != 0 or low != float("-inf") or not isfinite(max(old_low, new_low)):
                return None
            extended = True
        if old_high != new_high:
            if index != last_index or high != float("inf") or not isfinite(min(old_high, new_high)):
                return None
            extended = True
        merged.append(Bin(low, high, old.sample_count + new.sample_count))

    return Histogram(existing.hist_type, merged, existing.hist_name) if extended else None


def accumulate_hists(
    metrics: Dict[str, Dict[str, Histogram]],
    global_hists: Dict[str, Dict[str, Histogram]],
    precision: Optional[int] = None,
) -> Dict[str, Dict[str, Histogram]]:
    """Merge the site histograms into the global ones.

    The boundaries are kept as reported: rounding them here folds the narrow bins of
    whichever site is combined first into one range, and the site that follows can no
    longer tell the two bins apart. ``precision`` stays in the signature for the callers
    that still pass it; the report applies it when it formats the histograms.
    """
    for ds_name in metrics:
        feature_hists = metrics[ds_name]
        if ds_name not in global_hists:
            global_hists[ds_name] = {}

        for feature in feature_hists:
            hist: Histogram = feature_hists[feature]
            if feature not in global_hists[ds_name]:
                # keep the boundaries as reported. rounding them here folds the narrow
                # bins of a site that happens to be combined first into one range, and
                # the site that follows can no longer tell the two bins apart
                g_bins = [Bin(bucket.low_value, bucket.high_value, bucket.sample_count) for bucket in hist.bins]
                global_hists[ds_name][feature] = Histogram(HistogramType.STANDARD, g_bins)
            else:
                g_hist = global_hists[ds_name][feature]
                if _same_bin_grid(g_hist.bins, hist.bins):
                    # the sites answer the grid the server asked for, so the counts are
                    # summed by position; an unbounded outer edge on either side is kept,
                    # because the samples of both outer bins belong to that same bin
                    global_hists[ds_name][feature] = Histogram(
                        g_hist.hist_type,
                        [
                            Bin(
                                min(global_bin.low_value, site_bin.low_value),
                                max(global_bin.high_value, site_bin.high_value),
                                global_bin.sample_count + site_bin.sample_count,
                            )
                            for global_bin, site_bin in zip(g_hist.bins, hist.bins)
                        ],
                    )
                    continue
                reconciled = _merge_matching_histogram_infinity_edges(g_hist, hist, precision=None)
                if reconciled is not None:
                    global_hists[ds_name][feature] = reconciled
                    continue
                g_buckets = bins_to_dict(g_hist.bins)
                for bucket in hist.bins:
                    bin_range = BinRange(bucket.low_value, bucket.high_value)
                    g_buckets[bin_range] = g_buckets.get(bin_range, 0) + bucket.sample_count

                # rebuild from the merged buckets: a client whose bins do not line up
                # with the ones seen so far contributes new ranges, and those ranges
                # have to stay in the result or their samples are lost
                updated_bins = [Bin(rng.min_value, rng.max_value, count) for rng, count in sorted(g_buckets.items())]

                global_hists[ds_name][feature] = Histogram(g_hist.hist_type, updated_bins)

    return global_hists


def get_means(sums: dict, counts: dict) -> dict:
    means = {}
    for ds_name in sums:
        means[ds_name] = {}
        feature_sums = sums[ds_name]
        feature_counts = counts[ds_name]
        for feature in feature_sums:
            means[ds_name][feature] = feature_sums[feature] / feature_counts[feature]
    return means


def filter_numeric_features(ds_features: Dict[str, List[Feature]]) -> Dict[str, List[Feature]]:
    numeric_ds_features = {}
    for ds_name in ds_features:
        features: List[Feature] = ds_features[ds_name]
        n_features = [f for f in features if (f.data_type == DataType.INT or f.data_type == DataType.FLOAT)]
        numeric_ds_features[ds_name] = n_features

    return numeric_ds_features
