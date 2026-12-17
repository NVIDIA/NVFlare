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

from nvflare.app_common.abstract.statistics_spec import Bin, BinRange, DataType, Feature, Histogram, HistogramType
from nvflare.app_common.app_constant import StatisticsConstants as StC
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
                global_metrics[metric] = accumulate_metrics(client_counts, global_metrics[metric], precision)
        elif metric == StC.STATS_SUM:
            for client_name in stats:
                global_metrics[metric] = accumulate_metrics(stats[client_name], global_metrics[metric], precision)
        elif metric == StC.STATS_MEAN:
            global_metrics[metric] = get_means(
                global_metrics[StC.STATS_SUM], global_metrics[StC.STATS_COUNT], precision
            )
        elif metric == StC.STATS_MAX:
            for client_name in stats:
                global_metrics[metric] = get_min_or_max_values(
                    stats[client_name], global_metrics[metric], max, precision
                )
        elif metric == StC.STATS_MIN:
            for client_name in stats:
                global_metrics[metric] = get_min_or_max_values(
                    stats[client_name], global_metrics[metric], min, precision
                )
        elif metric == StC.STATS_HISTOGRAM:
            for client_name in stats:
                global_metrics[metric] = accumulate_hists(stats[client_name], global_metrics[metric])
        elif metric == StC.STATS_VAR:
            for client_name in stats:
                global_metrics[metric] = accumulate_metrics(stats[client_name], global_metrics[metric], precision)
        elif metric == StC.STATS_STDDEV:
            ds_vars = global_metrics[StC.STATS_VAR]
            ds_stddev = {}
            for ds_name in ds_vars:
                ds_stddev[ds_name] = {}
                feature_vars = ds_vars[ds_name]
                for feature in feature_vars:
                    ds_stddev[ds_name][feature] = round(sqrt(feature_vars[feature]), precision)

                global_metrics[StC.STATS_STDDEV] = ds_stddev
        elif metric == StC.STATS_QUANTILE:
            global_metrics[metric] = get_quantiles(stats, statistic_configs, precision)

    return global_metrics


def accumulate_metrics(metrics: dict, global_metrics: dict, precision: int) -> dict:
    for ds_name in metrics:
        if ds_name not in global_metrics:
            global_metrics[ds_name] = {}

        feature_metrics = metrics[ds_name]
        for feature_name in feature_metrics:
            if feature_metrics[feature_name] is not None:
                if feature_name not in global_metrics[ds_name]:
                    global_metrics[ds_name][feature_name] = round(feature_metrics[feature_name], precision)
                else:
                    global_metrics[ds_name][feature_name] = round(
                        global_metrics[ds_name][feature_name] + feature_metrics[feature_name], precision
                    )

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


def get_min_or_max_values(metrics: dict, global_metrics: dict, fn2, precision: int = 4) -> dict:
    """Use 2 argument function to calculate fn2(global, client), for example, min or max.

    .. note::

        The global min/max values are min/max of all clients and all datasets.

    Args:
        metrics: client's metric
        global_metrics: global metrics
        fn2: two-argument function such as min or max
        precision: decimal number precision

    Returns: Dict[dataset, Dict[feature, int]]

    """
    for ds_name in metrics:
        if ds_name not in global_metrics:
            global_metrics[ds_name] = {}

        feature_metrics = metrics[ds_name]
        for feature_name in feature_metrics:
            if feature_name not in global_metrics[ds_name]:
                global_metrics[ds_name][feature_name] = round(feature_metrics[feature_name], precision)
            else:
                global_metrics[ds_name][feature_name] = round(
                    fn2(global_metrics[ds_name][feature_name], feature_metrics[feature_name]), precision
                )

    results = {}
    for ds_name in global_metrics:
        for feature_name in global_metrics[ds_name]:
            if feature_name not in results:
                results[feature_name] = round(global_metrics[ds_name][feature_name], precision)
            else:
                results[feature_name] = round(
                    fn2(results[feature_name], global_metrics[ds_name][feature_name]), precision
                )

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
    finite-to-finite endpoint differences. ``precision=None`` keeps the exact
    source boundaries, as required for hierarchical histograms.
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


def _snap_edge(value: float, reference: float, width: float) -> float:
    """Return ``reference`` when ``value`` differs from it only by float precision.

    A site that builds its edges with ``np.histogram`` on float32 data gets float32
    edges, which differ from the float64 edges of the same grid in the last bits.
    The tolerance follows both the bin width and the edge magnitude, and stays
    below a quarter of a bin so that different edges of a grid never match. A bin
    with an infinite edge has no width, so only the magnitude term applies.
    """
    if not (isfinite(value) and isfinite(reference)):
        return value
    tol = 1e-6 * max(abs(value), abs(reference))
    if isfinite(width):
        tol = min(max(1e-3 * width, tol), 0.25 * width)
    return reference if abs(value - reference) <= tol else value


def accumulate_hists(
    metrics: Dict[str, Dict[str, Histogram]], global_hists: Dict[str, Dict[str, Histogram]], precision: int = 4
) -> Dict[str, Dict[str, Histogram]]:
    for ds_name in metrics:
        feature_hists = metrics[ds_name]
        if ds_name not in global_hists:
            global_hists[ds_name] = {}

        for feature in feature_hists:
            hist: Histogram = feature_hists[feature]
            if feature not in global_hists[ds_name]:
                g_bins = []
                for bucket in hist.bins:
                    g_bins.append(Bin(bucket.low_value, bucket.high_value, bucket.sample_count))
                g_hist = Histogram(HistogramType.STANDARD, g_bins)
                global_hists[ds_name][feature] = g_hist
            else:
                g_hist = global_hists[ds_name][feature]
                if len(hist.bins) == len(g_hist.bins):
                    snapped = []
                    for i, (old, new) in enumerate(zip(g_hist.bins, hist.bins)):
                        # a bin with an infinite edge uses the width of a finite neighbor
                        widths = [b.high_value - b.low_value for b in (old, new, *g_hist.bins[max(i - 1, 0) : i + 2])]
                        width = next((w for w in widths if isfinite(w)), float("inf"))
                        low = _snap_edge(new.low_value, old.low_value, width)
                        high = _snap_edge(new.high_value, old.high_value, width)
                        snapped.append(Bin(low, high, new.sample_count))
                    hist = Histogram(hist.hist_type, snapped, hist.hist_name)
                reconciled = _merge_matching_histogram_infinity_edges(g_hist, hist, precision=None)
                if reconciled is not None:
                    global_hists[ds_name][feature] = reconciled
                    continue
                g_buckets = bins_to_dict(g_hist.bins)
                for bucket in hist.bins:
                    bin_range = BinRange(bucket.low_value, bucket.high_value)
                    if bin_range in g_buckets:
                        g_buckets[bin_range] += bucket.sample_count
                    else:
                        g_buckets[bin_range] = bucket.sample_count

                # update ordered bins
                updated_bins = []
                for gb in g_hist.bins:
                    bin_range = BinRange(gb.low_value, gb.high_value)
                    updated_bins.append(Bin(gb.low_value, gb.high_value, g_buckets[bin_range]))

                global_hists[ds_name][feature] = Histogram(g_hist.hist_type, updated_bins)

    return global_hists


def get_means(sums: dict, counts: dict, precision: int = 4) -> dict:
    means = {}
    for ds_name in sums:
        means[ds_name] = {}
        feature_sums = sums[ds_name]
        feature_counts = counts[ds_name]
        for feature in feature_sums:
            means[ds_name][feature] = round(feature_sums[feature] / feature_counts[feature], precision)
    return means


def filter_numeric_features(ds_features: Dict[str, List[Feature]]) -> Dict[str, List[Feature]]:
    numeric_ds_features = {}
    for ds_name in ds_features:
        features: List[Feature] = ds_features[ds_name]
        n_features = [f for f in features if (f.data_type == DataType.INT or f.data_type == DataType.FLOAT)]
        numeric_ds_features[ds_name] = n_features

    return numeric_ds_features
