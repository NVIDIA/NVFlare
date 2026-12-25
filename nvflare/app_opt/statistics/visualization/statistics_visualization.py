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

from typing import Dict, Optional, Tuple

from nvflare.fuel.utils.import_utils import optional_import

_NEG_INF = float("-inf")
_POS_INF = float("inf")


def convert_data(feature_metrics) -> dict:
    converted = {}
    for statistic in feature_metrics:
        converted[statistic] = {}
        for site in feature_metrics[statistic]:
            for ds in feature_metrics[statistic][site]:
                site_dataset = f"{site}-{ds}"
                converted[statistic][site_dataset] = feature_metrics[statistic][site][ds]
    return converted


class Visualization:
    def import_modules(self):
        display, import_flag = optional_import(module="IPython.display", name="display")
        if not import_flag:
            print(display.failure)
        pd, import_flag = optional_import(module="pandas")
        if not import_flag:
            print(pd.failure)
        return display, pd

    def show_stats(self, data, white_list_features=None):
        if white_list_features is None:
            white_list_features = []

        display, pd = self.import_modules()
        all_features = [k for k in data]
        target_features = self._get_target_features(all_features, white_list_features)
        for feature in target_features:
            print(f"\n{feature}\n")
            feature_metrics = data[feature]
            converted = convert_data(feature_metrics)
            df = pd.DataFrame.from_dict(converted)
            display(df)

    def show_histograms(self, data, display_format="sample_count", white_list_features=None, plot_type="both"):
        if white_list_features is None:
            white_list_features = []
        feature_dfs = self.get_histogram_dataframes(data, display_format, white_list_features)
        self.show_dataframe_plots(feature_dfs, plot_type)

    def show_dataframe_plots(self, feature_dfs, plot_type="both"):
        for feature in feature_dfs:
            df = feature_dfs[feature]
            if plot_type == "both":
                axes = df.plot.line(rot=40, title=feature)
                axes = df.plot.line(rot=40, subplots=True, title=feature)
            elif plot_type == "main":
                axes = df.plot.line(rot=40, title=feature)
            elif plot_type == "subplot":
                axes = df.plot.line(rot=40, subplots=True, title=feature)
            else:
                print(f"not supported plot type: '{plot_type}'")

    def get_histogram_dataframes(self, data, display_format="sample_count", white_list_features=None) -> Dict:
        if white_list_features is None:
            white_list_features = []
        display, pd = self.import_modules()
        (hists, edges) = self._prepare_histogram_data(data, display_format, white_list_features)
        all_features = [k for k in edges]
        target_features = self._get_target_features(all_features, white_list_features)

        feature_dfs = {}
        for feature in target_features:
            hist_data = hists[feature]
            index = edges[feature]
            df = pd.DataFrame(hist_data, index=index)
            feature_dfs[feature] = df

        return feature_dfs

    def _prepare_histogram_data(self, data, display_format="sample_count", white_list_features=None):
        if white_list_features is None:
            white_list_features = []
        all_features = [k for k in data]
        target_features = self._get_target_features(all_features, white_list_features)

        feature_hists = {}
        feature_edges = {}

        for feature in target_features:
            converted = convert_data(data[feature])
            xs = converted["histogram"]
            bounds_by_key = _bounds_per_dataset(data[feature]["histogram"], xs)
            per_site = {}
            display_lows = {}
            for ds, ds_hist in xs.items():
                bounds = bounds_by_key[ds]
                counts = {}
                total = 0
                for bucket in ds_hist:
                    key = _bucket_key(bucket, bounds)
                    counts[key] = counts.get(key, 0) + bucket[2]
                    total += bucket[2]
                    if bucket[0] == _NEG_INF:
                        # the bucket is summed into the grid's first row, but a site that saw
                        # -inf is the reason that row is labelled with it
                        display_lows[key] = _NEG_INF
                per_site[ds] = (counts, total)

            keys = sorted({key for counts, _ in per_site.values() for key in counts})
            hists = {}
            for ds, (counts, total) in per_site.items():
                if display_format == "percent":
                    hists[ds] = [counts.get(key, 0) / total if total else 0 for key in keys]
                else:
                    hists[ds] = [counts.get(key, 0) for key in keys]
            feature_hists[feature] = hists
            feature_edges[feature] = _row_labels(keys, display_lows)

        return feature_hists, feature_edges

    def sum_counts_in_histogram(self, hist):
        sum_value = 0
        for bucket in hist:
            sum_value += bucket[2]
        return sum_value

    def _get_target_features(self, all_features, white_list_features=None):
        if white_list_features is None:
            white_list_features = []
        target_features = white_list_features
        if not white_list_features:
            target_features = all_features
        return target_features


def _bounds_per_dataset(site_datasets, xs) -> Dict:
    """The outer bounds of each dataset's grid.

    The server picks the histogram range for every dataset separately, so a train bucket
    that saw -inf belongs on the train grid: sharing one set of bounds across datasets
    would widen it onto the test grid's lower edge and hide it from the train buckets of
    the sites that stayed inside the range.
    """
    dataset_names = {name for datasets in site_datasets.values() for name in datasets}
    # longest name first: "pre-train" also ends in "-train", and matching the shorter one
    # would file its columns under another dataset's bounds
    dataset_names = sorted(dataset_names, key=len, reverse=True)
    groups = {}
    for key, hist in xs.items():
        dataset = next((name for name in dataset_names if key.endswith("-" + name)), None)
        groups.setdefault(dataset, {})[key] = hist
    bounds = {}
    for members in groups.values():
        shared = _shared_bounds(members)
        for key in members:
            bounds[key] = shared
    return bounds


def _shared_bounds(xs) -> Optional[Tuple[Optional[float], Optional[float]]]:
    """The outer bounds of the grid every site was asked for.

    Every site bins the same range, so the finite edges they agree on give the bounds of
    that grid, and a site that saw an infinity only widens its own outer edge past them.
    The two sides are resolved on their own: a histogram whose every upper edge is +inf
    still has a usable lower bound, and giving up on both sides split such a bin in two.
    """
    lows = [bucket[0] for ds_hist in xs.values() for bucket in ds_hist if bucket[0] != _NEG_INF]
    highs = [bucket[1] for ds_hist in xs.values() for bucket in ds_hist if bucket[1] != _POS_INF]
    low = min(lows) if lows else None
    high = max(highs) if highs else None
    if low is None and high is None:
        return None
    if low is not None and high is not None and low >= high:
        # a single finite edge separates the two buckets and cannot stand for both, so
        # widening onto it would merge them; the reported infinities stay part of the key
        return None
    return low, high


def _bucket_key(bucket, bounds):
    """Key a bucket by its edges instead of its position in the edge list.

    Keying by position is what let `(0, 0.5)` from one site and `(-inf, 0.5)` from another
    share the first key: the lower edge never entered the comparison. The two outer edges
    are normalised onto the grid's bounds first, so a site that saw an infinity sums into
    the row the grid gives it instead of into a row of its own. A side without a finite
    bound has nothing to widen onto and keeps the infinity it reported.
    """
    low, high = bucket[0], bucket[1]
    if bounds is not None:
        if low == _NEG_INF and bounds[0] is not None:
            low = bounds[0]
        if high == _POS_INF and bounds[1] is not None:
            high = bounds[1]
    return low, high


def _row_labels(keys, display_lows):
    """The row label of each bucket key.

    Two datasets with different ranges can give two keys the same lower edge, e.g. a train
    bucket `(0.0, 0.5)` and a test bucket `(0.0, 1.0)`: labelling rows by the lower edge
    alone dropped the upper one and made the frame carry the same label twice. Those rows
    keep both endpoints; the rest stay a bare lower edge.
    """
    labels = [display_lows.get(key, key[0]) for key in keys]
    repeated = {label for label in labels if labels.count(label) > 1}
    return [f"({label}, {high})" if label in repeated else label for label, (_, high) in zip(labels, keys)]
