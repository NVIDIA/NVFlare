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

from typing import Dict

from nvflare.fuel.utils.import_utils import optional_import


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
            counts_by_dataset = {}
            edges = set()
            for ds in xs:
                ds_hist = xs[ds]
                sum_value = self.sum_counts_in_histogram(ds_hist)
                counts = {}
                for bucket in ds_hist:
                    # key on the full range, not its lower edge: a histogram can hold
                    # (0, 1) and (0, 2) side by side, and a lower-edge key would
                    # overwrite one of them and drop its samples from the chart
                    bucket_range = (bucket[0], bucket[1])
                    edges.add(bucket_range)
                    count = bucket[2] / sum_value if display_format == "percent" else bucket[2]
                    # rounding the edges down to the display precision can put two
                    # narrow bins on the same range, so add to what the range already
                    # holds; assigning would keep only the last bin and lose samples
                    counts[bucket_range] = counts.get(bucket_range, 0) + count
                counts_by_dataset[ds] = counts

            # datasets can report different ranges, so index on every range seen
            # and let a dataset contribute 0 where it has no bucket
            ranges = sorted(edges)
            lower_edges = [r[0] for r in ranges]
            if len(set(lower_edges)) == len(lower_edges):
                # no two ranges share a lower edge, so the lower edge identifies a
                # bucket on its own; keeping it as the index leaves the x axis
                # numeric, as it was before the ranges were tracked in full
                feature_edges[feature] = lower_edges
            else:
                # sites that bin their own data can report (0, 1) and (0, 2) at once,
                # and the lower edge would then label both; the full range is the
                # only key that keeps them apart
                feature_edges[feature] = ranges
            feature_hists[feature] = {
                ds: [counts.get(r, 0) for r in ranges] for ds, counts in counts_by_dataset.items()
            }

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
