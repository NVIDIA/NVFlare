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
            # a numeric index holding -inf leaves the first point off the axis, so plot by position
            positional = _NEG_INF in df.index

            def plot(subplots=False):
                plot_df = df.reset_index(drop=True) if positional else df
                axes = plot_df.plot.line(rot=40, title=feature, subplots=subplots)
                if positional:
                    for ax in axes.flat if subplots else [axes]:
                        ax.set_xticks(range(len(df)), labels=df.index.astype(str), rotation=40)
                return axes

            if plot_type == "both":
                plot()
                plot(subplots=True)
            elif plot_type == "main":
                plot()
            elif plot_type == "subplot":
                plot(subplots=True)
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
            xs = {name: hist for name, hist in converted["histogram"].items() if hist}
            if not xs:
                feature_hists[feature] = {}
                feature_edges[feature] = []
                continue

            # counts stay aligned by bin position on the grid every site was asked for
            num_bins = len(next(iter(xs.values())))
            if any(len(hist) != num_bins for hist in xs.values()):
                raise ValueError(f"{feature}: incompatible histogram grids")

            labels = []
            for index, buckets in enumerate(zip(*xs.values())):
                # a site may widen only the outermost edges to an infinity; every other
                # edge at the same position has to agree for the counts to share a row
                lows = {b[0] for b in buckets if not (index == 0 and b[0] == _NEG_INF)}
                highs = {b[1] for b in buckets if not (index == num_bins - 1 and b[1] == _POS_INF)}
                if len(lows) > 1 or len(highs) > 1:
                    raise ValueError(f"{feature}: incompatible histogram grids")
                # the first row carries -inf as its label whenever any site reports it
                labels.append(min(b[0] for b in buckets))

            hists = {}
            for name, hist in xs.items():
                counts = [b[2] for b in hist]
                if display_format == "percent":
                    total = sum(counts)
                    counts = [count / total if total else 0 for count in counts]
                hists[name] = counts

            feature_hists[feature] = hists
            feature_edges[feature] = labels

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
