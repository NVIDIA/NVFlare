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
                converted[statistic][site_dataset] = _restore_numbers(feature_metrics[statistic][site][ds])
    return converted


def _restore_numbers(value):
    """Read nonfinite statistics from strict JSON and accept legacy numeric values."""
    if isinstance(value, str) and value in ("NaN", "Infinity", "-Infinity"):
        return float(value)
    if isinstance(value, list):
        return [_restore_numbers(item) for item in value]
    if isinstance(value, dict):
        return {key: _restore_numbers(item) for key, item in value.items()}
    return value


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
        for feature, df in feature_dfs.items():
            if plot_type not in ("main", "subplot", "both"):
                print(f"not supported plot type: '{plot_type}'")
                continue
            # Gaps between a dataset's bins can leave isolated points invisible in a line plot.
            options = {"marker": "o"} if df.isna().values.any() else {}
            if plot_type in ("main", "both"):
                df.plot.line(rot=40, title=feature, **options)
            if plot_type in ("subplot", "both"):
                df.plot.line(rot=40, subplots=True, title=feature, **options)

    def get_histogram_dataframes(self, data, display_format="sample_count", white_list_features=None) -> Dict:
        """Align datasets by bin lower edge. A missing bin is NaN, distinct from a reported zero."""
        _, pd = self.import_modules()
        target_features = self._get_target_features(list(data), white_list_features)
        feature_dfs = {}
        for feature in target_features:
            if feature not in data:
                print(f"No statistics available for feature '{feature}'.")
                continue
            converted = convert_data(data[feature])
            histograms = converted.get("histogram", {})
            if not histograms:
                print(f"No histogram available for '{feature}'. Use show_stats() to inspect the reported statistics.")
                continue
            reported_datasets = {dataset for values in converted.values() for dataset in values}
            unavailable = reported_datasets.difference(histograms)
            if unavailable:
                print(f"Histogram unavailable for '{feature}' at: {', '.join(sorted(unavailable))}.")
            hists = {}
            for ds, ds_hist in histograms.items():
                if ds_hist is None or len(ds_hist) == 0:
                    print(f"Histogram unavailable for '{feature}' at: {ds}.")
                    continue
                edges = [bucket[0] for bucket in ds_hist]
                counts = [bucket[2] for bucket in ds_hist]
                if display_format == "percent":
                    total = self.sum_counts_in_histogram(ds_hist)
                    if total == 0:
                        print(f"No histogram samples available for '{feature}' at: {ds}.")
                        continue
                    counts = [count / total for count in counts]
                hists[ds] = pd.Series(counts, index=edges)
            if not hists:
                continue
            # Rounding can give several bins the same lower edge. Align by occurrence as
            # well as edge, then restore the numeric coordinates for plotting.
            repeated = any(not series.index.is_unique for series in hists.values())
            if repeated:
                for series in hists.values():
                    occurrence = series.groupby(level=0, sort=False, dropna=False).cumcount()
                    series.index = pd.MultiIndex.from_arrays([series.index, occurrence])
            frame = pd.DataFrame(hists)
            if repeated:
                frame.index = frame.index.get_level_values(0)
            feature_dfs[feature] = frame

        return feature_dfs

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
