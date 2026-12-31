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

from unittest.mock import Mock

import numpy as np
import pytest

from nvflare.app_opt.statistics.visualization.statistics_visualization import Visualization

pd = pytest.importorskip("pandas")


@pytest.fixture
def visualization(monkeypatch):
    result = Visualization()
    monkeypatch.setattr(result, "import_modules", lambda: (Mock(), pd))
    return result


def test_count_only_report_has_no_histogram_instead_of_raising(visualization, capsys):
    data = {"intensity": {"count": {"site-1": {"train": 100}}}}
    assert visualization.get_histogram_dataframes(data, white_list_features=["intensity"]) == {}
    message = capsys.readouterr().out
    assert "No histogram available for 'intensity'" in message
    assert "show_stats()" in message
    assert "privacy" not in message.lower()  # The report does not identify why the histogram is absent.


def test_available_histograms_survive_missing_features_and_sites(visualization, capsys):
    data = {
        "missing": {"count": {"site-1": {"train": 100}}},
        "available": {
            "count": {"site-1": {"train": 100}, "site-2": {"train": 100}},
            "histogram": {"site-2": {"train": [[0, 1, 2], [1, 2, 3]]}},
        },
    }
    result = visualization.get_histogram_dataframes(data)
    assert list(result) == ["available"]
    pd.testing.assert_frame_equal(result["available"], pd.DataFrame({"site-2-train": [2, 3]}, index=[0, 1]))
    assert "site-1-train" in capsys.readouterr().out


@pytest.mark.parametrize("histogram", [None, [], np.empty((0, 3))])
def test_empty_site_histogram_does_not_discard_an_available_site(visualization, histogram, capsys):
    data = {"x": {"histogram": {"empty": {"train": histogram}, "available": {"test": [[1, 2, 4]]}}}}
    result = visualization.get_histogram_dataframes(data, "percent", ["x"])
    assert result["x"].to_dict() == {"available-test": {1: 1.0}}
    assert "empty-train" in capsys.readouterr().out


@pytest.mark.parametrize("display_format, expected", [("sample_count", [2, 3]), ("percent", [0.4, 0.6])])
def test_numpy_histogram(visualization, display_format, expected):
    data = {"x": {"histogram": {"site": {"train": np.array([[0, 1, 2], [1, 2, 3]])}}}}
    df = visualization.get_histogram_dataframes(data, display_format)["x"]
    pd.testing.assert_frame_equal(df, pd.DataFrame({"site-train": expected}, index=[0, 1]))


@pytest.mark.parametrize("test_bins", [[[10, 11, 4], [11, 12, 6]], [[10, 11, 4], [11, 12, 6], [12, 13, 10]]])
def test_datasets_keep_their_own_bin_edges_after_an_empty_histogram(visualization, test_bins):
    datasets = {"empty": [], "train": [[0, 1, 2], [1, 2, 3]], "test": test_bins}
    data = {"x": {"histogram": {"site": datasets}}}
    df = visualization.get_histogram_dataframes(data)["x"]
    assert list(df.columns) == ["site-train", "site-test"]
    assert df["site-train"].dropna().to_dict() == {0: 2, 1: 3}
    assert df["site-test"].dropna().to_dict() == {low: count for low, _, count in test_bins}
    assert pd.isna(df.loc[0, "site-test"])


def test_overlapping_grids_normalize_each_dataset_separately(visualization):
    datasets = {"train": [[0, 1, 0], [1, 2, 2]], "test": [[1, 2, 3], [2, 3, 1]]}
    data = {"x": {"histogram": {"site": datasets}}}
    df = visualization.get_histogram_dataframes(data, "percent")["x"]
    expected = pd.DataFrame({"site-train": [0.0, 1.0, np.nan], "site-test": [np.nan, 0.75, 0.25]}, index=[0, 1, 2])
    pd.testing.assert_frame_equal(df, expected)


def test_plot_marks_isolated_points_for_interleaved_grids(visualization, monkeypatch):
    plot = Mock()
    monkeypatch.setattr(pd.plotting.PlotAccessor, "line", plot)
    datasets = {"train": [[0, 2, 3], [2, 4, 1]], "test": [[1, 3, 4], [3, 5, 6]]}
    visualization.show_histograms({"x": {"histogram": {"site": datasets}}})
    assert plot.call_count == 2
    assert all(call.kwargs.get("marker") for call in plot.call_args_list)

    plot.reset_mock()
    visualization.show_histograms({"x": {"histogram": {"site": {"train": datasets["train"]}}}}, plot_type="main")
    plot.assert_called_once_with(rot=40, title="x")


def test_zero_sample_percentages_are_unavailable(visualization, capsys):
    data = {"x": {"histogram": {"site-1": {"train": [[0, 1, 0], [1, 2, 0]]}}}}
    assert visualization.get_histogram_dataframes(data, "percent") == {}
    assert "No histogram samples" in capsys.readouterr().out
    assert visualization.get_histogram_dataframes(data)["x"].to_dict() == {"site-1-train": {0: 0, 1: 0}}


def test_show_histograms_only_plots_available_features(visualization, monkeypatch):
    plot = Mock()
    monkeypatch.setattr(visualization, "show_dataframe_plots", plot)
    visualization.show_histograms({"x": {"count": {"site-1": {"train": 100}}}})
    plot.assert_called_once_with({}, "both")


def test_unknown_feature_is_reported_as_unavailable(visualization, capsys):
    assert visualization.get_histogram_dataframes({}, white_list_features=["unknown"]) == {}
    assert "No statistics available for feature 'unknown'" in capsys.readouterr().out


@pytest.mark.parametrize("edge", [0.0, -np.inf])
@pytest.mark.parametrize("display_format, expected", [("sample_count", [1, 3, 6]), ("percent", [0.1, 0.3, 0.6])])
def test_repeated_lower_edges_preserve_each_bin_on_mixed_grids(visualization, edge, display_format, expected):
    datasets = {
        "narrow": [[edge, edge, 1], [edge, 1, 3], [1, 2, 6]],
        "wide": [[edge, 2, 2], [2, 4, 3]],
    }
    data = {"x": {"histogram": {"site": datasets}}}
    frame = visualization.get_histogram_dataframes(data, display_format)["x"]

    assert frame.index.tolist() == [edge, edge, 1, 2]
    assert frame["site-narrow"].dropna().tolist() == expected
    assert frame["site-wide"].dropna().tolist() == ([2, 3] if display_format == "sample_count" else [0.4, 0.6])
    assert pd.isna(frame["site-wide"].iloc[1])
