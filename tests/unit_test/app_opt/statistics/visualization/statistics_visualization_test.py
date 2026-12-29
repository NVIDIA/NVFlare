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


@pytest.mark.parametrize("histogram", [None, []])
def test_empty_site_histogram_does_not_discard_an_available_site(visualization, histogram, capsys):
    data = {"x": {"histogram": {"empty": {"train": histogram}, "available": {"test": [[1, 2, 4]]}}}}
    result = visualization.get_histogram_dataframes(data, "percent", ["x"])
    assert result["x"].to_dict() == {"available-test": {1: 1.0}}
    assert "empty-train" in capsys.readouterr().out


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
