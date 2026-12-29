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

import json

import pytest

from nvflare.app_common.abstract.statistics_spec import Bin
from nvflare.app_opt.statistics.visualization.statistics_visualization import Visualization

NEG_INF = float("-inf")
POS_INF = float("inf")


def _hist(*buckets):
    return [Bin(low, high, count) for low, high, count in buckets]


def _frame(site_hists, display_format="sample_count"):
    data = {"f": {"histogram": {site: {"train": hist} for site, hist in site_hists.items()}}}
    return Visualization().get_histogram_dataframes(data, display_format=display_format)["f"]


def test_negative_infinity_sums_into_the_first_grid_row():
    frame = _frame({"A": _hist((0.0, 0.5, 1), (0.5, 1.0, 1)), "B": _hist((NEG_INF, 0.5, 2), (0.5, 1.0, 1))})

    # the site that saw -inf still contributes to the first bin the grid asked for, and it
    # is the reason that row is labelled with the infinity it reported
    assert list(frame.index) == [NEG_INF, 0.5]
    assert frame["A-train"].tolist() == [1, 1]
    assert frame["B-train"].tolist() == [2, 1]


def test_positive_infinity_sums_into_the_last_grid_row():
    frame = _frame({"A": _hist((0.0, 0.5, 1), (0.5, 1.0, 1)), "B": _hist((0.0, 0.5, 2), (0.5, POS_INF, 1))})

    # the last row keeps the grid's own lower edge instead of adding a row for the infinity
    assert list(frame.index) == [0.0, 0.5]
    assert frame["A-train"].tolist() == [1, 1]
    assert frame["B-train"].tolist() == [2, 1]


def test_percent_shares_are_taken_per_site():
    frame = _frame({"A": _hist((0.0, 0.5, 1), (0.5, 1.0, 1)), "B": _hist((NEG_INF, 0.5, 2), (0.5, 1.0, 1))}, "percent")

    assert frame["A-train"].tolist() == pytest.approx([0.5, 0.5])
    assert frame["B-train"].tolist() == pytest.approx([2 / 3, 1 / 3])


@pytest.mark.parametrize("display_format", ["sample_count", "percent"])
def test_site_order_does_not_change_the_frame(display_format):
    site_hists = {"A": _hist((0.0, 0.5, 1), (0.5, 1.0, 1)), "B": _hist((NEG_INF, 0.5, 2), (0.5, 1.0, 1))}
    forward = _frame(site_hists, display_format)
    backward = _frame(dict(reversed(list(site_hists.items()))), display_format)

    # the row index used to come from whichever site was first, so the same two histograms
    # produced two different frames
    assert list(forward.index) == list(backward.index)
    assert forward.sort_index(axis=1).equals(backward.sort_index(axis=1))


def test_one_bin_with_infinities_stays_on_one_row():
    frame = _frame({"A": _hist((0.25, POS_INF, 2)), "B": _hist((NEG_INF, POS_INF, 3))})

    # every edge is an infinity, so the only row is labelled with the -inf one site reported
    assert list(frame.index) == [NEG_INF]
    assert frame["A-train"].tolist() == [2]
    assert frame["B-train"].tolist() == [3]


def test_empty_histograms_are_left_out():
    data = {
        "f": {
            "histogram": {
                "A": {"train": _hist((0.0, 0.5, 1), (0.5, 1.0, 1))},
                "B": {"train": []},
            }
        }
    }
    frame = Visualization().get_histogram_dataframes(data)["f"]

    assert list(frame.columns) == ["A-train"]
    assert list(frame.index) == [0.0, 0.5]


def test_a_feature_without_any_bucket_gets_an_empty_frame():
    frame = _frame({"A": []})

    assert frame.empty
    assert list(frame.columns) == []
    assert list(frame.index) == []


@pytest.mark.parametrize(
    "site_hists",
    [
        # different number of bins
        {"A": _hist((0.0, 0.5, 1), (0.5, 1.0, 1)), "B": _hist((0.0, 0.5, 2), (0.5, 0.75, 1), (0.75, 1.0, 1))},
        # same number of bins, different inner edges
        {"A": _hist((0.0, 0.5, 1), (0.5, 1.0, 1)), "B": _hist((0.0, 0.25, 2), (0.25, 1.0, 1))},
        # same number of bins, different finite outer edges
        {"A": _hist((0.0, 0.5, 1), (0.5, 1.0, 1)), "B": _hist((-1.0, 0.5, 2), (0.5, 1.0, 1))},
    ],
)
def test_incompatible_grids_are_rejected(site_hists):
    # positional counts only line up when every site binned the same grid
    with pytest.raises(ValueError, match="incompatible histogram grids"):
        _frame(site_hists)


def test_datasets_on_different_grids_are_rejected():
    data = {
        "f": {
            "histogram": {
                "A": {
                    "train": _hist((NEG_INF, 0.5, 1), (0.5, 1.0, 1)),
                    "test": _hist((-1.0, 0.0, 1), (0.0, 1.0, 1)),
                }
            }
        }
    }

    with pytest.raises(ValueError, match="incompatible histogram grids"):
        Visualization().get_histogram_dataframes(data)


def test_buckets_loaded_from_json_still_plot():
    # reports are saved as JSON, where a Bin becomes a plain three-item list
    data = {"f": {"histogram": {"A": {"train": _hist((0.0, 0.5, 1), (0.5, 1.0, 1))}}}}
    frame = Visualization().get_histogram_dataframes(json.loads(json.dumps(data)))["f"]

    assert list(frame.index) == [0.0, 0.5]
    assert frame["A-train"].tolist() == [1, 1]


@pytest.mark.parametrize("plot_type", ["main", "subplot"])
def test_infinite_edges_are_plotted_at_finite_positions(plot_type):
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    frame = _frame({"A": _hist((0.0, 0.5, 1), (0.5, 1.0, 1)), "B": _hist((NEG_INF, 0.5, 2), (0.5, 1.0, 1))})

    Visualization().show_dataframe_plots({"f": frame}, plot_type=plot_type)
    axes = plt.gcf().axes
    plt.close("all")

    # -inf used to be read as an x coordinate, which leaves one point per series and no line
    assert axes
    for ax in axes:
        for line in ax.lines:
            assert list(line.get_xdata()) == [0.0, 1.0]
    # shared subplots only draw tick labels under the last axes
    assert [label.get_text() for label in axes[-1].get_xticklabels()][0] == "-inf"
