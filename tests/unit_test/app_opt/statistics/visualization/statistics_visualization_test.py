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

    # the last row keeps the grid's own lower edge: keying the outer bin by the reported
    # infinity would split it into (0.5, 1.0) and (0.5, inf)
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


def test_buckets_kept_apart_when_one_finite_edge_separates_them():
    frame = _frame({"A": _hist((NEG_INF, 0.5, 2), (0.5, POS_INF, 3))})

    # 0.5 is the only finite edge either bucket has, so it cannot stand for both the upper
    # edge of the first bucket and the lower edge of the second: widening onto it would key
    # both buckets alike and report one row of 5
    assert list(frame.index) == [NEG_INF, 0.5]
    assert frame["A-train"].tolist() == [2, 3]


def test_bounds_are_shared_within_a_dataset_only():
    data = {
        "f": {
            "histogram": {
                "A": {
                    "train": _hist((NEG_INF, 0.5, 1), (0.5, 1.0, 1)),
                    "test": _hist((-1.0, 0.0, 1), (0.0, 1.0, 1)),
                },
                "B": {"train": _hist((0.0, 0.5, 2), (0.5, 1.0, 1))},
            }
        }
    }
    frame = Visualization().get_histogram_dataframes(data)["f"]

    # the test grid reaches -1.0, so one set of bounds for every dataset would push A's
    # train bucket to (-1.0, 0.5) and leave it on a row of its own instead of on B's (0.0, 0.5)
    assert any(a == 1 and b == 2 for a, b in zip(frame["A-train"], frame["B-train"]))


def test_one_bin_with_infinities_stays_on_one_row():
    frame = _frame({"A": _hist((0.25, POS_INF, 2)), "B": _hist((NEG_INF, POS_INF, 3))})

    # every upper edge is +inf, so the grid only has a lower bound; the site that saw -inf
    # still belongs on that one row instead of on a row of its own
    assert list(frame.index) == [NEG_INF]
    assert frame["A-train"].tolist() == [2]
    assert frame["B-train"].tolist() == [3]


def test_dataset_name_ending_in_another_dataset_name_keeps_its_bounds():
    data = {
        "f": {
            "histogram": {
                "A": {
                    "pre-train": _hist((NEG_INF, 0.5, 1), (0.5, 1.0, 1)),
                    "train": _hist((-1.0, 0.0, 1), (0.0, 1.0, 1)),
                },
                "B": {"pre-train": _hist((0.0, 0.5, 2), (0.5, 1.0, 1))},
            }
        }
    }
    frame = Visualization().get_histogram_dataframes(data)["f"]

    # "A-pre-train" also ends in "-train": matching the shorter name filed it under the
    # train grid, whose lower edge of -1.0 widened its -inf bucket onto a row of its own
    assert any(a == 1 and b == 2 for a, b in zip(frame["A-pre-train"], frame["B-pre-train"]))


def test_rows_sharing_a_lower_edge_keep_their_upper_edge():
    data = {
        "f": {
            "histogram": {
                "A": {
                    "train": _hist((0.0, 0.5, 1), (0.5, 1.0, 1)),
                    "test": _hist((0.0, 1.0, 1), (1.0, 2.0, 1)),
                }
            }
        }
    }
    frame = Visualization().get_histogram_dataframes(data)["f"]

    # the train (0.0, 0.5) and test (0.0, 1.0) buckets both start at 0.0: a bare lower edge
    # labelled two different buckets alike, so a count landed on the other bucket's row
    assert len(frame.index) == len(set(frame.index)) == 4
    assert "(0.0, 0.5)" in list(frame.index)
    assert "(0.0, 1.0)" in list(frame.index)
