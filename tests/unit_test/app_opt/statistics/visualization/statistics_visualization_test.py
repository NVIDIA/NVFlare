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

from nvflare.app_opt.statistics.visualization.statistics_visualization import Visualization


class TestHistogramDataframes:
    def test_indexes_on_every_range_any_dataset_reported(self):
        # sites bin their own data, so the global histogram can hold a range that
        # the individual datasets never produced
        data = {
            "x": {
                "histogram": {
                    "site-1": {"train": [(0.0, 1.0, 2), (1.0, 2.0, 1)]},
                    "site-2": {"train": [(1.0, 2.0, 3), (2.0, 3.0, 4)]},
                    "GLOBAL": {"train": [(0.0, 1.0, 2), (1.0, 2.0, 4), (2.0, 3.0, 4)]},
                }
            }
        }

        df = Visualization().get_histogram_dataframes(data)["x"]

        # every lower edge is distinct, so the index keeps the numeric lower edges
        # and the plot keeps its numeric x axis
        assert list(df.index) == [0.0, 1.0, 2.0]
        assert df.index.dtype.kind == "f"
        assert list(df["site-1-train"]) == [2, 1, 0]
        assert list(df["site-2-train"]) == [0, 3, 4]
        assert list(df["GLOBAL-train"]) == [2, 4, 4]

    def test_percent_format_leaves_missing_range_at_zero(self):
        data = {
            "x": {
                "histogram": {
                    "site-1": {"train": [(0.0, 1.0, 1), (1.0, 2.0, 1)]},
                    "site-2": {"train": [(1.0, 2.0, 3), (2.0, 3.0, 1)]},
                }
            }
        }

        df = Visualization().get_histogram_dataframes(data, display_format="percent")["x"]

        assert list(df["site-1-train"]) == [0.5, 0.5, 0.0]
        assert list(df["site-2-train"]) == [0.0, 0.75, 0.25]

    def test_keeps_ranges_that_share_a_lower_edge(self):
        # sites that bin their own data can leave the global histogram holding
        # (0, 1) and (0, 2) at once; keying on the lower edge alone drops one
        data = {
            "x": {
                "histogram": {
                    "site-1": {"train": [(0.0, 1.0, 5), (1.0, 2.0, 1)]},
                    "GLOBAL": {"train": [(0.0, 1.0, 5), (0.0, 2.0, 7), (1.0, 2.0, 1)]},
                }
            }
        }

        df = Visualization().get_histogram_dataframes(data)["x"]

        assert list(df.index) == [(0.0, 1.0), (0.0, 2.0), (1.0, 2.0)]
        assert list(df["GLOBAL-train"]) == [5, 7, 1]
        assert list(df["site-1-train"]) == [5, 0, 1]

    def test_shared_lower_edge_switches_the_whole_index_to_ranges(self):
        # one shared lower edge is enough to make the lower edges ambiguous, and a
        # mixed index of floats and tuples would plot just as badly, so every
        # bucket falls back to its range
        data = {
            "x": {
                "histogram": {
                    "site-1": {"train": [(0.0, 1.0, 2), (5.0, 10.0, 3)]},
                    "GLOBAL": {"train": [(0.0, 1.0, 2), (0.0, 2.0, 1), (5.0, 10.0, 3)]},
                }
            }
        }

        df = Visualization().get_histogram_dataframes(data)["x"]

        assert list(df.index) == [(0.0, 1.0), (0.0, 2.0), (5.0, 10.0)]
        assert list(df["GLOBAL-train"]) == [2, 1, 3]
        assert list(df["site-1-train"]) == [2, 0, 3]

    def test_merges_bins_that_round_to_the_same_range(self):
        # the controller rounds each edge to the display precision and leaves the
        # bins alone, so two narrow bins can arrive carrying the same range; the
        # counts of that range have to add up rather than keep only the last one
        data = {
            "x": {
                "histogram": {
                    "site-1": {"train": [(0.0, 0.0, 4), (0.0, 0.0, 6), (1.0, 2.0, 3)]},
                }
            }
        }

        df = Visualization().get_histogram_dataframes(data)["x"]

        assert list(df.index) == [0.0, 1.0]
        assert list(df["site-1-train"]) == [10, 3]

        pct = Visualization().get_histogram_dataframes(data, display_format="percent")["x"]

        assert list(pct["site-1-train"]) == [10 / 13, 3 / 13]
