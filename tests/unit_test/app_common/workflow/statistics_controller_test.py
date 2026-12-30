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


from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from nvflare.apis.fl_context import FLContext
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.statistics_spec import Bin, Histogram, HistogramType, StatisticConfig
from nvflare.app_common.app_constant import StatisticsConstants as SC
from nvflare.app_common.decomposers import common_decomposers
from nvflare.app_common.executors.statistics.statistics_task_handler import StatisticsTaskHandler
from nvflare.app_common.statistics.numeric_stats import accumulate_hists, get_global_stats
from nvflare.app_common.statistics.statisitcs_objects_decomposer import fobs_registration
from nvflare.app_common.workflows.statistics_controller import StatisticsController
from nvflare.app_opt.statistics.df.df_core_statistics import DFStatisticsCore
from nvflare.fuel.utils import fobs
from tests.timing_utils import isolate_time

from .mock_statistics_controller import MockStatisticsController


class TestStatisticsController:
    @classmethod
    def setup_class(cls):
        print("starting class: {} execution".format(cls.__name__))
        statistic_configs = {
            "count": {},
            "mean": {},
            "sum": {},
            "stddev": {},
            "histogram": {"*": {"bins": 10}, "Age": {"bins": 5, "range": [0, 120]}},
        }
        cls.stats_controller = MockStatisticsController(statistic_configs=statistic_configs, writer_id="")

    def test_target_statistics(self):

        target_statistics: list[StatisticConfig] = StatisticsController._get_target_statistics(
            self.stats_controller.statistic_configs, SC.ordered_statistics[SC.STATS_1st_STATISTICS]
        )

        for mc in target_statistics:
            assert mc.name in SC.ordered_statistics[SC.STATS_1st_STATISTICS]
            if mc.name not in [SC.STATS_MAX, SC.STATS_MIN]:
                assert mc.config == {}
            else:
                assert mc.config == {"*": {"bins": 10}, "Age": {"bins": 5, "range": [0, 120]}}

        target_statistics: list[StatisticConfig] = StatisticsController._get_target_statistics(
            self.stats_controller.statistic_configs, SC.ordered_statistics[SC.STATS_2nd_STATISTICS]
        )

        for mc in target_statistics:
            assert mc.name in SC.ordered_statistics[SC.STATS_2nd_STATISTICS]
            if mc.name not in [SC.STATS_HISTOGRAM]:
                assert mc.config == {}
            else:
                assert mc.config == {"*": {"bins": 10}, "Age": {"bins": 5, "range": [0, 120]}}

    def test_wait_for_all_results_stops_after_missing_results_arrive(self):
        client_statistics = {
            "count": {"site-1": {}},
        }

        def receive_remaining_results(seconds):
            assert seconds == 0.1
            client_statistics["count"].update({"site-2": {}, "site-3": {}})

        with patch(
            "nvflare.app_common.workflows.statistics_controller.time.sleep", side_effect=receive_remaining_results
        ) as mock_sleep:
            result = StatisticsController._wait_for_all_results(
                self.stats_controller.logger, 0.5, 3, client_statistics, 0.1
            )

        assert result is True
        assert set(client_statistics["count"]) == {"site-1", "site-2", "site-3"}
        mock_sleep.assert_called_once_with(0.1)

    def test_prepare_input(self):
        xs = self.stats_controller._prepare_inputs(SC.STATS_1st_STATISTICS)
        assert xs[SC.STATISTICS_TASK_KEY] == SC.STATS_1st_STATISTICS
        seq = StatisticsController._get_target_statistics(
            self.stats_controller.statistic_configs, SC.ordered_statistics[SC.STATS_1st_STATISTICS]
        )
        rhs = [mc.name for mc in seq]
        rhs.sort()
        target_statistics: list[StatisticConfig] = fobs.loads(xs[SC.STATS_TARGET_STATISTICS])
        lhs = [mc.name for mc in target_statistics]
        lhs.sort()
        assert lhs == rhs

        # simulate aggregation and populate the global results
        self.stats_controller.global_statistics[SC.STATS_COUNT] = {"train": {"Age": 100}, "test": {"Age": 10}}
        self.stats_controller.global_statistics[SC.STATS_MEAN] = {"train": {"Age": 25}, "test": {"Age": 30}}

        self.stats_controller.global_statistics[SC.STATS_MAX] = {"train": {"Age": 120}, "test": {"Age": 120}}
        self.stats_controller.global_statistics[SC.STATS_MIN] = {"train": {"Age": 0}, "test": {"Age": 0}}

        assert self.stats_controller.global_statistics != {}

        xs = self.stats_controller._prepare_inputs(SC.STATS_2nd_STATISTICS)
        assert xs[SC.STATISTICS_TASK_KEY] == SC.STATS_2nd_STATISTICS
        seq = StatisticsController._get_target_statistics(
            self.stats_controller.statistic_configs, SC.ordered_statistics[SC.STATS_2nd_STATISTICS]
        )
        rhs = [mc.name for mc in seq]
        rhs.sort()
        target_statistics: list[StatisticConfig] = fobs.loads(xs[SC.STATS_TARGET_STATISTICS])
        lhs = [mc.name for mc in target_statistics]
        lhs.sort()
        assert lhs == rhs

    def test_validate_min_clients(self):

        # waiting for 1 more client
        client_statistics = {
            "count": {"site-1": {}},
            "mean": {"site-2": {}},
            "sum": {"site-3": {}},
            "stddev": {"site-4": {}},
        }
        assert not self.stats_controller._validate_min_clients(5, client_statistics)

        # waiting for 1 more client
        client_statistics = {
            "count": {"site-1": {"train": {}}},
            "mean": {"site-2": {"train": {}}},
            "sum": {"site-3": {"train": {}}},
            "stddev": {"site-4": {"train": {}}},
        }
        assert not self.stats_controller._validate_min_clients(5, client_statistics)

    def test_validate_min_clients_returns_false_when_no_clients_responded(self):
        # zero clients responded at all -- must not vacuously pass as "ok to proceed"
        assert not self.stats_controller._validate_min_clients(5, {})

    def test_validate_min_clients_returns_false_when_no_dataset_has_statistics(self):
        # clients "responded" (enough of them per statistic), but every one of
        # them reported an empty per-dataset dict -- resulting_clients ends up
        # empty too, and must not vacuously pass as "ok to proceed" either.
        client_statistics = {"count": {"site-1": {}}}
        assert not self.stats_controller._validate_min_clients(1, client_statistics)

    def test_control_flow_reports_statistics_phases(self):
        controller = StatisticsController(statistic_configs={SC.STATS_COUNT: {}}, writer_id="writer", min_clients=2)
        controller._participating_client_count = 3
        controller.pre_run_task_flow = MagicMock()
        controller.statistics_task_flow = MagicMock()
        controller.post_fn = MagicMock(return_value=None)

        with (
            patch.object(StatisticsController, "_wait_for_all_results", return_value=True),
            patch.object(controller, "_validate_min_clients", return_value=True),
            patch("nvflare.app_common.workflows.statistics_controller.log_progress") as progress,
        ):
            controller.control_flow(Signal(), FLContext())

        messages = [call.args[1] for call in progress.call_args_list]
        assert "Federated statistics · 3 clients" in messages[0]
        assert messages[1:] == [
            "  Computing first-pass statistics…",
            "  Computing derived statistics…",
            "\n  ✓ Federated statistics completed",
        ]

    def test_control_flow_respects_explicit_post_processing_failure(self):
        controller = StatisticsController(statistic_configs={SC.STATS_COUNT: {}}, writer_id="writer", min_clients=2)
        controller.pre_run_task_flow = MagicMock()
        controller.statistics_task_flow = MagicMock()
        controller.post_fn = MagicMock(return_value=False)

        with (
            patch.object(StatisticsController, "_wait_for_all_results", return_value=True),
            patch("nvflare.app_common.workflows.statistics_controller.log_progress") as progress,
        ):
            controller.control_flow(Signal(), FLContext())

        assert "✓ Federated statistics completed" not in "\n".join(call.args[1] for call in progress.call_args_list)

    def test_control_flow_omits_preparation_phase_when_disabled(self):
        controller = StatisticsController(
            statistic_configs={SC.STATS_COUNT: {}}, writer_id="writer", min_clients=2, enable_pre_run_task=False
        )
        controller.statistics_task_flow = MagicMock()
        controller.post_fn = MagicMock(return_value=True)

        with (
            patch.object(StatisticsController, "_wait_for_all_results", return_value=True),
            patch("nvflare.app_common.workflows.statistics_controller.log_progress") as progress,
        ):
            controller.control_flow(Signal(), FLContext())

        assert "Preparing client datasets" not in "\n".join(call.args[1] for call in progress.call_args_list)

    def test_control_flow_does_not_report_completion_after_second_pass_abort(self):
        controller = StatisticsController(statistic_configs={SC.STATS_COUNT: {}}, writer_id="writer", min_clients=2)
        controller.pre_run_task_flow = MagicMock()
        controller.post_fn = MagicMock(return_value=True)
        abort_signal = Signal()

        def run_statistics(signal, fl_ctx, task_name):
            if task_name == SC.STATS_2nd_STATISTICS:
                signal.trigger("second pass aborted")

        controller.statistics_task_flow = MagicMock(side_effect=run_statistics)

        with (
            patch.object(StatisticsController, "_wait_for_all_results", return_value=True) as wait_for_results,
            patch("nvflare.app_common.workflows.statistics_controller.log_progress") as progress,
        ):
            result = controller.control_flow(abort_signal, FLContext())

        assert result is False
        wait_for_results.assert_not_called()
        controller.post_fn.assert_not_called()
        assert "✓ Federated statistics completed" not in "\n".join(call.args[1] for call in progress.call_args_list)


def test_bad_site_histogram_stops_the_flow_before_the_report():
    # a site that answers another grid must stop the statistics flow, so the report is
    # never combined and never written
    controller = StatisticsController(
        statistic_configs={SC.STATS_HISTOGRAM: {"x": {SC.STATS_BINS: 2, SC.STATS_BIN_RANGE: [0, 2]}}},
        writer_id="writer",
        min_clients=2,
    )
    controller.pre_run_task_flow = MagicMock()
    controller.post_fn = MagicMock()
    controller.client_statistics = {
        SC.STATS_HISTOGRAM: {
            "site-A": {"train": {"x": Histogram(HistogramType.STANDARD, [Bin(0.0, 1.0, 50), Bin(1.0, 2.0, 50)])}},
            "site-B": {"train": {"x": Histogram(HistogramType.STANDARD, [Bin(0.0, 2.0, 100)])}},
        }
    }

    def run_statistics(abort_signal, fl_ctx, statistic_task):
        controller.global_statistics = get_global_stats(
            controller.global_statistics,
            controller.client_statistics,
            statistic_task,
            controller.statistic_configs,
            controller.precision,
        )

    controller.statistics_task_flow = MagicMock(side_effect=run_statistics)

    with (
        patch.object(StatisticsController, "_wait_for_all_results", return_value=True),
        patch.object(controller, "_validate_min_clients", return_value=True),
        patch("nvflare.app_common.workflows.statistics_controller.log_progress"),
    ):
        with pytest.raises(
            ValueError, match=r"site-B / train / x: expected 2 bins with boundaries \[0.0, 1.0, 2.0\], received 1 bin"
        ):
            controller.control_flow(Signal(), FLContext())

    controller.post_fn.assert_not_called()


def test_histogram_precision_rounds_while_edges_stay_apart():
    bins = [Bin(0.123456, 0.654321, 5), Bin(0.654321, 0.987654, 2)]

    assert StatisticsController._apply_histogram_precision(bins, 4) == [
        Bin(0.1235, 0.6543, 5),
        Bin(0.6543, 0.9877, 2),
    ]


def test_histogram_precision_keeps_the_edges_that_would_collide():
    # the middle bin is narrower than the report precision, so rounding its two edges
    # on their own gives them the same value and saves a bin of zero width that hides
    # the samples it holds
    bins = [Bin(0.0, 0.014, 50), Bin(0.014, 0.0144, 100), Bin(0.0144, 1.0, 50)]

    assert StatisticsController._apply_histogram_precision(bins, 2) == bins


def test_histogram_precision_keeps_each_bin_own_upper_edge():
    # the reported bins do not touch, so nothing was reported over (1, 2): taking the
    # next bin's lower edge as the upper one would count the samples of (0, 1) in a
    # range no client ever reported
    bins = [Bin(0, 1, 5), Bin(2, 3, 7)]

    assert StatisticsController._apply_histogram_precision(bins, 0) == [Bin(0, 1, 5), Bin(2, 3, 7)]


def test_histogram_precision_does_not_close_the_gap_between_bins():
    # rounding each bin on its own leaves the unreported ranges unreported, and every
    # bin keeps the samples it was reported with
    bins = [Bin(0.0, 1.4, 5), Bin(2.6, 3.9, 7), Bin(5.1, 6.4, 11)]

    rounded = StatisticsController._apply_histogram_precision(bins, 0)

    assert rounded == [Bin(0.0, 1.0, 5), Bin(3.0, 4.0, 7), Bin(5.0, 6.0, 11)]
    assert [bucket.sample_count for bucket in rounded] == [5, 7, 11]
    boundaries = [rounded[0].low_value] + [bucket.high_value for bucket in rounded]
    assert boundaries == sorted(set(boundaries)), f"the rounded boundaries {boundaries} are not strictly increasing"
    for bucket, next_bucket in zip(rounded, rounded[1:]):
        assert bucket.high_value < next_bucket.low_value, f"the gap after {bucket} was closed by rounding"


def test_histogram_precision_preserves_a_gap_that_would_round_away():
    bins = [Bin(0.0, 1.1, 2), Bin(1.2, 2.0, 3)]
    assert StatisticsController._apply_histogram_precision(bins, 0) == bins


def test_histogram_precision_preserves_a_gap_between_python_and_numpy_edges():
    bins = [Bin(0.0, 0.1, 1), Bin(np.float32(0.1), 1.0, 2)]
    rounded = StatisticsController._apply_histogram_precision(bins, 2)
    assert rounded[0].high_value < float(rounded[1].low_value)


def test_histogram_precision_preserves_large_integer_edges():
    edge = 2**53 + 1
    bins = [Bin(0, np.int64(edge), 1), Bin(edge, edge + 3, 2)]
    rounded = StatisticsController._apply_histogram_precision(bins, 2)
    assert int(rounded[0].high_value) == int(rounded[1].low_value) == edge


def test_combined_histogram_keeps_the_reported_edges_of_a_narrow_bin():
    # both sites answer the grid the controller asked for, and the report is built from
    # the statistics the controller combined, so the saved bins must keep the counts of
    # the sites and stay apart once the precision is applied
    edges = [0.0, 0.014, 0.0144, 1.0]
    site_a = Histogram(
        HistogramType.STANDARD,
        [Bin(edges[0], edges[1], 25), Bin(edges[1], edges[2], 60), Bin(edges[2], edges[3], 25)],
    )
    site_b = Histogram(
        HistogramType.STANDARD,
        [Bin(edges[0], edges[1], 25), Bin(edges[1], edges[2], 40), Bin(edges[2], edges[3], 25)],
    )

    global_hists = accumulate_hists({"train": {"x": site_a}}, {})
    global_hists = accumulate_hists({"train": {"x": site_b}}, global_hists)

    controller = StatisticsController(
        statistic_configs={SC.STATS_HISTOGRAM: {"x": {SC.STATS_BINS: 3, SC.STATS_BIN_RANGE: [edges[0], edges[-1]]}}},
        writer_id="writer",
        precision=2,
        min_clients=2,
    )
    controller.client_statistics = {
        SC.STATS_HISTOGRAM: {"site-A": {"train": {"x": site_a}}, "site-B": {"train": {"x": site_b}}}
    }
    controller.global_statistics = {SC.STATS_HISTOGRAM: global_hists}

    saved = controller._combine_all_statistics()["x"][SC.STATS_HISTOGRAM]

    global_bins = saved[SC.GLOBAL]["train"]
    assert [bucket.sample_count for bucket in global_bins] == [50, 100, 50]

    for reported in (saved["site-A"]["train"], saved["site-B"]["train"], global_bins):
        boundaries = [reported[0].low_value] + [bucket.high_value for bucket in reported]
        assert boundaries == sorted(set(boundaries)), f"the saved boundaries {boundaries} are not strictly increasing"
        assert all(bucket.low_value < bucket.high_value for bucket in reported)


@pytest.mark.parametrize(
    "upper, num_bins, precision, expected_edges",
    [
        (1.0, 3, 2, [0.0, 0.33, 0.67, 1.0]),
        (1.0, 3, 6, [0.0, 0.333333, 0.666667, 1.0]),
        # NumPy and Python round the binary value of 0.015 differently at two decimals.
        (0.03, 2, 2, [0.0, 0.01, 0.03]),
    ],
)
def test_combined_histogram_rounds_the_global_edges_like_the_site_edges(upper, num_bins, precision, expected_edges):
    config = {SC.STATS_HISTOGRAM: {"x": {"bins": num_bins, "range": [0.0, upper]}}}
    controller = StatisticsController(config, writer_id="writer", precision=precision)
    generator = _DataFrameStatistics(pd.DataFrame({"x": [0.0, upper]}))
    site = generator.histogram("train", "x", num_bins, 0.0, upper)
    controller.client_statistics = {SC.STATS_HISTOGRAM: {"A": {"train": {"x": site}}}}
    controller.global_statistics = get_global_stats({}, controller.client_statistics, SC.STATS_2nd_STATISTICS, config)

    report = controller._combine_all_statistics()["x"][SC.STATS_HISTOGRAM]
    counts = [1] + [0] * (num_bins - 2) + [1]
    expected = [Bin(lo, hi, count) for lo, hi, count in zip(expected_edges, expected_edges[1:], counts)]
    assert report["A"]["train"] == report[SC.GLOBAL]["train"] == expected


def test_histogram_precision_is_shared_across_sites_and_datasets_when_an_outer_bin_extends_to_infinity():
    config = {SC.STATS_HISTOGRAM: {"x": {"bins": 2, "range": [0.0, 0.00012]}}}
    controller = StatisticsController(config, writer_id="writer")
    finite = Histogram(HistogramType.STANDARD, [Bin(0.0, 0.00006, 1), Bin(0.00006, 0.00012, 2)])
    extended = Histogram(HistogramType.STANDARD, [Bin(0.0, 0.00006, 3), Bin(0.00006, np.inf, 4)])
    sites = {
        "A": {"train": {"x": finite}, "test": {"x": extended}},
        "B": {"train": {"x": extended}, "test": {"x": extended}},
    }
    controller.client_statistics = {SC.STATS_HISTOGRAM: sites}
    controller.global_statistics = get_global_stats({}, controller.client_statistics, SC.STATS_2nd_STATISTICS, config)

    report = controller._combine_all_statistics()["x"][SC.STATS_HISTOGRAM]

    # Only A's last training bin would collapse, but test uses the same grid.
    assert report["A"]["train"] == finite.bins
    assert report["B"]["train"] == extended.bins
    assert report[SC.GLOBAL]["train"] == [Bin(0.0, 0.00006, 4), Bin(0.00006, np.inf, 6)]
    assert report["A"]["test"] == report["B"]["test"] == extended.bins
    assert report[SC.GLOBAL]["test"] == [Bin(0.0, 0.00006, 6), Bin(0.00006, np.inf, 8)]


def test_histogram_precision_fallback_is_per_feature():
    features = {"x": {"bins": 2, "range": [0.003, 0.009]}, "y": {"bins": 2, "range": [0, 1.234]}}
    config = {SC.STATS_HISTOGRAM: features}
    controller = StatisticsController(config, writer_id="writer", precision=2)
    generator = _DataFrameStatistics(pd.DataFrame({"x": [0.003, 0.009], "y": [0.0, 1.0]}))
    generator.data["test"] = pd.DataFrame({"x": [0.003, np.inf], "y": [0.0, 1.0]})
    site = {
        ds: {name: generator.histogram(ds, name, cfg["bins"], *cfg["range"]) for name, cfg in features.items()}
        for ds in ("test", "train")
    }
    controller.client_statistics = {SC.STATS_HISTOGRAM: {"A": site}}
    controller.global_statistics = get_global_stats({}, controller.client_statistics, SC.STATS_2nd_STATISTICS, config)

    report = controller._combine_all_statistics()
    for key in ("A", SC.GLOBAL):
        assert report["x"][SC.STATS_HISTOGRAM][key]["train"] == [Bin(0.003, 0.006, 1), Bin(0.006, 0.009, 1)]
        assert report["x"][SC.STATS_HISTOGRAM][key]["test"] == [Bin(0.003, 0.006, 1), Bin(0.006, np.inf, 1)]
        for ds in ("train", "test"):
            assert report["y"][SC.STATS_HISTOGRAM][key][ds] == [Bin(0, 0.62, 1), Bin(0.62, 1.23, 1)]


@pytest.fixture(autouse=True)
def _isolate_module_clocks(monkeypatch):
    isolate_time(
        monkeypatch,
        "nvflare.app_common.workflows.statistics_controller",
    )


class _DataFrameStatistics(DFStatisticsCore):
    def __init__(self, df):
        super().__init__()
        self.data = {"train": df}


def _run_both_rounds(site_values, precision):
    """Run both statistics rounds with the client handler and the controller, and return the report of feature x."""
    common_decomposers.register()
    fobs_registration()
    configs = {SC.STATS_COUNT: {}, SC.STATS_MEAN: {}, SC.STATS_SUM: {}, SC.STATS_STDDEV: {}}
    configs[SC.STATS_HISTOGRAM] = {"*": {"bins": 4}}
    controller = StatisticsController(configs, writer_id="", precision=precision)
    handlers = {}
    for site, values in site_values.items():
        handlers[site] = StatisticsTaskHandler("", precision=precision)
        handlers[site].stats_generator = _DataFrameStatistics(pd.DataFrame({"x": values}))

    for task in (SC.STATS_1st_STATISTICS, SC.STATS_2nd_STATISTICS):
        inputs = controller._prepare_inputs(task)
        for site, handler in handlers.items():
            result = handler.execute_task(SC.FED_STATS_TASK, inputs, FLContext(), Signal())
            for statistic, values in fobs.loads(result[task]).items():
                controller.client_statistics.setdefault(statistic, {})[site] = values
        controller.global_statistics = get_global_stats(
            controller.global_statistics, controller.client_statistics, task, configs, precision
        )
    return controller._combine_all_statistics()["x"]


def test_mixed_dtypes_share_the_estimated_histogram_range():
    # First-round bounds must survive serialization, including NumPy's unsigned integer scalars.
    sites = {"A": np.arange(206, dtype=np.uint16), "B": np.arange(206, dtype=np.float32)}
    histograms = _run_both_rounds(sites, precision=4)[SC.STATS_HISTOGRAM]
    assert histograms["A"]["train"] == histograms["B"]["train"]
    assert [b.sample_count for b in histograms[SC.GLOBAL]["train"]] == [104, 102, 102, 104]


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
def test_undefined_site_stddev_preserves_other_statistics(isolated_fobs, dtype):
    sites = {"A": pd.Series([1, None], dtype=dtype), "B": pd.Series([2, 3], dtype=dtype)}
    report = _run_both_rounds(sites, precision=4)

    assert report[SC.STATS_MEAN]["A"]["train"] == 1.0
    assert np.isnan(report[SC.STATS_STDDEV]["A"]["train"])
    assert report[SC.STATS_STDDEV]["B"]["train"] == 0.7071
    assert report[SC.STATS_STDDEV][SC.GLOBAL]["train"] == 1.0


def test_site_and_global_means_use_python_rounding(isolated_fobs):
    # Dividing a Python sum by a NumPy count can produce a NumPy mean that rounds to 0.02.
    report = _run_both_rounds({"A": [0.0, 0.03]}, precision=2)
    assert report[SC.STATS_MEAN]["A"]["train"] == report[SC.STATS_MEAN][SC.GLOBAL]["train"] == 0.01


@pytest.mark.parametrize("scale", [1e-3, 1e-2, 1.0, 1e3])
def test_global_statistics_match_pooled_data(scale):
    rng = np.random.default_rng(0)
    sites = {f"site-{i}": rng.normal(1.0, 1.0, 200) * scale for i in range(3)}
    pooled = pd.Series(np.concatenate(list(sites.values())))

    report = _run_both_rounds(sites, precision=4)

    for statistic, expected in (
        (SC.STATS_SUM, pooled.sum()),
        (SC.STATS_MEAN, pooled.mean()),
        (SC.STATS_STDDEV, pooled.std()),
    ):
        assert report[statistic][SC.GLOBAL]["train"] == round(expected, 4), statistic
    assert sum(b.sample_count for b in report[SC.STATS_HISTOGRAM][SC.GLOBAL]["train"]) == len(pooled)
