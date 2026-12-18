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

import pytest

from nvflare.apis.fl_context import FLContext
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.statistics_spec import Bin, Histogram, HistogramType, StatisticConfig
from nvflare.app_common.app_constant import StatisticsConstants as SC
from nvflare.app_common.statistics.numeric_stats import get_global_stats
from nvflare.app_common.workflows.statistics_controller import StatisticsController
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

    def test_combine_all_statistics_keeps_histogram_edges_that_round_together(self):
        edges = [0.0, 0.00001, 0.00002, 0.00003, 0.00004]
        client_hists = {}
        for client, counts in (("site-1", [0, 206, 0, 0]), ("site-2", [0, 0, 206, 0])):
            bins = [Bin(low, high, count) for low, high, count in zip(edges, edges[1:], counts)]
            client_hists[client] = {"train": {"x": Histogram(HistogramType.STANDARD, bins)}}
        controller = StatisticsController(statistic_configs={SC.STATS_HISTOGRAM: {"*": {"bins": 4}}}, writer_id="")
        controller.client_statistics = {SC.STATS_HISTOGRAM: client_hists}
        controller.global_statistics = get_global_stats(
            {}, controller.client_statistics, SC.STATS_2nd_STATISTICS, controller.statistic_configs
        )

        result = controller._combine_all_statistics()["x"][SC.STATS_HISTOGRAM]
        global_bins = result[SC.GLOBAL]["train"]
        client_bins = result["site-1"]["train"]

        assert [b.sample_count for b in global_bins] == [0, 206, 206, 0]
        assert [(b.low_value, b.high_value) for b in global_bins] == list(zip(edges, edges[1:]))
        assert [(b.low_value, b.high_value) for b in client_bins] == list(zip(edges, edges[1:]))

    @pytest.mark.parametrize(
        "precision, edges, expected_edges",
        [
            (2, [0.0, 1 / 3, 2 / 3, 1.0], [0.0, 0.33, 0.67, 1.0]),
            (6, [0.0, 1 / 3, 2 / 3, 1.0], [0.0, 0.333333, 0.666667, 1.0]),
            # 0.006 and 0.011 both round to 0.01, so the original edges are kept
            (2, [0.001, 0.006, 0.011], [0.001, 0.006, 0.011]),
        ],
    )
    def test_combine_all_statistics_rounds_global_histogram_with_configured_precision(
        self, precision, edges, expected_edges
    ):
        client_hists = {}
        for client in ("site-1", "site-2"):
            bins = [Bin(low, high, 1) for low, high in zip(edges, edges[1:])]
            client_hists[client] = {"train": {"x": Histogram(HistogramType.STANDARD, bins)}}
        controller = StatisticsController(
            statistic_configs={SC.STATS_HISTOGRAM: {"*": {"bins": len(edges) - 1}}}, writer_id="", precision=precision
        )
        controller.client_statistics = {SC.STATS_HISTOGRAM: client_hists}
        controller.global_statistics = get_global_stats(
            {}, controller.client_statistics, SC.STATS_2nd_STATISTICS, controller.statistic_configs
        )

        global_bins = controller._combine_all_statistics()["x"][SC.STATS_HISTOGRAM][SC.GLOBAL]["train"]

        assert [(b.low_value, b.high_value, b.sample_count) for b in global_bins] == [
            (low, high, 2) for low, high in zip(expected_edges, expected_edges[1:])
        ]

    def test_apply_histogram_precision_keeps_overlapping_ranges_apart(self):
        # global ranges from two grids that do not line up; 0.0099 and 0.0101 both round to 0.01
        bins = [Bin(0.0, 0.0101, 1), Bin(0.0099, 0.02, 1)]
        assert StatisticsController._apply_histogram_precision(bins, 2) == bins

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


@pytest.fixture(autouse=True)
def _isolate_module_clocks(monkeypatch):
    isolate_time(
        monkeypatch,
        "nvflare.app_common.workflows.statistics_controller",
    )
