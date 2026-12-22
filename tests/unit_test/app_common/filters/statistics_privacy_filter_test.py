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

from types import SimpleNamespace

import pytest

from nvflare.apis.dxo import DXO, DataKind, from_shareable
from nvflare.apis.filter import ContentBlockedException
from nvflare.apis.fl_context import FLContextManager
from nvflare.app_common.app_constant import StatisticsConstants as StC
from nvflare.app_common.filters.statistics_privacy_filter import StatisticsPrivacyFilter
from nvflare.app_common.statistics.min_count_cleanser import MinCountCleanser
from nvflare.app_common.statistics.min_max_cleanser import AddNoiseToMinMax
from nvflare.fuel.utils import fobs


def _dxo(counts):
    statistics = {
        StC.STATS_COUNT: {"train": dict(counts)},
        StC.STATS_FAILURE_COUNT: {"train": {name: 0 for name in counts}},
        StC.STATS_SUM: {"train": {name: float(count) for name, count in counts.items()}},
    }
    data = {StC.STATISTICS_TASK_KEY: StC.STATS_1st_STATISTICS, StC.STATS_1st_STATISTICS: fobs.dumps(statistics)}
    return DXO(data_kind=DataKind.STATISTICS, data=data)


def _filter(dxo, cleansers):
    result = StatisticsPrivacyFilter(result_cleanser_ids=[]).filter_stats_statistics(dxo, "site-1", cleansers)
    statistics = fobs.loads(result.data[StC.STATS_1st_STATISTICS])
    marker = result.data.get(StC.STATS_WITHHELD_FEATURES)
    return statistics, None if marker is None else fobs.loads(marker)


def _process(dxo, ids, threshold=10):
    components = {"min_count": MinCountCleanser(threshold), "other": object(), "noise": AddNoiseToMinMax(0.1, 0.3)}
    engine = SimpleNamespace(get_component=components.get)
    context = FLContextManager(engine=engine, identity_name="site-1").new_context()
    return from_shareable(StatisticsPrivacyFilter(ids).process(dxo.to_shareable(), context))


def _age_result():
    dxo = _dxo({"age": 2})
    stats = fobs.loads(dxo.data[StC.STATS_1st_STATISTICS])
    stats[StC.STATS_MIN] = {"train": {"age": 18.0}}
    dxo.data[StC.STATS_1st_STATISTICS] = fobs.dumps(stats)
    return dxo


@pytest.mark.parametrize(
    "ids, message",
    [
        (["min_count_TYPO"], "'min_count_TYPO' is missing or disabled"),
        (["noise", "min_count_TYPO"], "'min_count_TYPO' is missing or disabled"),
        (["other"], "Expected a StatisticsPrivacyCleanser for 'other', got object"),
        ([], "Set result_cleanser_ids to a list containing at least one enabled cleanser ID"),
    ],
)
def test_requires_every_configured_cleanser(ids, message):
    with pytest.raises(ValueError, match=message):
        _process(_age_result(), ids)


@pytest.mark.parametrize("ids", ["min_count", [""], [None]])
def test_invalid_cleanser_id_list(ids):
    with pytest.raises(ValueError, match="result_cleanser_ids"):
        _process(_age_result(), ids)


def test_preserves_previous_withholding_decisions():
    counts = {"income": 2, "age": 7, "height": 20}
    site_result = _process(_dxo(counts), ["min_count"], threshold=5)
    result = _process(site_result, ["min_count"], threshold=10)
    assert fobs.loads(result.data[StC.STATS_WITHHELD_FEATURES]) == {"train": ["income", "age"]}
    stats = fobs.loads(result.data[StC.STATS_1st_STATISTICS])
    assert stats[StC.STATS_COUNT]["train"] == counts
    assert stats[StC.STATS_SUM]["train"] == {"height": 20.0}
    assert stats[StC.STATS_FAILURE_COUNT]["train"] == {"height": 0}


def test_marker_cannot_bypass_checks_for_remaining_statistics():
    dxo = _age_result()
    dxo.data[StC.STATS_WITHHELD_FEATURES] = fobs.dumps({"train": ["age"]})
    with pytest.raises(ContentBlockedException):
        _process(dxo, ["min_count"])


def test_filtered_result_keeps_metadata_history_and_allowed_counts():
    dxo = _age_result()
    dxo.set_meta_prop("trace", "test-run")
    dxo.add_filter_history("PreviousFilter")
    result = _process(dxo, ["min_count", "noise"])

    stats = fobs.loads(result.data[StC.STATS_1st_STATISTICS])
    assert stats[StC.STATS_MIN]["train"] == {}
    assert stats[StC.STATS_COUNT]["train"] == {"age": 2}
    assert fobs.loads(result.data[StC.STATS_WITHHELD_FEATURES]) == {"train": ["age"]}
    assert result.get_meta_prop("trace") == "test-run"
    assert result.get_filter_history() == ["PreviousFilter", "StatisticsPrivacyFilter"]


@pytest.mark.parametrize("failures", [None, {}, {"train": {}}, {"train": {"age": -10}}, {"train": {"age": 3}}])
def test_invalid_failure_counts_block_the_result(failures):
    dxo = _age_result()
    stats = fobs.loads(dxo.data[StC.STATS_1st_STATISTICS])
    if failures is None:
        del stats[StC.STATS_FAILURE_COUNT]
    else:
        stats[StC.STATS_FAILURE_COUNT] = failures
    dxo.data[StC.STATS_1st_STATISTICS] = fobs.dumps(stats)
    with pytest.raises(ContentBlockedException, match="failure_count"):
        _process(dxo, ["min_count"])


class TestStatisticsPrivacyFilterWithheldFeatures:
    def test_reports_the_features_the_cleanser_withheld(self):
        statistics, withheld = _filter(_dxo({"age": 3, "edu": 50}), [MinCountCleanser(min_count=10)])

        assert withheld == {"train": ["age"]}
        assert statistics[StC.STATS_COUNT] == {"train": {"age": 3, "edu": 50}}
        assert statistics[StC.STATS_SUM] == {"train": {"edu": 50.0}}

    def test_reports_nothing_when_no_feature_is_withheld(self):
        statistics, withheld = _filter(_dxo({"age": 30}), [MinCountCleanser(min_count=10)])

        assert withheld is None
        assert statistics[StC.STATS_SUM] == {"train": {"age": 30.0}}

    def test_cleanser_that_does_not_withhold_features_reports_nothing(self):
        _, withheld = _filter(_dxo({"age": 3}), [AddNoiseToMinMax(min_noise_level=0.1, max_noise_level=0.3)])

        assert withheld is None
