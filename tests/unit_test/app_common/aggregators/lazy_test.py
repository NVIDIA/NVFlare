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

from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.app_common.abstract.aggregator import Aggregator
from nvflare.app_common.aggregators import lazy as lazy_module
from nvflare.app_common.aggregators.lazy import LazyAggregator, _AcceptWaitRC
from nvflare.fuel.utils.waiter_utils import WaiterRC


@pytest.mark.parametrize("wait_result,error", [(WaiterRC.TIMEOUT, TimeoutError), (WaiterRC.ERROR, RuntimeError)])
def test_failed_accept_wait_never_aggregates_or_reopens(monkeypatch, wait_result, error):
    aggregator = LazyAggregator("underlying", accept_timeout=1.0)
    underlying = Mock(spec=Aggregator)
    aggregator.aggregator = underlying
    queued = Shareable({"value": 3})
    context = FLContext()
    assert aggregator.accept(queued, context)
    monkeypatch.setattr(lazy_module, "conditional_wait", lambda **kwargs: wait_result)

    with pytest.raises(error, match="contribution acceptance"):
        aggregator.aggregate(context)

    underlying.aggregate.assert_not_called()
    underlying.reset.assert_not_called()
    assert aggregator.contributions.qsize() == 1
    assert aggregator.aggregating
    assert not aggregator.accept(Shareable({"value": 5}), context)


def test_successful_accept_wait_aggregates_and_resets(monkeypatch):
    aggregator = LazyAggregator("underlying")
    underlying = Mock(spec=Aggregator)
    result = Shareable({"value": 5})
    underlying.aggregate.return_value = result
    aggregator.aggregator = underlying
    context = FLContext()

    def wait(**kwargs):
        assert aggregator.aggregating
        return WaiterRC.IS_SET

    monkeypatch.setattr(lazy_module, "conditional_wait", wait)
    assert aggregator.aggregate(context) is result
    underlying.aggregate.assert_called_once_with(context)
    underlying.reset.assert_called_once_with(context)
    assert not aggregator.aggregating
    assert aggregator.accept(Shareable({"value": 7}), context)


@pytest.mark.parametrize("wait_result", [WaiterRC.ABORTED, _AcceptWaitRC.END_RUN])
def test_aborted_accept_wait_does_not_aggregate_or_reset(monkeypatch, wait_result):
    aggregator = LazyAggregator("underlying")
    underlying = Mock(spec=Aggregator)
    aggregator.aggregator = underlying
    context = FLContext()
    monkeypatch.setattr(lazy_module, "conditional_wait", lambda **kwargs: wait_result)

    result = aggregator.aggregate(context)

    assert isinstance(result, Shareable)
    underlying.aggregate.assert_not_called()
    underlying.reset.assert_not_called()
    assert aggregator.aggregating
