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

import logging
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nvflare.collab import collab
from nvflare.collab.api.context import set_call_context
from nvflare.fuel.utils import mem_utils, memory_utils


@pytest.mark.parametrize(
    "accessor",
    [
        lambda: collab.context,
        lambda: collab.fl_ctx,
        lambda: collab.caller,
        lambda: collab.get_prop("missing"),
    ],
)
def test_facade_requires_active_call_context(accessor):
    set_call_context(None)

    with pytest.raises(RuntimeError, match="Collab context is only available"):
        accessor()


def test_facade_cleanup_forwards_cuda_option_without_context(monkeypatch):
    set_call_context(None)
    cleanup = Mock()
    monkeypatch.setattr(memory_utils, "cleanup_memory", cleanup)

    collab.cleanup_memory()
    cleanup.assert_called_once_with(cuda_empty_cache=False)

    cleanup.reset_mock()
    collab.cleanup_memory(cuda_empty_cache=True)
    cleanup.assert_called_once_with(cuda_empty_cache=True)


@pytest.mark.parametrize("enabled", [False, True])
def test_facade_log_rss_without_context(monkeypatch, caplog, enabled):
    set_call_context(None)
    process = Mock()
    process.return_value.memory_info.return_value.rss = 5 * 1024 * 1024
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=process))
    monkeypatch.setattr(mem_utils, "_ENABLED", enabled)

    with caplog.at_level(logging.INFO, logger=mem_utils.__name__):
        collab.log_rss("after aggregation")

    if enabled:
        process.assert_called_once_with()
        assert caplog.messages == ["[RSS] after aggregation: 5.0 MB"]
    else:
        process.assert_not_called()
        assert caplog.messages == []
