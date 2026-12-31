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

from unittest.mock import patch

import pytest

from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.app_common.widgets.convert_to_fed_event import ConvertToFedEvent


@pytest.mark.parametrize("prefix, sent", [("fed.", ["fed.my_event"]), ("audit.", ["audit.my_event"]), ("", [])])
def test_event_is_sent_only_with_a_prefix(prefix, sent):
    converter = ConvertToFedEvent(["my_event"], fed_event_prefix=prefix)
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.EVENT_DATA, Shareable(), private=True, sticky=False)

    with patch.object(converter, "fire_fed_event") as fire_fed_event:
        converter.handle_event("my_event", fl_ctx)

    assert [call.args[0] for call in fire_fed_event.call_args_list] == sent
