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

import os
from contextlib import contextmanager

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_context import FLContext
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.utils.file_utils import resolve_path_under_root
from nvflare.widgets.widget import Widget


def validate_model_history(keep_model_history: bool, model_history_interval: int):
    if not isinstance(keep_model_history, bool):
        raise TypeError("keep_model_history must be a bool")
    if type(model_history_interval) is not int or model_history_interval < 1:
        raise ValueError("model_history_interval must be a positive integer")


def model_history_path(model_path: str, fl_ctx: FLContext) -> str:
    """Return a round-numbered sibling checkpoint in the model_history directory.

    Prefix the complete filename so framework-specific suffixes such as
    .weights.h5 remain valid. FLARE's zero-based rounds are numbered from one
    in history filenames.
    """
    current_round = fl_ctx.get_prop(AppConstants.MODEL_HISTORY_ROUND, fl_ctx.get_prop(AppConstants.CURRENT_ROUND))
    if type(current_round) is not int or current_round < 0:
        raise ValueError("model history requires a non-negative integer CURRENT_ROUND")
    root = os.path.dirname(os.path.abspath(model_path))
    relative = os.path.join("model_history", f"round_{current_round + 1:06d}_{os.path.basename(model_path)}")
    destination = resolve_path_under_root(root, relative, "model history path")
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    return destination


class ModelHistory(Widget):
    """Enable native checkpoint history for persistors in this application.

    The policy is independent of model format. Each persistor implements its
    own native serialization, and latest/best checkpoint behavior is unchanged.
    """

    def __init__(self, model_history_interval: int = 1):
        super().__init__()
        validate_model_history(True, model_history_interval)
        self.model_history_interval = model_history_interval

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        if event_type == EventType.START_RUN:
            fl_ctx.set_prop(AppConstants.MODEL_HISTORY_INTERVAL, self.model_history_interval, private=True, sticky=True)


@contextmanager
def model_history_round(fl_ctx: FLContext, round_num: int):
    """Scope a saved result's round without changing the client's training round."""
    interval = fl_ctx.get_prop(AppConstants.MODEL_HISTORY_INTERVAL, 0)
    if type(interval) is not int or interval <= 0:
        yield
        return
    key = AppConstants.MODEL_HISTORY_ROUND
    previous = fl_ctx.get_prop_detail(key)
    attrs = (
        {"private": previous["private"], "sticky": previous["sticky"]}
        if previous
        else {"private": True, "sticky": False}
    )
    fl_ctx.set_prop(key, round_num, **attrs)
    try:
        yield
    finally:
        if previous:
            fl_ctx.set_prop(key, previous["value"], **attrs)
        else:
            fl_ctx.remove_prop(key)
