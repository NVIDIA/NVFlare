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

"""Result materialization policy shared by Client API and task-worker executors."""

from nvflare.apis.fl_constant import FilterKey, FLContextKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.utils.task_utils import get_filters
from nvflare.private.privacy_manager import Scope


def requires_materialized_task_result(task_name: str, fl_ctx: FLContext) -> bool:
    """Whether the active client pipeline declares a need for concrete result tensors."""
    runner = fl_ctx.get_prop(FLContextKey.RUNNER)
    active_task_name = fl_ctx.get_prop(FLContextKey.TASK_NAME)
    if active_task_name != task_name:
        # Only the outer executor consumes a nested workflow's result locally.
        find_executor = getattr(runner, "find_executor", None)
        active_executor = (
            find_executor(active_task_name) if callable(find_executor) and isinstance(active_task_name, str) else None
        )
        requirement = getattr(active_executor, "requires_materialized_task_result", None)
        return callable(requirement) and requirement(task_name) is True

    config_filters = getattr(runner, "task_result_filters", None)
    if isinstance(config_filters, dict) and get_filters(
        Scope.TASK_RESULT_FILTERS_NAME, fl_ctx, config_filters, task_name, FilterKey.OUT
    ):
        return True

    engine = fl_ctx.get_engine()
    get_all_components = getattr(engine, "get_all_components", None) if engine is not None else None
    components = get_all_components() if callable(get_all_components) else None
    if not isinstance(components, dict):
        return False

    for component in components.values():
        requirement = getattr(component, "requires_materialized_task_result", None)
        if callable(requirement) and requirement(task_name) is True:
            return True
    return False
