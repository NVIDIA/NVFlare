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
from collections import OrderedDict
from contextlib import contextmanager

from nvflare.app_common.utils.tensor_disk_offload_context import (
    cleanup_tensor_disk_offload,
    create_scoped_tensor_disk_offload,
)
from nvflare.fuel.utils.fobs import dots, get_dot_handler


def check_tensor_streaming():
    if get_dot_handler(dots.TENSOR_DOWNLOAD) is None:
        raise RuntimeError("enable_tensor_disk_offload requires PyTorch tensor streaming")


@contextmanager
def receive_offloaded_reply(engine, job_id, *, server):
    context = create_scoped_tensor_disk_offload(engine, job_id, server=server)
    try:
        yield context
    except BaseException:
        # The reply has not been delivered to application code.
        cleanup_tensor_disk_offload(engine, context)
        raise


def validate_offloaded_reply(result, context):
    """Verify that the returned tensor leaves belong to this receive operation."""
    decoder = get_dot_handler(dots.TENSOR_DOWNLOAD)
    found_tensor = False
    seen = set()
    pending = [result]
    while pending:
        value = pending.pop()
        if type(value) in (dict, OrderedDict, list, tuple):
            if id(value) in seen:
                continue
            seen.add(id(value))
            if isinstance(value, dict):
                if any(type(key) is not str for key in value):
                    raise ValueError("enable_tensor_disk_offload requires string dictionary keys")
                pending.extend(value.values())
            else:
                pending.extend(value)
        elif decoder.is_scoped_tensor_ref(value, context):
            found_tensor = True
        elif value is not None and type(value) not in (bool, int, float, str):
            raise ValueError(f"enable_tensor_disk_offload received an unsupported value of type {type(value).__name__}")
    if not found_tensor:
        raise ValueError("enable_tensor_disk_offload requires at least one streamed PyTorch tensor")
