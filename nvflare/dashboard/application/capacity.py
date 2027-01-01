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

"""Validate and store the Dashboard's GPU capacity settings."""

import json

from nvflare.lighter.constants import PropKey

from .validation import DashboardError

MAX_CAPACITY_BYTES = 2048
_GPU_COUNT_ALIAS = "num_gpus"
_CAPACITY_MAX_VALUES = {PropKey.NUM_GPUS: 255, PropKey.GPU_MEM: 2**31 - 1}


def _normalize_client_capacity(capacity, *, ignore_unknown=False):
    if not isinstance(capacity, dict):
        raise ValueError("Capacity must be a JSON object.")

    result = {}
    for name, value in capacity.items():
        key = PropKey.NUM_GPUS if name == _GPU_COUNT_ALIAS else name
        maximum = _CAPACITY_MAX_VALUES.get(key)
        if maximum is None:
            if ignore_unknown:
                continue
            raise ValueError("Capacity supports only num_of_gpus (or num_gpus) and mem_per_gpu_in_GiB.")
        if type(value) is not int or not 0 <= value <= maximum:
            raise ValueError(f"{key} must be an integer from 0 to {maximum}.")
        if key in result and result[key] != value:
            raise ValueError("num_of_gpus and num_gpus must agree when both are provided.")
        result[key] = value

    return result


def encode_client_capacity(capacity):
    """Validate capacity and serialize its canonical keys for the database."""
    try:
        encoded = json.dumps(_normalize_client_capacity(capacity), separators=(",", ":"))
        # The canonical keys, JSON punctuation, and integer values are all ASCII.
        if len(encoded) > MAX_CAPACITY_BYTES:
            raise ValueError(f"Capacity must serialize to no more than {MAX_CAPACITY_BYTES} bytes.")
        return encoded
    except ValueError as error:
        message = str(error)
        raise DashboardError(message, status_code=400, errors={"capacity": message}) from error


def load_client_capacity(stored):
    """Omit invalid legacy capacity while keeping its client site available."""
    if not isinstance(stored, str) or not stored or len(stored) > MAX_CAPACITY_BYTES:
        return {}
    try:
        if len(stored.encode("utf-8")) > MAX_CAPACITY_BYTES:
            return {}
        return _normalize_client_capacity(json.loads(stored), ignore_unknown=True)
    except (ValueError, RecursionError):
        return {}
