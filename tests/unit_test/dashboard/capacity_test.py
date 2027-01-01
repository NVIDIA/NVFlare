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

import json
from types import SimpleNamespace

import pytest

from nvflare.dashboard.application import capacity
from nvflare.dashboard.application.validation import DashboardError


def test_capacity_normalizes_legacy_alias():
    expected = {"num_of_gpus": 0, "mem_per_gpu_in_GiB": 288}
    assert json.loads(capacity.encode_client_capacity({"num_gpus": 0, **expected})) == expected
    assert capacity.load_client_capacity('{"num_gpus":0,"mem_per_gpu_in_GiB":288}') == expected


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        {"other": 1},
        {"num_of_gpus": [2]},
        {"num_of_gpus": True},
        {"num_of_gpus": -1},
        {"num_of_gpus": 256},
        {"num_of_gpus": 2, "num_gpus": 3},
        {"mem_per_gpu_in_GiB": "16"},
        {"mem_per_gpu_in_GiB": 2**31},
        {"mem_per_gpu_in_GiB": 16.5},
        {"mem_per_gpu_in_GiB": float("inf")},
    ],
)
def test_capacity_rejects_unsupported_values(value):
    with pytest.raises(DashboardError) as raised:
        capacity.encode_client_capacity(value)
    assert raised.value.status_code == 400
    assert "capacity" in raised.value.errors


@pytest.mark.parametrize("stored", ["", "not JSON", "null", "[1]", '{"num_gpus":{"count":2}}'])
def test_invalid_legacy_capacity_is_ignored(stored):
    assert capacity.load_client_capacity(stored) == {}


@pytest.mark.parametrize("padding", [" " * 2048, "é" * 1024])
def test_oversized_legacy_capacity_is_ignored_before_parsing(monkeypatch, padding):
    def unexpected_decode(_stored):
        pytest.fail("Oversized capacity reached the JSON decoder")

    monkeypatch.setattr(capacity, "json", SimpleNamespace(loads=unexpected_decode))
    assert capacity.load_client_capacity(padding + "{}") == {}


def test_legacy_capacity_tolerates_decoder_recursion_error(monkeypatch):
    def fail_decode(_stored):
        raise RecursionError("simulated decoder failure")

    monkeypatch.setattr(capacity, "json", SimpleNamespace(loads=fail_decode))
    assert capacity.load_client_capacity("{}") == {}
