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

import pytest

from nvflare.client.task_api import TRAINER_BOOTSTRAP, ExternalTaskClientAPI
from nvflare.private.fed.task_worker.artifacts import FileTaskArtifactStore
from nvflare.private.fed.task_worker.protocol import TaskAttemptIdentity


@pytest.fixture
def task_api(tmp_path):
    identity = TaskAttemptIdentity("job", "site", "task", "train", "attempt")
    store = FileTaskArtifactStore(str(tmp_path))
    store.create_attempt(identity)
    profile = tmp_path / identity.attempt_id / TRAINER_BOOTSTRAP
    # The input is deliberately absent. Rank 1 must never try to read it.
    profile.write_text(json.dumps({"identity": identity.to_dict(), "max_payload_bytes": None, "metadata": {}}))
    return ExternalTaskClientAPI(str(profile))


@pytest.mark.parametrize("global_rank", [None, "1"])
def test_nonzero_rank_can_initialize_without_opening_the_assignment(task_api, monkeypatch, global_rank):
    if global_rank is None:
        monkeypatch.delenv("RANK", raising=False)
    else:
        monkeypatch.setenv("RANK", global_rank)

    task_api.init(rank=1)

    assert task_api.rank == "1"
    assert task_api.receive() is None


def test_explicit_rank_must_match_torchrun_rank(task_api, monkeypatch):
    monkeypatch.setenv("RANK", "1")
    with pytest.raises(ValueError, match="global launch rank"):
        task_api.init(rank=0)
