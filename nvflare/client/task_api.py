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

"""Client API endpoint for a trainer process inside one task worker allocation."""

import json
import math
import os
import time
from pathlib import Path
from uuid import uuid4

from nvflare.apis.fl_constant import FLMetaKey
from nvflare.apis.workspace import Workspace
from nvflare.client.cell.bootstrap import BootstrapKey, read_bootstrap_config
from nvflare.client.in_process.adapters import TaskInProcessAdapter
from nvflare.client.in_process.api import InProcessClientAPI
from nvflare.client.rank import normalize_process_rank, resolve_process_rank
from nvflare.fuel.utils import fobs
from nvflare.private.fed.task_worker.artifacts import (
    _RESULT_KIND,
    ArtifactReference,
    FileTaskArtifactStore,
    _read_json,
    _write_json_exclusive,
)
from nvflare.private.fed.task_worker.protocol import TaskAttemptIdentity, _atomic_publish, _open_regular


def _mark_progress(store, identity, name):
    path = os.path.join(store.attempt_dir(identity), name)
    record = {"identity": identity.to_dict(), "monotonic": time.monotonic()}
    _atomic_publish(path, json.dumps(record, sort_keys=True).encode("utf-8"))


def _read_progress(store, identity, name):
    try:
        with _open_regular(os.path.join(store.attempt_dir(identity), name)) as stream:
            data = stream.read(65537)
    except FileNotFoundError:
        return None
    if len(data) > 65536:
        raise ValueError("Client API progress marker is too large")
    record = json.loads(data)
    if set(record) != {"identity", "monotonic"} or record["identity"] != identity.to_dict():
        raise ValueError("Client API progress marker has an invalid identity")
    value = record["monotonic"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("Client API progress marker has an invalid timestamp")
    return value


TRAINER_BOOTSTRAP = "trainer_bootstrap.json"
_RESULT_RECORD = "trainer_result.json"
_LOG_GLOB = "trainer_analytics_*.fobs"


def _write_trainer_result(store, identity, shareable):
    _mark_progress(store, identity, "result_staging_started.json")
    reference = store.stage_result(identity, shareable)
    _write_json_exclusive(
        store.attempt_dir(identity), _RESULT_RECORD, {"identity": identity.to_dict(), "artifact": reference.to_dict()}
    )
    _mark_progress(store, identity, "script_result_sent.json")
    return reference


def read_trainer_result(store, identity):
    if _read_progress(store, identity, "script_result_sent.json") is None:
        raise RuntimeError("Client API task script exited without sending a result")
    record = _read_json(os.path.join(store.attempt_dir(identity), _RESULT_RECORD))
    if set(record) != {"identity", "artifact"} or record["identity"] != identity.to_dict():
        raise ValueError("invalid task trainer result record")
    reference = ArtifactReference.from_dict(record["artifact"])
    if reference.kind != _RESULT_KIND:
        raise ValueError("task trainer result record refers to the wrong artifact kind")
    return reference


def drain_trainer_analytics(store, identity, on_log, stopped):
    """Forward a batch of queued metrics in order, checking for stop before each request."""
    paths = sorted(Path(store.attempt_dir(identity)).glob(_LOG_GLOB))
    for path in paths:
        if stopped():
            return False
        with _open_regular(str(path)) as stream:
            message = fobs.load(stream)
        if stopped():
            return False
        on_log(message)
        path.unlink()
    return bool(paths)


class ExternalTaskClientAPI(InProcessClientAPI):
    """Read the staged input and freeze the result until the task worker settles the group."""

    def __init__(self, bootstrap_path):
        self._profile = read_bootstrap_config(bootstrap_path)
        self._identity = TaskAttemptIdentity.from_dict(self._profile["identity"])
        self._store = FileTaskArtifactStore(
            os.path.dirname(os.path.dirname(bootstrap_path)), max_payload_bytes=self._profile["max_payload_bytes"]
        )
        if bootstrap_path != os.path.join(self._store.attempt_dir(self._identity), TRAINER_BOOTSTRAP):
            raise ValueError("task trainer bootstrap is outside its attempt directory")
        self._task_adapter = TaskInProcessAdapter(self._publish_result, self._publish_log)
        super().__init__(self._profile["metadata"], adapter=self._task_adapter)

    def init(self, rank=None, config=None):
        rank = resolve_process_rank(rank)
        launch_rank = os.environ.get("RANK")
        if launch_rank is not None and rank != normalize_process_rank(launch_rank):
            raise ValueError("Client API rank must match the task trainer's global launch rank")
        super().init(rank=rank, config=config)
        if rank != "0":
            return

        # The worker checked site authorization before writing this profile.
        from nvflare.private.fed.task_worker.worker import register_task_codecs

        workspace = Workspace(self._profile["workspace_root"], site_name=self._identity.site_name)
        register_task_codecs(
            workspace,
            self._identity.job_id,
            self._profile["codecs"],
            self.client_config.get_exchange_format(),
            self.client_config.get_server_expected_format(),
        )
        self.configure_memory_management(
            self._profile[BootstrapKey.MEMORY_GC_ROUNDS], self._profile[BootstrapKey.CUDA_EMPTY_CACHE]
        )
        self.sys_info["task_checkpoint"] = self._store.checkpoint_paths(self._identity)
        data = self._store.read_input(self._identity)
        data.set_header(FLMetaKey.JOB_ID, self._identity.job_id)
        data.set_header(FLMetaKey.SITE_NAME, self._identity.site_name)
        self._task_adapter.stage_input(data)
        _mark_progress(self._store, self._identity, "result_wait_started.json")

    def _publish_result(self, shareable):
        return _write_trainer_result(self._store, self._identity, shareable)

    def _publish_log(self, message):
        name = f"trainer_analytics_{time.monotonic_ns():020d}_{uuid4().hex}.fobs"
        _atomic_publish(os.path.join(self._store.attempt_dir(self._identity), name), fobs.dumps(message))

    def receive(self, timeout=None):
        if self.rank == "0" and not self.stop:
            return super().receive(timeout)
        return None

    def send(self, model, clear_cache=True):
        if self.rank == "0":
            if self.stop:
                raise RuntimeError("task trainer has already sent its result or shut down")
            return super().send(model, clear_cache)

    def is_running(self):
        return self.rank == "0" and super().is_running()
