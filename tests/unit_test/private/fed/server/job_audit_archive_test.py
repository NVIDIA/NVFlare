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

import errno
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from nvflare.apis.fl_constant import SystemComponents
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.workspace import Workspace
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage
from nvflare.private.fed.server.job_audit_archive import stage_retained_audit, validate_server_audit_storage


def test_server_rejects_retained_root_under_mapped_job_store(tmp_path, monkeypatch):
    workspace_dir = tmp_path / "server"
    local_config = workspace_dir / "local"
    local_config.mkdir(parents=True)
    (workspace_dir / "startup").mkdir()
    storage_dir = tmp_path / "storage"
    retained_dir = storage_dir / "jobs" / "retained"
    retained_dir.mkdir(parents=True)
    (local_config / "audit_config.json").write_text(
        json.dumps({"retained_root": str(retained_dir), "rotate_bytes": 500})
    )
    workspace = Workspace(str(workspace_dir), "server")

    monkeypatch.setenv("NVFL_JOB_STORE_ROOT", "/namespace/jobs")
    manager = SimpleJobDefManager(uri_root=str(tmp_path / "unused"))
    store = FilesystemStorage(root_dir=str(storage_dir), uri_root="/namespace")
    components = {SystemComponents.JOB_MANAGER: manager, manager.job_store_id: store}

    with pytest.raises(ValueError, match="overlaps the job store"):
        validate_server_audit_storage(workspace, components)
    assert list(retained_dir.iterdir()) == []


@pytest.mark.parametrize("error", [errno.EXDEV, errno.EOPNOTSUPP])
def test_archives_audit_files_when_hard_linking_is_unavailable(tmp_path, error):
    retention = tmp_path / "retained"
    retention.mkdir()
    original = retention / f"audit.{'a' * 32}.1.jsonl"
    content = b'{"event_id": "event-1"}\n'
    original.write_bytes(content)
    with patch("nvflare.private.fed.server.job_audit_archive.os.link", side_effect=OSError(error, "link failed")):
        with stage_retained_audit(retention, tmp_path, []) as staging:
            staging_path = Path(staging)
            assert (staging_path / "nvflare_audit" / original.name).read_bytes() == content
    assert not staging_path.exists()
    assert original.read_bytes() == content
