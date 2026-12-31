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

import hashlib
import os
import shutil
import tempfile
import weakref
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Optional

from nvflare.fuel.utils.config_service import ConfigService
from nvflare.fuel.utils.fobs import FOBSContextKey
from nvflare.private.defs import RequestHeader

_ENABLE_TENSOR_DISK_OFFLOAD = FOBSContextKey.TENSOR_DISK_OFFLOAD
_TENSOR_DISK_OFFLOAD_ROOT_DIR = "tensor_disk_offload_root_dir"
_TENSOR_DISK_OFFLOAD_CONTEXT = "tensor_disk_offload_context"


@dataclass
class TensorDiskOffloadContext:
    previous_value: Any = None
    previous_root_dir: Optional[str] = None
    root_dir: Optional[str] = None
    applied: bool = False
    previous_context: Optional["TensorDiskOffloadContext"] = None
    lock: Any = field(default_factory=Lock, repr=False)
    closed: bool = False
    scoped_root_cleanup: Optional[weakref.finalize] = field(default=None, repr=False)

    def get_fobs_props(self) -> dict:
        return {
            _ENABLE_TENSOR_DISK_OFFLOAD: True,
            _TENSOR_DISK_OFFLOAD_ROOT_DIR: self.root_dir,
            _TENSOR_DISK_OFFLOAD_CONTEXT: self,
        }


def _get_cell(engine):
    if not engine:
        return None

    run_manager = getattr(engine, "run_manager", None)
    if run_manager and run_manager.cell:
        return run_manager.cell
    return engine.get_cell()


def server_root_dir_prefix(workspace_root: str, job_id: str) -> str:
    # The server parent removes roots by this prefix, so it must match only this server's roots of this job.
    # The workspace digest keeps it from another server sharing the host and temp dir; "+" cannot occur in a
    # job id, so it never matches a job whose id merely starts with this one, nor a client's root.
    owner = hashlib.sha256(os.path.realpath(workspace_root).encode()).hexdigest()[:12]
    return f"nvflare_tensor_offload_server_{owner}_{job_id}+"


def client_root_dir_prefix(workspace_root: str, job_id: str, launch_id: str) -> str:
    """Keep each client launch distinct, including replacements for the same job."""
    owner = f"{os.path.realpath(workspace_root)}\0{job_id}\0{launch_id}"
    return f"nvflare_tensor_offload_collab_{hashlib.sha256(owner.encode()).hexdigest()[:32]}+"


def _workspace_root(engine) -> str:
    get_workspace = getattr(engine, "get_workspace", None)
    return get_workspace().get_root_dir() if get_workspace else ""


def create_scoped_tensor_disk_offload(engine, job_id: str, *, server: bool) -> TensorDiskOffloadContext:
    """Create a private receive root kept alive by its successful downloads."""
    workspace = _workspace_root(engine)
    if server:
        prefix = server_root_dir_prefix(workspace, job_id)
    else:
        prefix = client_root_dir_prefix(workspace, job_id, ConfigService.get_str_var(RequestHeader.CJ_LAUNCH_ID))
    root_dir = tempfile.mkdtemp(prefix=prefix)
    context = TensorDiskOffloadContext(root_dir=root_dir)
    context.scoped_root_cleanup = weakref.finalize(context, shutil.rmtree, root_dir, ignore_errors=True)
    return context


def setup_tensor_disk_offload(
    engine, enabled: bool, job_id: str = "job", root_dir: Optional[str] = None
) -> TensorDiskOffloadContext:
    """Enable tensor disk offload in the active cell FOBS context.

    Args:
        engine: engine that owns the active Cell.
        enabled: whether to prepare disk-backed tensor downloads.
        job_id: identifier used to name the temporary offload root.
        root_dir: optional existing parent directory for the temporary root.

    Returns:
      Context needed to restore the prior setting and cleanup temporary files.
    """
    if not enabled:
        return TensorDiskOffloadContext()

    cell = _get_cell(engine)
    if not cell:
        return TensorDiskOffloadContext()

    fobs_ctx = cell.get_fobs_context()
    previous_value = fobs_ctx.get(_ENABLE_TENSOR_DISK_OFFLOAD, False)
    previous_root_dir = fobs_ctx.get(_TENSOR_DISK_OFFLOAD_ROOT_DIR)
    offload_dir = tempfile.mkdtemp(prefix=server_root_dir_prefix(_workspace_root(engine), job_id), dir=root_dir)
    context = TensorDiskOffloadContext(
        previous_value=previous_value,
        previous_root_dir=previous_root_dir,
        root_dir=offload_dir,
        applied=True,
        previous_context=fobs_ctx.get(_TENSOR_DISK_OFFLOAD_CONTEXT),
    )
    try:
        cell.update_fobs_context(context.get_fobs_props())
    except Exception:
        shutil.rmtree(offload_dir, ignore_errors=True)
        raise
    return context


def cleanup_tensor_disk_offload(engine, context: TensorDiskOffloadContext) -> None:
    """Cancel active downloads, restore the prior FOBS context and remove the offload root."""
    if not context:
        return

    if context.root_dir:
        # Copies of the decode context share this guard. Close admission before
        # snapshotting consumers, including downloads paused before registration.
        with context.lock:
            context.closed = True
        try:
            from nvflare.app_opt.pt.tensor_downloader import cleanup_active_disk_tensor_downloads
        except ImportError:
            pass  # PyTorch is optional; without it there are no disk tensor consumers.
        else:
            cleanup_active_disk_tensor_downloads(
                reason="tensor disk offload ended before download completed", root_dir=context.root_dir
            )

    try:
        if context.applied:
            cell = _get_cell(engine)
            if cell:
                cell.update_fobs_context(
                    {
                        _ENABLE_TENSOR_DISK_OFFLOAD: context.previous_value,
                        _TENSOR_DISK_OFFLOAD_ROOT_DIR: context.previous_root_dir,
                        _TENSOR_DISK_OFFLOAD_CONTEXT: context.previous_context,
                    }
                )
    finally:
        if context.scoped_root_cleanup:
            context.scoped_root_cleanup()
        elif context.root_dir:
            shutil.rmtree(context.root_dir, ignore_errors=True)
