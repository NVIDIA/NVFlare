# Copyright (c) 2021-2026, NVIDIA CORPORATION.  All rights reserved.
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
import json
import os
import re
import stat
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from nvflare.apis.fl_constant import WorkspaceConstants
from nvflare.apis.utils.format_check import check_job_id, name_check
from nvflare.apis.workspace import Workspace

AUDIT_CONFIG_NAME = "audit_config.json"
JOB_AUDIT_CONFIG_ENV = "NVFLARE_JOB_AUDIT_CONFIG"
_CONFIG_KEYS = {"retained_root", "rotate_bytes", "compress"}


@dataclass(frozen=True)
class AuditRetentionConfig:
    root: Path
    site_name: str
    rotate_bytes: int
    compress: bool

    def check_disjoint(self, path, label: str) -> None:
        managed_path = Path(path).resolve()
        if self.root.is_relative_to(managed_path) or managed_path.is_relative_to(self.root):
            raise ValueError(f"{AUDIT_CONFIG_NAME}: retained_root overlaps the {label}")

    def directory(self, job_id: str | None = None, *, create: bool = False) -> Path:
        """Return this site's protected directory without following site or job symlinks."""
        if job_id is None:
            parts = (self.site_name, "site")
        else:
            check_job_id(job_id)
            parts = (self.site_name, "jobs", job_id)

        directory = self.root
        for part in parts:
            directory = directory / part
            if create:
                directory.mkdir(mode=0o700, exist_ok=True)
            try:
                mode = directory.lstat().st_mode
            except FileNotFoundError:
                if create:
                    raise
            else:
                if not stat.S_ISDIR(mode):
                    raise ValueError(f"{AUDIT_CONFIG_NAME}: retained audit directories must be real directories")
        return directory

    def fingerprint(self) -> str:
        """Match the local job process to the site settings used to launch it."""
        values = (str(self.root), self.site_name, self.rotate_bytes, self.compress)
        return hashlib.sha256(json.dumps(values).encode("utf-8")).hexdigest()


@lru_cache(maxsize=16)
def _read_site_config(path: Path, site_name: str) -> AuditRetentionConfig | None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(mode):
        raise ValueError(f"{AUDIT_CONFIG_NAME}: site configuration must be a regular file")

    try:
        values = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_config_keys)
    except (OSError, ValueError) as error:
        raise ValueError(f"{AUDIT_CONFIG_NAME}: cannot read a valid audit configuration") from error
    if not isinstance(values, dict) or values.keys() - _CONFIG_KEYS:
        raise ValueError(f"{AUDIT_CONFIG_NAME}: expected only retained_root, rotate_bytes and optional compress")

    root, rotate_bytes, compress = (
        values.get("retained_root"),
        values.get("rotate_bytes"),
        values.get("compress", False),
    )
    if not isinstance(root, str) or "\x00" in root or not Path(root).is_absolute():
        raise ValueError(f"{AUDIT_CONFIG_NAME}: retained_root must be an absolute directory path")
    if type(rotate_bytes) is not int or rotate_bytes <= 0:
        raise ValueError(f"{AUDIT_CONFIG_NAME}: rotate_bytes must be a positive integer")
    if type(compress) is not bool:
        raise ValueError(f"{AUDIT_CONFIG_NAME}: compress must be true or false")
    if not isinstance(site_name, str) or name_check(site_name, "site")[0]:
        raise ValueError(f"{AUDIT_CONFIG_NAME}: a valid site name is required")

    root = Path(root).resolve()
    if not root.is_dir() or not os.access(root, os.W_OK | os.X_OK):
        raise ValueError(f"{AUDIT_CONFIG_NAME}: retained_root must be an existing writable directory")

    return AuditRetentionConfig(root, site_name, rotate_bytes, compress)


def _unique_config_keys(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError("duplicate audit configuration key")
        values[key] = value
    return values


def _real_child_directory(parent: Path, name) -> Path | None:
    if not isinstance(name, str) or name in ("", ".", "..") or "\x00" in name or Path(name).name != name:
        return None
    path = parent / name
    return path if not path.is_symlink() and path.is_dir() else None


def _is_provisioned_deployment(deployment: Path) -> bool:
    project_path = deployment / "project.yml"
    if not project_path.is_file():
        return False
    try:
        project = yaml.safe_load(project_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return False
    if not isinstance(project, dict):
        return False

    project_dir = _real_child_directory(deployment, project.get("name"))
    participants = project.get("participants")
    if project_dir is None or not isinstance(participants, list):
        return False

    for stage in project_dir.iterdir():
        if not re.fullmatch(r"prod_[0-9]{2}", stage.name) or stage.is_symlink() or not stage.is_dir():
            continue
        for participant in participants:
            if not isinstance(participant, dict) or participant.get("type") not in ("server", "client"):
                continue
            kit = _real_child_directory(stage, participant.get("name"))
            if kit is None or not (kit / WorkspaceConstants.SITE_FOLDER_NAME).is_dir():
                continue
            startup_file = (
                WorkspaceConstants.SERVER_STARTUP_CONFIG
                if participant["type"] == "server"
                else WorkspaceConstants.CLIENT_STARTUP_CONFIG
            )
            if (kit / WorkspaceConstants.STARTUP_FOLDER_NAME / startup_file).is_file():
                return True
    return False


def _check_poc_workspace_overlap(config: AuditRetentionConfig) -> None:
    # Proof-of-concept and Recipe can delete their entire deployment tree,
    # including a different deployment from the active site.
    for directory in (config.root, *config.root.parents):
        if _is_provisioned_deployment(directory):
            config.check_disjoint(directory, "POC or Recipe deployment workspace")


def get_audit_retention_config(workspace: Workspace) -> AuditRetentionConfig | None:
    if not isinstance(workspace, Workspace):
        return None
    path = Path(workspace.get_site_config_dir()).absolute() / AUDIT_CONFIG_NAME
    config = _read_site_config(path, workspace.site_name)
    if config:
        for root, label in (
            (workspace.get_root_dir(), "site workspace"),
            (workspace.result_root, "result directory"),
            (workspace.log_root, "logging directory"),
            (workspace.audit_root, "legacy audit directory"),
        ):
            if root:
                config.check_disjoint(root, label)
        _check_poc_workspace_overlap(config)
    return config


def job_audit_config_fingerprint(config: AuditRetentionConfig | None) -> str:
    return config.fingerprint() if config else "disabled"
