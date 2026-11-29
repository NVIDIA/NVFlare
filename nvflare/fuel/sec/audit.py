# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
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
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from nvflare.fuel.sec.audit_rotation import RotatingAuditFile

EXCLUDED_ACTIONS = {
    "scheduler.check_resource",
    "_check_session",
    "_commands",
    "__aux_command__",
}


class Auditor(object):
    _admin_audit_noop = False

    def __init__(self, audit_file_name: str, *, rotate_bytes: int | None = None, compress: bool = False):
        """Writes audit events as JSONL records with UTC timestamps.

        Args:
            audit_file_name (str): the location to save audit log file
            rotate_bytes: when set, write retained files in the parent directory of audit_file_name
            compress: publish gzip copies of closed retained files
        """
        assert isinstance(audit_file_name, str), "audit_file_name must be str"
        if rotate_bytes is None:
            if compress:
                raise ValueError("audit compression requires rotation")
            if os.path.exists(audit_file_name):
                assert os.path.isfile(audit_file_name), "audit_file_name is not a valid file"

            self.audit_file = open(audit_file_name, "a", encoding="utf-8")
        else:
            self.audit_file = RotatingAuditFile(Path(audit_file_name).parent, rotate_bytes, compress)
        self._lock = threading.Lock()

    def add_event(
        self, user: str, action: str, ref: str = "", msg: str = "", *, job_id: str = "", scope_name: str = ""
    ) -> str:

        if action in EXCLUDED_ACTIONS:
            return ""

        with self._lock:
            # A late Cell callback can arrive while the process is shutting down.
            if self.audit_file is None:
                return ""

            event_id = str(uuid.uuid4())
            record = {"event_id": event_id}
            if ref:
                record["reference"] = str(ref)
            record.update(
                timestamp=datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                user=str(user),
                action=str(action),
            )
            if job_id:
                record["job"] = str(job_id)
            if scope_name:
                record["scope"] = str(scope_name)
            if msg:
                record["message"] = str(msg)

            self.audit_file.write(json.dumps(record) + "\n")
            self.audit_file.flush()
            return event_id

    def add_job_event(
        self, job_id: str, scope_name: str = "", task_name: str = "", task_id: str = "", ref: str = "", msg: str = ""
    ) -> str:
        with self._lock:
            if self.audit_file is None:
                return ""

            event_id = str(uuid.uuid4())
            record = {"event_id": event_id}
            if ref:
                record["reference"] = str(ref)
            record["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="microseconds")
            if scope_name:
                record["scope"] = str(scope_name)
            record["job"] = str(job_id)
            if task_name:
                record["action"] = f"{task_name}#{task_id}"
            if msg:
                record["message"] = str(msg)

            self.audit_file.write(json.dumps(record) + "\n")
            self.audit_file.flush()
            return event_id

    def close(self):
        rotating_file = None
        with self._lock:
            if isinstance(self.audit_file, RotatingAuditFile):
                rotating_file = self.audit_file
            elif self.audit_file is not None:
                self.audit_file.close()
            self.audit_file = None
        # The admitted write is finished and subsequent calls see a closed writer.
        # Compressing files on shutdown should not hold the record-writing lock.
        if rotating_file is not None:
            rotating_file.close()


class AuditService(object):
    """Service for interacting with Auditor to add events to log."""

    the_auditor = None
    _lock = threading.Lock()

    @staticmethod
    def initialize(audit_file_name: str, *, rotate_bytes: int | None = None, compress: bool = False):
        with AuditService._lock:
            if not AuditService.the_auditor:
                AuditService.the_auditor = Auditor(audit_file_name, rotate_bytes=rotate_bytes, compress=compress)
            return AuditService.the_auditor

    @staticmethod
    def get_auditor():
        with AuditService._lock:
            return AuditService.the_auditor

    @staticmethod
    def add_event(
        user: str, action: str, ref: str = "", msg: str = "", *, job_id: str = "", scope_name: str = ""
    ) -> str:
        with AuditService._lock:
            auditor = AuditService.the_auditor
        if not auditor:
            return ""
        if job_id or scope_name:
            return auditor.add_event(user, action, ref, msg, job_id=job_id, scope_name=scope_name)
        return auditor.add_event(user, action, ref, msg)

    @staticmethod
    def add_job_event(
        job_id: str, scope_name: str = "", task_name: str = "", task_id: str = "", ref: str = "", msg: str = ""
    ) -> str:
        with AuditService._lock:
            auditor = AuditService.the_auditor
        if not auditor:
            return ""
        return auditor.add_job_event(
            scope_name=scope_name, job_id=job_id, task_name=task_name, task_id=task_id, ref=ref, msg=msg
        )

    @staticmethod
    def close():
        with AuditService._lock:
            auditor = AuditService.the_auditor
            AuditService.the_auditor = None
        if auditor:
            auditor.close()
