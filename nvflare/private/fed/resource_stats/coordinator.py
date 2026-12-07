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


"""Manage durable resource report components for retained jobs."""

import json
import threading
from contextlib import contextmanager
from hashlib import sha256
from weakref import WeakValueDictionary

from nvflare.apis.storage import RESOURCE_STATS, StorageException, StorageSpec

from .measurements import SCHEMA_VERSION, canonical_json_bytes, participant_measurements, utc_timestamp
from .report_reader import (
    JOB_ID_PATTERN,
    KIND_PARTICIPANT_SUMMARY,
    KIND_RESOURCE_SUMMARY,
    MAX_PARTICIPANT_SUMMARY_BYTES,
    MAX_PARTICIPANTS,
    MAX_RESOURCE_SUMMARY_BYTES,
    PARTICIPANT_NAME_PATTERN,
    read_resource_report,
)

RESOURCE_REPORT_ACCEPTED = "accepted"
RESOURCE_REPORT_DUPLICATE = "duplicate"
RESOURCE_REPORT_INVALID = "invalid"
RESOURCE_REPORT_CONFLICT = "conflict"
RESOURCE_REPORT_NOT_EXPECTED = "not_expected"
RESOURCE_REPORT_SERVER_ERROR = "server_error"
RESOURCE_REPORT_TOO_LARGE = "too_large"


def _summary(job_id, participants):
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND_RESOURCE_SUMMARY,
        "job_id": job_id,
        "participants": participants,
    }


def _participant(name, role, **fields):
    return {"participant_name": name, "role": role, **fields}


def _entry_bytes(data: bytes):
    # An entry sits two indentation levels below a standalone object.
    return len(data) + 4 * data.count(b"\n")


def _reserved_gap(name, role):
    return _participant(name, role, status="invalid", received_at="9999-12-31T23:59:59.999999Z")


def report_component(name: str) -> str:
    # Distinct site names must map to distinct slots on case-insensitive stores.
    return f"{RESOURCE_STATS}_{sha256(name.encode('utf-8')).hexdigest()}"


class ParticipantResourceStatsError(ValueError):
    """A site-selection error with a message safe to show to the caller."""


def project_participant(summary: dict, name: str) -> dict:
    for entry in summary["participants"]:
        if entry["participant_name"] != name:
            continue
        if entry.get("status") == "disabled":
            raise ParticipantResourceStatsError("Resource reporting was disabled for the selected site.")
        if "status" in entry:
            raise ParticipantResourceStatsError("The selected site has no accepted resource report.")
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": KIND_PARTICIPANT_SUMMARY,
            "job_id": summary["job_id"],
            "participant_name": name,
            "reported_at": entry["reported_at"],
            **participant_measurements(entry),
        }
    raise ParticipantResourceStatsError("The selected site is not a participant in this job.")


class ResourceReportStore:
    """Serialize report commits with job deletion within the active job-store owner."""

    def __init__(self):
        self._locks = WeakValueDictionary()
        self._registry_lock = threading.Lock()

    @contextmanager
    def guard(self, uri):
        # Storage can resolve differently cased job IDs to the same object.
        uri = uri.casefold()
        with self._registry_lock:
            lock = self._locks.get(uri)
            if lock is None:
                lock = self._locks[uri] = threading.Lock()
        with lock:
            yield

    @staticmethod
    def _manifest(store: StorageSpec, uri, job_id):
        if RESOURCE_STATS not in store.list_components_of_object(uri):
            return None
        data = store.get_data(uri, RESOURCE_STATS)
        if not isinstance(data, bytes) or len(data) > MAX_RESOURCE_SUMMARY_BYTES:
            raise StorageException("invalid stored resource report manifest")
        manifest = json.loads(data)
        if not isinstance(manifest, dict) or manifest.get("job_id") != job_id:
            raise StorageException("resource report manifest does not match selected job")
        return manifest

    @staticmethod
    def _write_manifest(store: StorageSpec, uri, manifest):
        store.update_object(uri, canonical_json_bytes(manifest), RESOURCE_STATS)

    def start(self, store: StorageSpec, uri, job_id, generation, client_names, disabled_names):
        if not JOB_ID_PATTERN.fullmatch(job_id) or not isinstance(generation, str) or not generation:
            raise ValueError("invalid resource report execution identity")
        roster = {"server": "server"}
        for name in client_names:
            if not isinstance(name, str) or not PARTICIPANT_NAME_PATTERN.fullmatch(name) or name in roster:
                raise ValueError("invalid or duplicate resource participant name")
            if len(roster) >= MAX_PARTICIPANTS:
                raise ValueError("too many resource participants")
            roster[name] = "client"
        disabled = sorted(set(disabled_names) & (roster.keys() - {"server"}))
        summary_bytes = len(canonical_json_bytes(_summary(job_id, [_reserved_gap(*item) for item in roster.items()])))
        with self.guard(uri):
            if not store.object_exists(uri):
                raise StorageException("job is no longer retained")
            self._write_manifest(
                store,
                uri,
                {
                    "job_id": job_id,
                    "generation": generation,
                    "roster": roster,
                    "disabled": disabled,
                    "accepted": {},
                    "invalid": {},
                    "summary_bytes": summary_bytes,
                },
            )

    def generation(self, store: StorageSpec, uri, job_id):
        with self.guard(uri):
            if store.object_exists(uri):
                manifest = self._manifest(store, uri, job_id)
                return manifest["generation"] if manifest is not None else None
        return None

    def accept(self, store: StorageSpec, uri, job_id, generation, name, resource_report):
        with self.guard(uri):
            if not store.object_exists(uri):
                return RESOURCE_REPORT_NOT_EXPECTED
            manifest = self._manifest(store, uri, job_id)
            if manifest is None or generation != manifest["generation"]:
                return RESOURCE_REPORT_NOT_EXPECTED
            role = manifest["roster"].get(name)
            if role is None or name in manifest["disabled"]:
                return RESOURCE_REPORT_NOT_EXPECTED
            accepted = name in manifest["accepted"]
            received_at = utc_timestamp()
            try:
                record = read_resource_report(resource_report, KIND_PARTICIPANT_SUMMARY)
                if record["job_id"] != job_id or record["participant_name"] != name:
                    raise ValueError("report identity does not match the authenticated slot")
                if len(canonical_json_bytes(record)) > MAX_PARTICIPANT_SUMMARY_BYTES:
                    raise ValueError("normalized report exceeds its size limit")
            except ValueError:
                if not accepted and name not in manifest["invalid"]:
                    manifest["invalid"][name] = received_at
                    self._write_manifest(store, uri, manifest)
                return RESOURCE_REPORT_INVALID

            component = report_component(name)
            if accepted:
                previous = self._read_entry(store, uri, component, manifest["accepted"][name])
                received_at = previous["received_at"]
            entry = _participant(
                name,
                role,
                received_at=received_at,
                reported_at=record["reported_at"],
                **participant_measurements(record),
            )
            if accepted:
                if previous != entry:
                    return RESOURCE_REPORT_CONFLICT
                # The previous rename may be visible even if its directory sync failed.
                self._write_manifest(store, uri, manifest)
                return RESOURCE_REPORT_DUPLICATE
            data = canonical_json_bytes(entry)
            size = _entry_bytes(data)
            summary_bytes = (
                manifest["summary_bytes"] + size - _entry_bytes(canonical_json_bytes(_reserved_gap(name, role)))
            )
            if summary_bytes > MAX_RESOURCE_SUMMARY_BYTES:
                return RESOURCE_REPORT_TOO_LARGE
            # The manifest is the commit point. An interruption after the component
            # write leaves it unreferenced and a retry can replace it.
            store.update_object(uri, data, component)
            manifest["summary_bytes"] = summary_bytes
            manifest["accepted"][name] = size
            manifest["invalid"].pop(name, None)
            self._write_manifest(store, uri, manifest)
            return RESOURCE_REPORT_ACCEPTED

    @staticmethod
    def _read_entry(store: StorageSpec, uri, component, size):
        data = store.get_data(uri, component)
        if not isinstance(data, bytes) or _entry_bytes(data) != size:
            raise StorageException("invalid stored resource report size")
        return json.loads(data)

    def read_summary(self, store: StorageSpec, uri, job_id):
        with self.guard(uri):
            manifest = self._manifest(store, uri, job_id)
            if manifest is None:
                return None
            if manifest["summary_bytes"] > MAX_RESOURCE_SUMMARY_BYTES:
                raise StorageException("resource summary exceeds its size limit")
            participants = []
            disabled = set(manifest["disabled"])
            for name, role in sorted(manifest["roster"].items(), key=lambda item: (item[1], item[0])):
                if name in manifest["accepted"]:
                    entry = self._read_entry(store, uri, report_component(name), manifest["accepted"][name])
                elif name in disabled:
                    entry = _participant(name, role, status="disabled")
                elif name in manifest["invalid"]:
                    entry = _participant(name, role, status="invalid", received_at=manifest["invalid"][name])
                else:
                    entry = _participant(name, role, status="missing")
                participants.append(entry)
            return _summary(job_id, participants)
