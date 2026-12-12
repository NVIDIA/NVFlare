# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recover a single selected attempt's job from the verified native raw run."""

import hashlib
import json
import re
import tempfile
from pathlib import Path, PurePosixPath

from .campaign_fixtures import stage_campaign
from .check_campaign import check_active, check_stopped
from .suite import ACTIVE_CASE, POSITIVE_CASES

PROJECT = {POSITIVE_CASES[0]: "optimize", POSITIVE_CASES[1]: "stopped", ACTIVE_CASE: "active"}


def _read(raw, refs, name):
    ref = refs.get(name)
    if ref is None or ref["redacted"] is not False:
        raise ValueError(f"missing or redacted capture file: {name}")
    path = raw / name
    if not path.resolve(strict=True).is_relative_to(raw) or not path.is_file():
        raise ValueError("capture file is outside the raw run or is not a regular file")
    if path.stat().st_size != ref["size"] or ref["size"] > 64 * 1024 * 1024:
        raise ValueError("unexpected retained file size")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError("raw capture file checksum mismatch")
    return data


def _recover(raw, attempt, destination):
    identity = attempt["identity"]
    attempt_id, case = identity["attempt_id"], identity["task_id"]
    if not re.fullmatch(r"[0-9a-f]{32}", attempt_id):
        raise ValueError("invalid native attempt ID")
    base = f"attempts/{attempt_id}/native/"
    refs = {ref["path"]: ref for ref in attempt["native_artifacts"]}
    if len(refs) != len(attempt["native_artifacts"]):
        raise ValueError("duplicate capture artifact reference")
    envelope = json.loads(_read(raw, refs, base + "capture-evidence.json"))
    execution = envelope["normalized_execution"]
    if (
        envelope["attempt_id"] != attempt_id
        or envelope["task_id"] != case
        or execution["attempt_id"] != attempt_id
        or execution["status"] != "completed"
    ):
        raise ValueError("completed capture does not match the selected attempt")
    answer = execution["final_answer"]
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("final answer was not retained")
    prefix = base + "capture/compute-artifacts/"
    manifest = json.loads(_read(raw, refs, prefix + "manifest.json"))
    receipt = envelope["source"]["execution_record"]["artifact_capture"]
    if (
        manifest["scope"] != "nvcarps.compute-artifacts/v1"
        or manifest["schema_version"] != 1
        or manifest["attempt_id"] != attempt_id
        or manifest["agent"] != execution["agent"]
        or manifest["complete"] is not True
        or manifest["gaps"] != []
        or {"source": "workspace", "status": "visited"} not in manifest["sources"]
        or receipt.get("manifest") != "compute-artifacts/manifest.json"
        or receipt.get("complete") is not True
        or receipt.get("files") != len(manifest["files"])
        or receipt.get("gaps") != 0
    ):
        raise ValueError("incomplete or mismatched workspace inventory")
    project = f"workspace/project/fixtures/{PROJECT[case]}/job/"
    seen, paths = set(), set()
    total = 0
    for item in manifest["files"]:
        role = item["source"]
        if not role.startswith(project):
            continue
        relative = role[len(project) :]
        path = PurePosixPath(relative)
        parts = path.parts
        if (
            not parts
            or path.is_absolute()
            or any(part == ".." or part.endswith((".", " ")) for part in parts)
            or any(c in '\\:*?"<>|' or not c.isprintable() for c in relative)
            or path.as_posix() != relative
            or relative.casefold() in seen
            or item["path"] in paths
            or not re.fullmatch(r"files/\d{6,}\.[a-zA-Z0-9]{1,10}", item["path"])
            or item["truncated"] is not False
            or item["observed_bytes"] != item["size_bytes"]
        ):
            raise ValueError("invalid, aliased or truncated job file")
        seen.add(relative.casefold())
        paths.add(item["path"])
        total += item["size_bytes"]
        if len(seen) > 4096 or total > 256 * 1024 * 1024:
            raise ValueError("saved job exceeds benchmark inspection limits")
        payload = _read(raw, refs, prefix + item["path"])
        if len(payload) != item["size_bytes"] or hashlib.sha256(payload).hexdigest() != item["sha256"]:
            raise ValueError("workspace file disagrees with the capture inventory")
        output = destination.joinpath(*parts)
        output.parent.mkdir(exist_ok=True, parents=True)
        with output.open("xb") as stream:
            stream.write(payload)
    if not seen:
        raise ValueError("capture contains no files from the selected job directory")
    return answer


def grade_workspace(raw, attempt):
    """Return passed, failed or unavailable; missing capture can never pass a case."""
    if raw is None or attempt is None:
        return {"status": "unavailable", "errors": ["raw attempt evidence was not supplied"]}
    with tempfile.TemporaryDirectory() as temp:
        after = Path(temp) / "job"
        try:
            case = attempt["identity"]["task_id"]
            answer = _recover(Path(raw).resolve(strict=True), attempt, after)
        except (AttributeError, KeyError, TypeError, ValueError, OSError, RecursionError) as exc:
            return {"status": "unavailable", "errors": [str(exc)]}
        if case == POSITIVE_CASES[0]:
            try:
                from .check_optimization import check_optimization
            except ImportError as exc:
                return {"status": "unavailable", "errors": [str(exc)]}

            try:
                check_optimization(after)
                errors = []
            except (KeyError, TypeError, ValueError, OSError, EOFError, RecursionError) as exc:
                errors = [str(exc)]
        else:
            before = Path(temp) / "fixture"
            active = case == ACTIVE_CASE
            stage_campaign(before, active=active)
            errors = (check_active if active else check_stopped)(before, after, answer)
        return {"status": "failed" if errors else "passed", "errors": errors}
