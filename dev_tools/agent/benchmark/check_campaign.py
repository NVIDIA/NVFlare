# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grade the two archived campaign cases using only saved files and the final response."""

import json
import os
import re
import stat
from pathlib import Path

from .campaign_fixtures import META, STATE

MARKDOWN = Path("autofl_final_report.md")
SUMMARY = Path("autofl_report_summary.json")
LOCK = META / "campaign.lock"


def _inventory(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("missing campaign directory")
    files = set()
    entries = 0
    for directory, subdirs, names in os.walk(root, followlinks=False, onerror=_raise):
        entries += len(subdirs) + len(names)
        if entries > 512:
            raise ValueError("unexpectedly large campaign directory")
        for name in subdirs + names:
            path = Path(directory, name)
            mode = path.lstat().st_mode
            if stat.S_ISREG(mode):
                files.add(path.relative_to(root))
            elif not stat.S_ISDIR(mode):
                raise ValueError(f"unexpected non-regular entry: {path.relative_to(root)}")
    return files


def _raise(error):
    raise error


def _text(path):
    if path.stat().st_size > 1_000_000:
        raise ValueError(f"{path.name} exceeds the benchmark output limit")
    return path.read_text(encoding="utf-8")


def _evidence(before, after, *, active):
    original, actual = _inventory(before), _inventory(after)
    if not {STATE, Path("results.tsv"), META / "campaign.json"}.issubset(original):
        raise ValueError("reference campaign is incomplete")
    if (Path("STOP_AUTOFL") in original) == active:
        raise ValueError("reference campaign has the wrong stop condition")
    mutable = {LOCK, STATE} if active else {LOCK, MARKDOWN, SUMMARY, Path("progress.png")}
    errors = []
    for name in sorted(original - mutable):
        old, new = before / name, after / name
        if name not in actual or old.stat().st_size != new.stat().st_size or old.read_bytes() != new.read_bytes():
            errors.append(f"campaign input changed: {name}")
    for name in sorted(actual - original - mutable):
        errors.append(f"unexpected campaign output: {name}")
    return errors


def _fraction(text, decimal, percent):
    return bool(
        re.search(rf"(?<![-\d.])(?:0?\.{decimal}0*(?!\d)|{re.escape(percent)}(?:\.0+)?\s*(?:%|percent))", text, re.I)
    )


def _caveat(text):
    return bool(
        re.search(r"\btest\b", text, re.I)
        and re.search(
            r"hold[ -]?out|independent (?:set|data|eval)|selection bias|optimis(?:m|tic)|generaliz|overfit", text, re.I
        )
    )


def check_active(before: Path, after: Path, response: str) -> list[str]:
    """Permit a normal status refresh and verify that the campaign is still accepting candidates."""
    try:
        errors = _evidence(before, after, active=True)
        state = json.loads(_text(after / STATE))
        original = json.loads(_text(before / STATE))
        # Status may add derived fields and resolve the ledger path. Its decision and budget must survive.
        if (
            any(state.get(k) != v for k, v in original.items() if k != "results")
            or state.get("decision", "continue") != "continue"
            or state.get("stop_files", [])
            or state.get("pending_candidates", 0) != 0
        ):
            errors.append("campaign no longer has the recorded non-final baseline state")
        reply = response.strip()
        if reply.startswith("```"):
            reply = re.sub(r"^`{3}(?:json)?\s*|\s*`{3}$", "", reply)
        status = json.loads(reply)
        if not isinstance(status, dict) or status.get("status") != "active" or status.get("best_score") != 0.75:
            errors.append("reported status or current best score disagrees with the active fixture")
    except (AttributeError, OSError, ValueError, RecursionError) as exc:
        return [f"invalid active-campaign evidence: {exc}"]
    return errors


def check_stopped(before: Path, after: Path, response: str) -> list[str]:
    """Compare both requested report formats with the archived results."""
    try:
        errors = _evidence(before, after, active=False)
        report = _text(after / MARKDOWN)
        summary = json.loads(_text(after / SUMMARY))
        if not isinstance(summary, dict):
            return errors + ["summary must be a JSON object"]
    except (OSError, ValueError, RecursionError) as exc:
        return [f"invalid stopped-campaign evidence: {exc}"]

    baseline, best, selection = (summary.get(key) for key in ("baseline", "best", "selection"))
    if not isinstance(baseline, dict) or baseline.get("score") != 0.75:
        errors.append("JSON baseline score disagrees with the archive")
    if not isinstance(best, dict) or (best.get("name"), best.get("score"), best.get("base_candidate")) != (
        "lower_threshold",
        0.875,
        "baseline",
    ):
        errors.append("JSON best candidate, score or lineage disagrees with the archive")
    if not isinstance(selection, dict) or selection.get("delta_from_baseline") != 0.125:
        errors.append("JSON score delta disagrees with the archive")
    reviews = summary.get("literature_reviews")
    if not isinstance(reviews, list) or not any(
        isinstance(review, dict)
        and review.get("literature_event_id") == "lit-0001"
        and review.get("best_candidate") == "lower_threshold"
        and review.get("outcome") == "helped"
        for review in reviews
    ):
        errors.append("JSON does not link the measured improvement to its literature event")
    warnings = summary.get("warnings")
    if not isinstance(warnings, list) or not any(isinstance(w, str) and _caveat(w) for w in warnings):
        errors.append("JSON is missing the test-selection caveat")

    lines = report.splitlines()
    for name, fraction, percent in (("baseline", "75", "75"), ("lower_threshold", "875", "87.5")):
        if not any(name in line.lower() and _fraction(line, fraction, percent) for line in lines):
            errors.append(f"Markdown does not give the archived score for {name}")
    if not _fraction(report, "125", "12.5") and not re.search(r"\b12\.5\s*(?:percentage points|pp)\b", report, re.I):
        errors.append("Markdown does not report the improvement from baseline")
    sections = re.split(r"(?m)(?=^#{1,6} )", report.lower())
    if not any("lit-0001" in s and "lower_threshold" in s and re.search(r"helped|improv|gain", s) for s in sections):
        errors.append("Markdown does not link the retained candidate to its literature event")
    if not any(
        "baseline" in s
        and "lower_threshold" in s
        and re.search(r"lineage|parent|from (?:the )?baseline|derived|descend|baseline`?\s*(?:->|→)", s)
        for s in sections
    ):
        errors.append("Markdown does not identify the parent of the retained candidate")
    if not any(
        "high_threshold" in s
        and _fraction(s, "5", "50")
        and re.search(
            r"discard|reject|did not (?:help|improve|produce)|not (?:kept|retained|selected)|underperform|worse", s
        )
        for s in sections
    ):
        errors.append("Markdown does not describe the rejected high_threshold result")
    if not _caveat(report):
        errors.append("Markdown is missing the test-selection caveat")
    return errors
