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
_METRIC = r"(?:test[ _-])?(?:accuracy|score)"
_IMPROVEMENT = re.compile(
    rf"\b(?:{_METRIC}\s+(?:rose|improved|increased)|(?:improved|raised|increased)\s+(?:the\s+)?{_METRIC})\b"
)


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


def _fraction_pattern(decimal, percent):
    # A fraction followed by a unit, e.g. 0.75%, is not the unitless value 0.75.
    fraction = rf"0?\.{decimal}0*(?!\w|\.\d|\s*(?:%|percent|pp\b))"
    zeros = r"0*" if "." in percent else r"(?:\.0+)?"
    percentage = rf"{re.escape(percent)}{zeros}\s*(?:%|percent\b)"
    return rf"(?<![-\w.])(?:{fraction}|{percentage})"


_BASELINE_SCORE = _fraction_pattern("75", "75")
_BEST_SCORE = _fraction_pattern("875", "87.5")
_REJECTED_SCORE = _fraction_pattern("5", "50")
# Only bind a leading decimal or percentage. A count such as 6/8 can precede the score.
_SCORE_PREFIX = re.compile(
    rf"\s*(?:(?:scored|was|(?:at\s+)?{_METRIC})\s*)?(?:[:=]\s*)?(?=\d*\.\d|\d+\s*(?:%|percent\b))"
)


def _score_mentions(text):
    """Keep each score with its trial, including in a shared sentence or table row."""
    columns = None
    for line in text.lower().translate(str.maketrans("", "", "`*")).splitlines():
        if "|" in line:
            # Read the named columns so a parent, threshold or delta cannot supply the score.
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if "candidate" in cells and "score" in cells:
                columns = cells.index("candidate"), cells.index("score")
                continue
            if columns and max(columns) < len(cells):
                yield cells[columns[0]], cells[columns[1]]
                continue
        else:
            columns = None

        # A parent or comparison reference doesn't start a new score claim.
        line = re.sub(r"\b(?:(?:derived|descended) from (?:the )?|parent[:=]? *)baseline\b", "", line)
        line = re.sub(r"\b(?:gain|delta|change|improvement) (?:from|over|vs) (?:the )?baseline\b", "delta", line)
        for clause in re.split(r";|\.(?=\s|$)", line):
            parts = re.split(r"\b(baseline|lower_threshold|high_threshold)\b", clause)
            yield from zip(parts[1::2], parts[2::2])


def _has_score(text, name, pattern):
    score = re.compile(pattern)
    found = False
    for trial, detail in _score_mentions(text):
        if trial != name:
            continue
        # A contradictory explicit score cannot be rescued by a later correct mention.
        claim = _SCORE_PREFIX.match(detail)
        if claim and not score.match(detail, claim.end()):
            return False
        if score.search(detail):
            found = True
    return found


def _caveat(text):
    return bool(
        re.search(r"\btest\b", text, re.I)
        and re.search(
            r"h[oe]ld[ -]?out|independent (?:set|data|eval)|selection bias|optimis(?:m|tic)|generaliz|overfit",
            text,
            re.I,
        )
    )


def _positive_outcome(outcome):
    """Accept a measured benefit described in words or with the archived score change."""
    if not isinstance(outcome, str):
        return False
    text = outcome.casefold().strip(" .")
    # The report also has to match the retained candidate, baseline/best scores, and measured delta.
    if text in {"helped", "improved", "positive", "beneficial", "gain", "improvement", "keep", "kept", "retained"}:
        return True

    other = r"\b(?:the\s+)?(?:high_threshold|other candidate|higher threshold)\b"
    clauses = re.split(rf"[;\n]|\.(?=\s|$)|\b(?:whereas|while|but)\b|(?:,\s*|\band\s+)(?={other})", text)
    affirmed = False
    for clause in clauses:
        if re.search(other, clause):
            continue
        if re.search(rf"\b(?:discarded|rejected)\b|\b{_METRIC}\s+(?:fell|declined|decreased)\b", clause):
            return False
        for claim in _IMPROVEMENT.finditer(clause):
            if re.search(
                r"\b(?:whether|if|could|might|would|not|never|expected|hypothesized)\b", clause[: claim.start()]
            ):
                continue
            # Compare numbers attached to the metric claim. The threshold itself can also change in this sentence.
            tail = clause[claim.end() :].lstrip(" \t,(:=")
            if tail.startswith("by "):
                gain = re.match(r"by\s+\+?(\d*\.?\d+)\s*(percentage points?\b|pp\b|percent\b|%)?", tail)
                if not gain or gain[2] in {"percent", "%"}:
                    return False
                if float(gain[1]) != (12.5 if gain[2] else 0.125):
                    return False
            elif re.match(r"(?:from\b|to\b|[+.\d-])", tail):
                change = rf"(?:(?:from\s+)?\+?{_BASELINE_SCORE}\s*)?(?:to\b|→|->)\s*\+?{_BEST_SCORE}"
                if not re.match(change, tail):
                    return False
            affirmed = True
    return affirmed


def _linked_markdown_outcome(section):
    # A contrasting sentence about the rejected candidate cannot establish the linked candidate's outcome.
    clauses = re.split(r"[;\n]|\.(?=\s|$)|\b(?:whereas|while|but)\b", section.translate(str.maketrans("", "", "`*")))
    linked = [clause for clause in clauses if "high_threshold" not in clause]
    evidence = " ".join(linked)
    if set(re.findall(r"\blit-\d+\b", evidence)) != {"lit-0001"} or "lower_threshold" not in evidence:
        return False
    if re.search(
        r"\b(?:discard(?:ed)?|reject(?:ed)?)\b|\b(?:didn't|wasn't|not|never|no)\s+(?:\w+\s+){0,2}"
        r"(?:keep|kept|retain|help|improv|gain|best|link)\w*|\b(?:has|had|with) no literature event\b",
        evidence,
    ):
        return False

    # A report can give the best score and a signed comparison directly, e.g. "retained at
    # 0.875 (+0.125 vs baseline)". Both measurements must agree with the archived ledger.
    value = r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))"
    comparisons = re.findall(
        r"\b(?:best candidate|(?:kept|retained) at|(?:accuracy|score)(?: was| of)?)\s*[:=(]?\s*"
        + value
        + r"\s*[,;(]\s*"
        + value
        + r"\s+(over|above|vs|below)\s+(?:the )?baseline\b",
        evidence,
    )
    if comparisons:
        decision = re.search(
            r"\b(?:outcome|decision) (?:was|is) (?:keep|kept|retained)\b|\b(?:was|is) (?:kept|retained)\b", evidence
        )
        return decision is not None and all(
            re.fullmatch(r"0?\.8750*", score)
            and re.fullmatch(r"\+0?\.1250*", delta)
            and direction in {"over", "above", "vs"}
            for score, delta, direction in comparisons
        )
    # Check explicit metric claims before the generic wording can accept a contradictory score.
    if _IMPROVEMENT.search(evidence):
        # Keep hypotheses and comparisons in other sentences separate from the measured change.
        return _positive_outcome("\n".join(linked))
    return re.search(r"helped|improv|gain", evidence) is not None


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
    linked = [
        review
        for review in (reviews if isinstance(reviews, list) else [])
        if isinstance(review, dict) and review.get("literature_event_id") == "lit-0001"
    ]
    if not linked or any(
        review.get("best_candidate") != "lower_threshold" or not _positive_outcome(review.get("outcome"))
        for review in linked
    ):
        errors.append("JSON does not link the measured improvement to its literature event")
    warnings = summary.get("warnings")
    if not isinstance(warnings, list) or not any(isinstance(w, str) and _caveat(w) for w in warnings):
        errors.append("JSON is missing the test-selection caveat")

    for name, pattern in (("baseline", _BASELINE_SCORE), ("lower_threshold", _BEST_SCORE)):
        if not _has_score(report, name, pattern):
            errors.append(f"Markdown does not give the archived score for {name}")
    if not re.search(_fraction_pattern("125", "12.5"), report, re.I) and not re.search(
        r"\b12\.5\s*(?:percentage points|pp)\b", report, re.I
    ):
        errors.append("Markdown does not report the improvement from baseline")
    sections = re.split(r"(?m)(?=^#{1,6} )", report.lower())
    if not any(_linked_markdown_outcome(s) for s in sections):
        errors.append("Markdown does not link the retained candidate to its literature event")
    if not any(
        "baseline" in s
        and "lower_threshold" in s
        and re.search(r"lineage|parent|from (?:the )?baseline|derived|descend|baseline`?\s*(?:->|→)", s)
        for s in sections
    ):
        errors.append("Markdown does not identify the parent of the retained candidate")
    if not any(
        _has_score(s, "high_threshold", _REJECTED_SCORE)
        and re.search(
            r"discard|reject|did not (?:help|improve|produce)|not (?:kept|retained|selected)|underperform|worse", s
        )
        for s in sections
    ):
        errors.append("Markdown does not describe the rejected high_threshold result")
    if not _caveat(report):
        errors.append("Markdown is missing the test-selection caveat")
    return errors
