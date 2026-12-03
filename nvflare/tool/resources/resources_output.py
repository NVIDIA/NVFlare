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

"""Human rendering for ``nvflare resources``."""

from __future__ import annotations

import math
import unicodedata

from nvflare.private.fed.resource_stats.measurements import sum_job_totals

_GIB = 2**30
_HOUR = 3600
_MISSING = "—"
_CAPACITY_EXPLANATION = "Each execution contributes its visible capacity multiplied by its duration."

_MEASUREMENT_LABELS = {
    "resource_time": "capacity-time",
    "cpu_consumed": "CPU work",
    "message_traffic": "message traffic",
}


def _terminal_label(value: str) -> str:
    """Show metadata literally without letting controls alter terminal output."""

    escaped = []
    for char in value:
        code = ord(char)
        if unicodedata.category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"}:
            if char in {"\n", "\r", "\t"}:
                escaped.append({"\n": r"\n", "\r": r"\r", "\t": r"\t"}[char])
            elif code <= 0xFF:
                escaped.append(f"\\x{code:02x}")
            elif code <= 0xFFFF:
                escaped.append(f"\\u{code:04x}")
            else:
                escaped.append(f"\\U{code:08x}")
        else:
            escaped.append(char)
    return "".join(escaped)


def _number(value, divisor=1, *, decimals=2) -> str:
    if value is None:
        return _MISSING
    try:
        amount = value / divisor
    except OverflowError:
        return _MISSING
    if not math.isfinite(amount):
        return _MISSING
    minimum = 10**-decimals
    if value > 0 and amount < minimum:
        return f"<{minimum:g}"
    formatted = f"{amount:.{decimals}f}"
    return formatted.rstrip("0").rstrip(".") if decimals else formatted


def _duration(value) -> str:
    if value is None:
        return _MISSING
    if 0 < value < 1:
        milliseconds = _milliseconds(value)
        return "1s" if milliseconds == "1000" else _with_unit(milliseconds, "ms")
    seconds = int(value)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if hours:
        return f"{hours}h{minutes}m{seconds}s"
    if minutes:
        return f"{minutes}m{seconds}s"
    return f"{seconds}s"


def _average(value, duration_seconds) -> str:
    if value is None or duration_seconds is None or duration_seconds <= 0:
        return _MISSING
    return _number(value, duration_seconds)


def _marked(value: str, status: str | None) -> str:
    return f"{value}*" if value != _MISSING and status == "partial" else value


def _measurement(value: dict, field: str) -> dict:
    source = value if field in {"resource_capacity", "resource_time"} else value.get("resource_utilization", {})
    return source.get(field, {"status": "unavailable"})


def _capacity_time(value: dict, resource: str) -> str:
    field = {"cpu": "unit_seconds", "memory": "byte_seconds", "gpu": "instance_seconds"}[resource]
    amount = value.get("resource_time", {}).get(resource, {}).get(field)
    return _number(amount, _GIB * _HOUR if resource == "memory" else _HOUR)


def _capacity_row(value: dict) -> list[str]:
    status = value.get("resource_time", {}).get("status", "reported")
    return [_duration(value.get("duration_seconds"))] + [
        _marked(_capacity_time(value, resource), status) for resource in ("cpu", "memory", "gpu")
    ]


def _with_unit(value: str, unit: str) -> str:
    return value if value == _MISSING else f"{value} {unit}"


def _milliseconds(seconds) -> str:
    return _number(seconds, 0.001, decimals=0 if seconds >= 0.001 else 2)


def _cpu_work(seconds) -> str:
    if seconds is None:
        return _MISSING
    if 0 < seconds < 1:
        milliseconds = _milliseconds(seconds)
        return "1 core-s" if milliseconds == "1000" else _with_unit(milliseconds, "core-ms")
    if round(seconds, 2) >= _HOUR:
        return _with_unit(_number(seconds, _HOUR), "core-h")
    return _with_unit(_number(seconds), "core-s")


def _payload_size(size) -> str:
    if size is None:
        return _MISSING
    if size < 1024:
        return f"{size} B"
    for divisor, unit in ((2**10, "KiB"), (2**20, "MiB")):
        if size < divisor * 1024 and round(size / divisor, 1) < 1024:
            return _with_unit(_number(size, divisor, decimals=1), unit)
    return _with_unit(_number(size, _GIB, decimals=1), "GiB")


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    values = [headers] + [[str(value) for value in row] for row in rows]
    widths = [max(len(row[index]) for row in values) for index in range(len(headers))]
    return ["  ".join(value.ljust(widths[index]) for index, value in enumerate(row)).rstrip() for row in values]


def _measurement_gaps(value: dict) -> list[str]:
    gaps = []
    for field, label in _MEASUREMENT_LABELS.items():
        status = _measurement(value, field).get("status", "reported")
        if status != "reported":
            gaps.append(f"{label} {'incomplete' if status == 'partial' else 'unavailable'}")
    return gaps


def _data_gaps(participants: list[dict]) -> list[str]:
    lines = []
    for entry in participants:
        name = entry["participant_name"]
        if "status" in entry:
            lines.append(f"  {name}: {entry['status']} report")
            continue
        gaps = _measurement_gaps(entry)
        if "duration_seconds" not in entry:
            gaps.insert(0, "measurement duration unavailable")
        if gaps:
            lines.append(f"  {name}: " + "; ".join(gaps))
    return lines


def _capacity_quantities(totals: dict) -> list[str]:
    status = totals["resource_time"].get("status", "reported")
    return [
        f"{label} {_with_unit(_marked(_capacity_time(totals, resource), status), unit)}"
        for label, resource, unit in (
            ("CPU", "cpu", "core-h"),
            ("RAM", "memory", "GiB-h"),
            ("GPU", "gpu", "GPU-h"),
        )
    ]


def _utilization_row(value: dict, show_message_traffic: bool, *, average_cpu=False) -> list[str]:
    utilization = value.get("resource_utilization", {})
    consumed = utilization.get("cpu_consumed", {})
    seconds = consumed.get("cpu_seconds")
    status = consumed.get("status")
    row = [_marked(_cpu_work(seconds), status)]
    if average_cpu:
        row.append(_marked(_average(seconds, value.get("duration_seconds")), status))
    if show_message_traffic:
        traffic = utilization.get("message_traffic", {})
        row.extend(
            _marked(_payload_size(traffic.get(field)), traffic.get("status"))
            for field in ("sent_bytes", "received_bytes")
        )
    return row


def _work_and_traffic_quantities(totals: dict, show_message_traffic: bool) -> list[str]:
    labels = ("CPU work", "Payload sent", "Payload received")
    return [f"{label} {value}" for label, value in zip(labels, _utilization_row(totals, show_message_traffic))]


def _totals_lines(totals, show_message_traffic):
    return [
        "",
        "Visible capacity over time totals",
        "  " + " | ".join(_capacity_quantities(totals)),
        "",
        "Recorded CPU work and payload traffic totals",
        "  " + " | ".join(_work_and_traffic_quantities(totals, show_message_traffic)),
    ]


def _startup_capacity(participant: dict) -> list[str]:
    capacity = participant.get("resource_capacity", {})
    return [
        f"CPU: {_with_unit(_number(capacity.get('cpu', {}).get('units')), 'visible units')}",
        f"RAM: {_with_unit(_number(capacity.get('memory', {}).get('bytes'), _GIB), 'GiB')}",
        f"GPU: {_with_unit(str(capacity.get('gpu', {}).get('count', _MISSING)), 'GPUs')}",
    ]


def render_job_resources(summary: dict, participant: dict | None = None, *, job_name: str | None = None) -> str:
    participants = sorted(summary["participants"], key=lambda entry: (entry["role"], entry["participant_name"]))
    accepted = sum(("status" not in entry) for entry in participants)
    selected = participant.get("participant_name") if participant else None
    visible_entries = [entry for entry in participants if not selected or entry["participant_name"] == selected]
    show_message_traffic = any(
        ("status" not in entry) and "sent_bytes" in _measurement(entry, "message_traffic") for entry in visible_entries
    )
    title = f"job {_terminal_label(job_name)} (ID: {summary['job_id']})" if job_name else f"job ID {summary['job_id']}"
    lines = [f"Recorded resources for {title}."]
    coverage = f"Participants with data: {accepted}/{len(participants)}"
    if selected:
        coverage = f"Job coverage: {accepted}/{len(participants)} participants reported | showing {selected}"
    lines.extend([coverage, "", "Visible capacity over time per participant", _CAPACITY_EXPLANATION])

    rows = []
    for entry in visible_entries:
        metrics = _capacity_row(entry) if ("status" not in entry) else [_MISSING] * 4
        rows.append([entry["participant_name"], *metrics])
    metric_headers = ["TIME", "CPU VISIBLE core-h", "MEM VISIBLE GiB-h", "GPU-h"]
    lines.extend(_table(["SITE", *metric_headers], rows))
    other_headers = ["SITE", "CPU WORK", "AVG CORES"]
    if show_message_traffic:
        other_headers.extend(["PAYLOAD SENT", "PAYLOAD RECEIVED"])
    other_rows = []
    for entry in visible_entries:
        values = _utilization_row(entry if ("status" not in entry) else {}, show_message_traffic, average_cpu=True)
        other_rows.append([entry["participant_name"], *values])
    lines.extend(["", "Recorded CPU work and payload traffic per participant", *_table(other_headers, other_rows)])
    if not selected:
        lines.extend(_totals_lines(sum_job_totals(participants), show_message_traffic))
    gaps = _data_gaps(visible_entries)
    if gaps:
        lines.extend(["", "Data gaps:", *gaps])
    show_legend = any("*" in line or _MISSING in line for line in lines)
    if show_legend:
        lines.extend(["", "* = incomplete; — = unavailable."])
    if selected and participant:
        lines.extend(["", f"Job-process startup capacity for {selected}", ""])
        lines.extend(_startup_capacity(participant))
    return "\n".join(lines)


def render_study_resources(summary: dict) -> str:
    coverage = summary["coverage"]
    lines = [
        f"Resources recorded for finalized jobs in study {summary['selection']['study_name']}.",
        f"Jobs: {coverage['selected_jobs']} found | {coverage['included_jobs']} with data | "
        f"{coverage['unavailable_jobs']} without data | {coverage['nonterminal_jobs']} not finalized",
        "",
        "Visible capacity over time",
        _CAPACITY_EXPLANATION,
        "",
    ]
    jobs = summary["jobs"]
    show_message_traffic = any(
        job["resource_data"] == "included" and "sent_bytes" in _measurement(job["totals"], "message_traffic")
        for job in jobs
    )
    for job in sorted(jobs, key=lambda job: job["job_id"]):
        lines.append(f"{job['job_id']}  {_terminal_label(job['job_name'])}  [{job['job_status']}]")
        if job["resource_data"] != "included":
            reason = (
                "no valid resource summary" if job["resource_data"] == "unavailable" else "not finalized (excluded)"
            )
            lines.append(f"  {_MISSING} {reason}")
            continue
        totals = job["totals"]
        lines.append("  Visible: " + " | ".join(_capacity_quantities(totals)))
        lines.append("  " + " | ".join(_work_and_traffic_quantities(totals, show_message_traffic)))
        gaps = _measurement_gaps(totals)
        if gaps:
            lines.append("  Data gaps: " + ", ".join(gaps))
    if coverage["included_jobs"]:
        totals = summary["totals"]
        lines.extend(_totals_lines(totals, "sent_bytes" in _measurement(totals, "message_traffic")))
    else:
        lines.extend(["", "Visible capacity over time totals", "  No jobs with resource data"])
    show_legend = any("*" in line or _MISSING in line for line in lines)
    if show_legend:
        lines.extend(["", "* = incomplete; — = unavailable."])
    selection = summary["selection"]
    if "since" in selection or "until" in selection:
        period = []
        if "since" in selection:
            period.append(f"at or after {selection['since']}")
        if "until" in selection:
            period.append(f"before {selection['until']}")
        lines.insert(1, f"Whole-job totals for jobs started {' and '.join(period)}.")
    return "\n".join(lines)
