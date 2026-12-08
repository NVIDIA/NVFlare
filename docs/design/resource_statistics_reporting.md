# Resource statistics: reports, delivery and queries

This page defines the resource-statistics records, delivery, and query behavior
introduced in the [overview](resource_statistics_design.md). The
[measurement design](resource_statistics_measurement.md) explains how the values
are obtained.

## Records and ownership

The design defines three public record kinds. Each `kind` string in the table is
prefixed by `nvflare.resource_stats.`, and every record has a `schema_version`
field. The public schema version is `"1.0"`.

| Kind | Required top-level fields, in addition to version and kind | Owner |
| --- | --- | --- |
| `participant_summary` | `job_id`, `participant_name`, `reported_at`, `resource_capacity`, `resource_time`, `resource_utilization`, `issues`; optional `duration_seconds` | The participant's parent constructs identity and timestamp around the job process's observations. |
| `resource_summary` | `job_id`, `participants` | The root server builds the expected participant roster and copies accepted measurements into it. |
| `study_summary` | `selection`, `generated_at`, `coverage`, `jobs`, `totals` | The authorized query derives a view of accessible jobs; it is not a stored report. |

The `participant_name` is the existing logical site name, or `server` for the
server slot. The root server assigns `role: "server"|"client"` from its roster;
the child process cannot claim a role. A job-process handoff contains
measurements but does not supply trusted job or site identity. The `reported_at`,
server-owned `received_at`, and `generated_at` fields are UTC RFC 3339
timestamps. They support diagnostics and are not used to calculate durations
across hosts. Elapsed time comes from a local monotonic clock.

Job IDs match `[A-Za-z0-9][A-Za-z0-9._-]{0,127}`. Participant names use the same
alphabet, are at most 128 characters long, and may also start with `_` or `-`.
Study names are at most 63 characters long and use lowercase alphanumeric
characters, with `_` or `-` allowed internally. They begin and end with an
alphanumeric character.
Timestamps require the `Z` UTC suffix and allow at most nine fractional-second
digits.

The following example shows a complete participant record:

```json
{
  "schema_version": "1.0",
  "kind": "nvflare.resource_stats.participant_summary",
  "job_id": "job-42",
  "participant_name": "site-1",
  "reported_at": "2026-10-29T12:00:10Z",
  "duration_seconds": 10,
  "resource_capacity": {
    "cpu": {"units": 2},
    "memory": {"bytes": 2147483648},
    "gpu": {"count": 1}
  },
  "resource_time": {
    "cpu": {"unit_seconds": 20},
    "memory": {"byte_seconds": 21474836480},
    "gpu": {"instance_seconds": 10}
  },
  "resource_utilization": {
    "cpu_consumed": {"cpu_seconds": 2},
    "message_traffic": {
      "sent_bytes": 2048,
      "received_bytes": 4096
    }
  },
  "issues": []
}
```

### Value and quality rules

Quantities use native JSON numbers. Bytes and GPU counts are integers;
CPU units, durations, CPU work and capacity-time may be fractional. Numbers must
be finite and nonnegative; boolean values and numeric strings are not measurements.
Integer products and sums remain Python integers. Mixed arithmetic uses floating
point and rejects nonfinite results rather than clamping them. The wire format
adds no fixed decimal precision or artificial integer-width limit.

Capacity and capacity-time are scalar objects:
`cpu.units`, `memory.bytes`, `gpu.count`, and respectively `cpu.unit_seconds`,
`memory.byte_seconds`, `gpu.instance_seconds`. There are no CPU-model or GPU-type
groups, device-memory fields, or hardware descriptions. An observed zero is
`"gpu": {"count": 0}`; zero capacity-time is `"gpu": {"instance_seconds": 0}`.
GPU counts follow NVFlare's shared inventory and integer-mask selection rules.
`gpu.instance_seconds` records GPU-seconds, not GPU utilization or exclusive allocation.

Successful metrics omit `status`; exceptional metrics retain their own
`status: "partial"` or `"unavailable"`. Explanations appear once in the owning
scope's `issues` list as `{metric, code}` entries, sorted and deduplicated by
metric then code. A complete scope has `issues: []`.

| Measurement state | Representation |
| --- | --- |
| Complete | Value fields are present and `status` is omitted. Zero is a valid observation. |
| Partial | `status: "partial"` accompanies usable values; the owning scope names the metric's issues. |
| Unavailable | `status: "unavailable"` replaces usable values; the owning scope names the metric's issues. |

Each participant report and accepted participant row owns one source issue list.
Worker records and terminal handoffs follow the same scope rule. Derived job
and per-study-job totals own aggregate issue lists, and study totals own their
list. Aggregate explanations describe aggregate coverage; they do not copy all
participant source details. The persisted job summary and study response add no
duplicate root list around their existing rows or totals.

The following abbreviated scope fragment shows incomplete CPU attribution
with a usable subtotal. Other measurements and record identity are omitted:

```json
{
  "resource_utilization": {
    "cpu_consumed": {
      "status": "partial",
      "cpu_seconds": 12.5
    }
  },
  "issues": [
    {
      "metric": "cpu_consumed",
      "code": "attribution_incomplete"
    }
  ]
}
```

The issue codes are `observation_incomplete`, `attribution_incomplete`,
`unsupported`, and `malformed_source`. Partial values use the first two codes;
partial traffic measurements use `observation_incomplete`. Issues must not contain raw exception
text or environment details.

Quality is tracked independently for `resource_capacity`, `resource_time`, and
each of `cpu_consumed` and `message_traffic`. Quality is not
attached to the `resource_utilization` container itself. Complete capacity and time
objects contain CPU, memory, and GPU dimensions; partial objects retain the known
dimensions. For example, an unavailable GPU probe does not discard known CPU or
RAM values. When no valid containing
participant window exists, `duration_seconds` is omitted, although CPU and
capacity-time values may still be useful without an average.

## Delivery and storage

The parent reads the bounded handoff for the terminal local launch and assembles
the participant report. It saves the report in a bounded local outbox for retry
across parent restarts. Client parents release compute resources and send the
terminal outcome, capture the report before `JOB_COMPLETED` hooks can move the
workspace, then stage it after those hooks. The
outbox uses the existing authenticated `REPORT_JOB_OUTCOME` transport with a
separate telemetry request carrying `resource_generation` and `resource_report`.
This request does not apply a job outcome. The outbox retries
temporary delivery failures and retires records after a definitive response or
expiry. A crash before durable staging may leave a gap. If the server parent
cannot stage its own report, it tries the job store directly before cleaning up
the handoff. Failure of both can leave a gap.

The job manager initializes a private manifest for the server-issued logical
execution generation before dispatch. It records expected and disabled sites.
The same execution can recover its generation after a restart. A new execution
gets a fresh generation. The local handoff nonce is separate and protects readers
from files left by a previous child launch.

The server chooses the report slot from the authenticated site, retained job,
and generation. It checks the existing schema, identity, numeric and input bounds.
A private job-store component holds each accepted participant's measurements
and receipt timestamp. The manifest records which slots are committed. If a
parent stops after writing a slot but before updating the manifest, the retry
can replace the uncommitted slot. The filesystem store syncs the job directory
after each rename, first for the report and then for the manifest, before the
server acknowledges acceptance. An identical retry preserves the original
receipt time and republishes the manifest so a failed sync can be retried. A
different valid payload for that slot is a conflict. An invalid first report
leaves an explicit gap that a valid retry can repair.

The job-store owner serializes report commits, generation changes and deletion.
Deletion removes report components with the job. Reports for deleted jobs,
disabled sites or previous generations are rejected. The store must publish
components atomically and have one active writer for a job. Jobs without a
report manifest can still be queried using their archived summary. Archive reads
prefer WORKSPACE and check separately stored OUTPUTS only if the summary is absent.

| Bound | Limit |
| --- | --- |
| Participant JSON before and after canonicalization | 1 MiB |
| Composed job or study summary JSON | 64 MiB |
| Expected participants per job and selected jobs per study | 10,000 each |
| Parent outbox | 64 MiB, 1,024 reports, seven-day expiry |

The job budget reserves space for every roster entry and its summary encoding.
When a contribution would exceed that budget, it is rejected and accepted slots
remain readable. Raw measurements are self-reported. The validation protects
attribution and processing bounds.

### Completion and client cleanup lifecycle

Server Job (SJ) terminal reporting or observed exit ends client authority over
the verdict. After SJ exit, the parent freezes the verdict, archives the workspace,
publishes terminal status, and releases the scheduler slot. Telemetry receipt
does not delay those steps. The server parent also delivers its report outside
completion, using a private handoff staged separately from the workspace archive.
Docker and containerized Slurm mount a separate handoff directory for each
server launch. Kubernetes stages the handoff outside the run directory during
the existing results transfer.

Successful clients have a 60-second cleanup window to finish
local ABOUT_TO_END_RUN and END_RUN work before heartbeat orphan cancellation.
The deadline is based on the first authenticated SJ terminal report or recorded
exit. Failed and administratively aborted jobs cancel clients immediately.
Statistics from a retained job can still arrive once cleanup and terminal
publication have finished. Essential outputs remain the workflow's responsibility
before SJ completion.

Worker measurements continue to use completion and failure diagnostics. The
enclosing record supplies identity and version. Traffic sampled before transport
shutdown remains partial when the final interval was not observed.

## Authorized reads and derived totals

The Session API exposes `Session.get_job_resources(job_id, site=None)` and
`Session.get_study_resources(*, since=None, until=None)`. A job response contains
`resource_summary`, a query-only `job_name`, and, when a site is selected,
`participant_summary`. The study method returns the `study_summary` record directly for the session's
active study. These methods extend the existing
[Session](https://github.com/NVIDIA/NVFlare/blob/main/nvflare/fuel/flare_api/flare_api.py)
and [admin job
commands](https://github.com/NVIDIA/NVFlare/blob/main/nvflare/private/fed/server/job_cmds.py)
rather than introducing an HTTP service. The server authenticates the caller and
applies existing job-ID and study checks before reading reports. Job resource
reads use the `download_job` authorization category, including its submitter and
organization restrictions; explicit command policies can override that category.
Study-query admission uses `view`, then checks the job resource-read permission
for each job, excluding denied jobs without exposing their IDs or counts.

Each server admits one resource query at a time, shared by job and
study queries. A concurrent request receives `resource query busy; retry later`
immediately instead of entering a queue. The admission slot is released when the
server-side query finishes, including failure paths.

Only finalized jobs can be queried. Job queries compose the summary from the
current generation's roster and accepted slots. A site query projects its
participant response from that same summary. Study queries read one job at a
time and aggregate the accepted measurements. Reports can arrive between
queries, so subsequent results can fill gaps without changing the job verdict.

Queries read committed report components directly. A study can make multiple
small reads per job, and latency depends on the job store and participant count.
The client timeout does not cancel the server scan or free its admission slot.

Job totals are derived from accepted entries independently for each measurement.
They sum stored `resource_time` and utilization without multiplying startup
capacity by participant duration again. All resource quantities are scalar totals.
Startup capacity and participant durations
are not summed. Any expected gap makes a usable job subtotal partial; if there are
no usable contributors, the result is unavailable rather than zero. Average CPU
use is a participant's CPU seconds divided by its positive containing duration,
not a percentage of host capacity.

A study row contains `job_id`, `job_name`, `job_status`, and
`resource_data: "included"|"unavailable"|"nonterminal"`. Only included rows have
derived `totals`. Coverage records `selected_jobs`, `included_jobs`,
`unavailable_jobs`, and `nonterminal_jobs` as integers. The study
`selection` contains only `study_name` for an unbounded query. A bounded query
also includes each supplied bound (`since` or `until`) normalized to UTC and
`time_scope: "whole_jobs_by_start_time"`. The `generated_at` field is the query
time. Study totals sum only included-job totals and preserve their per-field quality.
Unavailable and nonterminal jobs remain explicit coverage gaps, so the
**included-jobs subtotal** is not a claim about all selected jobs.

Nonfinite arithmetic results are rejected rather than clamped or represented as
infinity. Resident and worker contributions use the same incremental merge: an
overflow retains any earlier usable subtotal and marks the metric incomplete.
Job and study queries instead mark an overflowing utilization total unavailable. An
overflowing capacity-time dimension is omitted, leaving the other dimensions
partial, or the measurement unavailable if none remain. The aggregate issue list
identifies the affected metric with `observation_incomplete`. Source reports and
independent measurements remain available.

The CLI uses the existing success/error envelope. Job JSON data contains
`selection: {job_id, site}`, `summary`, and an optional `participant`. Study JSON
data contains `selection` and `summary`. An unbounded query has `selection: {study}`.
A bounded query adds each supplied normalized bound (`since` or `until`) and
`time_scope: "whole_jobs_by_start_time"` to that selection. Either `--since` or
`--until` requires `--study` and cannot be combined with `--job`. The CLI rejects
`--site` without `--job`. A job query may also specify its study. The `--schema` option describes
the command interface, not the report-format schema. Authorization,
nonterminal-job, and unavailable-data errors remain distinguishable. Text output
rounds only for display and lists affected metrics as incomplete or unavailable.
JSON retains native numbers, per-metric status, and detailed scope-level issue codes.

## Failure boundary

Public reports keep schema 1.0 and native numeric values. Time bounds in a study
query's `selection` describe the query and leave the stored report schema
unchanged. The server trusts authenticated identity and validates structure,
but it cannot verify physical measurements. Loss of a job process or exhaustion
of the local retry budget can leave gaps. Scheduling, live monitoring, billing,
and checkpoint acceptance remain outside this protocol.
