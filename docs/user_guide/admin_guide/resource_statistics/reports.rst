.. _resource_statistics_reports:

Reports, quality and queries
****************************

Collection and ownership
========================

Resource statistics starts after workspace preparation and before application
construction. Each execution observes startup capacity before starting CPU and
monotonic-duration counters. At completion, it freezes the counters and sends
its measurements through the existing job outcome path. Reporting failures do
not replace the application outcome.

In task mode, the coordinator counts its own CPU and adds settled workers' CPU,
capacity-time and traffic once. Saved-result retransmission does not add compute.
Unsettled workers leave coverage gaps and omit the participant duration when a
containing observation window cannot be established. The runtime owns launch,
cancellation, results and settlement; statistics does not change those rules.

When a job process restarts, the parent reads only the terminal launch's private
handoff and checks its launch-generation token. It never substitutes a surviving
report from an earlier launch. Missing earlier observations mark the available
subtotal partial. Scheduling retries without execution do not create a gap.

SJ terminal reporting or observed exit ends client authority to change the job
verdict. After SJ exit, the server selects and freezes the verdict. For successful
jobs, a **temporary report drain** collects missing client reports until every
expected, enabled client has supplied valid statistics or the existing 60-second
cleanup deadline expires. Invalid or missing reports do not end collection early;
disabled clients do not hold it open. Failed and aborted jobs skip the drain and
cancel clients immediately.

Successful clients may finish local ABOUT_TO_END_RUN / END_RUN work, such as
saving and flushing files, during that same window. Their parents send final
statistics after the client process exits. The deadline is the first authenticated
SJ terminal-report or observed-exit timestamp recorded by the parent, plus 60
seconds. Delayed heartbeats, polling and repeated reports cannot restart it;
missing timing metadata grants no new window. Ordinary orphan cancellation
resumes after expiry.

Once reports are complete or the deadline expires at a completion poll, the server
closes the summary, records remaining gaps, and archives before publishing terminal
status and releasing the scheduler slot. Stored status remains ``RUNNING`` during
collection and archival, although the verdict is frozen. Missing clients can delay
publication by the remaining cleanup window, up to 60 seconds plus polling and
archival time. Reports after closure are rejected. Essential outputs must still be
confirmed before SJ completes.

`Follow-up #5925 <https://github.com/NVIDIA/NVFlare/issues/5925>`_ will replace this
temporary drain with independent participant-report storage that accepts reports
after job completion. The former 900-second outcome wait and separate 20-second
statistics grace remain removed. ``client_outcome_wait_timeout`` is deprecated and
ignored, with a once-per-process warning, including when supplied through ``--set``
or ``NVFLARE_CLIENT_OUTCOME_WAIT_TIMEOUT``.

An abort during finalization preserves the selected verdict. ``Session.abort_job``
retries for up to 90 seconds, then raises ``JobFinishing`` if publication is still
pending (an in-flight transport request retains its own timeout). The job-abort CLI
reports ``JOB_FINISHING`` with exit code 3. Explicit system shutdown waits through
that budget, then can interrupt pending finalization. It continues aborting other
active jobs and propagates genuine errors; the server still rejects active jobs
without an accepted abort. Interrupted finalization can leave an incomplete archive
or stored ``RUNNING`` status, recovered as ``FINISHED:ABANDONED`` on server restart.
Shutdown does not claim the selected verdict was published.


Stored reports
==============

The server stores one file, ``resource_stats/resource_summary.json``, per job.
It lists every expected participant. Each accepted entry contains the measurements,
the participant's report time (``reported_at``) and the server's receipt time
(``received_at``). Job and study queries use those entries to calculate totals.
A site query returns the selected participant's measurements and original report
time from the same entry.

Queries look in the workspace archive first. If the summary is absent and the
job stored outputs separately, they look in the outputs archive. The ZIP reader
limits the size of archive metadata and the summary it reads.

Statistics are self-reported. Job code can alter observations in memory or on
disk. Server checks enforce attribution, bounded input and usable numeric
structure, not measurement authenticity. Local producers do not repeat those
measurement checks. File operations retain path and size protections, and local
handoffs retain stale-launch protection.

Queries use existing job access controls. A study query checks authorization for
each job before reading it. Each server admits one archive-backed query at a
time. Concurrent requests receive ``resource query busy; retry later``. A study
query reads one job at a time. Filesystem storage seeks directly to the summary
after reading the ZIP index. Other stores may stage a whole archive, so query
time and temporary disk use can depend on archive size. A client timeout does
not cancel the scan.

JSON fields
===========

Public reports use schema version ``1.0`` and native JSON numbers. Counts and
bytes are integers; CPU capacity, seconds and capacity-time may be fractional.

.. list-table:: Measurements
   :header-rows: 1
   :widths: 40 60

   * - Field
     - Meaning
   * - ``resource_capacity``
     - Startup CPU ``units``, RAM ``bytes`` and selected GPU ``count``.
   * - ``resource_time``
     - Accumulated CPU ``unit_seconds``, RAM ``byte_seconds`` and GPU ``instance_seconds``.
   * - ``duration_seconds``
     - Participant containing duration; omitted when unavailable. Worker durations are internal.
   * - ``resource_utilization.cpu_consumed.cpu_seconds``
     - CPU work across disjoint observed execution scopes.
   * - ``resource_utilization.message_traffic``
     - Separate integer ``sent_bytes`` and ``received_bytes`` payload totals.
   * - ``issues``
     - One ordered, deduplicated list of affected metrics and issue codes for the scope.

A complete measurement omits ``status``. A partial measurement keeps usable
values and explicitly sets ``status: "partial"``. An unavailable measurement
contains ``status: "unavailable"`` without an invented zero. For example:

.. code-block:: json

   {
     "resource_utilization": {
       "cpu_consumed": {"status": "partial", "cpu_seconds": 12.5}
     },
     "issues": [{"metric": "cpu_consumed", "code": "attribution_incomplete"}]
   }

Partial CPU work does not make independently complete traffic incomplete.
An unavailable GPU dimension leaves known CPU/RAM capacity usable. Zero GPU
capacity, zero byte counters and zero RAM limits remain observed zeros.

Issue codes are ``observation_incomplete``, ``attribution_incomplete``,
``unsupported`` and ``malformed_source``. They describe missing observations,
incomplete ownership coverage, unavailable platform support or unusable input.
Derived totals describe their own coverage gaps without repeating every source
diagnostic. Job summaries keep source issues on participant rows; study responses
keep them on totals, without duplicate root-level issue lists.

Duplicate participant reports do not add measurements. A changed replacement is
rejected after a report is accepted. Missing, invalid and disabled participant
reports remain explicit gaps. A server crash before publication can lose the
in-memory reports; this is not a durable delivery or billing system.

Example reports
===============

These examples show a participant report and its job summary using synthetic data.

.. literalinclude:: examples/participant_summary.json
   :language: json

.. literalinclude:: examples/resource_summary.json
   :language: json
