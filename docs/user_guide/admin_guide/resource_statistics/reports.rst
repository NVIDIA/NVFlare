.. _resource_statistics_reports:

Reports, quality and queries
****************************

Collection and ownership
========================

Resource statistics starts after workspace preparation and before application
construction. Each execution observes startup capacity before starting CPU and
monotonic-duration counters. At completion, it freezes the counters and sends
its measurements through an independent request over the existing transport. Reporting failures do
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

Server Job (SJ) terminal reporting or observed exit ends client authority over
the verdict. The server archives the workspace before publishing terminal status
and releasing the scheduler slot. Client resource reports can arrive after this
and fill gaps in subsequent queries.

Successful clients have 60 seconds from the first SJ terminal report or observed
exit to finish local ABOUT_TO_END_RUN and END_RUN work. Failed and aborted jobs
cancel clients immediately. The parent stages the report after process exit and
can retry delivery across a restart. Before the parent stages it, a crash can
leave a gap. Essential outputs still need to be confirmed before SJ completion.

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

The server stores each participant's accepted report under the job. A job query
combines the expected roster with the available reports. Each accepted entry
includes the measurements, report time (``reported_at``) and server receipt time
(``received_at``). A site query returns the selected participant's measurements
and report time from the same entry. Deleting a job removes its reports. Older
jobs with an archived summary can still be queried.

Statistics are self-reported. Job code can alter observations in memory or on
disk. Server checks enforce attribution, bounded input and usable numeric
structure, not measurement authenticity. Local producers do not repeat those
measurement checks. File operations retain path and size protections, and local
handoffs retain stale-launch protection.

Queries use existing job access controls. A study query checks authorization for
each job before reading it. Each server admits one resource query at a time.
Concurrent requests receive ``resource query busy; retry later``. A study query
reads one job at a time. A client timeout does not cancel the server scan.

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
