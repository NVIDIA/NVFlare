.. _autofl_skill:

############################
NVFlare Auto-FL Agent Skill
############################

The NVFlare Auto-FL agent skill optimizes an existing NVFlare ``job.py``
through a coding agent. It is not an ``nvflare autofl`` command and does not
add an Auto-FL command family to the NVFlare CLI.

Install the NVFlare-owned skill set from the repository root for Codex and
Claude Code:

.. code-block:: shell

   npx skills add ./skills --skill '*' -a codex -a claude-code -y

The standard Agent Skills installer places the complete skill set, including
Auto-FL's deterministic helper scripts, in each selected agent's managed skill
directory. NVFlare does not provide a separate skill installation command, and
skills are not distributed through the NVFlare Python wheel.

User Experience
===============

Select the installed skill in the coding agent and provide the optimization
intent:

.. code-block:: text

   Select: NVFlare Auto-FL skill
   Prompt: Optimize ./job.py for accuracy in sim.

An explicit candidate budget is optional. Without one, the campaign continues
until the user interrupts it or a hard safety or runtime blocker prevents
further comparable execution.

Users do not invoke scripts from the installed skill directory. The activated
coding agent resolves and runs those bundled resources internally. Bundled
scripts are private implementation details, not public NVFlare commands or
Python APIs.

Deterministic Import
====================

The skill first parses ``job.py`` without importing or executing it. Its private
importer recognizes supported NVFlare Recipe and FedJob construction patterns,
aliases, ``SimEnv`` configuration, fixed training budgets, metrics, train
scripts, and common argparse tunables.

The result is a reviewable ``autofl.yaml`` containing:

- the optimization metric, direction, environment, and candidate budget;
- the metric semantics that every comparable candidate must preserve;
- the fixed comparison budget that candidates must preserve;
- ``trust_contract.allowed_edit_paths`` and allowed Python creation patterns;
- source and importer provenance;
- unresolved dynamic or unsupported fields requiring review.

Before baseline execution, the runner merges imported fixed-budget values,
user ``--base-args``, and task-local comparison-budget arguments into one
command line so each budget option is emitted exactly once. Explicit
duplicates with identical values are dropped; conflicting values are
rejected at initialization with an ``AUTOFL_BUDGET_ARGUMENT_CONFLICT``
error before any campaign file is written. Duplicates are matched by the
flag spellings the job's parser defines, including short aliases; a
spelling the parser does not define passes through unchanged so argparse
still reports it. A short-option cluster that itself sets a pinned
zero-argument flag is kept, and the runner omits its own copy so the
option still appears exactly once. Any other short-option token that may
involve a pinned flag is rejected; write the options as separate tokens.

When the user does not name a metric, a deterministic ``key_metric`` extracted
from ``job.py`` takes precedence. The default user experience does not require
editing ``autofl.yaml``.

The objective's ``metric_invariants`` cover the metric definition, evaluation
data and split, timing and checkpoint, aggregation and evaluated population,
and scale, units, and direction. A candidate is not comparable merely because
it emits the same metric name. If the metric implementation needs correction,
the agent abandons that candidate, reports prior scores as incomparable, and
preserves the scored workspace as audit evidence. After human approval, the
source is repaired in a fresh job workspace containing no prior Auto-FL
campaign metadata or generated artifacts, and a new baseline is initialized
there. Running ``initialize`` in the scored workspace resumes its old evidence
instead of creating a new baseline. The correction is never credited as an
optimization gain.

Simulation Execution Permission
===============================

Before starting or resuming simulation, confirm that the campaign runs in a
disposable container or dedicated VM without host secrets. Baseline and
candidate Python run with the runner's privileges and can read mounted files
and forwarded variables. The agent waits for explicit confirmation and asks
again if the environment changes or becomes uncertain. The runner checks
the agent's attestation. It does not provision or inspect the container or VM.

The simulator also needs to bind sockets. The agent asks once for approval
to run the installed Auto-FL runner outside its restricted command sandbox.
Approve only the resolved Python interpreter and runner, the ``initialize``
and ``evaluate`` actions, and the selected absolute ``job.py``. Do not approve
generic Python or shell execution, full access, another job, or POC/production
commands. The skill does not create or modify agent permission configuration.

Command approval alone cannot authorize simulation without isolation
confirmation. POC and production retain their own authentication and site policy.

Candidate Lifecycle
===================

The coding agent forms a hypothesis and asks the private skill runner to create
an isolated candidate source tree. The agent may edit allowed existing files or
add Python modules, including new client algorithms and server aggregators.
Before evaluation, the agent reviews the candidate intent and diff against the
objective's metric invariants.

For every candidate, NVFlare-owned helper code:

- recomputes changed files rather than trusting agent-written manifest paths;
- rejects edits outside the trust contract and fixed-budget drift;
- runs simulation through the configured ``SimEnv`` or prepares standard POC
  or production submission;
- records the score, metric provenance, source patch, command, artifacts, and
  failure evidence;
- retains an improved candidate or restores the previous best source.

POC and production candidates use the normal ``nvflare job submit``, ``job
wait``, and ``job download`` lifecycle with configured startup-kit policy. The
skill does not bypass authentication or site policy.

Campaign Artifacts
==================

The job directory contains the human-reviewable and reproducibility artifacts:

- ``autofl.yaml``: imported campaign and trust contract;
- ``results.tsv``: atomic candidate ledger with metric provenance;
- ``progress.png``: campaign trajectory;
- ``autofl_report.md``: current campaign summary;
- ``.nvflare/autofl/campaign_state.json``: next action and stop status;
- ``.nvflare/autofl/candidates/<id>/candidate_manifest.json``: candidate
  hypothesis, source hashes, changed files, result, and artifacts.

A manual stop takes precedence over pending execution. If a candidate is
pending, the agent abandons it safely before generating the final report.
NVFlare serializes lifecycle actions for each job workspace. If another action
is already active, the helper exits with code 2 and the agent retries after the
active action finishes; separate job workspaces remain independent.

Supported First Version
=======================

The first version supports statically recognizable NVFlare Recipe constructors
and NVFlare-distributed classes ending in ``Job``. Generic, local, and
non-NVFlare job or recipe classes remain unresolved. Ambiguous scripts and
dynamic safety-critical comparison fields block baseline execution rather than
being guessed.

Final Report After Stop
=======================

After a campaign stops cleanly, reaches its explicit cap, or ends at a hard
blocker, select the companion report skill:

.. code-block:: text

   Select: NVFlare Auto-FL Report skill
   Prompt: Generate the final report for the stopped campaign in ./job.

The report skill verifies that authoritative campaign state allows a final
response and that no ledger row or candidate manifest remains pending. For an
abrupt interruption, the human must first confirm that no campaign process is
running; this confirmation bypasses stale stop state only and never unfinished
candidate evidence. An available candidate manifest is complete only with
``keep``, ``discard``, ``crash``, or ``abandoned`` status; missing, unknown, or
unreadable status blocks reporting.

Report generation holds the same campaign lifecycle lock as the active Auto-FL
runner. It refuses concurrent lifecycle activity and rejects custom plot,
Markdown, or JSON output paths that alias campaign evidence, ``job.py``,
trust-contract source paths, or one another. Outputs within the campaign
directory must not match the trust contract's allowed source-creation patterns.
The persisted POSIX lock file does not by itself mean a campaign is active, so
a read-only campaign archive can be reported when that lock file already exists
and the three output paths are explicitly writable.

The skill refreshes ``progress.png`` when plotting is available and generates:

- ``autofl_final_report.md`` with a selected-candidate rationale, concise
  summaries of what helped and what did not help, the major trajectory,
  retained-best provenance, lineage, literature outcomes, grouped failures,
  commands, and comparability warnings;
- ``autofl_report_summary.json`` with the same evidence under the skill-local
  ``nvflare.autofl.report.v1`` schema.

Literature outcomes use the ``literature_event_id`` written by the campaign
runner rather than inferring relationships from ledger position. Baselines are
identified strictly by ``status=baseline``; ``best`` includes only a scored
baseline or ``keep`` row, while a better unretained ``discard`` is reported as
``best_observed``. If a valid plot cannot be produced, the Markdown and JSON
reports are still generated with an explicit plot-availability warning.
An exploration batch stopped before its required candidate count is reported
as incomplete, and the Markdown report references ``progress.png`` relatively
so the two artifacts can be moved together.

The concise synthesis follows the same evidence rules. "What helped" contains
only strict improvements that were retained. "What did not help" presents
representative scored discards by their recorded algorithm family and
literature event, plus grouped crashes. Missing family metadata stays
``unclassified``; the report does not guess mechanisms from candidate names.
The trajectory keeps the first and final running best and the largest measured
objective improvements rather than evenly sampling the campaign.

The product campaign and report contracts preserve the ``min`` or ``max``
direction imported from the job's NVFlare metric contract. Raw loss metrics
should declare ``key_metric_mode="min"``; explicitly negated metrics remain
valid ``max`` objectives. Ledger values stay raw, while improvement is positive
when the declared objective improves. A job that supplies a custom
``model_selector`` is not admitted automatically because that selector
supersedes ``key_metric_mode`` and arbitrary component behavior cannot be
imported deterministically. The report also surfaces
abandoned-candidate state and warns if the state's ledger pointer,
candidate-attempt, baseline, or improvement accounting disagrees with the
ledger.

As with active Auto-FL, users invoke the skill through their coding agent and
do not run scripts from the installed skill directory themselves.
