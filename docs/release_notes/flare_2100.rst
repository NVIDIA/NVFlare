:orphan:

***************************
What's New in FLARE v2.10.0
***************************

Highlights
==========

- `Task-scoped execution`_ — Slurm and Kubernetes can release GPUs between
  tasks while the site stays connected.
- `Lightning step-level sync <PyTorch Lightning Training with Step-Level Sync_>`_
  — a new training mode keeps the optimizer and data loader running
  across federated rounds in one ``fit()`` call.
- `Client staging for system upgrades <Staging Clients Before a System Upgrade_>`_
  — sites can start 2.10 clients while 2.9 jobs continue. Staged clients
  join automatically after the server cutover.
- `Disk-backed aggregation`_ — PyTorch FedAvg and FedProx can aggregate
  large models one tensor at a time to reduce server memory use.
- `Automatic client job recovery`_ — FLARE can restart an eligible job
  after a Slurm wall-time limit. The application restores its checkpoint.
- `Job and study resource reports <Cost Estimation_>`_ — use
  ``nvflare resources`` to compare CPU, memory, and GPU capacity over time
  and estimate costs.
- `Final global evaluation <PyTorch Recipes_>`_ — evaluate the server model
  on participating sites after PyTorch SCAFFOLD, Cyclic, or disk-backed
  FedAvg and FedProx training.
- `FedCE contribution estimates <PyTorch Recipes_>`_ — measure each site's
  contribution while keeping FedAvg's step-based weighting.
- :ref:`Asynchronous FedBuff training <fedbuff_recipe>` — buffer updates
  as they arrive with the Collab API and replay their order in simulations.
- `Per-job certificates and single sign-on <Security and Identity_>`_ —
  secure jobs use short-lived credentials. Administrators can opt in to
  OpenID Connect sign-in and certificate-based study memberships.
- `Deployment options <Networking and Deployment_>`_ — sites can use
  outbound HTTP proxies and reserve GPUs for Docker jobs.
- `NVFLARE Agent Skills <Developer Experience_>`_ — the NVIDIA Verified
  plugin bundles nine skills. Five self-paced exercises cover training
  conversion and federated statistics.

See the :ref:`migration_guide` before upgrading from 2.9. The
:ref:`open milestone proposals <flare_2100_proposals>` are listed separately.

Resource Efficiency
===================

Task-Scoped Execution
---------------------

By default, each Client Job holds its resources for the entire job, including
time spent waiting for other sites and server aggregation. With
``execution_lifetime="task"``, a lightweight Client Job stays connected while
the Client Parent launches a fresh worker for each task attempt. Once the
scheduler confirms worker shutdown, it can assign the GPUs to other workloads.
The coordinator can upload the result after the worker exits.

- **Slurm.** Each task attempt gets its own allocation and wall-time limit.
  The coordinator can run under Slurm, as a local process, or in Docker with
  the corresponding site profile. The Slurm profile requires shared paths,
  enforced cgroups, and allocation accounting. Jobs sharing a workspace
  and user identity must run trusted code.
- **Kubernetes.** A Kubernetes Client Job coordinates a separate worker Pod
  for each attempt. Sites can configure study-specific images, dataset mounts,
  and Secret references in ``local/study_runtime.yaml``.
- **Worker resources.** Size workers with ``resource_spec`` or
  ``launcher_spec``. Use ``cj_resource_spec`` for a separate coordinator
  budget on launchers that enforce it. A Process coordinator rejects a
  nonzero budget.
- **Client API.** Run the script in process or start an external trainer for
  each task. External trainers support single-node PyTorch DDP with
  ``torchrun``. Rank 0 receives the assignment and sends the result.
- **State between tasks.** Each worker repeats startup and data loading.
  Use ``flare.system_info()["task_checkpoint"]`` to save and restore local
  state. For example, FedCE needs the previous local model and the history
  of minus-model validation scores.

Local simulation, SCAFFOLD, and cross-site evaluation that collects local
models require job lifetime. See :ref:`recipe_execution_lifetime` for the
recipe options and :ref:`task_scoped_execution` for launcher requirements,
checkpoint handling, and a deployment walkthrough.

Cost Estimation
===============

FLARE automatically records resource statistics for the server, each client
site, and their workers. Reports include three kinds of measurements.

- **Capacity.** The CPUs, RAM, and CUDA devices visible to the job at startup,
  respecting affinity and cgroup limits.
- **Resource time.** Capacity multiplied by each execution's own duration, such
  as CPU core-hours and GPU device-hours. For example, two visible GPUs
  over 30 minutes contribute one GPU-hour.
- **Utilization.** Reports include CPU time consumed and message payload
  bytes sent and received. Totals account for each task worker separately
  from its coordinator.

After finalization, use ``nvflare resources --job JOB_ID`` and optionally
``--site SITE_NAME``. Use ``nvflare resources --study STUDY_NAME`` to compare
accessible retained jobs. The study filters ``--since`` and ``--until`` select
jobs by start time and include their full recorded usage.

The corresponding Python methods are ``Session.get_job_resources()`` and
``Session.get_study_resources()``. Missing measurements appear as gaps and
do not change the job outcome. Capacity over time can help estimate cost but
does not measure GPU busy time. See :ref:`resource_statistics`.

Memory and Large Models
=======================

Disk-Backed Aggregation
-----------------------

The PyTorch ``FedAvgRecipe`` and ``FedProxRecipe`` accept
``enable_disk_aggregation=True``. Incoming updates remain disk references,
and aggregation reduces one tensor key at a time, so the server does not hold
the global model and all client updates in memory. The global model is
persisted as safetensors.

.. code-block:: python

   from nvflare.app_opt.pt.recipes import FedAvgRecipe

   recipe = FedAvgRecipe(
       min_clients=2,
       num_rounds=3,
       train_script="client.py",
       enable_disk_aggregation=True,
       initial_ckpt="/models/initial.safetensors",
   )

- The default keeps aggregation and persistence in memory.
- Supply an initial safetensors checkpoint. A Hugging Face safetensors
  directory or index requires an absolute server path.
- Provide enough writable temporary and workspace storage for incoming
  updates and checkpoint slots. Memory use still depends on tensor and
  batch size, concurrent transfers, and filesystem cache.
- Disk aggregation rejects a custom ``model``, ``aggregator``,
  ``model_persistor``, ``model_locator``, or checkpoint filename. It saves
  weights in sequential slots. Historical snapshots, full training-state
  resume, native DCP, and power-loss recovery are unsupported.
- Disk aggregation enables incoming-tensor offload and PyTorch exchange.
  Setting ``enable_tensor_disk_offload=False`` or choosing another
  ``server_expected_format`` raises an error.
- Incoming-tensor offload (``enable_tensor_disk_offload=True``, introduced in
  2.8) continues to be available when the global model stays in memory. It
  requires ``server_expected_format=ExchangeFormat.PYTORCH``.
- A deliberate download cancellation during workflow finalization is now
  distinguished from a genuine transfer failure, so a late cancelled download
  no longer terminates the server job.
- Disk-backed model distribution reuses one ``pread`` reader per backing file
  for the length of a download instead of reopening the file and parsing its
  header for every tensor. This requires ``safetensors>=0.8.0``.
- Offload files are no longer left in the temporary directory when a server job
  exits abnormally, such as after an interrupted upload.

Disk-Backed Task-Worker Payloads
--------------------------------

PyTorch task workers and the Client Job share a workspace at the same path.
Workers receive memory-mapped tensors by default, and the Client Job
materializes results for upload. Two independent client options reduce memory
use for large models.

- ``enable_task_input_disk_offload=True`` lets an in-process Client API script
  read individual tensors with ``reference.materialize()`` and return unchanged
  parameters by reference. It requires native PyTorch exchange on both ends
  and full-weight results. See :ref:`task_worker_input_offload`.
- ``enable_task_result_disk_offload=True`` lets the coordinator upload results
  from disk after the worker exits. Result filters still receive tensors.
  Callbacks that need tensor values must declare
  ``requires_materialized_task_result(task_name)``. See :ref:`task_result_callbacks`.

CPU Quantization
----------------

``ModelQuantizer`` and ``ModelDequantizer`` support block-wise INT4
quantization on the CPU using NumPy.

Reliability
===========

- **Confirmed shutdown before release.** A failed launch or an abort no longer
  releases job credentials and resource reservations while the job or its
  child processes may still be running. Parents retain the launch handle and
  keep reconciling until the backend confirms shutdown, on Process, Docker, and
  Kubernetes. Kubernetes job Pods use a settlement finalizer, so the server
  Helm Role needs Pod ``patch`` permission (see the migration guide).

Automatic Client Job Recovery
-----------------------------

After a confirmed infrastructure failure such as a Slurm wall-time limit,
the Client Parent can relaunch an eligible Client Job with the same logical
job, launcher configuration, credentials, and persistent workspace. The
application restores its own checkpoint. The Client Parent and server must
stay running.

- Recovery applies to leaf Client Jobs on Process, Docker, Slurm, and
  Kubernetes. Intermediate Client Jobs in hierarchical federations keep the
  previous fail-on-crash behavior.
- On Kubernetes, recovery needs the persistent jobs volume. Resident Client
  Jobs use an ``emptyDir`` workspace unless ``persist_resident_workspaces`` is
  enabled.
- Task worker recovery depends on the launcher. On Kubernetes, a
  confirmed worker crash or scheduler timeout exits the Client Job through the
  same recovery path. On Slurm, a worker allocation that ends in timeout,
  preemption, out-of-memory, node failure, boot failure, or a signal kill is
  treated as retryable, and the replacement continues the same assignment. A
  plain nonzero exit, an operator ``scancel``, and application errors keep
  their existing outcomes, and a valid result always takes precedence. Recovery
  proceeds only after the Client Parent has confirmed that the old Client Job
  and every worker allocation have stopped.
- Automatic Client Job recovery is unavailable for Process or Docker
  coordinators with Slurm workers, and for a Process job running an
  ``external_process`` trainer.
- ``max_cj_restart_failures`` (default three consecutive failed replacement
  initializations; a successful one resets the count) bounds retries.

Developer Experience
====================

- **Quick Start and documentation.** A rewritten README and Quick Start, a
  reorganized tutorial navigation, and self-paced Chapters 1 and 2 rewritten
  around the Recipe API.
- **Agent Skills.** The NVIDIA Verified ``nvidia-nvflare`` plugin bundles nine
  skills for Claude Code, Codex, and Cursor. The
  :github_nvflare_link:`five standalone exercises <examples/hello-world/agent-skills>`
  cover PyTorch, Lightning, and Hugging Face conversion and federated
  statistics for tables and images. Each exercise includes a ``prompt.md``
  and a standalone project. See :ref:`agent_skills_quickstart`.
- **Example catalog.** ``nvflare examples list`` and ``nvflare examples get
  <name>`` retrieve a curated example matching the installed NVFlare version,
  without cloning the repository. Examples that reuse another example, such
  as ``hello-pt-environments``, download their dependency with them, and the
  GitHub API can be accessed with a token.
- **Progress log mode.** An opt-in ``progress`` log configuration
  (``python job.py --log_config progress``) shows what a data scientist follows
  during a run: the current round, client, aggregated and evaluation metrics,
  and labeled warnings and errors. Progress reporting covers the round-based
  recipes and extends across workflows. ``concise`` stays the default, and
  ``msg_only``, ``full``, and ``verbose`` are unchanged.
- **Run summary.** ``Run.get_result()`` reports a successful run's rounds,
  cross-site evaluation, elapsed time, and artifact locations. For a failed or
  aborted run it reports the most relevant client or server error, the
  application source location, logs, and the retained result workspace.
- **Recipes, Simulator, and POC.** Clearer Recipe script arguments and
  simulation status, a warning when export flags are not declared by the
  script, per-deployment POC workspace isolation, bounded POC readiness
  checks, and an optional sampling seed for client selection. Invalid logging
  options are reported before the simulator workspace is created, and a
  simulator run is reported as failed when a client stops on a fatal system
  error before sending a result.
- **Download only a job's outputs.** ``nvflare job download --outputs-only``,
  ``run.get_result(outputs_only=True)``, and
  ``Session.download_job_result(outputs_only=True)`` return only the files the
  job produced, such as the global model and metrics, and leave out the
  deployed app, custom code, and logs. The server stores the outputs apart from
  the rest of the workspace when the job ends. A failed job, or a job that
  finished before this change, returns the whole job as before.
- **TensorBoard.** ``TBWriter.add_scalar()`` and ``add_scalars()`` accept
  PyTorch-style keyword arguments, including ``walltime``.
- **Model filters.** ``ModelFilter`` is an opt-in
  ``DXOFilter`` whose ``process_model(model, fl_ctx)`` callback works on an
  ``FLModel``, so applications that use ``FLModel`` need not rebuild model
  fields from DXO payloads. Job filters and executors accept a single task
  name or a list of names.
- **Data partitioning.** ``nvflare.utils.data`` adds three deterministic
  NumPy splitters for simulating sites. Use ``dirichlet_label_partition``,
  ``iid_partition``, and ``quantity_skew_partition``. Each takes a seed, and the
  returned ``PartitionResult`` can be saved to and loaded from JSON.

Training and Evaluation
=======================

PyTorch Lightning Training with Step-Level Sync
-----------------------------------------------

FLARE 2.10 adds a federated training mode for PyTorch Lightning. A single
``trainer.fit()`` spans multiple rounds. Each site exchanges models every
N optimizer steps, loads the next global model in place, and resumes at
the next batch. The optimizer, learning-rate scheduler, and mixed-precision
scaler retain their state across rounds.

Use ``flare.patch(trainer, sync_every_n_steps=N)`` when you want to
synchronize several times per epoch. The default remains one ``fit()`` per
round. With ``max_steps=N`` and a data loader that restarts in a fixed
order, that default can repeat the same batches every round.

In a `two-site FedAvg simulation
<https://github.com/rfilgueiras/nvflare-step-sync-bench/tree/b775f3ae8e7a98f7f4ba11ba22ce55bc4f5d52ef/reference-results/gcp>`_,
the sites fine-tuned ESM2 for 16 rounds of 50 optimizer steps each. With
a single shuffle, restarting ``fit()`` each round limited each site to 800
distinct samples. Step sync covered all 6,702 samples at one site and
all 4,479 at the other. With per-epoch shuffling and optimizer state
restored between rounds, both modes achieved similar accuracy.

In step mode, the server's ``num_rounds`` controls how long sites train.
Keeping the trainer running avoids repeated setup. Lightning can
validate local weights while the server aggregates. Use
``on_fl_model_loaded`` to score the incoming global model and
``on_fl_before_send`` to return its metrics. See
:ref:`Lightning step-level sync <user_guide/data_scientist_guide/client_api_usage:lightning step-level sync>`
for callback examples and external trainer shutdown settings.

PyTorch Recipes
---------------

- **Final global evaluation.** The ``add_final_global_evaluation`` helper
  from ``nvflare.recipe`` now supports PyTorch SCAFFOLD, Cyclic, and
  disk-backed FedAvg and FedProx. Each selected client must handle
  evaluation-only tasks. Cyclic evaluates the last site's updated weights
  without forwarding that site's training metrics or step count.
- **FedCE.** ``FedCERecipe(estimate_only=True)`` estimates each client's
  contribution while FedAvg weights updates by local step count. Participating
  clients receive both the estimates and the normalized aggregation weights,
  which reveal relative step counts.

Security and Identity
=====================

Secure deployments require a job-signing CA. Single sign-on and
certificate-derived study memberships are optional. Static admin kits
and registry-based study membership remain supported.

Single Sign-On for Administrators (Optional)
--------------------------------------------

Administrators can sign in through their organization's OpenID Connect (OIDC)
identity provider. An admin startup kit can be provisioned without a bundled
key by setting ``admin_cert_provider``. At login, the built-in ``step_ca``
provider uses the ``step`` CLI, where step-ca performs the OIDC login and maps
the identity provider's claims to a certificate identity, organization, and
FLARE role, and issues an admin certificate chain rooted in the FLARE project
CA.

- FLARE validates the chain, validity period, key match, identity,
  organization, and role before use, then relies on the existing admin mTLS
  login, authorization, and job-signing paths. No OIDC tokens are introduced
  into the server or clients.
- Valid certificates are cached per OS user until they enter the renewal
  window, so the browser flow does not run for every CLI command.
- Static admin startup kits are unchanged and can coexist with provider-backed
  kits in the same ``project.yml``. A provider-backed kit cannot also use an
  externally supplied admin certificate.
- Requires the ``step`` CLI on the admin machine and a ``provisioner`` setting
  in the provider configuration.
- A downloadable step-ca template maps issuer-validated OIDC claims to
  certificate identity, role, and study memberships, and a certificate
  deployment guide is published.
- Admin login child processes are cleaned up after a timeout.

Per-Job Credentials and Studies
-------------------------------

- **Per-job certificates (required in secure mode).** In secure mode, each
  job process (server job and client job) uses its own short-lived credential
  issued by a job-signing CA. ``CertBuilder`` generates this CA in the
  server kit by default. Deployments can supply their own CA with
  ``external_job_ca``.
  A server without a job CA cannot deploy secure jobs. See
  :ref:`per_job_certificates` for the server kit upgrade and the isolation
  limits of each launcher.
- **Certificate-derived study memberships (optional).** Administrators can
  access named studies through registry membership or, in addition, through
  membership carried in a validated certificate (one membership per URI SAN,
  up to 64 studies). Existing registry-based access is unchanged, and the
  registry stays authoritative for study existence and site enrollment.
- **Study environment settings.** Process jobs apply the selected study's
  ``env`` and ``secret_env`` from ``local/study_runtime.yaml``.
- **Client study allow-list.** A client's ``local/study_runtime.yaml`` is also
  the list of studies that site runs. When the file lists at least one study,
  the client rejects a job for any unlisted study, including ``default``, at
  its resource check, and an ``@ALL`` job still runs on the other sites. With
  no file or an empty ``studies`` map, the site accepts every study, so default
  deployments are unchanged. A study entry may be empty (``default: {}``).
- **Audit records.** FLARE writes JSON Lines with UTC timestamps to
  ``audit.jsonl`` by default. Events cover administration, task execution,
  model initialization and saving, model retrieval, and evaluation results.
  Existing audit files are left in their original format.

Provisioning and Certificates
-----------------------------

- Distributed provisioning creates the job CA key on the server with
  ``nvflare cert request``. The CA operator signs the request with
  ``nvflare cert approve``.
- Deployments can supply endpoint certificates, file-based admin credentials,
  and the server job CA externally. See :ref:`public_root_only_provisioning`.
- A Kubernetes client can mount its certificate and private key from a TLS
  Secret using ``parent.tls_secret``. The
  :github_nvflare_link:`site enrollment example <examples/advanced/k8s-site-enrollment>`
  uses cert-manager to issue the site's certificate.

Hardening
---------

- Site authorization errors deny the command. The ``super`` role is subject
  to the configured authorization policy. Removing an organization's last
  site from a study revokes access derived from that organization.
- Admin sessions are bound to authenticated transport registrations.
  Streamed downloads check receiver authorization, and admin client
  downloads stay inside the configured directory.
- Dashboard startup kits use AES-256 ZIP encryption. Open them with an
  AES-capable extractor such as 7-Zip and the PIN from the download dialog.
- Dashboard role self-assignment and client property injection are blocked.
  Org Admin signup is restored with explicit approval: participants request a
  role and organization, the project administrator approves them, and
  self-service role and organization changes are locked once set or approved.
- The Dashboard validates organization, client, server, and user names against
  the provisioning naming rules before saving, and returns a field-level
  error instead of failing later when a startup kit is generated. The legacy
  ``cc_mode`` project field is no longer exposed or writable.
- Server-parent commands are authorized by job and caller role, so a client job
  can no longer address another job's ID to obtain its participant objects or
  change its status.
- Job credentials are rejected as package signers, and a certificate from the
  job CA cannot impersonate a site to replace its connection: the job CA is
  restricted to valid job and workspace-transfer scopes before endpoint
  replacement.
- Workflow model and checkpoint paths are confined to the job's output
  directories: ``FedAvg`` model files, cross-site model and validation-result
  output, ``PTFileModelPersistor`` checkpoint paths, and metadata sidecars.
- The Hugging Face checkpoint reader requires ``torch.load`` support for
  ``weights_only=True`` when reading PyTorch checkpoints.
- ZIP extraction refuses a destination that is a hard link, so it cannot
  overwrite another linked file.
- ``certifi>=2026.10.19`` and ``uv>=0.13.6,<0.14.0`` are required.
- PSI no longer logs site sizes or identities, and no longer echoes duplicate
  item values in validation errors.
- ``netrc`` can no longer override example API tokens.

Networking and Deployment
=========================

- **TLS verification.** Outbound F3 connections trust the configured CA
  bundle. Set ``tls_verify_hostname`` to ``true`` in ``local/comm_config.json``
  to verify the listener name across all drivers. See :ref:`communication_security`.
- **Outbound proxies.** The HTTPS (WebSocket) transport honors standard proxy
  environment variables; ``wss_proxy``, ``no_proxy``, and Basic proxy
  credentials are documented.
- **Docker GPU reservation.** Docker jobs reuse the client's GPU resource
  manager, so concurrent jobs no longer receive the same GPUs. Passthrough
  clients keep their previous behavior.
- Lightweight per-peer payload byte counters in CellNet.
- **Flower integration.** The integration uses the Flower HTTP Fleet API and
  requires ``flwr>=1.43``, because Flower 1.40 removed the gRPC adapter
  protocol buffers the previous integration used. The permission check for
  a predeployed Flower app uses the same server configuration as the runtime.
- **Confidential computing.** CVM Builder replaces the ``cc_provision``
  example. Standalone GPU deployments can use Trustee NvRemote for
  attestation. Confidential computing also blocks jobs that supply custom
  executable code through Docker, Kubernetes, or Slurm launcher settings.
- **Optional Dashboard dependencies.** Flask and the other Dashboard web
  dependencies are no longer installed with the base package. Install
  ``nvflare[dashboard]`` for the Dashboard and ``nvflare[edge-http]`` for HTTP
  routing-proxy hosts; a clear message appears when they are missing.

Bug Fixes
=========

Federated Statistics
--------------------

- Hierarchical variance and standard deviation below the top level are now
  computed correctly from the site standard deviations.
- Sites withheld by a privacy filter are handled in hierarchical statistics
  and excluded from the global count.
- ``StatisticsPrivacyFilter`` blocks results when a configured cleanser is
  unavailable or the list is empty. Chained filters preserve result metadata
  and earlier feature exclusions.
- Hierarchical minima and maxima retain zero values. Histograms count
  infinite samples once in the corresponding edge bucket.
- Feature data types reported by earlier clients are preserved.
- Quantiles are preserved when a client sends an empty digest.
- Python scalars in dataframe statistics are handled.

Aggregation and Workflows
-------------------------

- PyTorch FedOpt final-global evaluation uses the correct framework, persistor,
  and locator metadata, and full cross-site evaluation reuses the registered
  locator.
- FedAvg and the classic ScatterAndGather weighted aggregator skip updates
  that report zero local steps. A round in which every valid reply reports
  zero steps keeps the global model unchanged.
- Disk-backed FedAvg checks tensor shape and dtype across updates before
  accumulation. Failed FedAvg callbacks no longer publish partial aggregates.
- An expired ``LazyAggregator.accept_timeout`` now raises ``TimeoutError``
  before the round is aggregated or saved. Discard the failed instance.
- Aggregation rejects incompatible parameter shapes before weighted
  aggregation and preflights full-model weight diffs before mutation; built-in
  FedAvg continues with the shape-compatible client contributions (see the
  :ref:`migration_guide`).
- Fixed FedBuff reselection stalls and lost buffered updates, late
  ``ModelController`` results, cross-site evaluation exceeding
  ``max_parallel_actions`` per site, wildcard task-filter matching, and a
  workflow property conflict when assigning server tasks.
- Lightning uses ``trainer.global_step`` to keep ``max_steps`` rounds the
  same length. A fit-per-round client reports zero steps if the optimizer
  never ran. Evaluation tasks preserve the training budget.
- Client API parameter differences skip unchanged Boolean buffers.
- Replayed numeric edge contributions no longer change the model.
- ``TaskController`` sends the output of an outgoing task-data filter instead
  of the original payload.
- A job whose resource reservation succeeds but whose admission then fails
  unexpectedly cancels the reservation, keeps retry backoff and the
  maximum-attempt limit effective, and lets the scheduler continue with later
  candidates.
- Late heartbeats and client failures no longer change a completed server
  job's outcome. A server job that fails during initialization reports
  ``FINISHED:EXECUTION_EXCEPTION``.
- An exception escaping the client runner no longer leaves the job running
  indefinitely.
- Client API rank resolution is shared by Hugging Face, Lightning, and plain
  PyTorch distributed clients, invalid ranks are rejected, and Hugging Face
  rejects a conflicting single-process rank marker on a nonzero rank.
- Swarm no longer aggregates before its last contribution is accepted, which
  could finish a job with an incorrect model. A late result after the round
  closes is acknowledged and never forwarded to the aggregator.
- Hierarchical edge updates honor the configured update interval instead of
  polling every 0.1 seconds, which inflated update traffic.
- A result-submission timeout that starts a second download while the server is
  still receiving the first no longer causes a premature end-of-file that fails
  the server job.

Networking and Infrastructure
-----------------------------

- Relay authentication refreshes after a server key replacement, and endpoint
  notifications refresh after connection handshakes.
- The HTTP (WebSocket) client accepts messages up to the same size as the
  server. Previously a bundled checkpoint larger than 4 MiB could disconnect
  the client and time out job deployment.
- Reliable F3 receive cleanup uses one shared deadline scheduler instead of one
  timer thread per retained task, so thread usage no longer grows with stream
  throughput.
- Certificate issuers keep the full CA subject, so a CA with an organization or
  other non-CN attribute no longer produces kits that fail chain validation.
  The ``nvflare cert`` command reference describes recovery for affected
  certificates.
- A Confidential Computing client's registration context is set before the
  registration handler runs, so the server accepts a registering client that
  passed attestation.
- Recipe admin sessions are closed after status, abort, monitoring, and result
  operations, including on exceptions.
- Slurm multi-node GPU step allocation.
- Transport startup and shutdown lifecycle handling, and async TCP and gRPC
  scheme handling in client startup URLs (``use_aio: true`` provisioning).
- Site communication settings reload after workspace bootstrap.
- A reconnect preserves endpoint readiness. A gRPC probe tries the next
  address if socket creation fails. F3 releases send tasks when their
  stream futures finish.

Recipes, Simulator, and POC
---------------------------

- The simulator checks ``min_clients`` against the actual client count,
  preserves the client configuration across runs, and stops when terminal
  client failures prevent progress.
- Simulator launch works when the interpreter or workspace path contains a
  space.
- POC readiness checks no longer fail prematurely or wait without a bound.
- ``nvflare poc prepare`` validates client names, including repeated names and
  names already used by another participant, before it removes the existing
  workspace, and reports an invalid-argument error.
- Configuration format detection for multi-dot file names, and saving a
  configuration with a YAML extension.

Logging and Job Isolation
-------------------------

- Job-scoped live logs survive graceful shutdown. A replacement Client Job
  can resume streaming logs.
- W&B receivers and XGBoost client runners start correctly with the
  ``spawn`` and ``forkserver`` multiprocessing methods.
- Setting a single client's log level with ``Session.configure_site_log`` or
  ``nvflare system log-config --site`` works.
- Concurrent jobs no longer share server-parent context IDs and metric timers.

Examples and Research
=====================

Examples
--------

- **Federated BioNeMo Evo2 fine-tuning.** Federated LoRA fine-tuning of Evo2
  1B on three-class splice-site classification with sample-weighted FedAvg and
  external BioNeMo trainer processes scheduled on one GPU.
- **Gen3 data access.** A federated regression example in which each client
  downloads its CSV files from Gen3 using credentials from site-owned study
  runtime settings.
- **NeMo PEFT.** An opt-in ``--model_profile=lightning35`` path adds Nemotron
  3.5 Lightning federated LoRA training, prediction, and evaluation, and the
  Nemotron 3 Nano defaults are unchanged.
- **Hello PyTorch.** The quickstart runs on CPU with synthetic data.
  The advanced variant keeps the Python environment across the job.
- **Collab API (technical preview).** The
  :github_nvflare_link:`FedBuff examples <examples/advanced/collab/fedbuff>`
  use ``FedBuffRecipe`` for buffered asynchronous training.
  ``FedBuffSimEnv`` can replay a fixed update order or a timed simulation
  plan. The synchronous FedDF example distills client predictions on
  unlabeled proxy images.
- **OMOP Common Data Model.** The
  :github_nvflare_link:`OMOP tutorial <examples/advanced/omop>` runs the
  same cohort query at each site and compares a federated bleeding-risk
  model with a pooled fit.
- **MedGemma.** The example exchanges only LoRA adapters by default and
  reports per-class metrics and macro F1.
- **K-Means and SVM.** Documentation states what each site shares with the
  server, and K-Means no longer produces NaN centers when a cluster receives
  no assignments.
- **External code.** The examples README links public NVFlare implementations
  from partners and the community.

Algorithms
----------

The PyTorch helpers in ``nvflare.app_opt.pt.distillation`` support
knowledge distillation with supplied data and optional data-free synthesis.
They can also run outside a federation.

Research
--------

- **FedSCS.** Robust aggregation that weights client updates by peer-update
  similarity and temporal stability.
- **FedRevive.** One Collab API workflow for FedAvg, FedBuff, and FedRevive with
  server-side data-free knowledge distillation.
- **FedCoRe.** A Qwen3-VL starter for federated cross-modal completion of
  missing images, using synthetic data.
- **BreastG-FCL.** Graph-conditioned federated continual learning for breast
  cancer radiogenomics on TCGA-BRCA, built on the Collab API.
- **MemCo.** Two Collab clients share selected planning experience and
  retrieve it before choosing actions on held-out tasks.
- **FedMoSA.** The research catalog links to an externally maintained
  example of federated medical image segmentation across CT and MR sites.
- **Client drift monitoring.** The externally maintained telltale example is
  listed in the research README.
- **decent-vla.** Federated fine-tuning of vision-language-action robot
  policies (SmolVLA, pi0.5, and GR00T N1.7) on LIBERO.
- **TRAP.** An experimental workflow with reference-based token penalties and
  local model-leakage audits for federated fine-tuning, built on
  ``ModelFilter``.
- **FDS.** The externally maintained project is listed in the research README.

Upgrade and Compatibility
=========================

Staging Clients Before a System Upgrade
---------------------------------------

FLARE 2.10 takes a first step toward staged system upgrades. Each site can
prepare its 2.10 client on its own schedule while its 2.9 client continues
to run jobs. The new client uses the same endpoint and a copy of the
existing kit in a separate workspace. It checks for a compatible server
or relay without registering or displacing the active client. Once the
upgrade is complete, staged clients join automatically, so site operators
can do their setup ahead of the maintenance window.

.. important::

   Plan for a server outage. FLARE 2.9 and 2.10 peers cannot participate
   in the same federation. Finish or abort running jobs before switching
   servers, then start upgraded relays once the 2.10 server is ready.
   See the :ref:`migration_guide` for the upgrade procedure.

Other Compatibility Changes
---------------------------

- FLARE supports Python 3.11 through 3.15. Rebuild environments and
  containers that use Python 3.10.
- Secure servers require a job-signing CA. Re-provision the server kit or
  install an approved external job CA before deploying jobs.
- Job export references installed component classes by import path. Install
  the packages at participating sites and review each site's class allow-list.
  See :ref:`installed_package_export_migration`.
- Receiving sites control external MLflow tracking endpoints by study and
  approve custom Weights & Biases backends. Review existing tracking jobs
  before upgrading.
- The custom XGBoost federated histogram and encryption integrations are
  deprecated. Bagging and cyclic training with standard XGBoost remain
  supported.
- ``nvflare job clone``, the Admin CLI ``clone_job``, and
  ``Session.clone_job()`` are deprecated. Cloned jobs retain the original
  signatures, signer, and certificate expiration.
- Collab normally serializes published calls and response callbacks per
  receiving object. Review blocking calls and retries in existing workflows.
  The ``async_aggregation`` example is now ``response_callbacks``.
- Internal client terminal-report names are renamed from job failure to job
  outcome; the previous constants, class, and wire value remain as aliases.
- Process jobs now apply ``local/study_runtime.yaml`` (previously ignored).
  Review existing files before upgrading.
- A client whose ``local/study_runtime.yaml`` lists studies now rejects jobs for
  unlisted studies, including ``default``. List every study the site should
  run.
- The legacy ``local/study_data.yaml`` and the Kubernetes launcher argument
  ``study_data_pvc_file_path`` are removed. Docker, Kubernetes, and Slurm
  launchers refuse to launch while the file exists. Move the datasets into
  ``local/study_runtime.yaml``.
- Job templates and the ``nvflare job create``, ``nvflare job list-templates``,
  and ``nvflare job show-variables`` commands have been removed. Use the
  Recipe API to define and export jobs.
- The generic job and site configuration loader now accepts JSON only.
  Convert HOCON and OmegaConf configurations and move CLI settings to
  ``~/.nvflare/config.json``. Provisioning and study runtime YAML files
  keep their existing format.
- ``TensorServerStreamer``, ``TensorClientStreamer``, and
  ``Recipe.enable_tensor_streaming()`` have been removed. The tensor
  downloader and disk offload remain available.
- ``MultiProcessExecutor`` and ``PTMultiProcessExecutor`` have been removed.
  For PyTorch DDP, use the Client API with ``launch_external_process=True``
  and ``torchrun``. See :ref:`multi_process_executor_migration`.
- The Flower integration requires ``flwr>=1.43``, and disk-backed model
  distribution requires ``safetensors>=0.8.0``.
- Source builds and editable installs are named ``nvflare`` (and
  ``nvflare-light``) instead of the ``-nightly`` distributions. Migrate from an
  overlapping legacy install through a fresh environment, or remove both
  distributions before installing.
- When configuring ``StatisticsPrivacyFilter``, register and enable every
  required cleanser. ``ExcludeVars`` now rejects invalid specifications at
  setup.

.. _flare_2100_proposals:

Proposed Changes for 2.10
=========================

These proposals were open in the 2.10 milestone on December 23, 2026.
Their scope can change before release. The upgrade instructions above
cover changes already merged.

- **Dependencies.** `#6115`_ proposes NumPy 2.0 or later, with minimum
  versions of scikit-learn 1.4.2 and pandas 2.2.2 for ``nvflare[SKLEARN]``.
- **Job archives.** `#6112`_ would reject ambiguous ZIP entries, including
  duplicate destinations and paths that differ only by case.
- **Privacy.** `#6100`_ would block invalid ``PercentilePrivacy`` updates and
  apply clipping to scalar floating-point weights.
- **Client authentication.** `#6067`_ would let a surviving Client Job
  continue authenticated communication with its server job after the
  Client Parent restarts.
- **PyTorch aggregation.** `#5529`_ would accumulate integral tensors such
  as BatchNorm counters in at least FP32 to avoid integer overflow.
- **Edge training.** `#5824`_ would align ``EdgeFedBuffRecipe`` and
  ``ETFedBuffRecipe`` keywords with Collab FedBuff while keeping existing
  calls compatible.
- **Self-paced training.** `#6129`_ clarifies when to run the Chapter 2
  visualizations. The proposed revisions to Chapters 3–12 cover systems
  and deployment (`#6116`_), privacy and security (`#6114`_), advanced
  workflows and language models (`#6117`_), low-level APIs and XGBoost
  (`#6127`_), and healthcare, life sciences, and financial services (`#6128`_).
- **Agent workflows.** `#5226`_ proposes FedReady, a research example of
  agent-assisted federation setup, data adaptation, and FedAvg training.
  `#5995`_ would extend the plugin development benchmark to cover Auto-FL
  optimization, reporting, and active campaign status.

.. _`#5226`: https://github.com/NVIDIA/NVFlare/pull/5226
.. _`#5529`: https://github.com/NVIDIA/NVFlare/pull/5529
.. _`#5824`: https://github.com/NVIDIA/NVFlare/pull/5824
.. _`#5995`: https://github.com/NVIDIA/NVFlare/pull/5995
.. _`#6067`: https://github.com/NVIDIA/NVFlare/pull/6067
.. _`#6100`: https://github.com/NVIDIA/NVFlare/pull/6100
.. _`#6112`: https://github.com/NVIDIA/NVFlare/pull/6112
.. _`#6114`: https://github.com/NVIDIA/NVFlare/pull/6114
.. _`#6115`: https://github.com/NVIDIA/NVFlare/pull/6115
.. _`#6116`: https://github.com/NVIDIA/NVFlare/pull/6116
.. _`#6117`: https://github.com/NVIDIA/NVFlare/pull/6117
.. _`#6127`: https://github.com/NVIDIA/NVFlare/pull/6127
.. _`#6128`: https://github.com/NVIDIA/NVFlare/pull/6128
.. _`#6129`: https://github.com/NVIDIA/NVFlare/pull/6129
