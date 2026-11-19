.. _migration_guide:

################
Migration Guide
################

This guide covers API and configuration changes when upgrading between FLARE releases.

Unreleased changes
==================

PyTorch-native model exchange
-----------------------------

PyTorch jobs now exchange PyTorch tensors by default, on both the server and
the client. Other frameworks continue to exchange NumPy arrays. The new default
applies to:

* ``PTFileModelPersistor`` and ``PTModel``: ``allow_numpy_conversion=False``.
* ``ScriptRunner`` and ``ClientAPIExecutor``: ``server_expected_format`` follows
  the training framework when it is omitted.
* PyTorch ``FedAvgRecipe``, ``FedProxRecipe``, ``FedOptRecipe``,
  ``ScaffoldRecipe``, ``CyclicRecipe`` and ``FedEvalRecipe``:
  ``server_expected_format=ExchangeFormat.PYTORCH``.
* ``SwarmLearningRecipe``: ``aggregation_format=ExchangeFormat.PYTORCH``.

Weights keep their dtype, such as ``bfloat16``, and are held on the CPU after a
checkpoint is loaded. The default FedAvg, FedOpt, Swarm and SCAFFOLD aggregators
accumulate and normalize FP16 and BF16 model updates in FP32, then return the
mean in the original dtype. This also applies to SCAFFOLD control updates.
``FedAvgRecipeWithHE`` still uses NumPy because its encryption filters require arrays.

Existing job files that omit these settings use the new defaults. Job files that
explicitly select NumPy on a PyTorch client continue to work.

Custom aggregators and filters now receive tensors. Aggregators can still return
NumPy arrays; PyTorch clients receive them as tensors. To keep NumPy exchange for
a recipe, pass ``server_expected_format=ExchangeFormat.NUMPY`` (or
``aggregation_format`` for Swarm). For a job built from components, set
``allow_numpy_conversion=True`` on the persistor and
``server_expected_format=ExchangeFormat.NUMPY`` on each ``ScriptRunner``. Use
these settings for custom executors or homomorphic encryption filters that
require NumPy, or when a client's job process does not have PyTorch installed.

PyTorch ``FedAvgRecipe`` and ``FedProxRecipe`` require all sites to use the same
``server_expected_format``. Per-site overrides configure the clients after
the server has already chosen how to load its initial weights.

For NumPy exchange with a NumPy or TensorFlow trainer, set
``server_expected_format=ExchangeFormat.NUMPY`` on the recipe. This tells the
built-in persistor to load arrays and PyTorch clients to send arrays.
If you supply a ``PTFileModelPersistor``, also set ``allow_numpy_conversion=True``
on it. Setting NumPy only at the sites while the server loads tensors raises
an error before export.

If any site uses ``framework="raw"``, set the format on the recipe.
RAW scripts bypass conversion on both receive and send. Explicit settings
at every site are valid only when they match the recipe and its persistor.

Setting ``server_expected_format=ExchangeFormat.RAW`` disables conversion for
all sites. In that case, every script must produce compatible updates. Mixing
this server setting with a concrete format raises an error.

Upgrading from 2.9 to 2.10
==========================

2.9 and 2.10 sites do not interoperate, whichever 2.10 features you use. Every
2.10 connection handshake carries a transport protocol version, and a peer with
a missing or different version, including every 2.9 peer, is rejected before it
attaches. Upgrade the server, clients, relays, and admin environments together,
using the procedure below, and review the behavior changes that follow it
before you restart a federation.

Upgrade Procedure
-----------------

Copy each existing client kit to a **separate workspace** and start it in a
2.10 environment, keeping the 2.9 client running. Shared workspaces conflict
on PID and shutdown files. No certificate or endpoint changes are needed.
The staged client probes under a distinct name without registering. It waits
for a compatible server, retrying every 60 seconds (configurable via
``client.upgrade_probe_interval``). Stop the process to cancel waiting.

At cutover, finish or abort jobs and issue ``shutdown all`` from the 2.9 admin
console. Exit the old server process, then start 2.10 using its existing kit
and workspace. Upgrade the admin environment and any relays; start upgraded
relays **after the 2.10 server is ready**. A relay handshake identifies the
relay's protocol, not the root server's protocol.

Staged clients join on a subsequent probe; late sites join when installed.
Verify with ``nvflare system version``. Leftover 2.9 peers are rejected before
endpoint attachment and cannot replace a 2.10 connection. This procedure
includes a server outage and does not resume running jobs across the upgrade.

Python Version
--------------

FLARE 2.10 supports Python 3.11 through 3.15. Create new virtual environments and
rebuild any FLARE container images that use Python 3.10 before upgrading.

XGBoost Deprecation
-------------------

NVFlare's integration with custom XGBoost federated features is deprecated
as of NVFlare 2.10. This covers horizontal/vertical federated histogram
training and encryption plugins. Existing APIs remain available in 2.10.
Tree-based bagging/cyclic with standard XGBoost remains supported.

Experiment Tracking Always Streams to the Server
------------------------------------------------

``add_experiment_tracking()`` no longer accepts ``client_side``,
``server_side``, or ``clients``. Passing any of them raises ``TypeError``.
It always streams client metrics to the server and records them there, which was
already the default:

.. code-block:: python

   add_experiment_tracking(recipe, "mlflow")

Remove these arguments from your job scripts. If you used ``client_side=True``
with ``server_side=False`` to keep metrics at each site, remove the whole call
instead. Removing only the arguments turns on streaming to the server.

This now works for every recipe. In 2.9, recipes such as Cyclic and Swarm did not
send metrics from in-process training scripts, and Flower jobs recorded nothing
in MLflow. If those jobs already call this function, their metrics now reach the
server.

Without this function, metrics that training scripts log stay at the site. In 2.9, FedAvg-style
recipes, external-process scripts, and Flower jobs sent metrics to the server
even when nothing there recorded them. Logged metrics now leave a site only through a
``ConvertToFedEvent`` client component, which this function adds. The
histogram-based XGBoost recipes still include that component and a TensorBoard
receiver by default.

This covers metrics logged with a tracking writer, such as ``SummaryWriter``.
Metrics that a script returns in ``FLModel.metrics`` are part of the training
result and still go to the server, with or without experiment tracking.

If you set ``{"events": ["analytix_log_stats"]}`` to make MLflow record Flower
metrics in 2.9, remove ``events``. The default now works, and the old setting
records nothing.

If your job adds a tracking receiver to the server itself, add that component to
each client target too. Otherwise the receiver gets no metrics:

.. code-block:: python

   job.to(ConvertToFedEvent(events_to_convert=["analytix_log_stats"]), "site-1", id="event_to_fed")

``BaseFedJob`` automatically adds the converter when ``analytics_receiver``
subscribes to client metrics, unless you supply your own ``convert_to_fed_event``.
If you supply one, make sure it forwards ``analytix_log_stats`` with the default
``fed.`` prefix.

``ConvertToFedEvent`` with an empty ``fed_event_prefix`` no longer sends events to
the server, because an event without a prefix is a local event. Use the default
``fed.`` prefix.

Keeping metrics at the site by default applies to jobs you create or export with
2.10. Jobs exported with 2.9 keep their configuration, so FedAvg-style jobs still
include ``ConvertToFedEvent`` and Flower jobs still send metrics to the server.
Export them again to get the new behavior.

One kind of 2.9 export does change: a job that uses ``ClientAPIExecutor`` in
``external_process`` or ``attach`` mode without ``ConvertToFedEvent`` no longer
sends metrics. If it has a tracking receiver on the server, export it again with
2.10 or add the component to ``config_fed_client.json``.

To record metrics at each site instead, do not call this function. Export the
job and add a receiver to each client configuration, as described in
:ref:`streaming_metrics_to_clients`. This now works for external-process scripts
too.

MLflow Tracking Backend by Study
--------------------------------

In 2.9 a job might use ``add_experiment_tracking(recipe, "mlflow",
{"tracking_uri": "https://mlflow.example.com"})``. To migrate that job to 2.10,
the site administrator adds one endpoint for the job's study in the receiving
site's ``local/resources.json`` or its ``resources.json.default`` fallback.

.. code-block:: json

   {
     "mlflow_study_tracking_uris": {
       "cardiology": "https://mlflow.example.com"
     }
   }

The job author enables tracking with ``add_experiment_tracking(recipe, "mlflow")``
and submits the job under the ``cardiology`` study. The receiver automatically
uses the endpoint for that study. An older job that still supplies the exact
configured URI works as before. A conflicting URI produces an initialization
error before the receiver opens an MLflow client. A study without an endpoint
uses job-local SQLite by default.

If a job selects MLflow's built-in ``Default`` experiment and its artifact
location is outside the job, the receiver reports an initialization error.
To use job-local tracking, set ``kw_args["experiment_name"]`` to a new
experiment name such as ``training``, or omit that option to use the
NVFlare-generated name.

Jobs that previously specified a FileStore URI can use job-local SQLite by
omitting the URI, or continue using FileStore when the operator configures it
for the study. For MLflow versions that require a FileStore opt-in, such as
3.15.1, set ``MLFLOW_ALLOW_FILE_STORE=true`` in the receiving process's
environment. A configured backend controls its artifact destination.

See :doc:`programming_guide/experiment_tracking/experiment_tracking_apis` for
operator configuration and job-local storage rules.

Kubernetes Job Cleanup Requirements
-----------------------------------

All jobs launched through ``ClientK8sJobLauncher`` or ``ServerK8sJobLauncher``
now require kubelet ``PodReadyToStartContainers`` shutdown evidence. This
applies to both client jobs (CJs) and server jobs (SJs), in resident job mode
and task mode. The condition is enabled by default since Kubernetes 1.29;
verify that the cluster reports it before upgrading. If it is missing or
disabled, job completion remains unconfirmed and the parent retains cleanup
ownership, resources and credentials while retrying bounded observations.

Existing parent service accounts also need ``patch`` permission on ``pods``
to release the job settlement finalizer. Upgrade the generated server Helm
Role or grant the permission in the job namespace when managing RBAC
separately. Finalizer-release warnings include the HTTP status and Pod identity;
on ``HTTP 403``, check the parent's Pod patch grant. See :ref:`helm_chart` for
deployment prerequisites.

Weights & Biases Backend Approval
---------------------------------

Jobs using ``WandBReceiver`` with a custom ``wandb_args.settings.base_url``
now require receiving-site approval unless the URL matches that site's
``WANDB_BASE_URL``. When that variable is unset, the receiver uses the saved
global W&B host, with the cloud endpoint as the final default. Add trusted URLs
to ``wandb_base_urls`` in the receiving site's canonical ``local/resources.json``
or its default fallback. Apply this at every site
running the receiver, including client-side tracking. Job settings cannot
provide proxy overrides or disable TLS verification. See
:ref:`experiment_tracking_log_writer` for experiment-tracking configuration.

Study Data File Removed
-----------------------

The v1 ``local/study_data.yaml`` and the K8s launcher argument
``study_data_pvc_file_path`` are removed. The Docker, Kubernetes, and Slurm
launchers refuse to launch jobs while ``local/study_data.yaml`` exists, and
``K8sJobLauncher`` no longer accepts ``study_data_pvc_file_path``. Move each
study's datasets into ``local/study_runtime.yaml`` (``format_version: 2``),
delete ``study_data.yaml``, and remove ``study_data_pvc_file_path`` from the
launcher configuration. For example,
``default: {data: {source: nvfldata, mode: ro}}`` becomes::

    format_version: 2
    studies:
      default:
        datasets:
          data: {source: nvfldata, mode: ro}

Process mode never read ``study_data.yaml``.

Two cases need attention before starting 2.10 on an existing kit and workspace:

- **Kits prepared with 2.8 are affected even if no study data was configured.**
  2.8 ``nvflare deploy prepare`` wrote a comment-only ``local/study_data.yaml``
  into every Docker and K8s kit and always set ``study_data_pvc_file_path`` on
  the K8s launcher. Delete the file even if it is comment-only, and remove the
  argument from the launcher configuration. Re-running ``nvflare deploy prepare``
  with 2.10 replaces the launcher argument but leaves the old file in place, so
  the file must still be deleted.
- **A client's** ``study_runtime.yaml`` **is also its study allow-list.** When
  the file lists at least one study, jobs for every unlisted study are rejected
  at the resource check, including ``default`` (jobs submitted without a
  study). List every study the site should run, not only those that had dataset
  mounts; an entry such as ``default: {}`` is enough for a study without
  datasets.

.. _multi_process_executor_migration:

Multi-process Executors Removed
-------------------------------

NVFlare 2.10 removes ``MultiProcessExecutor``, ``PTMultiProcessExecutor`` and their
sub-worker runtime without a prior deprecation release. Update jobs that
import, subclass or configure either executor before upgrading to 2.10.

For PyTorch DDP training, use the job-based Client API with
``launch_external_process=True`` and ``torchrun``. The
:github_nvflare_link:`multi-GPU example <examples/advanced/multi-gpu/pt>` shows how
global rank zero exchanges models with FLARE and how the training script
synchronizes models and shutdown across ranks. Port any custom component setup
or FL event handling that relied on relaying between the parent and workers.

Update any code that uses the removed rank context keys or message protocol.

- ``FLContextKey`` and ``ReservedKey`` lose ``RANK_NUMBER``, ``NUM_OF_PROCESSES``,
  ``FROM_RANK_NUMBER`` and ``EVENT_ORIGIN_SITE``.
- ``CellChannel`` loses ``CLIENT_SUB_WORKER_COMMAND`` and
  ``MULTI_PROCESS_EXECUTOR``.
- ``CellChannelTopic`` loses ``EXECUTE_RESULT`` and ``FIRE_EVENT``.

Client API External-Process Shutdown
------------------------------------

Launched external-process ``CellClientAPI`` sessions now shut down when the
main thread returns, before Python joins non-daemon worker threads. Scripts
that call ``flare`` from worker threads should join those threads before main
returns.

.. _installed_package_export_migration:

Installed Component Classes No Longer Copied into Jobs
------------------------------------------------------

Before 2.10, job export copied the source of every component class from outside
NVFlare into the app's ``custom`` folder and followed that file's imports. For
a class from an installed package this copied the library into the job. A
recipe given ``model=torch.nn.Linear(2, 1)`` exported about 1,500 files from
PyTorch and other installed packages.

In 2.10, a component class from the Python standard library or
``site-packages`` is written to the job configuration by class path, and
nothing is copied. Classes defined in your project and packages installed in
editable mode are packaged as before. So are scripts and files that you add to
the job explicitly, wherever they are located. See
:ref:`fed_job_component_source_packaging`.

Check two things when you upgrade:

- **Every site must have the package installed.** Export no longer copies an
  installed package for a component class, so a package that is installed only
  on the submitting machine does not reach the sites that way. Install it at
  each site, or keep it as project source, for example with an editable
  install.
- **An app that held only installed-package classes is no longer BYOC.** The
  copied files gave the app a ``custom`` folder, which made it BYOC at the
  site that received it. Without them, the site checks the app's components
  against its ``class_allow_list``.

The second change affects a job with per-site apps and a library model, such
as a recipe that uses ``set_per_site_config`` with
``model=torch.nn.Linear(2, 1)``. The server app holds only the model, so in POC
and production the server now rejects the job when it starts::

    Component 'nvflare.app_opt.pt.file_model_persistor.PTFileModelPersistor' at config path ... is not in allow_list

The same applies to a job whose training script is installed at the sites and
is not bundled with the job. A job with one shared app that carries a local
training script, a job whose model class is defined in your project, and
simulator runs are not affected.

To run an affected job, define the model in your own module. Export copies the
module to the server app, which makes the app BYOC as before, and the submitter
needs the BYOC right on the server:

.. code-block:: python

  # model.py
  import torch.nn as nn


  class Net(nn.Linear):
      def __init__(self):
          super().__init__(in_features=2, out_features=1)

.. code-block:: python

  from model import Net

  recipe = FedAvgRecipe(model=Net(), train_script="train.py", min_clients=2)

A site can instead add ``PTFileModelPersistor`` and the model class to its
``class_allow_list``. ``PTFileModelPersistor`` is left out of the default list
because it loads checkpoints with ``torch.load``; read
:ref:`unsafe_component_detection` before allowing it.

Configured Task Check Periods Apply
-----------------------------------

Controllers now check task status at their configured ``task_check_period``;
earlier versions always used 0.2 seconds. Built-in controllers that defaulted
to 0.5 seconds now default to 0.2, so jobs that use the defaults are unchanged.
A job that sets ``task_check_period`` now gets that period. A job with a shorter
period and ``wait_time_after_min_received=0``, such as XGBoost bagging, can now
end a round sooner and include fewer results beyond ``min_clients``.

Re-provision Secure Projects for Per-Job Certificates
-----------------------------------------------------

This is the one security change in 2.10 that is required. Single sign-on and
certificate-derived study memberships are optional and need no action.

In secure mode, 2.10 gives each job process (server job and client job) its
own short-lived credential, issued by a job-signing CA that ``CertBuilder``
generates into the server startup kit. The site's long-lived key is no longer
used by job processes.

Impact (secure mode only; non-secure deployments are not affected):

- A secure-mode server kit without a job CA, or with one about to expire,
  cannot deploy jobs; the reason is reported in the job deploy detail. There
  is no fallback to the site certificate.
- The server and clients must run the same release.
- In secure mode, the Docker and Slurm launchers refuse a clear-text parent
  connection. Configure the client's internal listener with ``stcp`` or
  ``mtls``.

Action: re-provision existing secure-mode projects with 2.10 and distribute
the new startup kits. ``CertBuilder`` generates the job CA by default. If your
deployment manages its own CA material, mark the server ``external_job_ca``
and install the job-CA credentials at deployment; setting
``enable_job_ca: false`` alone leaves a secure server unable to deploy jobs.

Process Jobs Now Apply ``local/study_runtime.yaml``
---------------------------------------------------

Process jobs previously ignored ``local/study_runtime.yaml``. They now apply
the selected study's ``env`` and ``secret_env`` before each launch. Study
values override inherited settings, and a missing secret source fails the
launch before the process starts. Container and mount settings are rejected in
Process mode.

Action: review any existing ``local/study_runtime.yaml`` on Process sites
before upgrading, because values that used to have no effect now take effect.

Aggregation Rejects Incompatible Parameter Shapes
-------------------------------------------------

Weighted aggregation previously accepted client parameters with different
shapes by broadcasting them (for example ``(2,)`` with ``(1,)``, or a
zero-dimensional value with a singleton array). 2.10 validates exact shapes
before accumulating and rejects a mismatched contribution.

Impact:

- Built-in FedAvg continues with the remaining valid clients. A metric shape
  mismatch rejects the whole client contribution.
- A round with no accepted contributions fails before updating or saving.
- Jobs that relied on silent broadcasting now see rejected contributions in
  the logs.

Action: make client parameter shapes match the global model.

Docker GPU Reservation
----------------------

For GPU-managed Docker clients, 2.10 reserves specific devices through the
client's GPU resource manager and passes those device IDs to Docker, so
concurrent jobs no longer receive the same GPUs.

Impact:

- Omitted job GPU counts inherit the site or study defaults at admission.
  Explicit job counts, including zero and legacy process counts, override the
  defaults.
- A failed job start now cancels pending client reservations immediately.
- Passthrough clients keep their previous behavior: job GPU counts and
  site or study ``device_requests`` (including pinned ``DeviceIDs``) go
  directly to Docker, with no FLARE reservation, and need no re-provisioning.
  Server containers keep native Docker GPU requests.

Action: review the GPU settings of Docker client sites that are GPU-managed.

Dashboard Changes
-----------------

- Public registration and user self-updates accept only an unset role,
  ``member``, or ``lead``. Administrative, custom, and malformed roles are
  rejected, and project administrators can still assign administrative roles.
- Client creation and PATCH requests that contain ``props`` are rejected with
  HTTP 400, and client-kit generation ignores previously stored ``props``.

Action: API integrations that send ``props`` must omit it.

Dashboard Dependencies Are Optional
-----------------------------------

The base ``nvflare`` package no longer installs Flask or the other Dashboard
web dependencies. Action: install ``nvflare[dashboard]`` where you run the
Dashboard, and ``nvflare[edge-http]`` on HTTP routing-proxy hosts. Docker
builds follow the same split.

Collab API (Technical Preview)
------------------------------

The ``async_aggregation`` example is renamed ``response_callbacks``, and its
entry point is ``job.py``. Update any paths or commands that refer to the old
name.

The ``simple_logging`` helper is removed from the Collab API. Delete its calls;
logging is already configured when the code runs inside an NVFlare job.

Task-Scoped Execution (Opt-In)
------------------------------

No action is needed for existing jobs; job lifetime remains the default. If
you adopt ``execution_lifetime="task"`` with PyTorch, note that unfiltered
Client Job input hooks receive local tensor references that support metadata
and ``nbytes``, not tensor attributes such as ``.shape`` or ``.numel()``.
Workers receive tensors.

Local Process and Docker task execution is not supported in 2.10. Use the
Kubernetes or Slurm task launchers for ``execution_lifetime="task"``, and keep
Process and Docker sites at job lifetime through per-site client apps.

Kubernetes: Pod Patch Permission
--------------------------------

Kubernetes job Pods use a settlement finalizer, so the server's Role needs
``patch`` permission on Pods. The server Helm chart adds it; add it to any
custom Role.

Internal Renames With Compatibility Aliases
-------------------------------------------

The client terminal-report constant, class, and handler are renamed from job
failure to job outcome (``REPORT_JOB_FAILURE``, ``JobFailureMsgKey``, and
``process_job_failure`` remain as aliases, and ``report_job_failure`` remains
the wire value). Existing peers and callers keep working; no action is needed
unless you subclass these.

New in 2.10 (No Migration Required)
-----------------------------------

The following features are opt-in or additive:

- Single sign-on for administrators through ``admin_cert_provider`` with the
  built-in ``step_ca`` provider (optional; off unless configured). Static admin
  startup kits are unchanged and can coexist with provider-backed kits.
- Disk-backed FedAvg and FedProx aggregation (``enable_disk_aggregation``).
- Certificate-derived study memberships (optional; registry-based study
  access is unchanged).
- Outbound HTTP proxy support for the HTTPS transport.

See :doc:`release_notes/flare_2100` for details, and see the job clone
deprecation under "Upcoming Main-Branch Changes" below.

Upgrading from 2.7.2 to 2.8.0
=============================

Python and Removed Legacy Surfaces
----------------------------------

FLARE 2.8.0 targets Python 3.10 through 3.14. Python 3.9 is no longer listed as
a supported development target.

The deprecated FLAdminAPI surface has been removed. Use the FLARE API, Recipe
API, Client API, and ``nvflare`` CLI workflows for new automation.

HA/Overseer code has also been removed from the 2.8 branch.

Client API Subprocess Timeout Validation
----------------------------------------

Subprocess-mode Client API jobs now validate two large-model safety settings at
job initialization:

- ``download_complete_timeout`` must not be ``None``. The subprocess must stay
  alive after ``send_to_peer()`` ACKs so the server can finish downloading
  tensors from the subprocess ``DownloadService``.
- ``max_resends`` must not be ``None`` when using ``ClientAPILauncherExecutor``.
  Unlimited resends can turn one delayed large-model transfer into an unbounded
  series of replacement download transactions.

If your 2.7.x job explicitly set either value to ``None``, update it before
running on 2.8.0. Recipe-based external-process jobs already serialize the
default ``max_resends=3`` in executor args, so the following setting is only
needed when overriding a previous explicit ``None`` or choosing a different
retry budget:

.. code-block:: python

   recipe.add_client_config({
       "download_complete_timeout": 1800,
       "max_resends": 3,  # finite non-negative integer; 0 disables retries
   })

For large tensor or NumPy payloads, also keep the related streaming timeouts
consistent. If you explicitly raise ``tensor_streaming_per_request_timeout`` or
``np_streaming_per_request_timeout``, set ``PEER_READ_TIMEOUT`` and
``download_complete_timeout`` to values at least as large as the configured
streaming per-request timeout, and keep ``tensor_min_download_timeout`` or
``np_min_download_timeout`` at least as large as the same value.

.. code-block:: python

   recipe.add_client_config({
       "tensor_streaming_per_request_timeout": 600,
       "tensor_min_download_timeout": 600,
       "PEER_READ_TIMEOUT": 600,
       "download_complete_timeout": 1800,
       "max_resends": 3,
   })

Late Retry Handling for Finished Download Refs
----------------------------------------------

FLARE 2.8.0 makes finished ``DownloadService`` refs retry-safe for the same
requester. If a client completed a large download but retries because the final
EOF response was delayed, the server returns the same terminal status instead of
``INVALID_REQUEST`` / ``no ref found``. This is an internal reliability fix and
does not require job-code changes, but it is most effective when the subprocess
timeouts above are configured consistently for very large models.

Upcoming Main-Branch Changes
============================

Job Clone Deprecation
---------------------

The ``nvflare job clone`` command, the legacy interactive Admin CLI
``clone_job`` command, and the Python FLARE API ``clone_job()`` method are
deprecated for NVFlare 2.10.0. They remain functional during the compatibility
period, but cloning copies the stored job artifact without running the
client-side signing path. The clone therefore retains the original
``.__nvfl_sig.json`` signatures and embedded ``.__nvfl_submitter.crt``
certificate, including its signer identity and absolute expiration. Cloning
does not renew or replace the original signing certificate.

To retry or retrigger a job, re-export or reuse the original local job folder
and submit it with current credentials so the artifact is signed with the
current submitter certificate:

.. code-block:: shell

   nvflare job submit -j JOB_FOLDER

If you no longer have the original local job folder, the clone command remains
available during the compatibility period. For a finished job, you can download
the job, reuse the job definition automatically extracted from ``job.zip``, and
submit that folder with current credentials. Downloading currently requires the
job to have finished, so this recovery path does not cover every case supported
by cloning.

Job Templates Removed
---------------------

Job templates are removed. The ``job_templates`` directory is no longer part of
the repository or the installed package, and the following are removed with it:

- ``nvflare job create``
- ``nvflare job list-templates`` (alias ``list_templates``)
- ``nvflare job show-variables`` (alias ``show_variables``)
- ``nvflare config -jt/--job_templates_dir``

Impact:

- Scripts that call these commands now fail with an invalid-command or
  invalid-argument error. ``nvflare job submit`` is unchanged.

Define jobs with the Job Recipe API instead. Use ``nvflare recipe list`` and
``nvflare recipe show <recipe>`` to discover recipes, export the job with
``python job.py --export --export-dir <job_folder>``, and submit it with
``nvflare job submit -j <job_folder>``.

HOCON and OmegaConf Config Support Removed
------------------------------------------

FLARE's generic configuration loader reads only JSON (``.json``, with ``.json.default``
as the fallback). HOCON (``.conf``) and OmegaConf (``.yml``/``.yaml``) job and
site configs are no longer recognized, and ``pyhocon`` is no longer a
dependency. The ``CONFIG`` and ``core_opt`` install extras are removed.
Provisioning, Kubernetes, ``local/study_runtime.yaml``, and integration test
scenario YAML files are not affected; they use separate PyYAML readers.
See :ref:`configurations` for the formats used by each configuration type.

Impact:

- Jobs with HOCON or YAML configs, including stored jobs and jobs submitted by
  older clients, are rejected. Rewrite their ``meta``, ``config_fed_server`` and
  ``config_fed_client`` files as JSON, or re-export them with the Job Recipe API.
- Hand-written ``.conf`` or ``.yml`` site configs are ignored. Provisioned site
  configs are already JSON.
- CLI settings move from ``~/.nvflare/config.conf`` to ``~/.nvflare/config.json``.
  The old file is no longer read; the CLI prints a warning while it exists.
  Re-register startup kits with ``nvflare config add <id> <startup-kit-dir>`` and
  ``nvflare config use <id>``, and set the POC workspace with
  ``nvflare poc config --pw <dir>``.
- ``nvflare job submit`` looks only for ``meta.json`` and ``config_fed_*.json``.

Tensor Streaming Removed
------------------------

The tensor streaming feature is removed: ``TensorServerStreamer`` and
``TensorClientStreamer`` (``nvflare.app_opt.tensor_stream``),
``Recipe.enable_tensor_streaming()``, and the ``tensor-stream`` example.

Impact:

- Jobs and scripts that reference these classes or call
  ``enable_tensor_streaming()`` fail. Remove the calls and the streamer
  components from job configurations.
- The tensor downloader and disk offload (``enable_tensor_disk_offload``) are
  not affected.

Flower Integration Requires Flower 1.43 or Later
------------------------------------------------

Flower 1.40 removed the gRPC adapter protocol buffers that the previous
integration used. The integration now uses the Flower HTTP Fleet API and
requires ``flwr>=1.43``. Upgrade Flower on the server and clients before
running Flower jobs. ``FlowerRecipe`` usage is unchanged.

Legacy Client API Stack Removal
-------------------------------

The legacy converter, launcher, agent, exchanger, and pipe APIs have been
removed. This includes ``BaseScriptRunner`` and ``ExternalConfigurator`` in
addition to the legacy executor and pipe classes. Migrate client jobs to
:class:`ClientAPIExecutor<nvflare.app_common.executors.client_api_executor.ClientAPIExecutor>`
using ``in_process``, ``external_process``, or ``attach`` mode.

Recipe-level ``pipe_type`` and ``pipe_root_path`` settings are no longer
accepted. Select transport in site ``comm_config.json`` instead; the F3
``FileDriver`` remains available as scheme ``shared-file`` for an attached
trainer. A launched external-process trainer instead requires a clear TCP
listener bound to loopback. For custom model representation logic,
transform parameters explicitly around ``flare.receive()`` and
``flare.send()`` or use helpers in :mod:`nvflare.client.converter_utils`.

FLARE API Compatibility Note
----------------------------

On the current ``main`` branch, :class:`NoConnection<nvflare.fuel.flare_api.api_spec.NoConnection>`
now subclasses Python's built-in ``ConnectionError`` instead of directly subclassing
``Exception``.

Impact:

- Existing code that catches ``ConnectionError`` will now also catch
  ``NoConnection``.
- Existing code that catches ``NoConnection`` continues to work unchanged.

If your application distinguishes FLARE connection failures from broader OS or
network exceptions, review any broad ``except ConnectionError:`` handlers before
upgrading to the next release built from ``main``.

FLARE API Lifecycle Restriction
-------------------------------

On the current ``main`` branch, :meth:`Session.shutdown<nvflare.fuel.flare_api.api_spec.SessionSpec.shutdown>`
and :meth:`Session.restart<nvflare.fuel.flare_api.api_spec.SessionSpec.restart>`
are now restricted to ``TargetType.SERVER`` only.

Impact:

- Existing callers that pass ``TargetType.ALL`` or ``TargetType.CLIENT`` will now fail.
- Server-scoped lifecycle control continues to work unchanged.
- :meth:`Session.shutdown_system<nvflare.fuel.flare_api.api_spec.SessionSpec.shutdown_system>`
  is unchanged and still supports whole-system shutdown.

For whole local PoC lifecycle control, use the PoC start/stop flow instead of
the general system admin API.

FLARE API Abort of a Starting Job
---------------------------------

On the current ``main`` branch, :meth:`Session.abort_job<nvflare.fuel.flare_api.api_spec.SessionSpec.abort_job>`
retries for up to 30 seconds when the server replies that the job is still
starting ("is starting; retry abort."). Previously this reply raised
``InternalError`` immediately.

Impact:

- Callers no longer need their own retry loop around ``abort_job`` for a job
  that was just submitted. This includes the Recipe ``Run.abort()``, the POC and
  production environments, and the ``nvflare job abort`` command.
- A call can now block for up to 30 seconds before raising if the job is still
  starting, for example while another thread holds the same ``Run`` lock.
- All other errors, including authorization failures, are raised immediately and
  are not retried. Existing handlers for them continue to work unchanged.

CLI Startup Kit Resolution Change
---------------------------------

On the current ``main`` branch, server-connected CLI commands use a shared
active startup kit registry in ``~/.nvflare/config.json``.

Impact:

- Use ``nvflare config add <id> <startup-kit-dir>`` and
  ``nvflare config use <id>`` to register and activate a startup kit.
- ``nvflare config -d/--startup_kit_dir`` remains accepted for compatibility
  with 2.7.x scripts, but is deprecated.
- ``NVFLARE_STARTUP_KIT_DIR`` remains an automation override and takes
  precedence over the active registry entry when set.
- Root ``nvflare config`` continues to manage local settings such as the POC
  workspace. Startup kit paths are managed by the ``nvflare config``
  subcommands.

If you use shell profiles or CI settings that export ``NVFLARE_STARTUP_KIT_DIR``,
review them before upgrading because they override the active registry entry.

CLI Config Flag Compatibility
-----------------------------

On the current ``main`` branch, ``nvflare config`` keeps the 2.7.x POC
workspace flag names.

Impact:

- ``-pw`` and ``--poc_workspace_dir`` remain the supported flags for setting
  the POC workspace.
- The interim development-only ``--poc.workspace`` spelling is not part of the
  public compatibility contract.

If you have older scripts that use ``-pw`` or ``--poc_workspace_dir``, they
continue to work.

Client Disable Semantics
------------------------

``nvflare system remove-client`` is not exposed as a supported public CLI
command. The legacy interactive-console ``remove_client`` command is hidden
from normal help and remains a registry cleanup operation only: it releases
the active token so the client can register again. It does not stop the client
process, revoke credentials, or prevent reconnect.

Use the new durable access-control commands when the intent is to keep a client
out of the federation:

- ``nvflare system disable-client <client> --force`` persists a disabled flag
  in the server workspace, removes any active registry entry, and rejects
  later registration or heartbeat from that client.
- ``nvflare system enable-client <client> --force`` clears the disabled flag so
  the client can rejoin on the next registration or heartbeat.

This is operational disablement, not certificate revocation.

Study Name Validation Relaxation
--------------------------------

On the current ``main`` branch, study names now allow underscores in internal
positions, so names such as ``my_study`` are valid.

Impact:

- ``project.yml`` validation now accepts study names with internal underscores.
- Login and study-scoped authorization paths will accept the same names.

If you maintain external validation or naming policy around study identifiers,
update those checks to match the new rule before upgrading.

Site Log Configuration Restriction
----------------------------------

On the current ``main`` branch, :meth:`Session.configure_site_log<nvflare.fuel.flare_api.api_spec.SessionSpec.configure_site_log>`
and the corresponding ``nvflare system log-config`` path now accept only simple
log levels and built-in log modes.

Impact:

- JSON ``dictConfig`` payloads are no longer accepted for site-wide log changes.
- File-path based logging configs are no longer accepted for site-wide log changes.
- Supported values remain the standard log levels plus built-in modes such as
  ``concise``, ``progress``, ``msg_only``, ``full``, ``verbose``, and ``reload``.

If you previously used advanced JSON/file-based configs with
``configure_site_log``, switch to the supported level/mode values before
upgrading to the next release built from ``main``.
For dict-based or file-path logging, use ``configure_job_log`` on a running job instead.

POC Start Defaults and Repeatable Selection
-------------------------------------------

On the current ``main`` branch, the documented default behavior of
``nvflare poc start`` is clarified to reflect the actual runtime behavior:
the default start set is the server plus client services, not every
participant directory under the workspace.

Impact:

- Running ``nvflare poc start`` with no explicit ``-p`` / ``--service`` starts
  the server and clients.
- Admin consoles are not started unless explicitly selected.
- ``-p`` / ``--service`` and ``-ex`` / ``--exclude`` can be repeated for
  ``poc start`` and ``poc stop``. Earlier versions silently kept only the last
  value when an option was repeated.
- ``poc stop -ex <participant>`` now leaves each excluded participant running;
  earlier versions ignored exclusions on the default coordinated shutdown path.

The default-start behavior is a documentation/help clarification. Preserving
repeated participant options is new CLI behavior on ``main``.

Upgrading from 2.7.0/2.7.1 to 2.7.2
======================================

Recipe API Changes
------------------

**initial_model renamed to model**

The ``initial_model`` parameter in all recipes has been renamed to ``model`` for clarity:

.. code-block:: python

    # Before (2.7.0/2.7.1)
    recipe = FedAvgRecipe(
        ...
        initial_model=SimpleNetwork(),
    )

    # After (2.7.2)
    recipe = FedAvgRecipe(
        ...
        model=SimpleNetwork(),
    )

The ``model`` parameter now also accepts dict-based configuration with optional pretrained checkpoint:

.. code-block:: python

    recipe = FedAvgRecipe(
        ...
        model={"path": "my_module.MyModel", "args": {"hidden_size": 256}},
        initial_ckpt="pretrained.pt",
    )

**PTFedAvgEarlyStopping merged into PTFedAvg**

``PTFedAvgEarlyStopping`` has been merged into ``PTFedAvg`` with InTime aggregation support.
A backward-compatible alias is provided, but new code should use ``PTFedAvg``:

.. code-block:: python

    # Before
    from nvflare.app_opt.pt.fedavg_early_stopping import PTFedAvgEarlyStopping
    controller = PTFedAvgEarlyStopping(...)

    # After
    from nvflare.app_opt.pt.fedavg import PTFedAvg
    controller = PTFedAvg(...)

MONAI Integration
------------------

The separate ``nvflare-monai`` wheel package is deprecated. Use the Client API directly
for MONAI integration. See the updated examples in ``examples/advanced/monai/`` and the
`MONAI Migration Guide <https://github.com/NVIDIA/NVFlare/blob/main/integration/monai/MIGRATION.md>`_.

New Features (No Migration Required)
--------------------------------------

The following 2.7.2 features work automatically with no code changes:

- **TensorDownloader**: Transparent memory optimization for PyTorch model weight transfer.
  See :ref:`tensor_downloader`.
- **Server-side memory cleanup**: Automatic garbage collection and heap trimming.
  See :doc:`/programming_guide/memory_management`.

Backward Compatibility
-----------------------

- **Job Config API**: Existing ``FedJob``-based configurations continue to work alongside the new Recipe API.
- **Config-based Jobs**: JSON/YAML configuration-based jobs continue to work as before.
- **Executor/ModelLearner APIs**: Still functional but no longer the recommended pattern. Use Recipe API + Client API for new projects.

For the full list of changes, see the :doc:`What's New in 2.7.2 </release_notes/flare_272>` release notes.

Upgrading from 2.5/2.6 to 2.7
================================

FLARE 2.7.0 introduced several major changes:

- **Job Recipe API**: A higher-level API for creating FL jobs. See :ref:`job_recipe`.
- **Client API** is now the recommended pattern for all new FL jobs.
- **Hierarchical FL**: New relay-based communication hierarchy for large-scale deployments.
  See :ref:`flare_hierarchical_architecture`.
- **Edge & Mobile**: Federated training on mobile devices (iOS/Android) with ExecuTorch.
  See :ref:`mobile_training`.
- **File Streaming**: Pull-based file download for large model transfers.
  See :ref:`file_streaming`.

For migrating from the older FLAdminAPI to the Client API, see :doc:`Migrating to FLARE API </programming_guide/migrating_to_flare_api>`.

For the full list of 2.7.0 changes, see :doc:`/release_notes/flare_270`.
