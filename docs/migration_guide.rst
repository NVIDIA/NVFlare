.. _migration_guide:

################
Migration Guide
################

This guide covers API and configuration changes when upgrading between FLARE releases.

Upgrading from 2.9 to 2.10
==========================

Sites can stage their 2.10 clients independently while the 2.9 federation
continues to run. This moves client setup outside the maintenance window.
Plan a coordinated cutover for the server, relays, and admin environments.
FLARE 2.10 rejects 2.9 peers during the transport handshake. Running jobs
cannot resume across the upgrade.

If you are upgrading directly from 2.9.0 or 2.9.1, also review the
`2.9.2 migration guide <https://nvflare.readthedocs.io/en/2.9.2/migration_guide.html>`_.
Version 2.9.1 changed confidential computing provisioning, checkpoint path
restrictions and security dependencies. Version 2.9.2 introduced the MLflow
and Weights & Biases backend policies described below. If you already
configured these policies for 2.9.2, keep them and check how your jobs
forward metrics in 2.10.

Before the maintenance window, check the changes that apply to your jobs.

- **Operators** — check the `Python version`_ and `site configuration and TLS`_.
  Prepare the `secure server kit <Secure Server Kits and Site Policy_>`_ and
  check `Kubernetes job cleanup requirements`_ where applicable.
- **Job authors** — review `PyTorch-native model exchange`_,
  `skipped Lightning training`_ and `experiment tracking <Experiment Tracking Always Streams to the Server_>`_.
- **Data and monitoring teams** — update `FedStats generators and report readers`_,
  `statistics pool names`_ and `audit log collectors <Audit Log File_>`_.

Upgrade Procedure
-----------------

1. Prepare the 2.10 environments and review the changes below. For a secure
   federation, prepare the :ref:`server kit with a job-signing CA
   <per_job_certificates>` before cutover. Existing client and admin
   certificates can be reused when the project CA and endpoints stay the same.
2. To stage a client, copy its kit to a **separate workspace** and start it in
   a 2.10 environment while the 2.9 client runs. Sharing a workspace causes
   PID and shutdown file conflicts. The staged client probes under a distinct
   name without registering. It checks its server or relay every 60 seconds
   by default (``client.upgrade_probe_interval``). Stop the staged process
   to cancel the wait.
3. Finish or abort jobs and issue ``shutdown all`` from the 2.9 admin console.
   Exit the old server, then start the 2.10 server using its prepared kit in
   the existing server workspace. If you deploy to a new workspace instead,
   carry over ``disabled_clients.json``, ``study_registry.json``, and any changes
   in ``local/``. Otherwise disabled clients can rejoin and study changes are lost.
   Switch to the 2.10 admin environment. Start upgraded relays **after the
   server is ready**. A client behind a relay can check only the relay's
   protocol version.
4. Staged clients join automatically on the next successful probe. Sites
   that missed the cutover can join when they start their 2.10 clients.
   Verify the federation with ``nvflare system version``. Run a short job
   before resubmitting interrupted work. Check that the expected sites
   participate, the server saves the model and any tracked metrics appear
   only at their intended destinations.

Python Version
--------------

FLARE 2.10 supports Python 3.11 through 3.15. Create new virtual environments and
rebuild any FLARE container images that use Python 3.10 before upgrading.

Package Name for Source Builds
------------------------------

Source builds and editable installs are now named ``nvflare`` instead of
``nvflare-nightly``. Pip treats the two names as separate packages, so
installing one does not remove the other. Use a new virtual environment, or
uninstall both before you install 2.10. Change any dependency on
``nvflare-nightly`` to ``nvflare``. For NVFlight, make the equivalent change
from ``nvflare-light-nightly`` to ``nvflare-light``. See :ref:`installation`
for the uninstall commands and wheel names.

If you build NVFlare from source without build isolation, update the build
environment to ``setuptools>=77.0.3``. Isolated builds install it automatically.

XGBoost Deprecation
-------------------

NVFlare's integration with custom XGBoost federated features is deprecated
as of NVFlare 2.10. This covers horizontal/vertical federated histogram
training and encryption plugins. Existing APIs remain available in 2.10.
Tree-based bagging/cyclic with standard XGBoost remains supported.

PyTorch-native model exchange
-----------------------------

With the built-in PyTorch defaults, custom filters and aggregators now
receive tensors. Check existing job files as well as new recipes. An
omitted format picks up the new default even in a previously exported job.
An explicit NumPy setting still works.

- ``PTFileModelPersistor`` and ``PTModel`` default to
  ``allow_numpy_conversion=False``. Checkpoint weights load onto the CPU
  and keep their dtype, including ``bfloat16``.
- ``ScriptRunner`` and ``ClientAPIExecutor`` infer the exchange format from
  the training framework. PyTorch trainers use tensors. Other frameworks
  keep their NumPy default.
- PyTorch ``FedAvgRecipe``, ``FedProxRecipe``, ``FedOptRecipe``,
  ``ScaffoldRecipe``, ``CyclicRecipe`` and ``FedEvalRecipe`` use
  ``ExchangeFormat.PYTORCH`` by default with built-in persistence. Swarm
  uses that default for ``aggregation_format``. ``FedAvgRecipeWithHE``
  keeps NumPy for encryption.
- For FedAvg and FedProx, a supplied ``PTFileModelPersistor`` selects
  NumPy when ``allow_numpy_conversion=True`` and the recipe omits the
  format. Other custom persistors retain the NumPy default.

If your components accept tensors, you can keep the new defaults. PyTorch
clients also convert NumPy aggregates to tensors. The default FedAvg,
FedOpt, Swarm and SCAFFOLD aggregators accumulate and normalize FP16 and
BF16 updates in FP32 and return the mean in the original dtype. This also
applies to SCAFFOLD control updates.

**Keeping NumPy exchange**

If a custom component requires arrays or the client job process lacks
PyTorch, select NumPy on the recipe. For example, with your existing
``model`` and training script, use the following settings.

.. code-block:: python

   from nvflare.app_opt.pt.recipes import FedAvgRecipe
   from nvflare.client.config import ExchangeFormat

   recipe = FedAvgRecipe(
       model=model,
       min_clients=2,
       train_script="client.py",
       server_expected_format=ExchangeFormat.NUMPY,
   )

For Swarm, set ``aggregation_format=ExchangeFormat.NUMPY``. If you supply
a ``PTFileModelPersistor``, set ``allow_numpy_conversion=True`` on it too.
For a job built from components, set this on the persistor and set
``server_expected_format=ExchangeFormat.NUMPY`` on each ``ScriptRunner``.
Disk-backed PyTorch aggregation requires tensor exchange.

**Mixed trainers and per-site settings**

PyTorch FedAvg and FedProx require a common ``server_expected_format``
across sites. The server chooses how to load its initial weights before
applying site overrides. With a NumPy or TensorFlow trainer, selecting
NumPy only at the sites while the server loads tensors fails before export.
Set the format on the recipe and remove conflicting site overrides.

If any site uses ``framework="raw"``, set the format explicitly on the
recipe. RAW scripts bypass conversion on receive and send. Explicit
settings at every site also work if they match the recipe and persistor.
``server_expected_format=ExchangeFormat.RAW`` disables conversion for all
sites. Every script must then produce compatible updates.

Skipped Lightning Training
--------------------------

When Lightning skips the training loop entirely, a trainer patched with
``flare.patch()`` now raises ``RuntimeError`` after cleanup. No result is sent
for the pending round. Retrying unchanged can leave the server waiting.

- Check for an empty training loader or ``limit_train_batches=0``. If you
  run one ``fit()`` per round, make sure ``max_steps`` and ``max_epochs``
  allow another round. A fit that starts training but takes no optimizer
  steps can still report zero steps.
- With step sync, FLARE lifts limits already reached when the fit starts.
  When resuming from a checkpoint, Lightning can restore counters later.
  Set limits above the saved counts or use ``max_steps=-1, max_epochs=-1``.
- Fix the loader or limits before retrying. If the failed fit made progress,
  restart with a fresh trainer and callback. Restore the last completed
  round's state or the initial state if the first round failed.
  See :ref:`Lightning step-level sync <user_guide/data_scientist_guide/client_api_usage:lightning step-level sync>`
  for retry conditions and ``ddp_spawn``.

Experiment Tracking Always Streams to the Server
------------------------------------------------

``add_experiment_tracking()`` records client metrics on the server. The
arguments ``client_side``, ``server_side`` and ``clients`` now raise
``TypeError``. Choose the destination before editing an existing call.

- **Server tracking** — remove the old arguments. For example, use
  ``add_experiment_tracking(recipe, "mlflow")``. The helper now works for
  in-process Cyclic and Swarm scripts and for Flower jobs. If you set
  ``{"events": ["analytix_log_stats"]}`` for Flower with MLflow, remove
  ``events`` or the receiver will miss the forwarded metrics.
- **Site-only tracking** — remove the entire call. Removing only the
  arguments would send metrics to the server. Export the job and configure
  a receiver at each client as described in :ref:`streaming_metrics_to_clients`.
  This also works for external-process scripts.

These settings affect writer output such as ``SummaryWriter`` events.
Metrics returned in ``FLModel.metrics`` are part of the training result and
still go to the server.

**Custom jobs and previously exported jobs**

In new 2.10 jobs, writer metrics stay local unless a client component
forwards them. The tracking helper adds ``ConvertToFedEvent`` for this
purpose. Histogram-based XGBoost recipes already include a converter and
a TensorBoard receiver by default.

If you add a tracking receiver to the server yourself, configure a converter
on each client target. This example forwards writer events from ``site-1``.

.. code-block:: python

   from nvflare.app_common.widgets.convert_to_fed_event import ConvertToFedEvent

   job.to(ConvertToFedEvent(events_to_convert=["analytix_log_stats"]), "site-1", id="event_to_fed")

``BaseFedJob`` adds the converter when ``analytics_receiver`` subscribes to
client metrics, unless you supply ``convert_to_fed_event``. Keep the default
``fed.`` prefix. An empty ``fed_event_prefix`` keeps events local.

Inspect existing exports before reusing them. A 2.9 FedAvg-style job can
still contain a converter, and a 2.9 Flower job can still forward metrics.
Re-export with 2.10 to pick up the new defaults. Conversely, a 2.9 export
using ``ClientAPIExecutor`` in ``external_process`` or ``attach`` mode
without a converter stops forwarding writer metrics. To keep server
tracking, re-export with the helper or add the converter to
``config_fed_client.json``.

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

If your script uses a shared checkpoint file to synchronize replicas, you
can replace that step with ``flare.broadcast_model()``. All ranks must
call it in the same order. Only the source rank supplies the full state
dictionary. Keep the shutdown signal in your training loop. See
:ref:`PyTorch DDP weight synchronization <user_guide/data_scientist_guide/client_api_usage:pytorch ddp weight synchronization>`
for supported models and backends.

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

Secure Server Kits and Site Policy
----------------------------------

Secure jobs require a job-signing CA on the server. A 2.9 server kit without
one cannot deploy jobs. Each server and client job process uses a short-lived
certificate issued for that job. There is no fallback to a site certificate.
Setting ``enable_job_ca: false`` alone prevents secure job deployment.
Non-secure deployments are unaffected.

- With default provisioning, rerun ``nvflare provision`` in the existing
  provisioning workspace to reuse the project CA and participant certificates.
  Redeploy the server kit with ``job_ca.crt`` and ``job_ca.key``. Keep the
  private key on the server. This change alone requires no client or admin
  kit replacement.
- Check the CA expiry and set ``job_cert_valid_days`` (default 30) for
  the longest job you expect to run. Job certificates cannot outlive the
  signing CA and do not renew during a run.
- With distributed provisioning, repeat ``nvflare cert request``,
  ``nvflare cert approve``, and ``nvflare package`` for the server, each with
  ``--force``. Then redeploy the new server kit. If your deployment supplies its
  own job CA, follow :ref:`external_job_ca`.
- For secure Docker and Slurm jobs connecting over TCP, provision the
  client's internal listener with ``scheme: stcp`` and ``conn_sec: mtls``.
  See :ref:`per_job_certificates` for certificate validity and launcher
  requirements.

Check the site's ``authorization.json`` for any commands that operators
with the ``super`` role need. The configured policy now applies to that role,
and an authorization error denies the command. Access derived from an
organization ends when its last site leaves a study.

Site Configuration and TLS
--------------------------

Keep communication settings in ``local/comm_config.json`` or its
``.default`` fallback. Nested files and job folders can no longer supply
those settings. Relays read ``startup/rootCA.pem``. If startup reports a
configuration merge conflict, correct the conflicting key in the named
files. Earlier releases could silently drop settings from the later file.
See :ref:`site configuration file locations <config_file_locations>`.

Verify that each outbound TLS peer's certificate chains to the configured
CA bundle. TCP and WebSocket clients no longer add system trust roots to
that bundle. To enable ``tls_verify_hostname`` across drivers, first ensure
certificates cover the names clients use, including service names and aliases.
See :ref:`communication_security`.

With gRPC and mutual TLS, the connecting side now checks that the common name
(CN) in the listener's certificate matches the identity of the endpoint it
claims to be, and rejects a mismatch. If you supply your own certificates, use
the participant's configured identity as the CN and put hostnames in the
subject alternative names (SANs).

The HTTP driver now honors ``wss_proxy``, ``no_proxy``, and ``.netrc``, which it
previously ignored. Before upgrading a site that uses this driver, check that
these settings are correct for the FLARE server, or add the server to
``no_proxy``.

Process Jobs Now Apply ``local/study_runtime.yaml``
---------------------------------------------------

Process jobs previously ignored ``local/study_runtime.yaml``. They now apply
the selected study's ``env`` and ``secret_env`` before each launch. Study
values override inherited settings, and a missing secret source fails the
launch before the process starts. Container and mount settings are rejected in
Process mode.

Check the environment variables and secret sources on Process sites before
upgrading.

Aggregation and Zero-Step Results
---------------------------------

Weighted aggregation checks exact parameter shapes before accumulation.
Match each client's parameter shapes to the global model. Arrays such as
``(2,)`` and ``(1,)`` can no longer be silently broadcast together.
Disk-backed FedAvg also checks tensor dtypes across contributions.

In-memory FedAvg rejects an entire contribution for an incompatible parameter
or metric shape, an invalid configured aggregation weight, or a nonfinite parameter, and continues
with the remaining valid clients. If all contributions are rejected, the round
fails before updating or saving the model. A nonfinite metric is dropped and
the client's model is kept. Disk-backed FedAvg fails the round if it rejects
any contribution with a nonzero weight.

Use ``NUM_STEPS_CURRENT_ROUND=0`` to report that no local training took
place. FedAvg and the classic ScatterAndGather weighted aggregator skip
zero-step updates and keep the model unchanged for an all-zero-step round.
Omitting the step count still gives it a default of one.

If you use ``LazyAggregator``, allow enough time for queued contributions in
``accept_timeout`` (default 600 seconds). Expiry raises ``TimeoutError`` and
fails the job before aggregation. Discard the failed aggregator instance.

FedStats Generators and Report Readers
--------------------------------------

- **JSON reports.** ``JsonStatsFileWriter`` now writes ``"Infinity"``,
  ``"-Infinity"`` and ``"NaN"`` as strings to produce valid JSON. Finite
  values and counts remain numbers. In Python, use ``float(value)`` on
  numeric fields to accept either representation. Leave site names, feature
  names and other labels unchanged. The built-in viewer reads both formats.
- **Missing bounds.** DataFrame ``min_value()`` and ``max_value()`` return a
  finite bound or ``None``. Check for ``None`` before doing arithmetic.
  A missing bound is omitted from the report. A feature can have a positive
  count and no histogram. If every site has only infinities for a feature,
  configure a finite range to count them in the outer bins. Privacy filters
  can still withhold results.
- **Custom histograms.** Existing five-argument ``Statistics.histogram()``
  methods still work if their bins match the requested grid. To avoid
  differences caused by the sample dtype, add ``*, bin_edges=None`` after
  the existing arguments. When supplied, use
  ``np.histogram(values, bins=bin_edges)`` for each batch. The server
  rejects incompatible bins. Keep the original range calculation for
  direct calls without ``bin_edges``.
- **Precision.** To reproduce counts, use the original bin edges. Reported
  edges can be rounded. If rounding would collapse a bin, the report keeps
  full precision for that feature. Set ``precision`` on ``FedStatsRecipe``
  or ``StatsJob`` to control report rounding. See :ref:`federated_statistics`.

Statistics Pool Names
---------------------

If your monitoring code registers a pool with ``@`` in its base name,
``StatsPoolManager`` now raises ``ValueError``. Pass the scope separately,
for example ``name="results", scope="HospitalA"``. FLARE appends the scope
when the base name is already in use. Use the registered name for lookup
and deletion. Scopes are case-sensitive, so ``results@HospitalA`` and
``results@hospitala`` can identify different pools. Existing summaries
still load. Use the exact name from ``list_pools`` with ``show_pool``.

Wildcard Task Filters
---------------------

Job filters configured with a ``*`` pattern, such as ``tasks=["*"]``, now apply
to the matching tasks. In 2.9 the pattern was accepted but never matched, so the
filters did not run. Review jobs that use a pattern: their filters can now
change or block task data and results. An exact task name takes precedence over
a pattern. Otherwise only the first configured pattern that matches is used.
See :ref:`filters`.

Privacy Filters
---------------

- For ``StatisticsPrivacyFilter``, set ``result_cleanser_ids`` to a nonempty
  list. Register and enable every required ``StatisticsPrivacyCleanser``.
  An empty list or an unavailable or invalid cleanser blocks the client
  result. See :ref:`federated_statistics`.
- For ``ExcludeVars``, use a list of exact variable names, a nonempty valid
  regular expression, or ``None`` to skip filtering. Invalid specifications
  now fail during setup.
- ``PercentilePrivacy`` blocks an update that contains integer or boolean
  entries, such as BatchNorm counters, or nonfinite values. Put
  ``ExcludeVars`` before it in the same scope of ``local/privacy.json`` to
  remove those buffers, for example with
  ``"exclude_vars": "(^|[.])num_batches_tracked$"``. It also clips scalar
  floating-point weights and rejects invalid ``percentile`` and ``gamma``
  values at construction.
- Filters configured for ``WEIGHTS`` or ``WEIGHT_DIFF`` now also apply to
  native ``FLModel`` parameters, which they previously skipped. The built-in
  variable exclusion, percentile, SVT, and quantization filters support both
  forms. A custom ``DXOFilter`` that does not support native parameters now
  blocks the result. Derive it from ``ModelParameterFilter`` or
  ``ModelFilter``, or keep exchanging legacy weight DXOs.

Container Streaming Types
-------------------------

Container streams support only exact ``dict``, ``list``, ``set``, and
``collections.OrderedDict`` values. Convert custom container subclasses to one
of these types before sending or registration. See the
:github_nvflare_link:`streaming guide <examples/advanced/streaming/README.md>`
for the supported wire types.

Job Archives
------------

FLARE rejects a job ZIP with duplicate destinations, paths
that differ only by case or Unicode normalization, backslashes, or empty,
``.``, or ``..`` path components. This also applies to jobs stored before the
upgrade. Repack affected jobs with unique canonical paths and resubmit them.

Audit Log File
--------------

FLARE writes audit events to ``audit.jsonl`` as JSON Lines with UTC timestamps.
It no longer writes ``audit.log``. Update log collectors and scripts that read
the old name or format. Existing files are left unchanged.

Custom Download References
--------------------------

This applies to custom code that passes its own ``ref_id`` when it registers an
object or file for download. ``ref_id`` is now only a diagnostic label. Send
receivers the reference that ``ObjectDownloader.add_object()`` or ``add_file()``
returns; the label alone no longer works for downloading. Use
``download_ref_label()`` to recover the label for logs and progress tracking.

Job IDs in Server Parent Components
-----------------------------------

Custom components that handle job lifecycle events in the server parent process
should call ``nvflare.apis.utils.job_utils.get_event_job_id(fl_ctx)``. A new
context in that process no longer carries over the ID of the last job it
handled. Code that runs inside a job process can continue to use
``fl_ctx.get_job_id()``.

Recipe ``PocEnv`` Workspaces
----------------------------

- Create a new ``PocEnv`` for each deployment. Reusing one now raises
  ``RuntimeError``.
- Read the workspace path from ``env.poc_workspace``. Each deployment gets its
  own folder, such as ``/tmp/nvflare/poc.recipe-<unique-id>``, instead of
  sharing ``/tmp/nvflare/poc``. Update scripts that read results from the shared
  path. To keep the folder after the run, call
  ``run.get_result(clean_up=False)``.
- Run ``nvflare poc stop`` before starting a ``PocEnv``. It no longer stops a
  running ``nvflare poc`` deployment for you.

See :ref:`recipe_execution_environments`.

Docker GPU Reservation
----------------------

For GPU-managed Docker clients, 2.10 reserves specific devices through the
client's GPU resource manager and passes those device IDs to Docker, so
concurrent jobs no longer receive the same GPUs.

Client kits prepared with 2.9 are passthrough and keep that behavior until you
prepare them again. To turn on reservation, provision the client with its
``num_of_gpus`` capacity and rerun ``nvflare deploy prepare``. Site and study
GPU defaults for a managed client must use ``Count``, not ``DeviceIDs``.

- Omitted job GPU counts inherit the site or study defaults at admission.
  Explicit job counts, including zero and legacy process counts, override the
  defaults.
- A failed job start now cancels pending client reservations immediately.
- Passthrough clients keep their previous behavior: job GPU counts and
  site or study ``device_requests`` (including pinned ``DeviceIDs``) go
  directly to Docker, with no FLARE reservation, and need no re-provisioning.
  Server containers keep native Docker GPU requests.

Review the default GPU counts on sites that use the GPU resource manager.

Dashboard Changes
-----------------

- During registration, users can request ``member``, ``lead``, or
  ``org_admin``. The project administrator approves the role and organization.
  Only a project administrator can change an existing or approved assignment.
- Omit ``props`` from client creation and PATCH requests. The Dashboard
  rejects these requests with HTTP 400 if they include that field.
- Server, site, and FLARE Console kits now use AES-256 encrypted ZIP files.
  Open the archive with an AES-capable extractor such as 7-Zip and the
  32-character PIN from the download dialog. Update scripts that use
  Info-ZIP ``unzip`` or Python's ``zipfile``, which cannot extract these kits.
- Scripts that download kits must send a PIN of 32 to 128 ASCII letters or
  digits. Other values return HTTP 400.
- Scripts that approve users must send the user's current role and organization
  as ``reviewed_role`` and ``reviewed_organization``. Missing or outdated values
  return HTTP 409.

Dashboard Dependencies Are Optional
-----------------------------------

The base ``nvflare`` package no longer installs Flask or the other Dashboard
web dependencies. Install ``nvflare[dashboard]`` where you run the Dashboard
and ``nvflare[edge-http]`` on HTTP routing-proxy hosts. Docker
builds follow the same split.

Collab API (Technical Preview)
------------------------------

Published calls and group response callbacks normally run one at a time
per receiving object. Use separate objects for independent work that needs
to run in parallel. A handler waiting on a blocking call or advancing a
live result stream can run a nested call or callback before it returns.
Release locks that the nested handler needs before waiting. A timeout can
leave work running on the receiver, so check the outcome before retrying
an operation with side effects.
See :ref:`collab_api`.

Update paths from ``async_aggregation`` to ``response_callbacks`` and run
``job.py``.

Task-Scoped Execution (Opt-In)
------------------------------

Job lifetime remains the default. To opt in, select a supported recipe
and confirm that the site runs a compatible worker launcher. A Slurm
worker can use a Slurm, Process, or Docker coordinator. A Kubernetes worker
requires a Kubernetes coordinator. Local simulation uses job lifetime.

For one external Client API trainer per task, set
``launch_external_process=True`` and ``launch_once=False`` on recipes that
expose these options. This supports single-node ``torchrun``. A job-long
external trainer and attach mode still require job lifetime.

With PyTorch, unfiltered Client Job input hooks receive local tensor
references with metadata and byte sizes. Workers receive memory-mapped
tensors by default. Before enabling either offload option, check the
:ref:`input requirements <task_worker_input_offload>` and
:ref:`result callback requirements <task_result_callbacks>`. See
:ref:`task_scoped_execution` for checkpointing and recovery by launcher.

Internal Renames With Compatibility Aliases
-------------------------------------------

Client terminal reports now use job outcome names. ``REPORT_JOB_FAILURE``,
``JobFailureMsgKey``, and ``process_job_failure`` remain as aliases.
The wire value remains ``report_job_failure``.

Job Clone Deprecation
---------------------

The ``nvflare job clone`` command, the legacy interactive Admin CLI
``clone_job`` command, and the Python FLARE API ``clone_job()`` method are
deprecated in 2.10. They remain functional during the compatibility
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

Remove ``TensorServerStreamer`` and ``TensorClientStreamer``
(``nvflare.app_opt.tensor_stream``) from job configurations and remove calls
to ``Recipe.enable_tensor_streaming()``. These APIs and the ``tensor-stream``
example have been removed. The tensor downloader and disk offload
(``enable_tensor_disk_offload``) remain available.

Flower Integration Requires Flower 1.43 or Later
------------------------------------------------

Flower 1.40 removed the gRPC adapter protocol buffers that the previous
integration used. The integration now uses the Flower HTTP Fleet API and
requires ``flwr>=1.43``. Upgrade Flower on the server and clients before
running Flower jobs. ``FlowerRecipe`` usage is unchanged.

FLARE API Abort of a Starting Job
---------------------------------

In 2.10, :meth:`Session.abort_job<nvflare.fuel.flare_api.api_spec.SessionSpec.abort_job>`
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

New in 2.10 (No Migration Required)
-----------------------------------

- Single sign-on for administrators through ``admin_cert_provider`` with the
  built-in ``step_ca`` provider (optional; off unless configured). Static admin
  startup kits are unchanged and can coexist with provider-backed kits.
- Disk-backed FedAvg and FedProx aggregation (``enable_disk_aggregation``).
- Checkpoint history and final-model evaluation are off by default. To
  include the last aggregate in best-model selection, enable
  ``evaluate_final_model`` only after clients can answer validation requests
  with metrics alone. See :ref:`final model evaluation <user_guide/data_scientist_guide/recipe_api:final model evaluation>`.
- Lightning step-sync clients that already handle validation requests can
  leave ``auto_validate`` off. Keep manual validation for one fit per round.
- Certificate-derived study memberships (optional; registry-based study
  access is unchanged).

Upgrading from 2.8 to 2.9
=========================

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

POC Start Defaults and Repeatable Selection
-------------------------------------------

The documented default behavior of ``nvflare poc start`` is clarified to
reflect the actual runtime behavior: the default start set is the server plus client services, not every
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
repeated participant options is new CLI behavior in 2.9.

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

FLARE API Compatibility Note
----------------------------

In 2.8.0, :class:`NoConnection<nvflare.fuel.flare_api.api_spec.NoConnection>`
subclasses Python's built-in ``ConnectionError`` instead of directly subclassing
``Exception``.

Impact:

- Existing code that catches ``ConnectionError`` will now also catch
  ``NoConnection``.
- Existing code that catches ``NoConnection`` continues to work unchanged.

If your application distinguishes FLARE connection failures from broader OS or
network exceptions, review any broad ``except ConnectionError:`` handlers before
upgrading.

CLI Startup Kit Resolution Change
---------------------------------

In 2.8.0, server-connected CLI commands use a shared
active startup kit registry in ``~/.nvflare/config.conf``. FLARE 2.10 moves it to
``~/.nvflare/config.json``.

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

In 2.8.0, ``nvflare config`` keeps the 2.7.x POC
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

In 2.8.0, study names allow underscores in internal
positions, so names such as ``my_study`` are valid.

Impact:

- ``project.yml`` validation now accepts study names with internal underscores.
- Login and study-scoped authorization paths will accept the same names.

If you maintain external validation or naming policy around study identifiers,
update those checks to match the new rule before upgrading.

Site Log Configuration Restriction
----------------------------------

In 2.8.0, :meth:`Session.configure_site_log<nvflare.fuel.flare_api.api_spec.SessionSpec.configure_site_log>`
and the corresponding ``nvflare system log-config`` path accept only simple
log levels and built-in log modes.

Impact:

- JSON ``dictConfig`` payloads are no longer accepted for site-wide log changes.
- File-path based logging configs are no longer accepted for site-wide log changes.
- Supported values remain the standard log levels plus built-in modes such as
  ``concise``, ``progress``, ``msg_only``, ``full``, ``verbose``, and ``reload``.

If you previously used advanced JSON/file-based configs with
``configure_site_log``, switch to the supported level/mode values before
upgrading. For dict-based or file-path logging, use ``configure_job_log`` on a running job instead.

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
