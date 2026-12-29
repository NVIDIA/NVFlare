.. _recipe_api:

Recipe API Reference
====================

This page is the authoritative reference for the stable Recipe APIs you can
rely on when writing, exporting, and running recipe-based jobs. It also calls
out which generated-job details are internal implementation details rather
than user-facing Recipe APIs. For a runnable introduction, see
:ref:`job_recipe`.

How Recipe Jobs Fit Together
----------------------------

Most recipe scripts use three pieces:

* A concrete recipe, such as ``FedAvgRecipe`` or ``CyclicRecipe``, describes the
  job you want to run. Set its constructor arguments, call Recipe helpers when
  needed, then call ``export()`` or ``execute()``.
* An execution environment, such as ``SimEnv``, ``PocEnv``, or ``ProdEnv``,
  describes where the job runs. Most scripts pass it to ``recipe.execute(env)``.
* A ``Run`` handle, returned by ``recipe.execute(env)``, lets you check the job
  ID, check status, fetch results, or abort the job.

For automation and tooling, ``nvflare recipe list --format json`` returns a
machine-readable recipe catalog. The catalog schema is linked at the end of
this page.

Start With A Concrete Recipe
----------------------------

Start recipe scripts by creating a concrete recipe class. Examples include
``FedAvgRecipe``, ``FedProxRecipe``, ``CyclicRecipe``, ``FedOptRecipe``, ``FedStatsRecipe``, and
the XGBoost recipes listed by ``nvflare recipe list``.

.. deprecated:: 2.10

   ``XGBHorizontalRecipe`` and ``XGBVerticalRecipe`` depend on custom XGBoost
   federated features and are deprecated. Existing APIs remain available in 2.10.
   ``XGBBaggingRecipe`` uses standard XGBoost and remains supported for both
   bagging and cyclic training.

Constructor parameters are public when they are documented in the recipe guide
or returned by:

.. code-block:: shell

   nvflare recipe show <recipe-name> --format json

The base ``Recipe`` type is an implementation base shared by concrete recipes;
it is not a user-facing job constructor. Application entrypoints should import
and instantiate a named concrete recipe rather than importing ``Recipe`` from
``nvflare.recipe.spec`` or passing around its generated job. The public
constructor surface is the documented constructor of each concrete recipe.

Recipe documentation and the lower-level :ref:`fed_job_api` documentation are
intentionally separate. Use recipes for supported high-level workflows. Use
``FedJob`` when implementing an advanced workflow that requires arbitrary
component placement or custom job construction, and keep that assembly behind
a dedicated recipe when exposing a reusable high-level entrypoint.

Final model evaluation
----------------------

Clients commonly evaluate the incoming global model before local training.
In N FedAvg rounds, clients score the initial model and the first N-1 aggregates.
The last aggregate can be the best model, but no training round sends it back to
clients for scoring. In Cyclic training, clients see different weights within
each relay. Comparing their training scores cannot tell you how the last model
performs across sites.

Set ``evaluate_final_model=True`` to add one evaluation-only broadcast after
training. For example, with FedAvg::

   recipe = FedAvgRecipe(
       name="training",
       model=model,
       min_clients=2,
       num_rounds=3,
       train_script="client.py",
       evaluate_final_model=True,
       final_evaluation_timeout=600,
   )

The server sends the final in-memory weights in a single ``validate`` task to
the clients targeted in the last training round. There is no additional training
or weight aggregation. If FedAvg stops early, the task uses the last update
even if the latest checkpoint holds an earlier model. If all updates were
skipped, there is no final evaluation.

The following recipes support the option.

* PyTorch, TensorFlow, NumPy and scikit-learn FedAvg, including PyTorch FedProx
  and FedCE and NumPy logistic regression (``FedAvgLrRecipe``).
* PyTorch and TensorFlow FedOpt, which evaluate the weights after the server optimizer step.
* PyTorch FedAvg with homomorphic encryption (``FedAvgRecipeWithHE``). Clients use
  the same decryption filter for training and validation. The recipe's encryption
  filter for training updates does not encrypt validation metrics.
* PyTorch and TensorFlow SCAFFOLD, which send only model weights for validation.
  Handle evaluation before reading training controls or updating control variates.
* Cyclic, including PyTorch and TensorFlow. After a successful last relay, every
  distinct site in its target list scores the same final weights once. A timed-out
  or cancelled last relay skips evaluation. Only the final broadcast supplies a
  comparable global score for selection.

PyTorch FedOpt and FedAvg with homomorphic encryption use ``ScatterAndGather``.
You can also enable the option directly on that controller. Training can finish
a round after reaching ``min_clients``, but final selection requires valid metrics
from every client targeted in the last round. Swarm Learning uses a separate
workflow and does not support this option.

This option defaults to ``False`` for compatibility with train-only scripts.
Clients must handle ``flare.is_evaluate()`` and return an ``FLModel`` containing
metrics only. Use a loop such as ``while flare.is_running()`` so the script
stays available after the last training request. Guard training code
with ``flare.is_train()`` and keep evaluation free of training-state updates.
For example, after applying the received global weights::

   if flare.is_evaluate():
       accuracy = evaluate(model, validation_loader)
       flare.send(flare.FLModel(metrics={"accuracy": accuracy}))
       continue

Each client must report the selector's configured ``key_metric``. The SCAFFOLD,
FedOpt, FedAvg with HE, Cyclic and logistic regression recipes use ``accuracy``.
``IntimeModelSelector`` applies its client weighting and min/max policy to those
metrics and selects the final model as best only when it improves the selected
score. A persistor supporting best-model events, such as the default PyTorch
persistor, then saves the best checkpoint. This allows a one-training-round run
to produce a best checkpoint with a compatible persistor. TensorFlow and NumPy
default persistors save the latest weights. The metrics summary records the
selection without a separate best checkpoint.
The final evaluation does not overwrite the final model with client weights.

``final_evaluation_timeout`` is a positive integer in seconds (default 6000).
Aborted, missing, failed, stale, or weight-bearing validation replies cannot
promote the final model. A reply that sets ``current_round`` must use the round of
the received model. The client API fills it in when omitted. If any targeted client does not
return valid metrics, the server logs a warning that names those clients and skips
best-model selection for the final model. The checkpoints saved during training
are unchanged, and the missing metrics do not by themselves fail the job.

The usual runtime checks still apply during final evaluation and can abort the job.
Examples are a disconnect that leaves fewer clients than the job's required minimum
(with ``min_clients`` equal to the number of enrolled clients, any disconnect), and
a client that has no executor for the ``validate`` task.

The job still has N training rounds. The evaluation request uses
``current_round=N`` for a run starting at zero, while ``total_rounds`` remains N.
Use the task type to distinguish evaluation from training. Best-selection
metadata uses that final model round, and ``metrics_summary.json`` reports
per-client final metrics separately under ``final_model_evaluation``. Its
``final_aggregated_metrics`` field continues to describe the training-round
metrics, which may evaluate an earlier incoming model.

Explicit cross-site evaluation helpers remain separate workflows and may
perform additional evaluations. With ``NumpyFedAvgRecipe``, enabling
``evaluate_final_model`` makes the client script answer cross-site validation
tasks too. The recipe omits the synthetic ``NPValidator``.

Best and final checkpoints
--------------------------

Standard FedAvg recipes configure ``IntimeModelSelector`` by default, using
``key_metric="accuracy"`` and maximizing it unless another direction is configured.
Clients must report the corresponding validation metric. With the default
PyTorch persistor and ``stop_cond=None``, the checkpoints have different purposes:

* ``FL_global_model.pt`` holds the latest saved global model and, after normal
  completion, the final aggregate.
* ``best_FL_global_model.pt`` holds the global model selected using the reported
  validation metrics. A best checkpoint is written only when selection succeeds.

In the usual evaluate-before-training client loop, the reported metrics describe
the global model received at the start of a round. They do not describe the new
aggregate produced after that round. The selector skips round zero because its
metrics describe the initial model, before any federated aggregation.

By default, a one-round run can produce ``FL_global_model.pt`` without producing
``best_FL_global_model.pt``. In longer runs, the last round's metrics still
describe the preceding global model. Set ``evaluate_final_model=True`` to let
the selector consider the final aggregate as well. A separate cross-site
evaluation reports performance without updating the training-time selector.

With ``stop_cond`` configured, FedAvg saves only models that improve its stopping
metric, so ``FL_global_model.pt`` can retain an earlier aggregate rather than the
last aggregate produced.

Model checkpoint history
------------------------

Model-saving recipes accept ``keep_model_history=False`` and
``model_history_interval=1``. Enable history to keep native round checkpoints
without writing a callback or a custom persistor::

   recipe = FedAvgRecipe(
       name="training",
       model=model,
       min_clients=2,
       train_script="client.py",
       keep_model_history=True,
       model_history_interval=5,
   )

This retains history at rounds 5, 10, 15, and so on, when the workflow calls its
persistor. The interval must be a positive integer. With history disabled, the
interval has no effect. The latest and best checkpoint behavior is unchanged.
FLARE's internal round indices start at zero; history filenames start at one.
For the default PyTorch persistor, files are placed beside the latest model::

   FL_global_model.pt
   best_FL_global_model.pt
   model_history/
       round_000005_FL_global_model.pt
       round_000010_FL_global_model.pt

The same options are exposed by the model-saving FedAvg family, Cyclic,
FedOpt, SCAFFOLD, Swarm Learning, and NumPy logistic-regression recipes. Built-in
persistors write their native formats: PyTorch checkpoints, safetensors, TensorFlow
weights, NumPy arrays, or joblib parameters.
Swarm history is retained at the sites that persist models.

History follows the workflow's persistence calls. A workflow that saves only at
selected rounds or only on improvement does not create history for other rounds.
For the scikit-learn persistor, enabling history can write intermediate round
snapshots even when its latest-file policy writes only the final model.
History files are not automatically added to cross-site evaluation inventories.
All selected checkpoints are retained; account for the additional storage use.
Enabling history requires a persistor that implements ``save_model_history``.
The recipe checks for a compatible persistor at export or run time.
Evaluation-only and external-executor recipes without a shared model persistor
do not expose these options.

History adds the ``nvflare.app_common.widgets.model_history.ModelHistory``
component to the job. It is in the default component allow list. Sites with an
explicit ``class_allow_list``, including startup kits provisioned by an earlier
release, must add it before running non-BYOC jobs with history enabled.

PyTorch persistor conversion
----------------------------

``PTFileModelPersistor`` defaults to ``allow_numpy_conversion=False``. It keeps
PyTorch tensors, including their dtype, without requiring a conversion flag.
The PyTorch ``FedAvgRecipe`` selects PyTorch exchange by default for its built-in
persistor and for a supplied tensor-preserving ``PTFileModelPersistor``::

   from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor
   from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe

   persistor = PTFileModelPersistor(
       source_ckpt_file_full_name="/models/initial.pt",
   )
   recipe = FedAvgRecipe(
       name="training",
       min_clients=2,
       train_script="client.py",
       model_persistor=persistor,
   )

To request NumPy conversion, explicitly pass ``allow_numpy_conversion=True`` to
the persistor. When the recipe exchange format is omitted, that choice also
selects NumPy exchange. An explicit ``server_expected_format`` takes precedence
for client exchange; it does not rewrite a supplied persistor's conversion
policy. The recipe leaves supplied persistors unchanged, including when they
are reused by another recipe. For a recipe-created persistor, an explicit NumPy
exchange format also configures NumPy conversion.

The server sends weights in each site's declared exchange format. For example,
a site can request NumPy exchange while its PyTorch training script continues
to receive tensors. The server converts updates back to the model's format
before aggregation. When a custom aggregator returns NumPy arrays, PyTorch
sites receive tensors again in the next round. The server applies the same
per-site exchange settings when sending checkpoints for validation.

The Job API adds the ``nvflare.app_opt.pt.model_exchange.PTModelExchange``
server filter for format mismatches and custom aggregation with
``PTFileModelPersistor``. The default component allow list includes this filter.
Sites with an explicit allow list must include it for non-BYOC jobs that use it.

Other custom persistor types retain their existing NumPy exchange fallback
unless an exchange format is supplied. Disk aggregation continues to require
PyTorch exchange and uses its own persistor. Standalone ``PTFileModelPersistor``
use also preserves tensors by default. This changes the previous NumPy default;
see the migration guide for callers that require NumPy arrays.

Recipe Execution
----------------

All concrete recipes support the common execution surface:

``recipe.export(job_dir, server_exec_params=None, client_exec_params=None, env=None)``
   Export the current recipe definition as a deployable NVFlare job directory.
   If ``env`` is supplied, the recipe can apply environment-specific processing
   before export. Execution parameter dictionaries become part of the job
   definition and must not contain secret values; see :ref:`recipe_secrets`.

``recipe.execute(env, server_exec_params=None, client_exec_params=None)``
   Execute the current recipe definition through an execution environment and
   return a ``Run`` handle. Execution parameter dictionaries must not contain
   secret values. When the Python process receives the Recipe export flags,
   ``execute`` exports instead of submitting:

   .. code-block:: shell

      python job.py --export --export-dir /tmp/nvflare/job

   Recipe scripts reserve ``--export`` and ``--export-dir``. NVFlare consumes
   these arguments during module import, before the script's argument parser
   runs, and emits a warning identifying them as system-level arguments. Recipe
   scripts should not redeclare these options or add aliases such as
   ``--export_config`` or ``--export_dir``. For ordinary Recipe scripts, call
   ``execute`` for both paths and let the system-level arguments select export
   instead of execution. Keep an explicit export path only when constructing
   the execution environment requires deployment artifacts that job export
   itself does not need.

``nvflare.recipe.is_export_requested()``
   Return whether Recipe consumed ``--export`` when the package was imported.
   The recorded decision does not change when ``sys.argv`` changes later. Use
   this accessor when script validation needs to distinguish export from
   execution, without redeclaring the reserved export flags.

``recipe.run(env, server_exec_params=None, client_exec_params=None)``
   Submit directly through the environment and return a ``Run`` handle. Most
   user examples should use ``execute`` so export flags continue to work.
   Execution parameter dictionaries must not contain secret values.

Recipe helpers mutate the recipe object. Call helpers before ``export()`` or
``execute()`` for the job you are about to create. After a job has been
exported or submitted, later helper calls do not change that already-created
job; they only affect future exports or runs from the same recipe object.

Recipe Customization Helpers
----------------------------

Recipes already provide public helpers for common generated-job customization.
Use these helpers instead of editing generated configuration files by hand.

Config helpers:

``recipe.add_client_config(config, clients=None)``
   Add top-level generated client app configuration parameters. If ``clients``
   is omitted, the config applies to all generated client apps. The dictionary
   is stored in clear text and must not contain secret values. For
   ``execution_lifetime`` selection, eligible recipes, and application-state
   requirements, see :ref:`recipe_execution_lifetime`.

``recipe.add_server_config(config)``
   Add top-level generated server app configuration parameters. The dictionary
   is stored in clear text and must not contain secret values.

These config helpers are for documented top-level configuration knobs such as
timeouts and streaming chunk sizes. They are not a component-placement API; do
not use them to replace generated ``components``, ``workflows``, or
``executors`` lists.

File packaging helpers:

``recipe.add_client_file(file_path, clients=None, *, dest_dir=None)``
   Bundle a file or directory into generated client app packages.

``recipe.add_server_file(file_path, *, dest_dir=None)``
   Bundle a file or directory into the generated server app package.

By default, adding a directory copies its contents directly into ``custom``.
To preserve an importable package root, set ``dest_dir`` to its package name::

   recipe.add_client_file("src/my_package", dest_dir="my_package")
   recipe.add_server_file("src/my_package", dest_dir="my_package")

Both calls produce ``custom/my_package/`` with nested source files and resources
intact. ``dest_dir`` must be relative and must not contain ``..`` path segments.
Directory copies into ``custom`` exclude ``__pycache__``, ``*.pyc``, and ``*.pyo``;
this also applies when ``dest_dir`` is omitted. Explicitly added individual files
are copied as requested.

With ``dest_dir`` omitted, Python file export performs best-effort discovery of
locally resolvable imports and includes discovered modules in the same target
app. An explicit ``dest_dir`` copies the supplied file or directory as a resource
without scanning imports; include all required dependencies yourself.

For a registered Python entry script, discovery follows the module names used
by its imports:

* An **unqualified absolute import**, such as ``import helper`` or
  ``from helper import Helper``, names the top-level module ``helper``. For a
  top-level script or a script in a flat directory without ``__init__.py``, the
  exporter searches the script's directory before the project source root and
  recursively scans local modules it finds.
* A **package-qualified absolute import**, such as ``import pkg.helper`` or
  ``from pkg.helper import Helper``, explicitly names ``pkg/helper.py``. Use
  this form for a package sibling when the entry script is registered with a
  package-qualified path such as ``pkg/client.py``.
* An **explicit relative import**, such as ``from .helper import Helper``,
  requires package execution context and may not work when an entry script is
  executed by file path.

Discovery is not a dependency declaration mechanism: it may not resolve every
import, and a module discovered for a client app is not propagated to the
server app.

Add shared modules to every app that imports them or deserializes types defined
in them. Keep the source package layout consistent with the fully qualified
module name. For example, for ``custom_enum.CustomEnum``::

   recipe.add_client_file("custom_enum.py")
   recipe.add_server_file("custom_enum.py")

Add imported dependencies the same way when they are also required by both app
types.

Helpers that accept ``clients`` target specific generated client apps. This
requires per-site client apps: call ``set_per_site_config`` immediately after
constructing a recipe that supports it. The recipe prepares those apps before
applying the first client-targeted helper, and each name in ``clients`` must
match a configured per-site client app. With the default all-clients topology,
targeted calls raise an error rather than silently dropping the change from the
generated job, and unknown site names raise an error rather than deploying a
bare app to that site.

Filter helpers:

``recipe.add_client_input_filter(filter, tasks=None, clients=None)``
   Add a client-side input filter for incoming task data from the server.

``recipe.add_client_output_filter(filter, tasks=None, clients=None)``
   Add a client-side output filter for outgoing task results to the server.

``recipe.add_server_input_filter(filter, tasks=None)``
   Add a server-side input filter for incoming task results from clients.

``recipe.add_server_output_filter(filter, tasks=None)``
   Add a server-side output filter for outgoing task data to clients.

Shared helpers:

``recipe.add_decomposers(decomposers)``
   Register decomposers on the generated server and client app packages.

``recipe.enable_log_streaming(*file_names)``
   Add the default Recipe log-streaming components. If no file names are given,
   the recipe streams ``log.json``.

Utility helpers:

``add_experiment_tracking(recipe, tracking_type, tracking_config=None, client_side=False, server_side=True, clients=None)``
   Add supported experiment tracking receivers such as TensorBoard, MLflow, or
   Weights & Biases. With ``client_side=True``, ``clients`` limits which sites
   receive the client-side receiver; call once per site with different
   ``tracking_config`` values for per-site tracking destinations. For MLflow,
   omitting ``tracking_config`` uses local storage and defaults the experiment
   name to ``<recipe-name>-experiment``. The run-name suffix defaults to
   ``<recipe-name>-Server`` for server-side tracking and
   ``<recipe-name>-Client`` for client-side tracking. Keep tracking credentials
   in the executing site's environment or mounted secret files; never put them
   in ``tracking_config``.

``add_cross_site_evaluation(recipe, submit_model_timeout=600, validation_timeout=6000, participating_clients=None)``
   Add cross-site evaluation to a training recipe when the recipe/framework
   supports it.

``add_final_global_evaluation(recipe, participating_clients=None, validation_timeout=6000)``
   Add a final evaluation of a PyTorch recipe's persisted global model without
   asking clients to submit their local models.

.. _recipe_per_site_and_metadata:

Per-Site And Metadata Helpers
-----------------------------

For NVFlare 2.9, the public Recipe configuration surface also includes:

``set_per_site_config(recipe, config)``
   Provide non-empty, site-keyed, recipe-specific configuration. Call it once,
   immediately after recipe construction and before client customizations. Each
   concrete recipe interprets the site dictionaries for its own workflow.
   Built-in FedAvg, FedEval, and XGBoost recipes require at least ``min_clients``
   entries, and reserved targets such as ``server`` and ``@ALL`` are not site
   names. The helper validates and stores the mapping; the recipe creates its
   client apps once, immediately before the first client customization or before
   export or execution. Built-in FedAvg recipes and ``FedEvalRecipe`` create one
   app per configured site; without per-site configuration, they create the
   default ``@ALL`` client app at that preparation point. Nested values become
   part of the job definition and must not contain secret values.

   FedAvg recipes accept ``train_script``, ``train_args``,
   ``launch_external_process``, ``command``, ``framework``,
   ``server_expected_format``, ``params_transfer_type``, ``launch_once``, and
   ``shutdown_timeout`` in each site's dictionary. ``FedEvalRecipe`` accepts the
   corresponding ``eval_script`` and ``eval_args`` fields plus its launch,
   command, and exchange-format overrides. XGBoost recipes require a
   ``data_loader`` for every site; bagging also accepts ``lr_scale``. They add
   their required data loader and executor components directly to each
   configured site.

   Where present, the deprecated ``per_site_config=...`` constructor argument
   delegates to this helper and emits ``FutureWarning``. New code should call
   ``set_per_site_config``.

``recipe.configured_sites()``
   Return top-level site names from applied per-site config. This method does
   not infer sites from metadata, indicate that sites are connected, validate
   production enrollment, or replace the execution environment.

``set_recipe_meta(recipe, key, value)``
   Set selected generated job metadata by ``JobMetaKey``. The accepted keys are
   exactly the members of
   :data:`nvflare.apis.job_def.USER_SETTABLE_JOB_META_KEYS`. Not settable
   through this helper: runtime/submission metadata managed by NVFlare
   internals, keys with dedicated constructor fields (``min_clients``,
   ``mandatory_clients``), and ``study``, which the server assigns from the
   admin session at submission. Set constructor fields through a concrete
   recipe constructor that exposes them, and select the study through ``PocEnv``
   or ``ProdEnv``. Metadata is stored in clear text and must not contain secret
   values. Raw strings and other ``JobMetaKey`` values are rejected.

   Accepted key and value shapes are:

   * ``JobMetaKey.RESOURCE_SPEC``: a dict of per-site resource requirements,
     keyed by site name with dict values.
   * ``JobMetaKey.JOB_LAUNCHER_SPEC``: a dict of per-site launcher
     requirements, keyed by site name with dict values.
   * ``JobMetaKey.SCOPE``: a string job-scope name.
   * ``JobMetaKey.CUSTOM_PROPS``: a dict of nested custom metadata.

   Dict values and nested dictionary or list contents must be JSON-serializable.
   Dictionary keys are coerced to strings as they appear in ``meta.json``, and
   non-finite floating-point values such as ``NaN`` and ``Infinity`` are
   rejected.

Repeated metadata calls for the same key replace that key's previous helper
value. Different metadata keys accumulate. Keys that overlap a dedicated
constructor field are rejected rather than given precedence; for accepted
keys, the helper value is what appears in the generated ``meta.json``
(metadata merges last). When ``RESOURCE_SPEC`` overrides per-site resource
specs on the generated job, a warning is emitted for specs already registered
when the helper is called, but specs added afterwards are overridden without
one.

Metadata helpers do not validate runtime resource availability, production
enrollment, or whether named sites are present for a run. Deployment through
the execution environment determines which sites are present.

.. _recipe_secrets:

Keeping Secrets Out Of Recipe Parameters
----------------------------------------

Recipe parameters are part of the job definition, not a secret transport.
Values supplied through recipe constructors and mutating helpers can be
serialized in clear text into generated configuration files. This includes
``train_args``, ``task_args``, ``eval_args``, ``per_site_config``, task data and
metadata, server/client config override dictionaries, execution parameters,
recipe metadata, tracking configuration, and dictionaries passed to
``add_client_config`` / ``add_server_config``. These values must **never**
contain actual passwords, API keys, access tokens, private keys, or other
credentials.

This contract applies to nested strings too, not just top-level parameter
values. A secret's environment-variable name, a reference placeholder, or the
path to a mounted secret file is configuration and can be supplied. The secret
value itself must remain at the executing site.

To catch mistakes, recipes scan their current parameters before export or run
with heuristics (well-known token formats, password-like flag and key names,
high-entropy strings) and emit a
``nvflare.recipe.secrets.PotentialSecretWarning`` when a value looks like an
actual secret. ``recipe.export()`` additionally scans the generated config
files of the exported job. The scan is best-effort: it neither finds
every possible credential nor makes a supplied value safe. Absence of a
warning does not prove that a parameter is safe. Investigate each warning and
keep any actual secret at the site, using a reference only at a supported
runtime boundary; use the standard
``warnings.filterwarnings`` machinery only after establishing that a finding
is a false positive. NVFlare emits detector warnings from a synthetic source
location so Python's warning formatter cannot echo a user source line that
contains the flagged value. A valid reference in a known unsupported parameter
emits ``UnsupportedSecretRefWarning`` instead of being silently accepted.

There are two supported ways to make a secret available at runtime:

* **Read it from the site environment (preferred).** Set an environment
  variable or mount a secret file (for example, a Kubernetes Secret volume) on each site,
  and read it inside your training script with ``os.environ`` or by opening
  the mounted file. Nothing secret ever enters the job definition. Passing a
  *path* to a mounted secret file in a recipe parameter is fine -- the path
  is not the secret.

* **Use a secret reference at a supported runtime boundary.** Put a placeholder
  in a supported recipe value instead of the actual secret. Use ``secret_ref``
  for an environment variable and ``secret_file_ref`` for a file containing
  the secret:

  .. code-block:: python

     from nvflare.recipe.secrets import secret_file_ref, secret_ref

     recipe = FedAvgRecipe(
         ...,
         train_args=f"--epochs 5 --api-key {secret_ref('MY_API_KEY')}",
     )
     recipe.add_client_config(
         {"service_password": secret_file_ref("/var/run/secrets/service/password")}
     )

     # In site-side component code:
     from nvflare.utils.configs import get_client_config_value

     service_password = get_client_config_value(fl_ctx, "service_password")

  The exported job contains only ``${secret:MY_API_KEY}`` and
  ``${secret:file:/var/run/secrets/service/password}``. References resolve only
  at these explicit runtime boundaries:

  * Command arguments consumed by NVFlare's task script runner or subprocess
    launcher. This includes recipe ``train_args``, ``task_args``, ``eval_args``,
    and ``script_args`` when those arguments use these runners. NVFlare expands
    ordinary configuration variables first, tokenizes the command, and then
    resolves each reference immediately before the script or process starts.
    Resolving after tokenization keeps a secret containing spaces in one
    argument. The subprocess launcher rejects references in command strings for
    directly invoked or leading-``env``-wrapped ``sh``/``bash`` and PowerShell.
    This is a targeted safeguard, not a general code-interpreter detector. Never
    put a reference in any argument another program will parse as code, including
    another shell, a shell hidden behind a different wrapper, or ``python -c``.
    Pass the secret through the child environment or read it from a mounted file
    inside the invoked command instead.

  * Values explicitly read from a runtime job JSON file with
    ``get_job_config_value``, ``get_client_config_value``, or
    ``get_server_config_value``. Typically, a recipe adds a top-level value with
    ``add_client_config`` or ``add_server_config`` and site-side code reads it
    through the matching specialized getter. References in nested string values
    resolve recursively when the value is read; dictionary keys are not resolved.
    These raw-file helpers do not expand ordinary placeholders such as
    ``{SITE_NAME}``, so do not combine those placeholders in a value consumed
    this way. Internal client-launcher timeout/count overrides are copied into a
    subprocess runtime config and therefore reject secret references instead of
    resolving them. Use references for values that site component code reads
    directly through these getters.

  Arbitrary component constructor arguments, job metadata, packaged custom
  files, and other job artifacts keep references as placeholders and are not
  secret delivery mechanisms. Read the site environment or mounted file inside
  user code for those cases. In particular, Flower ``extra_env`` and
  ``run_config`` values do not support secret references.

  If an environment variable or file is unavailable, the config getter or
  script/process launch fails with an error that identifies the missing
  reference but never includes a secret value. Resolved values exist only in
  runtime memory and are not written back to generated job configuration.

Environment variables must be set in the environment of the server or client
job process that uses the reference. For native-process POC and production
deployments, this can be the environment inherited by that process. Docker and
Kubernetes job containers do not automatically inherit arbitrary host shell
variables or host mounts: configure the launcher/container spec to inject the
variable or mount the file into the actual job container. A referenced file
must exist at the same whitespace- and brace-free path inside the consuming process or
container and should be readable only by that identity.

For Kubernetes, project a Secret key into the job container as an environment
variable or mounted file, then use the corresponding reference helper. The
Recipe API does not query a Kubernetes Secret directly by Secret name and key.

Note that with external-process execution, command-line arguments (including
resolved secret references) are visible to local process listings on the
executing site, as with any command-line tool. Reading the secret from the
environment or mounted file inside the training script avoids this too. Code
and configured components must also avoid printing resolved values: reference
resolution keeps values out of the exported job but cannot sanitize output
produced by user code.

Threaded simulation runs in-process client scripts concurrently and shares the
process-global ``sys.argv`` and environment. Use external-process execution for
secret-bearing command arguments in the simulator, or preferably read a
site-local secret directly inside code, rather than relying on in-process
per-client argument isolation.

.. _recipe_execution_environments:

Execution Environments
----------------------

Most scripts pass an environment to ``recipe.execute(env)``. Built-in
environments include ``SimEnv``, ``PocEnv``, and ``ProdEnv``.

Their public constructor signatures are:

.. code-block:: python

   SimEnv(
       *, num_clients=0, clients=None, num_threads=None, gpu_config=None,
       log_config=None, workspace_root="/tmp/nvflare/simulation", extra=None
   )
   PocEnv(
       *, num_clients=2, clients=None, gpu_ids=None, use_he=False,
       docker_image=None, project_conf_path="", username="admin@nvidia.com",
       study="default", extra=None
   )
   ProdEnv(
       startup_kit_location, login_timeout=5.0,
       username="admin@nvidia.com", study="default", extra=None
   )

``SimEnv`` requires either a positive ``num_clients`` or a non-empty ``clients``
list; if both are supplied, their sizes must match. ``num_threads`` controls
simulated client worker-process concurrency. ``gpu_config`` assigns GPU IDs,
``log_config`` selects logging configuration, and ``workspace_root`` selects
the simulation artifact root.

``NVFLARE_SIMULATOR_WORKSPACE_ROOT`` is a process-level orchestration override.
When set, it takes precedence over ``workspace_root`` (including an explicitly
supplied value), and ``SimEnv`` emits ``RuntimeWarning`` if it changes the
configured path. Normal Recipe applications should leave the variable unset
and configure ``workspace_root`` directly.

``PocEnv`` runs server and clients as separate local processes. ``clients``
selects explicit site names; ``gpu_ids`` assigns client GPUs; ``use_he`` enables
homomorphic encryption; and ``docker_image`` selects the SP/CP image for Docker
POC mode. Jobs in Docker POC mode specify their SJ/CJ image in recipe launcher
metadata. When ``project_conf_path`` is supplied, its project definition takes
precedence over client-count and Docker preparation options.

Each ``PocEnv`` instance creates a unique Recipe-owned workspace beside the
workspace configured for the reusable ``nvflare poc`` CLI workflow. The CLI
workspace is never replaced by Recipe provisioning. A ``PocEnv`` owns one
provisioning lifecycle and cannot be reused after provisioning begins; create a
new instance for another deployment. Pass ``clean_up=False`` to
``Run.get_result()`` to retain the Recipe workspace for inspection.
``Run.abort()`` aborts the job without stopping the environment, so executing
again with that same ``PocEnv`` raises. Call ``Run.get_result()`` or
``PocEnv.stop()``, then create a new environment for the next execution.
File isolation does not isolate configured server ports. Before starting local
processes, ``PocEnv`` checks those ports and rejects resources already in use.
Docker Recipe deployments use unique per-workspace container and network names,
so a deployment that loses a concurrent port race cannot observe or stop the
other deployment's containers. The local port probe is also used for a local
Docker daemon; for a remote ``DOCKER_HOST`` or Docker context, daemon-side
startup and readiness checks are authoritative because local loopback is a
different host. ``PocEnv`` also refuses to start while the configured CLI POC
deployment is running; stop that deployment with ``nvflare poc stop`` first. If
failure cleanup cannot be verified, the raised error identifies the unique
Recipe workspace for manual cleanup. Other deployments do not scan or delete
retained Recipe workspaces.

``ProdEnv`` submits through an admin startup kit. ``login_timeout`` must be
positive, and ``username`` selects the admin identity. ``PocEnv`` and
``ProdEnv`` use ``study`` to select the submission context; see
:ref:`multi_study_guide` for named-study configuration.

Most recipe scripts do not call environment methods directly. They are listed
here for anyone implementing an execution environment.

``deploy(job) -> str``
   Deploy the job produced by the recipe and return a job ID.

``get_job_status(job_id) -> Optional[str]``
   Return the current job status when supported.

``abort_job(job_id) -> None``
   Request that a running job stop.

``get_job_result(job_id, timeout=0.0) -> Optional[str]``
   Return the result workspace path when the job has completed, or ``None`` if
   the result is not ready or not supported.

``stop(clean_up=False) -> None``
   Stop environment resources and optionally clean up temporary workspaces.

These methods are primarily for environment implementers. User code
should prefer ``recipe.execute(env)`` over calling an environment directly.

Run Handles
-----------

``recipe.execute`` and ``recipe.run`` return a ``Run`` object when the job is
submitted. ``Run`` exposes:

``run.get_job_id()``
   Return the environment job ID.

``run.get_status()``
   Return the latest status when available.

``run.get_result(timeout=0.0, clean_up=True)``
   Wait for the result, cache the final status/result, stop the environment,
   and return the result workspace path when available.

``run.abort()``
   Request that the environment abort the running job.

Following a Run
---------------

Recipe execution prints the job name before deployment. Simulation also prints
the resolved client count; POC and production print status changes while the job
runs.

The simulator continues to use ``concise`` logging by default, preserving the
existing timestamped application-log view. Select ``progress`` for focused
training rounds and metrics in deep-learning, traditional-ML, Swarm, cyclic,
and XGBoost jobs, evaluation progress, or workflow phases for federated
statistics, PSI, and survival analysis. Warnings and errors remain visible:

.. code-block:: bash

   python job.py --log_config progress

Named logging levels and custom JSON configuration files are also accepted.
Simulation validates its effective logging selector immediately before deployment,
before creating a workspace or starting processes. Invalid command-line or inherited
environment selectors produce usage errors; invalid explicit ``SimEnv(log_config=...)``
values raise ``ValueError`` at deployment. Help and export-only workflows do not
validate runtime logging. Scripts may prepare a logging JSON file or repair an
inherited ``FL_LOG_LEVEL`` after importing Recipe and before deployment.

Detailed diagnostic records remain in ``log.txt`` and ``log.json``. To show full
diagnostics on the console, run:

.. code-block:: bash

   python job.py --log_config full

For custom workflows using ``MetricsArtifactWriter``, client contributions can place a current post-training metric
mapping, such as ``{"auc": 0.85}``, in ``AppConstants.PROGRESS_METRICS``. The writer uses that mapping for progress
display and records it separately as per-site ``progress_metrics`` in metric artifacts. The per-site ``metrics`` values
retain their aggregation or evaluation phase, without changing the incoming-model meaning of ``INITIAL_METRICS`` used by
model-selection components.

Recipe consumes ``--log_config`` as a system argument before the script's own
argument parser. The ``concise``, ``progress``, ``msg_only``, ``full``, and
``verbose`` modes are supported. The separate ``nvflare simulator`` command continues to use
``-l`` or ``--log_config``. See :ref:`logging_configuration` for the mode and file
details.

POC and production use the same focused presentation when ``progress`` is
selected and the updated server is available. Live remote progress is a recent
preview from a bounded server ``log.json`` tail, with a bounded ``log.txt``
fallback. It does not grant access to client machines or reconfigure running
services. After completion, use the logs in the downloaded result. An authorized
operator can also run ``nvflare job logs <job_id>`` for server logs and for client
logs that were already streamed to the server. Other retained service or client
logs require authorized access to the corresponding site. See
:ref:`job_cli` for log retrieval and client-log streaming details.

End-of-Run Summary
------------------

``run.get_result()`` waits for the result, records the final status, stops the
environment, and returns the result workspace path when one is available. It also
prints a ``RUN SUMMARY`` containing:

* the completed, failed, or not-scheduled status and elapsed time;
* up to ten recorded rounds of aggregated training metrics;
* cross-site model-evaluation results when present; and
* locations of model, statistics, metric, evaluation, and log artifacts.

The summary reads existing artifacts and does not load model weights or change
metric values. Missing, malformed, oversized, or custom-layout artifacts do not
prevent result retrieval. Metric tables are bounded; inspect the referenced
artifacts for complete values.

A failed job can still return a workspace. Failure output summarizes available
errors, affected sites, application code locations, and log paths. Full tracebacks
remain in the site logs. POC and production can include client details only when
those logs were already streamed to the server; the summary does not enable log
streaming or contact clients.

Use ``run.get_result(clean_up=False)`` to retain environment files for inspection.
If cleanup removes a workspace, the output states that it is no longer available.
Repeated calls return the cached result without printing the summary again.

What You Can Rely On
--------------------

You can rely on documented concrete recipe constructor parameters, documented
Recipe methods, documented helper functions, ``ExecEnv`` methods, ``Run``
methods, and documented JSON fields from ``nvflare recipe`` commands.

The following are internal details and should not be used in recipe scripts:

* private attributes, including attributes whose names start with ``_``;
* generated job internals and nested generated job objects;
* the internal generated job attribute of a recipe;
* direct mutation of generated metadata dictionaries;
* generated deploy-map internals;
* internal fields used by Recipe helpers.

If a workflow needs arbitrary component placement that is not covered by a named
Recipe helper, use the lower-level Job API workflow or add a new named Recipe
helper for the repeated pattern.

Recipe Catalog JSON
-------------------

``nvflare recipe list --format json`` returns a machine-readable list of the
available recipes. The structure of a successful response is stable and
described by
:download:`recipe_catalog.schema.json <../../schemas/recipe_catalog.schema.json>`;
tools that discover recipes can rely on the fields documented there.

``nvflare recipe list --schema`` describes the command-line arguments for the
command. It is not the same as the catalog output schema.
