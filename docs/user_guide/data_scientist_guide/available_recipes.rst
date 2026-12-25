.. _available_recipes:

##################
Available Recipes
##################

NVFlare provides a variety of pre-built recipes for common federated learning algorithms and workflows.
Recipes are high-level, declarative APIs that simplify job configuration and execution.

.. contents:: Table of Contents
   :local:
   :depth: 2

Before You Start
================

This page is a catalog of available recipe classes and short starting snippets.
For model input formats, checkpoint behavior, and execution environments, see
:ref:`job_recipe`. For common Recipe methods, helpers, and stable API behavior,
see :ref:`recipe_api`.

.. important::

   Recipe arguments and helper configuration become part of the generated job
   definition. Never put an actual password, token, API key, private key, or
   other credential in any recipe parameter, including nested dictionaries.
   Keep secrets in site environment variables or mounted secret files. Use
   ``secret_ref`` or ``secret_file_ref`` only at supported runtime boundaries;
   otherwise read the secret directly inside your training code. See
   :ref:`recipe_secrets` for the supported locations.

.. _recipe_execution_lifetime:

Client Execution Lifetime
=========================

NVFlare 2.10 adds task-scoped execution options. The default, job-scoped
execution (``execution_lifetime="job"``), keeps client compute alive across
tasks. With task-scoped execution (``execution_lifetime="task"``), each client
task attempt runs in a fresh worker on a configured Kubernetes or Slurm site.
The server workflow and its aggregation state continue across rounds.
Configuration and diagnostic messages also use *job lifetime* and *task lifetime*
for these modes.

Use task-scoped execution when releasing worker memory between tasks is worth
the repeated process startup, data loading, and checkpoint I/O. Use job-scoped
execution to retain that state in memory. Both settings support GPU training.

Restarting workers adds overhead. The site backend manages CPU and GPU
allocation independently of the recipe's lifetime choice.

For site prerequisites, worker and coordinator budgets, checkpoint handling,
and a submission walkthrough, see :ref:`task_scoped_execution`.

The table below lists how to select task-scoped execution for the built-in
recipe catalog. Names match ``nvflare recipe list``. For rows marked **Constructor**,
pass ``execution_lifetime="task"`` to the recipe constructor. For rows marked
**Client config**, call the common helper before exporting the job:

.. code-block:: python

    recipe.add_client_config({"execution_lifetime": "task"})

A training script that needs local state across workers must implement
checkpoint restoration, as described below.

.. list-table:: Recipe execution-lifetime options
   :header-rows: 1
   :widths: 58 42

   * - Recipe catalog names
     - Task-scoped execution
   * - ``fedavg``, ``fedavg-pt``
     - Constructor
   * - ``fedopt-pt``, ``fedprox-pt``
     - Constructor
   * - ``fedavg-numpy``
     - Constructor
   * - ``fedavg-sklearn``
     - Constructor; the sklearn-linear client restores a native classifier checkpoint
   * - ``kmeans-sklearn``
     - Constructor; the shipped client derives cluster count from each received model
   * - ``svm-sklearn``
     - Constructor
   * - ``fedce-pt``
     - Client config. The training program must checkpoint FedCE client state as described below.
   * - ``fedavg-tf``, ``fedopt-tf``
     - Client config
   * - ``lr``
     - Client config
   * - ``fedeval-pt``, ``fed-task``
     - Client config
   * - ``cyclic``, ``cyclic-pt``, ``cyclic-tf``
     - Client config
   * - ``fedstats``
     - Client config; the statistics generator is recreated for each stage
   * - ``fedavg-he-pt``
     - Client config; requires provisioned HE contexts and a supported HE
       deployment
   * - ``scaffold-pt``, ``scaffold-tf``
     - Use job-scoped execution to keep the client control variates in memory.
   * - ``swarm-pt``
     - Use job-scoped execution
   * - ``xgb-bagging``, ``xgb-horizontal``, ``xgb-vertical``
     - Use job-scoped execution

Export recipes with task-scoped execution using ``--export`` or
``recipe.export(...)`` and submit the job to sites configured for
:doc:`Kubernetes <../admin_guide/deployment/kubernetes_task_launcher>` or
:doc:`Slurm <../admin_guide/deployment/slurm_task_launcher>`.
Local simulation uses job-scoped execution. Process and Docker CJs can use Slurm
workers when Site IT enables the corresponding Slurm task profile.
Client API recipes support in-process scripts with task-scoped execution.
Recipes that expose ``launch_once`` also support external trainers with
``launch_external_process=True`` and ``launch_once=False``. You can also configure
a per-task external trainer with ``ScriptRunner`` in a ``FedJob``. Attach execution,
job-long external trainers, custom or legacy Learner executors, and Collab,
Flower, PSI, and edge recipes require job-scoped execution.

Application State And Evaluation
--------------------------------

With task-scoped execution, scripts must save any optimizer, scheduler,
estimator, data-loader, or random-number state they need and restore it with
their framework's native checkpoint APIs. Client API scripts receive
``flare.system_info()["task_checkpoint"]``
with an ``input`` path for the last successfully committed local checkpoint
(``None`` initially) and an ``output`` path for the new candidate checkpoint.
The runtime promotes the candidate on successful local task completion. The
server still supplies the global model for the next training task.

With FedCE and ``execution_lifetime="task"``, each new worker runs the Python
training program supplied as ``train_script``. Before computing the next
contribution score, that program must restore the client's previous locally
trained model and its history of minus-model validation scores from the checkpoint
``input`` file. It must save the updated state to the checkpoint ``output`` file
for the next task, including optimizer and random-number state when training
depends on them. The shipped FedCE prostate research example implements this
checkpoint contract and uses job-scoped execution by default.

See the :github_nvflare_link:`PyTorch hello-world client
<examples/hello-world/hello-pt/client.py>` for an example using native PyTorch
checkpoints. State held inside persistent data-loader workers or external
trainer sessions needs additional application integration. Lightning's default
in-memory ``restore_state=True`` mode requires job-scoped execution.

Evaluation of server-provided global models can use task-scoped execution. For
PyTorch recipes that support ``add_final_global_evaluation()``, the client script
must handle evaluation-only tasks. Cross-site evaluation that asks clients to
submit their previous local models requires job-scoped execution. See
:ref:`recipe_api` for evaluation helpers.

.. _task_worker_input_offload:

Disk-backed Task Worker Inputs
------------------------------

Workers receive memory-mapped PyTorch tensors by default. For a single pass,
remove each tensor from the received model as you consume it and release other
references to its storage. For example, if the script owns the input mapping
and will consume each parameter once:

.. code-block:: python

    for name in tuple(model.params):
        weight = model.params.pop(name)
        # Process this weight before loading the next one.
        del weight

The Client Job (CJ) and task worker must see the same job workspace at the
same filesystem path, even when they run on different hosts. This requirement
applies to default memory-mapped inputs, disk-backed references, and
:ref:`disk-backed result uploads <task_result_callbacks>`. The worker verifies
the staged tensor files before starting the training script. Each call to
``materialize()`` reopens the backing file.

Enable disk-backed task worker inputs when the script needs to reread a tensor
later in the same task without keeping a mapped tensor alive, or return an
unchanged tensor from the input. On shared storage that supports hard links,
NVFlare can stage the unchanged result by linking its input file, without
materializing the tensor or writing a second copy. If linking fails, the
worker copies the original file and verifies the copy before publishing it.

This option requires a task-lifetime Client API executor with native PyTorch
exchange on both ends and full-weight results. Workers need access to
``/proc/self/fd`` on Linux or ``/dev/fd`` on macOS to open the verified file
for memory mapping. If the path is unavailable, input decoding fails before
the training script starts. For PyTorch FedAvg, select
``server_expected_format=ExchangeFormat.PYTORCH`` and keep
``params_transfer_type=TransferType.FULL``. Add the setting before exporting:

.. code-block:: python

    recipe.add_client_config({"enable_task_input_disk_offload": True})

The client script must run in-process. The equivalent top-level client JSON field is
``"enable_task_input_disk_offload": true``. It defaults to ``false`` and requires
task lifetime. Upgrade the Client Parent, Client Job, and workers to a release
with this option before enabling it. Format conversion and automatic parameter
differences require concrete tensors. With this option enabled,
``flare.receive()`` returns verified references in place of PyTorch tensors in
both ``model.params`` and ``model.meta``. The supported script interface is
``reference.materialize()`` to read a PyTorch tensor and passing the original
reference as a result parameter to return its unchanged value. Use these
operations directly. The reference class and its file details are internal.

For example, after receiving a model with a parameter named ``weight``:

.. code-block:: python

    reference = model.params["weight"]
    weight = reference.materialize()
    # Use the tensor, then release it. The reference can be read again later.
    del weight
    flare.send(flare.FLModel(params=model.params))

To return updated values, substitute the updated tensor for its reference in
the result. References borrow files owned by the current task attempt. Save
concrete values if the script needs them in a later task. Existing scripts
that call tensor methods directly on received values should leave the option
disabled unless adapted to this interface. Client Job input filters and
result uploads have separate settings and behavior. See
:ref:`task_result_callbacks` for disk-backed Client Job uploads after the
worker has finished staging its result.

.. _task_result_callbacks:

Task Result Callbacks
---------------------

PyTorch task-lifetime results are concrete tensors by default. Existing result-event
callbacks continue to read and edit tensors without additional declarations.

For a task-lifetime recipe, explicitly enable disk-backed PyTorch result upload
with this client configuration before exporting the job:

.. code-block:: python

    recipe.add_client_config({"enable_task_result_disk_offload": True})

The equivalent top-level client JSON field is
``"enable_task_result_disk_offload": true``. It defaults to ``false`` and is
independent of server-side ``enable_tensor_disk_offload``. On the optimized path,
the resident Client Job (CJ) uploads saved tensor bytes and its result callbacks
receive local file references. The receiver gets the same tensor values, shapes
and dtypes. Training inputs are configured independently as described in
:ref:`task_worker_input_offload`.

**Before opting in with custom client components:** if a resident callback reads
or edits tensor values, add ``requires_materialized_task_result(task_name)`` to
that component and return ``True`` for every task whose result it consumes.
NVFlare queries this method before execution. For example, an existing CJ
component that scales a training result's ``weight`` tensor can declare:

.. code-block:: python

    from nvflare.apis.dxo import from_shareable
    from nvflare.apis.event_type import EventType
    from nvflare.apis.fl_component import FLComponent
    from nvflare.apis.fl_constant import FLContextKey, ReturnCode

    class ScaleTrainingResult(FLComponent):
        def requires_materialized_task_result(self, task_name):
            return task_name == "train"

        def handle_event(self, event_type, fl_ctx):
            if event_type != EventType.AFTER_TASK_EXECUTION:
                return
            if fl_ctx.get_prop(FLContextKey.TASK_NAME) != "train":
                return
            result = fl_ctx.get_prop(FLContextKey.TASK_RESULT)
            if result.get_return_code() == ReturnCode.OK:
                from_shareable(result).data["weight"].mul_(0.5)

This opts the matching tasks into concrete mapped tensors; callback edits are
included in the upload. Configured job result filters and site privacy result
filters receive concrete tensors automatically and need no additional hook.
Components that only forward results or inspect ordinary result metadata can
retain the default disk-backed upload behavior.

On the optimized path, do not use a callback exception to reject a result:
event-dispatch errors are logged and do not guarantee a task failure. Without the declaration, tensor
operations on a file reference can fail and leave an unedited result to upload.
Prefer a configured result filter for result transformations. Requesting
concrete tensors can restore model-sized mapped memory in CJ, so declare only
the tasks that need it.

Fed Task
==============

For one-round workflows that do not have a global model lifecycle, use ``FedTaskRecipe``.
This is useful for client-side embedding extraction, preprocessing, feature generation, local evaluation,
or other federated tasks that only need the server to coordinate one script execution across clients.

.. code-block:: python

    from nvflare.recipe import FedTaskRecipe, SimEnv

    recipe = FedTaskRecipe(
        name="extract-embeddings",
        task_name="embed",
        min_clients=2,
        task_script="client.py",
        task_args="--data-root /data --output-root /tmp/embeddings",
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

``FedTaskRecipe`` sends one ``FLModel`` task to the selected clients and waits for their results.
It does not require ``model``, ``initial_ckpt``, or ``model_persistor``.

Federated Averaging (FedAvg)
============================

The most fundamental federated learning algorithm that aggregates model updates from multiple clients
by computing a weighted average.

PyTorch FedAvg
--------------

.. code-block:: python

    from nvflare.app_opt.pt.recipes import FedAvgRecipe
    from nvflare.recipe import SimEnv

    recipe = FedAvgRecipe(
        name="fedavg-pt",
        min_clients=2,
        num_rounds=5,
        model=MyModel(),
        train_script="client.py",
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

For large PyTorch model updates, ``FedAvgRecipe`` also supports
``enable_tensor_disk_offload=True`` to reduce server memory use by materializing
incoming streamed tensors to temporary files. Aggregation and the global model remain in memory. See
:ref:`Starting Federated Learning Servers <starting_fl_servers>` for deployment
notes about configuring the server temporary directory.

**Examples:**

- `examples/hello-world/hello-pt <https://github.com/NVIDIA/NVFlare/tree/main/examples/hello-world/hello-pt>`_
- `examples/advanced/cifar10/pt/cifar10-sim/cifar10_fedavg <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/cifar10/pt/cifar10-sim/cifar10_fedavg>`_

.. _disk_backed_fedavg:

Disk-backed aggregation
~~~~~~~~~~~~~~~~~~~~~~~

To also keep aggregation and global model weights on disk, start from a safetensors checkpoint:

.. code-block:: python

    from nvflare.app_opt.pt.recipes import FedAvgRecipe

    recipe = FedAvgRecipe(
        min_clients=2,
        train_script="client.py",
        initial_ckpt="/models/initial.safetensors",
        enable_disk_aggregation=True,
    )

The recipe enables incoming tensor offload and PyTorch exchange automatically. Omit ``model`` and custom
server model components. Checkpoints contain model weights only. For storage setup, see :ref:`starting_fl_servers`.

TensorFlow FedAvg
-----------------

.. code-block:: python

    from nvflare.app_opt.tf.recipes import FedAvgRecipe
    from nvflare.recipe import SimEnv

    recipe = FedAvgRecipe(
        name="fedavg-tf",
        min_clients=2,
        num_rounds=5,
        model=MyTFModel(),
        train_script="client.py",
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

**Examples:**

- `examples/hello-world/hello-tf <https://github.com/NVIDIA/NVFlare/tree/main/examples/hello-world/hello-tf>`_
- `examples/advanced/cifar10/tf/cifar10_fedavg <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/cifar10/tf/cifar10_fedavg>`_

NumPy FedAvg
------------

For framework-agnostic or NumPy-based models.

.. code-block:: python

    from nvflare.app_common.np.recipes import NumpyFedAvgRecipe
    from nvflare.recipe import SimEnv

    recipe = NumpyFedAvgRecipe(
        name="fedavg-numpy",
        min_clients=2,
        num_rounds=5,
        model=[0.0, 0.0, 0.0],
        train_script="client.py",
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

**Examples:**

- `examples/hello-world/hello-numpy <https://github.com/NVIDIA/NVFlare/tree/main/examples/hello-world/hello-numpy>`_

Sklearn FedAvg
--------------

For scikit-learn based models.

.. code-block:: python

    from nvflare.app_opt.sklearn.recipes import SklearnFedAvgRecipe
    from nvflare.recipe import SimEnv

    recipe = SklearnFedAvgRecipe(
        name="fedavg-sklearn",
        min_clients=2,
        num_rounds=5,
        train_script="client.py",
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

**Examples:**

- `examples/advanced/sklearn-linear <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/sklearn-linear>`_

FedAvg with Homomorphic Encryption
----------------------------------

FedAvg with secure aggregation using homomorphic encryption.

.. code-block:: python

    from nvflare.app_opt.pt.recipes import FedAvgRecipeWithHE
    from nvflare.recipe import ProdEnv

    recipe = FedAvgRecipeWithHE(
        name="fedavg-he",
        min_clients=2,
        num_rounds=5,
        model=MyModel(),
        train_script="client.py",
    )
    env = ProdEnv(
        startup_kit_location="/path/to/startup_kit/admin@nvidia.com",
        username="admin@nvidia.com",
    )
    run = recipe.execute(env)

.. note::
   ``FedAvgRecipeWithHE`` requires provisioned startup kits with homomorphic encryption context files.
   Use ``ProdEnv`` or ``PocEnv`` with HE provisioning; ``SimEnv`` is not supported.

**Examples:**

- `examples/advanced/cifar10/pt/cifar10-real-world#secure-aggregation-using-homomorphic-encryption <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/cifar10/pt/cifar10-real-world#42-secure-aggregation-using-homomorphic-encryption>`_

FedCE
=====

``FedCERecipe`` estimates each PyTorch client's contribution from gradient-direction novelty and
a client-computed leave-one-out (minus-model) score. By default, it uses the estimates to weight
model updates and metrics. Set ``estimate_only=True`` to measure contributions during standard FedAvg
training. In either mode, ``fedce_mode`` selects how to combine the two signals (``"plus"`` or ``"times"``).

FedCE requires at least two clients and assumes full participation in every round. Configure
``min_clients`` to include all participating clients whenever possible. If the client set changes,
NVFlare logs a warning. The default mode uses a uniform prior for unseen clients and retains
the most recent estimates of absent clients.

.. code-block:: python

    from nvflare.app_opt.pt.recipes import FedCERecipe

    recipe = FedCERecipe(
        name="fedce-pt",
        model=MyModel(),
        min_clients=3,
        num_rounds=10,
        train_script="client.py",
        fedce_mode="plus",
        estimate_only=True,
    )

In estimate-only mode, FedAvg weights updates and metrics by ``NUM_STEPS_CURRENT_ROUND``.
A missing count gets weight one and a zero count excludes the update. FedAvg rejects a result
with an incompatible parameter or metric shape before it affects the aggregate or estimates.

The server compares each accepted update with the step-weighted sum of the other clients' updates.
It computes these sums in blocks using a shared FP64 buffer on the server CPU (about 4 MiB).
This calculation leaves message sizes and aggregation precision unchanged. The server still
retains the accepted updates or their disk references until scoring. The estimates describe this
FedAvg run and may differ from those observed when FedCE weights the updates.

Each client receives the estimates (``fedce_coef``) and normalized aggregation weights
(``fedce_aggregation_weights``) for all participating sites. In estimate-only mode, the weights
reveal the relative number of optimizer steps at each site.

For example, a client with an estimated contribution of 70% and
25% of the steps must remove its 25% share to reconstruct the model without it. In your client script,
use the applied weight for this calculation in both modes:

.. code-block:: python

    from nvflare.app_opt.pt.fedce import PTFedCEHelper

    share = PTFedCEHelper.get_aggregation_weight(input_model, client_name)
    if 0 < share < 1:
        estimate = PTFedCEHelper.get_contribution_weight(input_model, client_name)
        minus_model = PTFedCEHelper.make_minus_model(model, previous_local_state, share)

If the client did not contribute or was the sole contributor, skip minus-model validation
and reporting a new estimate. The model may still carry a previous estimate or a fallback prior.
The client must still return model differences and set ``FLModel.meta["fedce_minus_val"]``
using ``PTFedCEHelper.set_minus_model_score``. If no validation history is available, pass
``None`` as the score. The server gives that client an equal share of the validation signal
and still measures its gradient novelty. A score of zero counts as a measurement.

The score must increase with estimated contribution, regardless of the validation metric's direction.
For a higher-is-better metric such as Dice, use ``1 - minus_model_dice`` so a larger performance drop
produces a larger score, matching the research implementation. For a lower-is-better metric such as loss,
use ``minus_model_loss`` because a larger loss after removing the client already indicates greater contribution.
When ``model`` is supplied as a dict config, pass ``trainable_param_names`` explicitly so contribution
estimation excludes non-trainable state such as BatchNorm running statistics and counters.

**Example:**

- `research/fed-ce <https://github.com/NVIDIA/NVFlare/tree/main/research/fed-ce>`_

WEIGHT_DIFF Compatibility
-------------------------

``DataKind.WEIGHT_DIFF`` is supported only when the client executor sends parameter
differences and the server aggregation path accepts differences. A client's
``FLModel.params_type`` is the authoritative description of its result. Recipe construction
cannot inspect an arbitrary training script, so it validates only recipe-owned server settings,
such as supported data kinds and a custom aggregator's declared ``expected_data_kind``.

.. list-table:: Recipe and aggregator support
   :header-rows: 1
   :widths: 28 30 12 30

   * - Recipe
     - Server aggregation path
     - Support
     - Required configuration
   * - Unified, PyTorch, TensorFlow, and NumPy ``FedAvgRecipe``; ``FedProxRecipe``
     - Built-in ``FedAvg`` streaming aggregation
     - Yes
     - Set ``aggregator_data_kind=DataKind.WEIGHT_DIFF`` and return
       ``FLModel(params_type=ParamsType.DIFF)`` from the client.
   * - ``FedAvgRecipe`` with a custom ``ModelAggregator``
     - User-provided aggregator
     - Conditional
     - The client returns ``ParamsType.DIFF``. The custom aggregator must accept difference
       models and preserve ``ParamsType.DIFF`` in its aggregate result. If it declares
       ``expected_data_kind``, it must declare ``DataKind.WEIGHT_DIFF``.
   * - ``FedAvgRecipeWithHE``
     - ``HEInTimeAccumulateWeightedAggregator``
     - Yes
     - Set ``aggregator_data_kind=DataKind.WEIGHT_DIFF`` and return
       ``FLModel(params_type=ParamsType.DIFF)`` from the client.
   * - PyTorch ``FedOptRecipe``
     - ``InTimeAccumulateWeightedAggregator``
     - Yes
     - The recipe fixes its aggregation path to ``WEIGHT_DIFF``. If a custom aggregator
       declares ``expected_data_kind``, it must declare ``DataKind.WEIGHT_DIFF``.
   * - TensorFlow ``FedOptRecipe``
     - Built-in ``FedAvg`` streaming aggregation with FedOpt model update
     - Yes
     - Return ``FLModel(params_type=ParamsType.DIFF)`` from the client; there is no separate
       ``aggregator_data_kind`` parameter.
   * - ``SwarmLearningRecipe``
     - ``InTimeAccumulateWeightedAggregator``
     - Yes
     - Set ``expected_data_kind=DataKind.WEIGHT_DIFF`` and return
       ``FLModel(params_type=ParamsType.DIFF)`` from the client.
   * - ``SklearnFedAvgRecipe``
     - Built-in ``FedAvg`` streaming aggregation
     - Conditional
     - The client script must compute the difference and return
       ``FLModel(params_type=ParamsType.DIFF)`` explicitly.

The standard ``InTimeAccumulateWeightedAggregator`` and
``HEInTimeAccumulateWeightedAggregator`` accept both ``WEIGHTS`` and ``WEIGHT_DIFF``
when their ``expected_data_kind`` is configured accordingly. Aggregators that declare
``expected_data_kind`` are checked against the recipe setting during construction.

For example, configure PyTorch FedAvg with differences as follows:

.. code-block:: python

    from nvflare.apis.dxo import DataKind
    from nvflare.app_opt.pt.recipes import FedAvgRecipe

    recipe = FedAvgRecipe(
        name="fedavg-diff",
        min_clients=2,
        num_rounds=5,
        model=MyModel(),
        train_script="client.py",
        aggregator_data_kind=DataKind.WEIGHT_DIFF,
    )

The client script must compute local minus global parameters and return them explicitly:

.. code-block:: python

    import nvflare.client as flare
    from nvflare.app_common.abstract.fl_model import ParamsType

    flare.send(flare.FLModel(params=model_diff, params_type=ParamsType.DIFF))

If a custom aggregator declares an incompatible ``expected_data_kind``, recipe construction
raises an error naming both the configured and declared kinds and how to align them.


FedProx
=======

FedProx is FedAvg with a proximal term added to client optimization to handle data heterogeneity.
PyTorch provides a concrete ``FedProxRecipe`` with a finite positive ``fedprox_mu`` (default ``0.01``).
It inherits the aggregation, persistence, transfer, and memory options of PyTorch ``FedAvgRecipe``.
See :ref:`disk_backed_fedavg` for the same option in ``FedProxRecipe``.

.. warning::

    ``FedProxRecipe`` requires a compatible client. Patched Lightning clients consume ``fedprox_mu``
    automatically. Raw PyTorch clients must read ``FLModel.meta[FEDPROX_MU]``, snapshot the received global
    model, and integrate ``PTFedProxLoss``. A client that ignores the metadata performs ordinary local training
    and is not FedProx-compatible.

PyTorch FedProx
---------------

.. code-block:: python

    from nvflare.app_opt.pt.recipes import FedProxRecipe
    from nvflare.recipe import SimEnv

    recipe = FedProxRecipe(
        name="fedprox-pt",
        min_clients=2,
        num_rounds=5,
        model=MyModel(),
        train_script="client.py",
        fedprox_mu=0.01,
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

For a PyTorch Lightning client patched with ``nvflare.client.lightning.patch``, no loss or training-loop change
is needed. The patch reads ``fedprox_mu`` from each received model and adds
``mu * (local_parameter - global_parameter)`` to every dense gradient after accumulation and AMP unscaling but
before gradient clipping. The loss returned or logged by ``training_step`` excludes this automatically injected
term, while optimization includes its exact gradient.

While a positive coefficient is active, the patch keeps an additional device-resident snapshot of every
optimizer-owned trainable parameter for the duration of the round. Account for this extra memory when sizing
large models.

Custom controllers that use the lower-level ``FedAvg(fedprox_mu=...)`` workflow can schedule the coefficient by
sending ``FEDPROX_MU`` on every training round after the schedule starts. Positive values activate FedProx and
may change between rounds; an explicit ``0.0`` disables it
for that round without allocating the snapshot. Omitting the key after it has been observed raises a contract
error instead of silently falling back to FedAvg. ``FedProxRecipe`` itself always represents active FedProx and
therefore accepts only finite positive values.

The automatic path supports Lightning automatic optimization with one optimizer and ``precision="32-true"``
or ``precision="bf16-mixed"``. It rejects scaler-backed precision, closure-based LBFGS, sparse gradients, and
mid-round trainability changes. For an unpatched or manual client loop, use ``PTFedProxLoss`` explicitly:

.. code-block:: python

    import copy

    import nvflare.client as flare
    from nvflare.app_common.utils.fedprox_utils import get_fedprox_mu
    from nvflare.app_opt.pt import PTFedProxLoss

    while flare.is_running():
        input_model = flare.receive()
        if flare.is_evaluate():
            # Evaluate the received model and send metrics.
            ...
        elif flare.is_submit_model():
            # Send the requested model.
            ...
        elif flare.is_train():
            mu = get_fedprox_mu(input_model)
            model.load_state_dict(input_model.params)
            global_model = copy.deepcopy(model)
            fedprox_loss = PTFedProxLoss(mu=mu)

            for data, target in train_loader:
                optimizer.zero_grad()
                output = model(data)
                ce_loss = criterion(output, target)
                prox_loss = fedprox_loss(model, global_model)
                loss = ce_loss + prox_loss
                loss.backward()
                optimizer.step()
        else:
            raise RuntimeError("Unsupported task")

**Examples:**

- `examples/advanced/cifar10/pt/cifar10-sim/cifar10_fedprox <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/cifar10/pt/cifar10-sim/cifar10_fedprox>`_

TensorFlow FedProx
------------------

TensorFlow does not currently provide a concrete FedProx recipe or an automatic metadata contract. To implement
FedProx manually with a TensorFlow ``FedAvgRecipe``, configure the coefficient for your own client training script
and use ``TFFedProxLoss``:

.. code-block:: python

    from nvflare.app_opt.tf.fedprox_loss import TFFedProxLoss

    fedprox_loss = TFFedProxLoss(mu=0.01)
    # Use in training loop

**Examples:**

- `examples/advanced/cifar10/tf/cifar10_fedprox <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/cifar10/tf/cifar10_fedprox>`_


FedOpt (Federated Optimization)
===============================

Federated optimization with server-side optimizer (e.g., SGD, Adam).

PyTorch FedOpt
--------------

.. code-block:: python

    from nvflare.app_opt.pt.recipes import FedOptRecipe
    from nvflare.recipe import SimEnv

    recipe = FedOptRecipe(
        name="fedopt-pt",
        min_clients=2,
        num_rounds=5,
        model=MyModel(),
        train_script="client.py",
        optimizer_args={"path": "torch.optim.SGD", "args": {"lr": 1.0, "momentum": 0.6}},
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

.. note::
   PyTorch FedOpt supports ``enable_tensor_disk_offload=True`` for streamed PyTorch tensor updates.
   Import ``ExchangeFormat`` from ``nvflare.client.config`` and configure
   ``server_expected_format=ExchangeFormat.PYTORCH`` so the server path preserves tensors instead of converting
   updates to NumPy before aggregation.

**Examples:**

- `examples/advanced/cifar10/pt/cifar10-sim/cifar10_fedopt <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/cifar10/pt/cifar10-sim/cifar10_fedopt>`_

TensorFlow FedOpt
-----------------

.. code-block:: python

    from nvflare.app_opt.tf.recipes import FedOptRecipe
    from nvflare.recipe import SimEnv

    recipe = FedOptRecipe(
        name="fedopt-tf",
        min_clients=2,
        num_rounds=5,
        model=MyTFModel(),
        train_script="client.py",
        optimizer_args={"path": "tensorflow.keras.optimizers.SGD", "args": {"learning_rate": 1.0}},
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

**Examples:**

- `examples/advanced/cifar10/tf/cifar10_fedopt <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/cifar10/tf/cifar10_fedopt>`_


SCAFFOLD
========

SCAFFOLD algorithm for handling data heterogeneity with control variates.

PyTorch SCAFFOLD
----------------

.. code-block:: python

    from nvflare.app_opt.pt.recipes import ScaffoldRecipe
    from nvflare.recipe import SimEnv

    recipe = ScaffoldRecipe(
        name="scaffold-pt",
        min_clients=2,
        num_rounds=5,
        model=MyModel(),
        train_script="client.py",
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

.. note::
   PyTorch SCAFFOLD supports ``enable_tensor_disk_offload=True`` for streamed PyTorch tensor updates.
   Import ``ExchangeFormat`` from ``nvflare.client.config`` and configure
   ``server_expected_format=ExchangeFormat.PYTORCH`` so the server path preserves tensors instead of converting
   updates to NumPy before aggregation.

PyTorch Lightning clients can use the same patched training script for FedAvg and SCAFFOLD:

.. code-block:: python

    import nvflare.client.lightning as flare
    from pytorch_lightning import Trainer

    trainer = Trainer(max_epochs=1)
    flare.patch(trainer)

    while flare.is_running():
        flare.receive()
        trainer.fit(model, datamodule=data_module)

``flare.patch`` detects SCAFFOLD global controls, applies ``PTScaffoldHelper`` after each optimizer step,
and adds the required control difference to the returned ``FLModel``. This automatic path supports Lightning
automatic optimization with one optimizer whose parameter groups use the same finite, non-negative learning
rate at each step and have positive total learning-rate exposure per round. Supported precision modes are
``32-true`` and ``bf16-mixed``. Manual optimization must use an explicit receive/train/send loop without
``flare.patch`` and integrate ``PTScaffoldHelper`` directly.

.. note::

   Starting with NVFlare 2.9.0, PyTorch SCAFFOLD control differences contain trainable parameters only.
   Buffers such as BatchNorm running statistics remain ordinary model state, so custom SCAFFOLD aggregators
   must accept sparse control dictionaries. Trainability may change between rounds; newly trainable local
   controls are reset to zero. Changing ``requires_grad`` during a training round is not supported.

**Examples:**

- `examples/advanced/cifar10/pt/cifar10-sim/cifar10_scaffold <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/cifar10/pt/cifar10-sim/cifar10_scaffold>`_
- `examples/hello-world/hello-lightning <https://github.com/NVIDIA/NVFlare/tree/main/examples/hello-world/hello-lightning>`_

TensorFlow SCAFFOLD
-------------------

.. code-block:: python

    from nvflare.app_opt.tf.recipes import ScaffoldRecipe
    from nvflare.recipe import SimEnv

    recipe = ScaffoldRecipe(
        name="scaffold-tf",
        min_clients=2,
        num_rounds=5,
        model=MyTFModel(),
        train_script="client.py",
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

**Examples:**

- `examples/advanced/cifar10/tf/cifar10_scaffold <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/cifar10/tf/cifar10_scaffold>`_


Cyclic Learning
===============

Sequential training across clients in a cyclic order.

PyTorch Cyclic
--------------

.. code-block:: python

    from nvflare.app_opt.pt.recipes import CyclicRecipe
    from nvflare.recipe import SimEnv

    recipe = CyclicRecipe(
        name="cyclic-pt",
        min_clients=2,
        num_rounds=5,
        model=MyModel(),
        train_script="client.py",
        task_assignment_timeout=30,
        shutdown_timeout=120.0,  # External client process only
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

**Examples:**

- `examples/hello-world/hello-cyclic <https://github.com/NVIDIA/NVFlare/tree/main/examples/hello-world/hello-cyclic>`_

``task_assignment_timeout`` configures the server ``CyclicController`` and
``shutdown_timeout`` configures the client ``ScriptRunner``. For controller or
runner options that do not have named recipe parameters, use
``server_config_overrides`` or ``client_config_overrides``. These dictionaries
are shallow-merged after the named parameters, so overlapping dictionary values
take precedence. ``task_check_period`` must be positive when overridden:

.. code-block:: python

    recipe = CyclicRecipe(
        name="cyclic-advanced",
        min_clients=2,
        model=MyModel(),
        train_script="client.py",
        task_assignment_timeout=30,
        server_config_overrides={"task_check_period": 1.0},
        client_config_overrides={"launch_once": False},
    )

TensorFlow Cyclic
-----------------

.. code-block:: python

    from nvflare.app_opt.tf.recipes import CyclicRecipe
    from nvflare.recipe import SimEnv

    recipe = CyclicRecipe(
        name="cyclic-tf",
        min_clients=2,
        num_rounds=5,
        model=MyTFModel(),
        train_script="client.py",
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)


XGBoost Recipes
===============

Federated XGBoost for tree-based models.

XGBoost Horizontal (Histogram-based)
------------------------------------

Histogram-based federated XGBoost for horizontal data partitioning.

.. code-block:: python

    from nvflare.app_opt.xgboost.recipes import XGBHorizontalRecipe
    from nvflare.recipe import SimEnv

    recipe = XGBHorizontalRecipe(
        name="xgb-horizontal",
        min_clients=2,
        num_rounds=10,
        xgb_params={"max_depth": 6, "eta": 0.1, "objective": "binary:logistic"},
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

**Examples:**

- `examples/advanced/xgboost/fedxgb <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/xgboost/fedxgb>`_

XGBoost Bagging (Tree-based)
----------------------------

Tree-based federated XGBoost using bagging.

.. code-block:: python

    from nvflare.app_opt.xgboost.recipes import XGBBaggingRecipe
    from nvflare.recipe import SimEnv

    recipe = XGBBaggingRecipe(
        name="xgb-bagging",
        min_clients=2,
        training_mode="bagging",
        num_rounds=10,
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

**Examples:**

- `examples/advanced/xgboost/fedxgb (job_tree.py) <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/xgboost/fedxgb>`_

XGBoost Vertical
----------------

Federated XGBoost for vertical data partitioning.

.. code-block:: python

    from nvflare.app_opt.xgboost.recipes import XGBVerticalRecipe
    from nvflare.recipe import SimEnv

    recipe = XGBVerticalRecipe(
        name="xgb-vertical",
        min_clients=2,
        num_rounds=10,
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

**Examples:**

- `examples/advanced/xgboost/fedxgb (job_vertical.py) <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/xgboost/fedxgb>`_
- `examples/advanced/xgboost/fedxgb_secure (job_vertical.py) <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/xgboost/fedxgb_secure>`_


Sklearn Specialized Recipes
===========================

K-Means FedAvg
--------------

Federated K-Means with count-weighted center aggregation. With the example client,
round 0 sends ``n_clusters`` exact training feature rows selected by k-means++ to
the server, without labels. The server fits KMeans to pooled seeds and sends
global centers to clients. Later rounds send local centroids and per-center
update counts; the server combines these with historical global centers and
counts. Centroids can still disclose individual rows, for example with singleton
clusters. Use this workflow only where sharing those rows and statistics is
permitted; it provides no built-in differential privacy, secure aggregation, or
minimum cluster-size protection. ``num_rounds`` includes initialization.

.. code-block:: python

    from nvflare.app_opt.sklearn.recipes import KMeansFedAvgRecipe
    from nvflare.recipe import SimEnv

    recipe = KMeansFedAvgRecipe(
        name="kmeans",
        min_clients=2,
        num_rounds=5,
        n_clusters=3,
        train_script="client.py",
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

**Examples:**

- `examples/advanced/sklearn-kmeans <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/sklearn-kmeans>`_

SVM FedAvg
----------

Federated SVM using support record pooling. Clients send exact support feature
rows and labels to the server; the server selects a subset and sends those
records to the clients sampled for round 1. The two rounds sample clients
independently, so recipients may differ from the round-0 contributors. This
recipe requires permission to share those records. Despite its name, it does
not average model parameters. Round 0 trains local and server SVCs; in round 1,
sampled clients fit on the selected records and validate on their local data.

.. code-block:: python

    from nvflare.app_opt.sklearn.recipes import SVMFedAvgRecipe
    from nvflare.recipe import SimEnv

    recipe = SVMFedAvgRecipe(
        name="svm",
        min_clients=2,
        train_script="client.py",
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

**Examples:**

- `examples/advanced/sklearn-svm <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/sklearn-svm>`_

Logistic Regression FedAvg
--------------------------

Federated Logistic Regression.

.. code-block:: python

    from nvflare.app_common.np.recipes.lr.fedavg import FedAvgLrRecipe
    from nvflare.recipe import SimEnv

    recipe = FedAvgLrRecipe(
        name="lr",
        min_clients=2,
        num_rounds=5,
        train_script="client.py",
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

**Examples:**

- `examples/hello-world/hello-lr <https://github.com/NVIDIA/NVFlare/tree/main/examples/hello-world/hello-lr>`_


Federated Statistics
====================

Compute federated statistics across distributed data.

.. code-block:: python

    from nvflare.recipe import SimEnv
    from nvflare.recipe.fedstats import FedStatsRecipe

    recipe = FedStatsRecipe(
        name="stats",
        stats_output_path="./output",
        sites=["site-1", "site-2"],
        statistic_configs={"count": {}, "mean": {}, "stddev": {}},
        stats_generator=my_stats_generator,
    )
    env = SimEnv(clients=["site-1", "site-2"])
    run = recipe.execute(env)

**Examples:**

- `examples/hello-world/hello-tabular-stats <https://github.com/NVIDIA/NVFlare/tree/main/examples/hello-world/hello-tabular-stats>`_
- `examples/advanced/federated-statistics/df_stats <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/federated-statistics/df_stats>`_
- `examples/advanced/federated-statistics/image_stats <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/federated-statistics/image_stats>`_

Kaplan-Meier Survival Analysis
------------------------------

Federated Kaplan-Meier survival analysis with optional homomorphic encryption over binned event histograms.
The ``KMRecipe`` is defined in the Kaplan-Meier example's ``job.py`` rather than exported as a package-level
recipe.

Run the snippet from the Kaplan-Meier example directory so ``from job import KMRecipe`` resolves correctly:

.. code-block:: bash

    cd examples/advanced/kaplan-meier-he

.. code-block:: python

    from job import KMRecipe
    from nvflare.recipe import SimEnv

    # KMRecipe is defined in examples/advanced/kaplan-meier-he/job.py
    recipe = KMRecipe(
        num_clients=5,
        encryption=True,
        data_root="/tmp/nvflare/dataset/km_data",
        he_context_path_client="/tmp/nvflare/he_context/he_context_client.txt",
        he_context_path_server="/tmp/nvflare/he_context/he_context_server.txt",
    )
    env = SimEnv(num_clients=5)
    run = recipe.execute(env)

**Examples:**

- `examples/advanced/kaplan-meier-he <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/kaplan-meier-he>`_


Federated Evaluation
====================

Evaluate a pre-trained model across multiple sites.

PyTorch FedEval
---------------

Evaluate a pre-trained PyTorch model by sending it to all clients for evaluation on their local data.

.. code-block:: python

    from nvflare.app_opt.pt.recipes.fedeval import FedEvalRecipe
    from nvflare.recipe import SimEnv

    recipe = FedEvalRecipe(
        name="eval_job",
        model=MyModel(),
        eval_ckpt="/path/to/pretrained_model.pt",
        min_clients=2,
        eval_script="client.py",
        eval_args="--batch_size 32",
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

.. note::
   ``eval_ckpt`` is **required**. It can be either:

   * an absolute path on the server to the pre-trained checkpoint (.pt, .pth), or
   * a relative or absolute path to a local checkpoint file that will be bundled with the job
     (for example, via utilities such as ``prepare_initial_ckpt``).

   When specifying an absolute server-side path, the checkpoint file may not exist locally when
   building the job.

**Examples:**

- `examples/hello-world/hello-lightning-eval <https://github.com/NVIDIA/NVFlare/tree/main/examples/hello-world/hello-lightning-eval>`_


Cross-Site Evaluation
=====================

Evaluate models across all client sites (compare each client's model against all datasets).

.. code-block:: python

    from nvflare.app_common.np.recipes import NumpyCrossSiteEvalRecipe
    from nvflare.recipe import SimEnv

    recipe = NumpyCrossSiteEvalRecipe(
        name="cross-eval",
        min_clients=2,
        eval_script="evaluate.py",
        eval_args="--data_root /path/to/data",
        initial_ckpt="/path/to/pretrained_model.npy",  # Optional: evaluate specific model
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

.. note::
   - Use ``eval_script`` to specify custom evaluation logic. If not provided, uses a built-in
     dummy validator (for testing only).
   - Use ``initial_ckpt`` to evaluate a specific pre-trained model. If not provided, the recipe
     evaluates models from the training run directory.

**Examples:**

- `examples/hello-world/hello-numpy-cross-val <https://github.com/NVIDIA/NVFlare/tree/main/examples/hello-world/hello-numpy-cross-val>`_


Private Set Intersection (PSI)
==============================

Compute intersection of private sets across clients.

.. code-block:: python

    from nvflare.app_common.psi.recipes import DhPSIRecipe
    from nvflare.recipe import SimEnv

    recipe = DhPSIRecipe(
        name="psi",
        min_clients=2,
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

**Examples:**

- `examples/advanced/psi/user_email_match <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/psi/user_email_match>`_


Flower Integration
==================

Run Flower-based federated learning jobs.

.. code-block:: python

    from nvflare.app_opt.flower.recipe import FlowerRecipe
    from nvflare.recipe import SimEnv

    recipe = FlowerRecipe(
        name="flower-job",
        min_clients=2,
        flower_content="path/to/flower/app",
        run_config={"num-server-rounds": 5}, # Optional: used to override default values in pyproject.toml
    )
    env = SimEnv(num_clients=2)
    run = recipe.execute(env)

**Examples:**

- `examples/hello-world/hello-flower <https://github.com/NVIDIA/NVFlare/tree/main/examples/hello-world/hello-flower>`_

Server-Predeployed Flower App Mode
----------------------------------

For production deployments where BYOC (Bring Your Own Code) is restricted, you can use 
server-predeployed Flower apps. In this mode, the Flower application code is **admin-controlled 
and pre-installed on the server** at a known path, and NVFlare distributes it to clients via 
Flower's FAB (Flower Application Bundle) mechanism. This eliminates the need for BYOC authorization.

**Important**: ``flower_app_path`` must reference apps that are **pre-approved and managed by 
server administrators**, not user-provided paths. The path must be within the workspace's 
``local/custom/`` directory to ensure the app is pre-deployed and controlled by the server 
admin, not arbitrarily chosen by users at job submission time.

.. code-block:: python

    from nvflare.app_opt.flower.recipe import FlowerRecipe
    from nvflare.recipe import ProdEnv

    recipe = FlowerRecipe(
        name="flower-job",
        min_clients=2,
        flower_app_path="local/custom/preapproved_apps/my_app",  # Admin-predeployed on server
        run_config={"num-server-rounds": 5},
    )
    env = ProdEnv(startup_kit_location="/path/to/startup_kit")
    run = recipe.execute(env)

**Key Differences:**

- ``flower_content``: Packages Flower app in job ZIP (requires BYOC authorization)
- ``flower_app_path``: References **admin-predeployed** app on server (no BYOC needed)

**Security Model**: When using ``flower_app_path`` with ``BYOC disabled`` and 
``flower_predeployed=true``:

- **No user-provided NVFlare custom code** is deployed through the job
- Flower app code is distributed only from **server-admin-controlled/pre-approved app locations**
- ``flower_app_path`` must start with ``local/custom/`` to enforce admin control
- Arbitrary user-chosen paths are **not allowed**; only pre-approved apps in designated directories

**Authorization Requirements:**

Sites using ``flower_app_path`` must have the ``server-predeployed-flwr`` permission 
granted in their ``authorization.json``. By default, this permission is set to ``"none"`` 
(denied) for all roles. To enable:

.. code-block:: json

    {
      "format_version": "1.0",
      "permissions": {
        "lead": {
          "server-predeployed-flwr": "any"
        }
      }
    }

See :ref:`site_policy_management` for details on site authorization policies.


Swarm Learning
==============

Decentralized federated learning without a central server.

.. code-block:: python

    from nvflare.app_opt.pt.recipes.swarm import SwarmLearningRecipe
    from nvflare.client.config import ExchangeFormat
    from nvflare.recipe import SimEnv

    recipe = SwarmLearningRecipe(
        name="swarm",
        model=MyModel(),
        min_clients=3,
        num_rounds=5,
        train_script="client.py",
        key_metric="accuracy",
        key_metric_mode="max",
        initial_ckpt="path/to/pretrained.pt",  # Optional: pre-trained weights
        progress_timeout=7200,
        learn_task_timeout=None,  # No training-task time limit
        learn_task_ack_timeout=3600,
        final_result_ack_timeout=3600,
        max_concurrent_submissions=1,
        aggregation_format=ExchangeFormat.PYTORCH,
        enable_tensor_disk_offload=True,
    )
    env = SimEnv(num_clients=3)
    run = recipe.execute(env)

For ``initial_ckpt``, a relative path is bundled and distributed to every client.
An absolute path is not distributed; it must be readable at the same path on every
client because the Swarm model persistor runs client-side.

The recipe configures client-side best-model selection by default. Training clients
must report a pre-training validation metric matching ``key_metric``; for dictionary
metrics, the named entry is selected. Set ``key_metric_mode="min"`` for metrics such
as loss, or set ``key_metric=None`` to disable best-model selection. In ``"min"``
mode, Swarm logs and best-metric records expose the negated comparison value. Model
selection starts after round 0, so a one-round job does not create a best-model
checkpoint. The best model is distributed at successful workflow completion and the
default PyTorch persistor writes ``best_FL_global_model.pt`` at each result client.
Rotating aggregation clients can write interim per-client best checkpoints during
the run; those files are authoritative only after successful completion at result
clients.

.. note::
   For large models (>2 GB), tune the following parameters:

   - ``learn_task_timeout`` (default ``None``): maximum training-task duration.
   - ``learn_task_ack_timeout`` and ``final_result_ack_timeout``: P2P model-transfer
     acknowledgment budgets. The ``round_timeout`` compatibility shortcut sets both
     when their explicit parameters are omitted.
   - ``progress_timeout`` (default 3600 s): maximum time without workflow progress.
   - ``max_concurrent_submissions`` (default 1, minimum 1): concurrent aggregation submissions.
   - For PyTorch tensor streaming with lower aggregation-client memory pressure, set
     ``aggregation_format=ExchangeFormat.PYTORCH`` and
     ``enable_tensor_disk_offload=True``. Configure ``tensor_download_chunk_size``
     and streaming timeouts through ``recipe.add_client_config({...})``. This
     offloads the receiving aggregation path, not the trainer's in-memory model
     or outgoing result tensors.
   - Client API transport is selected by the site's Cell driver configuration rather than
     by the recipe. A site can use the F3 ``FileDriver`` (scheme ``shared-file``) for an
     attached trainer when shared-filesystem transport is required; a launched
     external-process trainer instead requires a clear TCP listener bound to loopback.
   - Download-layer settings such as ``tensor_min_download_timeout`` can be set
     via ``recipe.add_client_config({...})``. See
     :ref:`timeout_troubleshooting`.

For advanced controller settings, ``server_config_overrides`` and
``client_config_overrides`` are shallow-merged into ``SwarmServerConfig`` and
``SwarmClientConfig`` after the named parameters. Overlapping dictionary values for
non-recipe-managed fields therefore take precedence over the documented named API.
Client overrides cannot replace the recipe-managed executor, aggregator, persistor,
shareable generator, model selector, or ``min_responses_required``. Use
``key_metric=None`` to disable selection; for a custom selector or other custom
components, use ``BaseSwarmLearningRecipe`` with an explicit ``SwarmClientConfig``.
Server overrides cannot replace ``min_clients``; set it through the named parameter
so all scheduler and workflow quorum settings remain aligned.


Edge Recipes
============

Recipes for edge device federated learning.

EdgeFedBuffRecipe
-----------------

.. code-block:: python

    from nvflare.edge.tools.edge_fed_buff_recipe import (
        EdgeFedBuffRecipe,
        ModelManagerConfig,
        DeviceManagerConfig,
    )

    recipe = EdgeFedBuffRecipe(
        job_name="edge-fedavg",
        model=MyModel(),
        model_manager_config=ModelManagerConfig(max_num_active_model_versions=3, max_model_version=20),
        device_manager_config=DeviceManagerConfig(device_selection_size=100),
        initial_ckpt="/path/to/pretrained.pt",  # Optional: pre-trained weights
    )

**Examples:**

- `examples/advanced/edge/jobs <https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/edge/jobs>`_


Utility Functions
=================

Add Experiment Tracking
-----------------------

Add experiment tracking (MLflow, TensorBoard, W&B) to any recipe.

.. code-block:: python

    from nvflare.recipe.utils import add_experiment_tracking

    add_experiment_tracking(recipe, tracking_type="tensorboard")
    # or
    add_experiment_tracking(recipe, tracking_type="mlflow")
    # or
    add_experiment_tracking(recipe, tracking_type="wandb")

Evaluate the Final Global Model
--------------------------------

Use this helper before exporting or running a PyTorch FedAvg, FedProx,
SCAFFOLD, or Cyclic recipe. Each selected site evaluates the server model
after training and returns its own metrics. For Cyclic, the final model
includes the update from the last site in the sequence. The server checkpoint
retains that site's initial metrics, progress metrics, and step count. The
round metrics file records supported scalar metrics and explains omissions
in ``skipped_metrics``. Both final and full cross-site evaluation omit training
statistics when sending server models to clients.

.. code-block:: python

    from nvflare.recipe import add_final_global_evaluation

    add_final_global_evaluation(recipe, participating_clients=["site-1", "site-2"])

Omit ``participating_clients`` to evaluate on all connected sites. In the client
loop, load the received weights and handle evaluation before any training step.

.. code-block:: python

    while flare.is_running():
        incoming = flare.receive()
        model.load_state_dict(incoming.params)
        if flare.is_evaluate():
            flare.send(flare.FLModel(metrics={"accuracy": evaluate(model, test_loader)}))
            continue
        # Train and send the normal round update here.

Read each site's scores in the server run directory under
``cross_site_val/cross_val_results.json``. The default PyTorch locator reports
``SRV_FL_global_model.pt`` for the final model and ``SRV_best_FL_global_model.pt``
for the best model, if saved. If you start from a previous run's checkpoint
with either filename, look for its initial score under ``SRV_initial_checkpoint``.
The locator reserves both training filenames even when no best model is saved.
If a custom output filename already uses ``initial_checkpoint``, the locator
appends the first available numeric suffix, starting with ``_1``.
Keep the initial checkpoint in a separate directory if you want to evaluate
it after training. Saving a model to the same path replaces the initial weights.

With :ref:`disk_backed_fedavg`, FedAvg and FedProx stream the last aggregate
directly from disk. Its result key is ``SRV_FL_global_model.safetensors``
when saved. If early stopping kept an earlier best in that file, the last
aggregate is in the current file and the key is
``SRV_.FL_global_model.current.safetensors``.

Add Cross-Site Evaluation
-------------------------

Add cross-site evaluation to supported training recipes.

.. code-block:: python

    from nvflare.recipe.utils import add_cross_site_evaluation

    add_cross_site_evaluation(recipe)
    # or limit evaluation to selected clients
    add_cross_site_evaluation(recipe, participating_clients=["site-1", "site-3"])

.. note::

    Full cross-site evaluation requires a model inventory and remains unavailable
    with ``enable_disk_aggregation=True``. Use ``add_final_global_evaluation()``
    to evaluate the last aggregate without requesting local models.
