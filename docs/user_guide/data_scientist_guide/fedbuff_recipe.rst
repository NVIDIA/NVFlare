.. _fedbuff_recipe:

FedBuff Training Recipe
=======================

``FedBuffRecipe`` runs buffered, actual-arrival training over the
:ref:`Collaboration API <collab_api>`. It uses the existing controller, executor,
serialization and execution environments. The
:github_nvflare_link:`NumPy example <examples/advanced/collab/fedbuff/numpy_async>` and
:github_nvflare_link:`CIFAR-10 example <examples/advanced/collab/fedbuff/pt_async_cifar10>`
demonstrate the same workflow with example-owned model helpers.

``model_loader``, ``model_ops`` and the optional ``observer`` run on the server.
The loader creates the initial model; model operations supply arithmetic;
the observer handles evaluation and artifacts. The separate ``client`` object
runs local training on each participating client.

Use and Deployment
------------------

Supply a client, model loader and model operations. An observer is optional:

.. code-block:: python

   from nvflare.collab import FedBuffRecipe
   from nvflare.recipe import SimEnv

   recipe = FedBuffRecipe(
       name="buffered_training",
       client=MyClient(),
       model_loader=MyModelLoader(),
       model_ops=MyModelOps(),
       observer=MyObserver(),
       num_rounds=100,
       concurrency=8,
       buffer_size=4,
       min_open_slots=1,
       weight_metric="num_steps",
   )
   run = recipe.execute(SimEnv(num_clients=8))

Use ``SimEnv``, ``PocEnv`` or ``ProdEnv`` from ``nvflare.recipe`` after preparing
the target environment and site data. Runtime options pass to ``CollabRecipe``;
``min_clients`` defaults to ``concurrency``. To replay a fixed schedule, run
the same recipe with ``FedBuffSimEnv(simulation_plan=...)`` (a dictionary or
JSON path); see :ref:`Reproducible Simulation Plans <reproducible_simulation>`.
Export with ``recipe.export(path)``; the recipe holds no plan, so an exported
job never contains one. Components must be importable and reconstructible from
constructor arguments. ``CollabRecipe`` reconstructs these direct component
arguments in exported jobs. Bundle supporting code with the existing source
packaging and ``add_server_file``/``add_client_file`` methods. The optional
``observer`` is one object; a list of objects is not a reconstructible direct
component argument. It can delegate to other local components when needed.
``server_objects`` are named Collab objects for addressable methods, rather
than a local observer list.

Client Contract
---------------

Clients publish ``train(assignment_ids, model_version, global_model,
logical_assignments)`` and return ``(model, metrics, metadata)``. Metadata contains
``assignment_id``, ``model_version`` and ``logical_name``, selected using
``collab.site_name``. Core logical names equal physical client names. Set
``metadata["is_delta"] = True`` for an assignment-relative delta; otherwise return
a full state. The server validates identity/version. Engine objects remain
server-local; the wire uses the normal Collab tuple.

Scheduling and Aggregation
--------------------------

* ``concurrency``: maximum number of outstanding physical client assignments.
* ``buffer_size``: accepted client contributions per global-model publication.
* ``min_open_slots``: free client slots required before dispatching replacement work.

These names keep client concurrency separate from aggregation frequency. The
`FedBuff paper <https://proceedings.mlr.press/v151/nguyen22b/nguyen22b.pdf>`_
uses the symbol K for **buffer size**, not active-client count. This API uses
full parameter names. The configurable refill threshold is an implementation
extension; the immediate-refill FedBuff setting is ``min_open_slots=1``.

Version zero is initial. ``num_rounds`` counts global aggregation/publication
steps; clients may remain in flight across rounds, so a round does not imply a
synchronization barrier. The workflow stops after that many publications, with
a total contribution budget of ``num_rounds * buffer_size``. It accepts results
in actual arrival order, with
one outstanding call per client. Successful Collab callbacks enqueue replies
directly into one shared server queue; admission to that queue defines receipt
order. Per-call handles track completion/errors without retaining model payloads
or using result-reader threads.

``concurrency`` must fit the available physical clients, and
``min_open_slots`` must be between one and ``concurrency``.
``buffer_size`` may exceed ``concurrency``. Setting
``concurrency=buffer_size=min_open_slots`` gives a synchronous boundary;
``buffer_size=min_open_slots=1`` gives per-arrival updates.

The workflow publishes before refill when both boundaries are reached, and
refills before invoking the publication hook so evaluation/artifact work does
not delay dispatch. Full returned models are differenced against their exact
assignment base. The weighted average is applied to the current global model
with ``server_lr``. Weights are equal unless ``weight_metric`` selects a finite,
positive metric. CIFAR uses ``num_steps``. ``WeightedAggregationHelper`` maintains
running sums.

Comparison with Other Recipes
-----------------------------

These settings express related concepts, but the execution units differ:

.. list-table::
   :header-rows: 1

   * - Concept
     - ``FedAvgRecipe``
     - ``FedBuffRecipe``
     - ``EdgeFedBuffRecipe``
   * - Job name
     - ``name``
     - ``name``
     - ``name`` (legacy ``job_name``)
   * - Global publication budget
     - ``num_rounds``
     - ``num_rounds``
     - ``num_rounds`` (maps to ``max_model_version=num_rounds+1``)
   * - Contributions per publication
     - Selected clients in a round
     - ``buffer_size`` (exact count)
     - ``buffer_size`` (threshold)
   * - Participants in flight
     - Selected clients in a round
     - ``concurrency``
     - ``concurrency`` (devices across the hierarchy)
   * - Refill threshold
     - Not applicable
     - ``min_open_slots``
     - ``min_open_slots``
   * - Global update scaling
     - No direct recipe argument
     - ``server_lr`` (default 1.0)
     - ``server_lr`` (default 0.01)

Edge starts with model version 1; FedBuff starts at version 0. For 100 learned
publications, use ``num_rounds=100`` in either recipe. Edge translates this to
``max_model_version=101`` in its model manager configuration. Edge counts
devices behind hierarchical clients, and a batched report can cross its
publication threshold. FedBuff accepts exactly ``buffer_size`` contributions.
Their scaling defaults should not be equated.

``min_clients`` has different roles: FedAvg uses it for job startup and the
number selected per round; FedBuff uses it for startup, while ``concurrency``
limits active assignments. FedAvg weights contributions by client step count
and optional per-site weights. FedBuff uses equal weights unless
``weight_metric`` selects a client metric. Matching scheduling settings alone
does not make their aggregation equivalent. Edge's legacy manager config fields
remain supported; see :ref:`edge-fedbuff-naming` for migration and precedence.
Edge retains its independent model history and client aggregation limits.

Model Operations and Ownership
------------------------------

Supply ``ModelOps`` with four methods: ``snapshot``, ``validate``,
``difference`` and ``apply``. Operations leave inputs unchanged; ``apply`` must
return a new state. The concrete helpers live in the
:github_nvflare_link:`NumPy example <examples/advanced/collab/fedbuff/numpy_async/job.py>`
and :github_nvflare_link:`PyTorch example <examples/advanced/collab/fedbuff/pt_async_cifar10/model.py>`.
They validate keys/shapes/dtypes/finite values, aggregate floating entries and
preserve non-floating global buffers. PyTorch snapshots are detached CPU tensors.
The async examples use float32 and expose no precision setting. Aggregation uses
the supplied dtype through the existing weighted helper; core adds no precision
conversion or overflow-recovery policy and has no mandatory tensor-framework
dependency.

``FedBuffTrainingCoordinator`` owns the current model. Each publication creates a
new state; active assignments reference their immutable base, shared by version. Removing
an assignment releases the coordinator's reference. The result queue and pending
call records are bounded by physical worker count; retained bases by active-client count, plus the
current model/accumulator. Observers own any evaluation histories. Do not mutate
borrowed model states, including in client training; create a local model/copy
before in-place updates.

Model Loader, Observer and Update Hooks
---------------------------------------

``model_loader.load_model()`` is required and returns the initial model state.
The observer is optional. Its methods are invoked locally by the workflow;
``@collab.init``/``@collab.final`` apply only to the primary Collab object and
registered named objects, not to a nested observer. The workflow registers
``close()`` before ``initialize()`` so controlled failures still release resources.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Hook
     - Contract
   * - ``initialize()``
     - Optional observer setup, before loading the initial model.
   * - ``on_model(model, version)``
     - Initial and each published model.
   * - ``on_update(update)``
     - Inspect a validated update before accumulation.
   * - ``on_event(event)``
     - Dispatch/accept identity/version metadata; no models.
   * - ``on_finish(model, version)``
     - Normal completion.
   * - ``close()``
     - Always called, including partial initialization/failure.

An optional ``update_transform(AcceptedUpdate)`` returns a model-operations-compatible
replacement delta. Optional ``initialize()``/``close()`` manage its resources.
The context distinguishes the assignment base, current model/version, original
client delta, weight, metrics and metadata. ``staleness`` is current minus base
version. For delta uploads, full ``returned_model`` is reconstructed only on
demand and cached; delta-only consumers incur no reconstruction. Explicit
full-state access can fail if the unscaled state is unrepresentable, even when
a scaled delta is valid. Copy any state retained beyond a hook. Hooks run
serially on the workflow thread and must leave borrowed states unchanged.

.. _fedbuff_recipe_component_scope:

Component Scope
---------------

The core implementation lives in ``nvflare.collab.fedbuff.recipe``. Separate
classes keep recipe configuration, Collab execution, and training state accounting
distinct within that module.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Component
     - Owns
     - Responsibilities supplied elsewhere
   * - :github_nvflare_link:`fedbuff_recipe.py <nvflare/collab/fedbuff/recipe.py>`:
       ``FedBuffRecipe`` and ``FedBuffWorkflow``
     - Configuration/export; Collab calls; actual-arrival dispatch/result
       delivery through one bounded result queue; timeout/abort cleanup;
       observer hooks.
     - Numerical acceptance/publication belongs to the coordinator. The loader
       supplies the initial model; the observer supplies artifacts; model operations supply arithmetic.
   * - :github_nvflare_link:`FedBuffTrainingCoordinator
       <nvflare/collab/fedbuff/recipe.py>` and server-local records/interfaces
     - Assignment IDs, active bases and versions; client concurrency, refill and contribution
       budget; result/weight validation; exact-base deltas; buffered publication;
       update-transform context.
     - Collab RPCs, execution environments, result arrival timing,
       framework-specific arithmetic and simulation plans.
   * - Example model helpers
     - Snapshots, shape/dtype/finite checks, differences, update application and
       non-floating buffer rules.
     - Assignment scheduling, transport, training and experiment storage.
   * - Model loader, observer and client
     - Initial model construction, dataset/shards, training and optimizer state;
       evaluation, metrics and artifacts through observer hooks.
     - Core assignment/version accounting and buffered aggregation.
   * - :ref:`Simulation plan runtime <reproducible_simulation>`
     - ``FedBuffSimEnv``-only logical starts, acceptance, virtual time,
       disk evidence and model history, owned by ``FedBuffWorkflow``.
     - Recipe construction, exported job configuration and production arrivals.
   * - :github_nvflare_link:`Reproducible simulation example
       <examples/advanced/collab/fedbuff/numpy_async_reproducible>`
     - A complete ``FedBuffRecipe`` composition with independent client seed
       streams and simulation plans for fixed acceptance or virtual timing.
     - Shared execution controls, retained model/result evidence and numerical
       acceptance are supplied by the core recipe and workflow.

``FedBuffRecipe`` builds ``FedBuffWorkflow``, which invokes ``FedBuffTrainingCoordinator``.
The coordinator performs no Collab calls and uses caller-supplied model arithmetic.
Both live and planned runs use the same numerical acceptance/publication path.
A plan given to ``FedBuffSimEnv`` selects planned execution for that run, and
the workflow owns retained bases/results; core never imports the examples.

The same module defines ``Assignment``, ``FedBuffResult``, ``AcceptedUpdate``,
``FedBuffEvent``. They describe server-local state and hook inputs, and introduce
no additional wire format. The generic ``ModelOps`` interface is in
``nvflare.collab.model_ops`` for use by other recipes. Normal consumers
import ``FedBuffRecipe`` from ``nvflare.collab``; alternative orchestration can
import ``FedBuffTrainingCoordinator`` from ``nvflare.collab.fedbuff.recipe``. Protected
workflow methods are implementation reuse points rather than a public scheduler/storage
plugin API.

Reproducible Simulation
-----------------------

Actual arrivals depend on training/RPC timing; fixed seeds alone do not make them
reproducible. :ref:`Reproducible Simulation Plans <reproducible_simulation>`
describe the fixed acceptance and virtual-time controls for this
same recipe. The
:github_nvflare_link:`reproducible example <examples/advanced/collab/fedbuff/numpy_async_reproducible>`
shows an ordinary ``FedBuffRecipe`` run with a simulation plan, seed
helpers and retained experiment evidence. Its concrete model and seed helpers
remain example code, outside the installed SDK. A new async algorithm can
connect its assignment, acceptance and publication operations through the
shared execution adapter; this example needs no recipe subclass.

Failure and Recovery Limits
---------------------------

Errors/timeouts, missing or invalid results, invalid weights and hook exceptions
stop the workflow without retry. Abort/failure discards partial buffers and
stops queuing late replies. Submitted Collab calls finish or reach their configured
timeout; cleanup does not cancel remote computation. Saved observer artifacts do
not restore assignments, buffers or client optimizer state. Existing Collab
result context can supply starting weights but starts a fresh version-zero run.

Export/simulator checks do not qualify a particular production deployment.
Edge's selection capacity, publication buffer and refill threshold align
conceptually with these settings; edge retains its separate runtime and hierarchy.
