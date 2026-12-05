.. _reproducible_simulation:

Reproducible Simulation Plans
=============================

``FedBuffSimEnv(..., simulation_plan=...)`` replays a fixed schedule of logical
asynchronous execution for a ``FedBuffRecipe`` in simulation. A plan is a JSON
dictionary or a path to a JSON file. ``FedBuffSimEnv`` and the plan format are
experimental; a general simulation plan on ``SimEnv`` is planned for a later
release. The rules are:

* The plan belongs to the simulation environment, not the recipe. A
  ``FedBuffRecipe`` is the same for every environment: run it with
  ``FedBuffSimEnv(simulation_plan=...)`` to replay, or with ``SimEnv``,
  ``PocEnv`` or ``ProdEnv`` for live arrivals.
* A plan runs only FedBuff jobs. ``FedBuffSimEnv`` raises ``ValueError`` before
  launching a job that has no FedBuff workflow.
* A plan is never exported. Recipes do not hold one, so ``recipe.export()`` and
  ``python job.py --export`` write the live FedBuff job.
* ``SimEnv``, ``FedJob.simulator_run`` and ``nvflare simulator`` have no plan
  arguments. To replay from the command line, run the job script that runs the
  recipe with ``FedBuffSimEnv``, as the examples below do.

``FedBuffSimEnv`` takes every ``SimEnv`` argument; without a plan it behaves like
``SimEnv``. For a run with a plan, the job's ``min_clients`` is capped at the
number of simulated clients, because the plan maps its logical clients onto that
pool.

Buffered Asynchronous Execution
-------------------------------

The :github_nvflare_link:`runnable NumPy example
<examples/advanced/collab/fedbuff/numpy_async_reproducible>` constructs a
``FedBuffRecipe`` and runs it from its folder with:

.. code-block:: bash

   cd examples/advanced/collab/fedbuff/numpy_async_reproducible
   python job.py --num-clients 2 --run-seed 10

Its ``make_recipe()`` returns a regular ``FedBuffRecipe`` and ``make_plan()``
builds the plan passed to it. The same run from Python, in the
``numpy_async_reproducible`` folder:

.. code-block:: python

   from job import make_plan, make_recipe
   from nvflare.collab import FedBuffSimEnv

   recipe = make_recipe(run_seed=10)
   run = recipe.execute(FedBuffSimEnv(num_clients=2, simulation_plan=make_plan(10)))

The :github_nvflare_link:`CIFAR-10 replay example
<examples/advanced/collab/fedbuff/pt_async_cifar10_reproducible>` uses the same
``FedBuffRecipe`` and shared execution adapter with a seeded PyTorch trainer and
logical CIFAR data shards. It resets client optimizer and loader state per
assignment so a logical client's result does not depend on its physical worker.

``FedBuffRecipe`` consumes an ``async_execution`` plan through its shared
execution adapter. ``logical_sequence`` names assignments in reservation order.
``arrival_sequence`` lists assignment IDs in acceptance order, independent of
physical completion order:

.. code-block:: python

   plan = {
       "format_version": 1,
       "async_execution": {
           "logical_sequence": ["a", "b", "c", "d"],
           "arrival_sequence": [1, 0, 2, 3],
           "train_seeds": [11, 12, 13, 14],
       },
   }
   recipe = FedBuffRecipe(...)
   run = recipe.execute(FedBuffSimEnv(num_clients=2, simulation_plan=plan))

The physical sites execute the logical assignments; their names do not
determine the assignment base or acceptance order. An arrival-sequence or start-time plan must have
``num_rounds * buffer_size`` assignments, and its acceptance order must be
compatible with the workflow's concurrency and refill threshold. A logical
client cannot be reserved again while an earlier assignment for that client
remains active, including across separate reservation batches. The runnable
example uses ``["alice", "bob", "bob", "alice"]`` with acceptance order
``[1, 0, 2, 3]`` to satisfy this rule.

An optional ``physical_sites`` list pins each assignment to a named physical
site; without it, available sites take pending work in FIFO order. The pinned
site names must exist in the ``SimEnv`` pool. ``dispatch.jsonl`` records the
actual assignment-to-site mapping in either mode.

``train_seeds`` are passed to the client's published ``train`` method as a
``{physical_site: seed}`` mapping. The client must apply them to its own
training/data RNG. A reused physical worker must reset or separate its data
and optimizer state by logical identity.

For virtual-time execution, replace ``arrival_sequence`` with ``timing``.
Starts are explicit, and delay distributions are sampled independently for
each assignment and phase from the plan seed:

.. code-block:: python

   constant = {"distribution": "constant", "value": 0}
   profile = {
       "download": constant,
       "train": {"distribution": "exponential", "mean": 2},
       "upload": {"distribution": "uniform", "min": 0.1, "max": 0.3},
   }
   plan["async_execution"].pop("arrival_sequence")
   plan["async_execution"]["timing"] = {
       "starts": [0, 0, 5, 8],
       "seed": 7,
       "profiles": {name: profile for name in ("a", "b", "c", "d")},
       "horizon": 20,
   }

The virtual clock advances through start, download, train and upload events.
Assignments bind to the published model at their start event, even if all
physical workers are busy. Upload events release stored results for acceptance.
Events at or after the horizon are not accepted. Starts at one time are
reserved as a batch; at equal times, starts precede phase completions. The
plan must leave enough free workflow slots at each start. A virtual deadline
limits logical progress; it is not a wall-clock timeout for client calls.

An external scheduler can supply one concrete duration per phase and
assignment in ``timing.delays`` in place of ``seed`` and ``profiles``.
For example, ``{"download": 0.1, "train": 2.0, "upload": 0.3}`` specifies
the three phase durations for one assignment. This supports measured traces
and samplers with correlated delays without registering Python code in FLARE.

To specify the exact order at equal times, use ``timing.events`` with
``timing.horizon`` in place of ``timing.starts`` and the delay controls.
Each event contains ``virtual_time``, ``assignment_id`` and ``phase``.
List phases in execution order and start assignments in sequential ID order.
Consecutive starts at the same time form one reservation batch. An upload can
therefore precede a same-time start, allowing that start to bind to the model
published by the upload. Specify ``async_execution.base_versions`` to require
a particular base version for each assignment.

Ordered plans can end after the final publication or include one final phase
at or beyond the horizon. FedBuff records that boundary phase and stops
before accepting any upload at that time. ``timing.release_on_train`` allows a
logical client to start again after its training phase. Its pending upload
still occupies a concurrency slot. ``timing.speculative`` allows reservations
within the concurrency limit even when fewer contributions are needed for
the remaining publications. Both options default to false. The
:github_nvflare_link:`FedRevive standard planner <research/fedrevive/schedule_standard.py>`
uses these options to produce a plan before building the recipe. The
:github_nvflare_link:`custom delay example <research/fedrevive/schedule_shifted.py>`
reuses that planner to generate log-normal training delays or sample measured
durations. The :github_nvflare_link:`uniform delay example <research/fedrevive/schedule_simple.py>`
shows a minimal custom sampler. Custom samplers receive an assignment- and
phase-specific RNG.
The :github_nvflare_link:`simulation plan notebook
<research/fedrevive/simulation_plan_tutorial.ipynb>` compares baseline and
custom delay timelines and inspects their staleness before training.

Evidence and Limits
-------------------

FedBuff preflights every plan before the first training call. It applies the
same reservation and acceptance rules using placeholder uploads and a version
counter. Invalid capacity, client eligibility, and base-version expectations
fail before any client trains. Actual logical events are checked against the
preflight during execution. Physical dispatch order can vary with the worker pool.
For timed plans with preflight, a failed call aborts the run if its upload is
required for acceptance. Other call failures are logged and discarded,
including failures that arrive after the horizon. For timed plans without
preflight, the runner cannot determine which calls are unneeded, so a failed
call aborts.

The run directory ``<workspace>/<job>/server/simulate_job/simulation/`` contains
the reusable input as ``simulation_plan.json``, the expected events in ``preflight.jsonl`` and actual events in
``assignments.jsonl``, ``accepted.jsonl``, ``dispatch.jsonl``, and, for timed
plans, ``phases.jsonl``. After execution, FedBuff reads the saved logical logs
to check completeness and order against the preflight derived from the input
plan. It also checks that the saved copy of the input plan still matches what was
loaded at launch. A mismatch fails the run. The plan is never part of the job
configuration: for each run, ``FedBuffSimEnv`` hands it to the server's
workflow as a private temporary file, so it is not copied to client workspaces.
The file's path is passed only to that run's simulator process. Run
simulations of a recipe one after another within a Python process; for
parallel runs, use separate processes and workspaces. ``run.jsonl`` records
``logical_trace_verified``, the normalized input's ``plan_sha256``, wall seconds,
and virtual time. Verification is ``true`` when it passes, ``false`` when it
was attempted and failed, and ``null`` when final verification did not run.
By default, ``models/`` and ``results/`` retain intermediate payloads.
Set ``async_execution.retain_artifacts`` to false to keep the traces and reclaim
temporary payloads after use. With preflight, the runner saves uploads only for
planned acceptances and reuses each version's base until its last planned
consumer finishes. Any call still in flight at the stop can read its base until
its result arrives. Unknown plan controls fail validation.

This controls logical assignments and server acceptance. Matching numerical
models also requires deterministic initialization, client training, data
loading, optional transforms and reduction behavior. A fixed FedBuff replay
does not assign virtual timestamps; choose a timed plan when the delay regime
is part of the experiment. Stored files are run evidence, not distributed
restart checkpoints.

``SimulationPlanRuntime`` (in ``nvflare.collab.fedbuff.simulation_plan``)
supplies plan claiming, trace writing and model/result storage. ``PlannedAsyncEvents`` supplies virtual events.
For another asynchronous Collab workflow, import ``AsyncExecutionAdapter`` and
``run_async_execution`` from ``nvflare.collab.fedbuff.replay``. Supply
the algorithm's state, its existing live loop, Collab submit/receive calls,
result normalization and optional event callbacks:

.. code-block:: python

   from nvflare.collab import collab
   from nvflare.collab.fedbuff.replay import AsyncExecutionAdapter, run_async_execution

   adapter = AsyncExecutionAdapter(
       state=coordinator,
       clients=physical_clients,
       contribution_budget=max_contributions,
       submit=submit,
       receive=receive,
       live_run=run_live,
       normalize=normalize_result,
       aborted=lambda: collab.is_aborted,
       on_publish=notify_model,
   )
   run_async_execution(adapter, runtime)  # runtime is None for live arrivals

The state exposes ``model``, ``version``, ``active``, ``available_slots``,
``finished``, ``reserve(names, metadata, factory)`` and
``accept(assignment, result)``; ``accept`` returns whether it published a new
model. ``reserve`` must assign sequential IDs starting at zero and return every
requested assignment. An assignment exposes ``assignment_id``,
``logical_name``, ``base_version``, ``metadata`` and its immutable base model.
The adapter can supply ``make_assignment`` when the algorithm needs a different
assignment class; that factory receives the stored base path instead of an
in-memory model. ``submit(site, assignment, **kwargs)`` schedules a physical
call; ``receive()`` returns ``(site, assignment_id, result, error)``.
``FedBuffWorkflow`` constructs this adapter. Provide
``make_planning_state`` to enable preflight and ordered timing. This callback
returns a fresh state with the same reservation and publication rules using
only logical state. Its ``accept`` receives a placeholder result. A workflow
that supports speculative reservations or release at training completion
also accepts ``speculative`` or ``released_assignments`` in ``reserve``.
Fixed replay with preflight requires the workflow to finish on the last planned
acceptance. Custom states without preflight can finish early. Exhausting the
sequence before the workflow finishes is an error in both cases.
The shared runner owns the live-versus-planned choice: it replays when given a
runtime and runs live otherwise. The workflow that owns the plan builds the
runtime, as ``FedBuffWorkflow`` does; the simulator does not supply one. This
release implements plans for FedBuff only.
