.. _task_scoped_execution:

Task-Scoped Execution on Slurm and Kubernetes
=============================================

NVFlare 2.10 lets you choose the lifetime of client compute. A client parent
(CP) starts a client job (CJ) at each site. In job-scoped execution (the
default), CJ runs successive tasks in the same job runtime. In task-scoped
execution, CJ stays resident to coordinate federation communication while CP
launches and cleans up a fresh Slurm allocation or Kubernetes Pod for each
client task attempt. In both modes, the server workflow continues across tasks
and rounds.

When to use task-scoped execution
---------------------------------

* Release worker GPUs while other sites finish their tasks or the server
  aggregates results. The scheduler can reuse those GPUs after worker cleanup
  is confirmed. The coordinator remains available on its own resource budget.
* Let sites acquire GPUs at different times. A synchronous round still waits
  for its required results, but sites can complete their tasks without holding
  GPU allocations simultaneously for the whole job.
* Give each Slurm task its own queue wait and wall-time lease. An early site's
  job-long GPU allocation can otherwise expire while another site is still
  queued. CP and CJ still need to outlive the federation job and cleanup, and
  queueing and execution must fit the configured deadlines.

Fresh workers repeat startup, imports, data loading, and checkpoint I/O. Compare
that overhead with the time and resources retained between tasks by your job.

.. list-table:: Job-scoped and task-scoped execution
   :header-rows: 1
   :widths: 24 38 38

   * - Behavior
     - Job-scoped execution (default)
     - Task-scoped execution
   * - Client configuration
     - ``execution_lifetime="job"``
     - ``execution_lifetime="task"``
   * - Compute location
     - The resident CJ executes successive tasks.
     - A fresh worker executes each task attempt.
   * - Compute resources
     - CJ retains its CPU, memory, and any GPUs for its lifetime.
     - Each worker has its own allocation or Pod. CJ has a separate budget.
   * - Local application state
     - Objects can remain in memory across tasks.
     - State needed by the next worker must be checkpointed and restored.
   * - Site setup
     - The ordinary job launcher starts CJ.
     - Site IT also configures a compatible task launcher and worker access.

Researcher opts in to task-scoped execution
-------------------------------------------

1. Check :ref:`recipe_execution_lifetime` for supported recipes. Task workers
   support ``ClientAPIExecutor``, ``StatisticsExecutor``, and ``NPTrainer``.
   Client API scripts can run in process or as one external trainer per task.
   For a recipe that exposes ``launch_once``, set ``launch_external_process=True``
   and ``launch_once=False`` to use an external trainer. A ``FedJob`` can configure
   the same options through ``ScriptRunner``. External trainers support single-node
   PyTorch DDP with ``torchrun``. Request GPUs in the worker's compute requirements
   and use rank 0 to receive the assignment and send the result.
2. For an existing recipe, select task-scoped execution before exporting.

   .. code-block:: python

       recipe.add_client_config({"execution_lifetime": "task"})

   Recipes listed with constructor support also accept
   ``execution_lifetime="task"`` directly. With the Job API, pass
   ``execution_lifetime="task"`` to ``FedJob`` or call
   ``job.set_execution_lifetime("task", target="site-1")`` for one site.
   Handwritten client configs set both ``"execution_lifetime": "task"`` and
   ``"format_version": 3`` at the top level of
   ``config/config_fed_client.json``. Recipe and Job API exports supply the
   format version automatically.

SCAFFOLD workflows and cross-site evaluation that asks clients to submit local
models require job-scoped execution. Evaluation of a server-provided global
model is supported. Worker component configs reject ``execution_scope`` and
``component_dependencies``. Local simulation uses job-scoped execution.

Confirm with Site IT
--------------------

Confirm the following with each participating client site before exporting.

* Which launcher pair the site has enabled. Slurm workers can use a Process,
  Docker, or native Slurm CJ under the corresponding site profile. Kubernetes
  workers use a Kubernetes CJ.
* The approved study name, the worker-visible dataset paths, and any worker
  runtime or image requirements. For Kubernetes, confirm the worker dataset
  mounts, Secret references, and approved CJ image.
* The available CPU, memory, and GPUs, any queue or deadline constraints, and
  whether the site's CJ can enforce a separate resource budget.

Site IT configures the launchers in the client workspace's
``local/resources.json`` and any per-study settings in
``local/study_runtime.yaml``. See the
:ref:`site configuration file locations <config_file_locations>` and the
:doc:`Slurm <../admin_guide/deployment/slurm_task_launcher>` and
:doc:`Kubernetes <../admin_guide/deployment/kubernetes_task_launcher>`
deployment guides for setup and worker preflight.

Set worker and coordinator resources
------------------------------------

Use portable ``resource_spec`` or native ``launcher_spec`` compute fields to
size workers. Set portable worker and coordinator budgets in the recipe
before export so they are included in the generated ``meta.json``. This example
assumes ``site-1`` uses a Process CJ and ``site-2`` uses a CJ that can enforce
its own budget.

.. code-block:: python

    from nvflare.apis.job_def import JobMetaKey
    from nvflare.recipe import set_recipe_meta

    set_recipe_meta(
        recipe,
        JobMetaKey.RESOURCE_SPEC,
        {
            "@default": {"num_of_cpus": 4, "memory": "8Gi", "num_of_gpus": 1},
            "server": {"num_of_cpus": 1, "memory": "2Gi", "num_of_gpus": 0},
        },
    )
    set_recipe_meta(
        recipe,
        JobMetaKey.CJ_RESOURCE_SPEC,
        {"site-2": {"num_of_cpus": 1, "memory": "2Gi", "num_of_gpus": 0}},
    )

Each worker requests four CPUs, 8 GiB, and one GPU. Set the worker
``num_of_gpus`` to ``0`` for CPU compute. The CJ at ``site-2`` requests one
CPU, 2 GiB, and zero GPUs. Size CJs for model transfer, filters, and result
processing as well as coordination.

A task worker can exit before the resident CJ uploads its PyTorch result.
By default, the CJ materializes the result as concrete tensors. Uploading a
large result can make a model's worth of file-backed tensor pages resident in
the CJ.

For ``execution_lifetime="task"``, opt in to disk-backed upload before export.

.. code-block:: python

    recipe.add_client_config({"enable_task_result_disk_offload": True})

This client setting is independent of the server's ``enable_tensor_disk_offload``.
On the disk-backed path, the CJ reads saved tensor bytes after the worker exits
and buffers complete tensor items. Allow for the largest tensor and transport
buffers when sizing the CJ. Configured result filters still receive concrete
tensors. With offload enabled, callbacks that read or edit tensor values must
declare ``requires_materialized_task_result(task_name)`` for the tasks they
consume. That declaration can restore model-sized mapped memory in the CJ.
See :ref:`task_result_callbacks` for details and the
`offload tests and benchmark <https://github.com/NVIDIA/NVFlare/pull/5952#testing>`_.

A Process CJ rejects a nonzero ``cj_resource_spec`` budget at launch. A site
entry inherits fields from ``@default``, so an empty entry cannot cancel that
budget. In a mixed federation with any Process CJs, omit ``@default`` from
``cj_resource_spec`` and list budgets only for task-scoped sites whose CJs can
enforce them.

For each Kubernetes client that needs a CJ image override, set
``launcher_spec.<site>.k8s.image`` using its client site name. The shared
``launcher_spec.default.k8s.image`` applies to Kubernetes server jobs too
and can replace the server's configured study image. Set ``launcher_spec``
in a recipe with ``set_recipe_meta`` and ``JobMetaKey.JOB_LAUNCHER_SPEC``.
When a client has no image override, its launcher uses that site's
``container.image`` for the selected study in ``local/study_runtime.yaml``.
See :ref:`Kubernetes per-study worker settings <kubernetes_task_study_runtime>`
for worker image selection.

Preserve training state between workers
---------------------------------------

The received global model and the previous local training checkpoint serve
different purposes. Save and restore optimizer, scheduler, random-number,
and data-position state when the algorithm needs them across tasks.

After ``flare.init()``, Client API scripts read
``flare.system_info()["task_checkpoint"]``. Its ``input`` is the previous
successfully committed checkpoint path, or ``None`` initially. Write the new
candidate to ``output`` before completing the task. The runtime promotes it
on successful local task completion. The application owns the checkpoint
format and restoration logic.

The :github_nvflare_link:`Hello PyTorch client
<examples/hello-world/hello-pt/client.py>` demonstrates native PyTorch
checkpoint save and restore. A file readable by CJ still needs to be readable
by the worker's runtime identity and mount layout.

FedCE supports task-scoped execution when the training script restores and
updates the client's previous locally trained model and minus-model validation
scores through the checkpoint. See :ref:`recipe_execution_lifetime` for the
FedCE checkpoint requirements and the reference example.

Export, submit, and verify a small job
--------------------------------------

Ask Site IT for an approved study that contains exactly the two test client
sites. The example's ``--n_clients 2`` sets the minimum client count. The export
uses an ``@ALL`` deploy map, so all eligible clients in the selected study can
receive the job. See :ref:`multi_study_guide` for study enrollment.

Use the
:github_nvflare_link:`Hello PyTorch example <examples/hello-world/hello-pt>`
from a checkout matching the deployed version. Install its declared
dependencies in the export environment and ensure the site runtimes contain
the application dependencies. The synthetic-data example runs on CPU. In
``job.py``, add the following inside ``create_recipe()`` before ``return recipe``
to request zero GPUs even at sites that default to GPU workers.

.. code-block:: python

    from nvflare.apis.job_def import JobMetaKey
    from nvflare.recipe import set_recipe_meta

    set_recipe_meta(recipe, JobMetaKey.RESOURCE_SPEC, {"@default": {"num_of_gpus": 0}})

If you set explicit CPU or memory budgets, include them in that same
``resource_spec``. Remove native GPU requests for this run, including any
Slurm ``gpus_per_node`` or Kubernetes ``num_of_gpus`` fields in
``launcher_spec``. Confirm with Site IT that site-provided launch options
also produce CPU-only workers. From the example directory, export the
two-client, three-round job.

.. code-block:: bash

    export JOB_ROOT=/tmp/nvflare-task-jobs
    python job.py --export --export-dir "$JOB_ROOT" \
      --execution_lifetime task --dataset synthetic --n_clients 2 --num_rounds 3

Set ``STUDY`` to the approved two-client study name. Use ``default`` only when
the default study is scoped to those two sites.

.. code-block:: bash

    export ADMIN_KIT=/path/to/admin/startup-kit
    export STUDY=two-client-study
    nvflare job submit -j "$JOB_ROOT/hello-pt" --study "$STUDY" --startup-kit "$ADMIN_KIT"
    export JOB_ID='job-id-from-submit'
    nvflare job wait "$JOB_ID" --study "$STUDY" --timeout 1800 --startup-kit "$ADMIN_KIT"
    nvflare job download "$JOB_ID" --study "$STUDY" -o "$JOB_ROOT/results" --startup-kit "$ADMIN_KIT"

Confirm ``FINISHED:COMPLETED``, contributions from both sites, the expected
round count, and a valid final model. Check restoration of local state on
successive training tasks. Then have Site IT verify worker release using
Slurm accounting or Kubernetes shutdown evidence, and run another allocation
to confirm capacity reuse. A successful training result and confirmed resource
release are separate observations.

For CUDA qualification, follow the backend guide's GPU probe and verify CUDA
work in each worker.

If a worker cannot open data, check its resolved path, UID/GID, and mounts.
If it cannot connect to CJ, check the advertised address, dynamic listener,
and compute-node routing. If it stays queued, inspect scheduler admission,
resource requests, and queue deadlines. CP must stay alive through worker
cleanup. Follow the backend guide's reconciliation procedure after CP loss.

Monitor, abort, and recover
---------------------------

Use the same job ID, study, and admin kit to inspect the server log or abort a
run.

.. code-block:: bash

    nvflare job logs "$JOB_ID" --study "$STUDY" --site server --tail 200 --startup-kit "$ADMIN_KIT"
    nvflare job abort "$JOB_ID" --study "$STUDY" --startup-kit "$ADMIN_KIT"

To include client coordinator logs, call ``recipe.enable_log_streaming()``
before export and confirm that Site IT permits job log streaming. For a
task-scoped run, ``--site all`` retrieves the server log and any coordinator
logs that have reached the server. The Hello PyTorch example leaves this
recipe option off. See :ref:`job_cli` for details.

For training-script logs, ask Site IT for the worker's per-attempt files.
Share the job ID, the client site, and the attempt ID if known. With file
logging configured, look for files such as ``task_<attempt_id>_log.json``.
The worker checks ``NVFL_LOG_ROOT``, ``NVFL_AUDIT_ROOT``, and
``NVFL_RESULT_ROOT`` in that order. The first non-empty setting puts the
files under ``<root>/<site>/<job-id>``. By default, the files are in the job
run directory on the
:doc:`Slurm shared workspace <../admin_guide/deployment/slurm_task_launcher>`
or the :doc:`Kubernetes jobs PVC <../admin_guide/deployment/kubernetes_task_launcher>`.

An abort acknowledgement means the request was accepted. Site IT confirms
physical worker shutdown and capacity release through the backend's native
evidence. For Slurm, match allocation and step IDs in the task journal with
controller and accounting records. For Kubernetes, inspect the owned Pod UID,
container/sandbox shutdown evidence, and any retained finalizer.

Automatic recovery depends on the coordinator profile:

* **Native Slurm CJ.** Eligible worker or CJ infrastructure loss can trigger
  coordinator replacement after CP confirms the old CJ and worker allocations
  have settled. The application restores its committed checkpoint.
* **Kubernetes CJ.** Recovery requires the persistent jobs PVC profile and
  confirmed CJ/worker shutdown before replacement.
* **Process or Docker CJ with Slurm workers.** Automatic CJ recovery is
  disabled for these profiles. CP continues worker cleanup while alive.

Site IT configures the recovery budget. Researchers implement checkpoint
restoration and size task deadlines to include queueing and recovery. See
:doc:`the recovery guide </design/client_job_recovery>` for failure eligibility,
restart-budget behavior, and checkpoint requirements.

After CP loss, preserve the workspace, task identities, and credentials while
Site IT reconciles coordinators and workers. CP restart adoption is unsupported.
Use the :doc:`Slurm cleanup procedure
<../admin_guide/deployment/slurm_task_launcher>` or
:doc:`Kubernetes operations guide
<../admin_guide/deployment/kubernetes_task_launcher>` before restarting or
resubmitting affected work.

After a Kubernetes API error during CJ cancellation, Site IT must verify
shutdown of the CJ Pod by UID and removal of its credential Secret, in addition
to confirming worker shutdown. The known CJ cleanup issue is tracked in
`#5791 <https://github.com/NVIDIA/NVFlare/issues/5791>`_.
