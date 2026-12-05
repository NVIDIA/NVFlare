.. _task_scoped_execution:
.. _run-tasks-in-slurm-or-kubernetes-workers:

Task-Scoped Execution on Slurm and Kubernetes
=============================================

NVFlare 2.10 lets you choose the lifetime of client compute. A client parent
(CP) starts a client job (CJ) at each site. In job-scoped execution (the
default), CJ runs successive tasks in the same job runtime. In task-scoped
execution, CJ stays resident to coordinate federation communication while CP
launches and cleans up a fresh Slurm allocation or Kubernetes Pod for each
client task attempt. In both modes, the server workflow continues across tasks
and rounds.

.. _when-to-use-task-lifetime:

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

Site IT enables the backend
---------------------------

At **each participating client site**, Site IT configures the prepared CP
workspace. Copy ``local/resources.json.default`` to ``local/resources.json``
when an active override does not exist. Keep one supported client job launcher
and add ``task_execution.launcher`` to that same file. Preserve the site's other
components, then restart or roll out CP to load the settings. Reapply the
override if deployment preparation regenerates the workspace. See
:ref:`Configuration Files <configurations>` for the site file formats and defaults.

Each site manages its own storage and scheduler access. Shared task artifacts
need coherent storage within that site. Participating sites can use separate
filesystems and keep their datasets local.

``local/study_runtime.yaml`` supplies optional, site-owned study settings such
as environment variables and dataset locations. It is separate from the
backend configuration in ``resources.json``. Researchers select the study
approved by Site IT and use its worker-visible paths.

Slurm sites
~~~~~~~~~~~

Site IT follows the :doc:`Slurm task deployment guide
<../admin_guide/deployment/slurm_task_launcher>` to configure the launcher pair,
account, partitions, worker interpreter, and resource defaults.

* **Placement.** CP can run on a login/service host or inside a CPU allocation
  that permits further Slurm submissions. A Process CJ shares CP's host and,
  when applicable, its allocation. A native Slurm CJ gets its own allocation.
  A Docker site can use Docker CP and Docker CJ with native Slurm workers.
* **Scheduler access.** Verify ``sbatch``, ``squeue``, ``sacct``, and ``scancel``
  under CP's actual runtime UID. A Docker CP needs compatible Slurm clients,
  site-managed authentication and configuration mounts, and access to the
  scheduler. Its Docker host must be an authorized cluster submit host.
* **Storage and identity.** Use the same canonical workspace path and UID on
  the submit host and compute nodes. Workers need their Python interpreter,
  dependencies, application files, and datasets at the configured paths.
  ``shared_filesystem`` and ``cgroup_enforced`` must both be ``true`` after
  verifying the filesystem and scheduler enforcement.
* **Worker connectivity.** GPU/CPU worker nodes must reach CJ's dynamic Cell
  listener. For a Process or Docker CJ, set ``worker_listener_host`` to the
  compute-reachable CP host. Docker task CJs use Linux host networking.
  Verify the route and firewall from a real allocation.

For a native Slurm CJ, the job and task launchers must have the same
``workspace_path``. Configure the CJ with ``sandbox: none`` and no image.
Workers use one node and require CPU and memory requests, including GPU
workers. This profile rejects ``additional_node_command``, worker images in
``launcher_spec``, and ``mem_per_gpu_in_GiB`` requests.

For a Docker host outside the compute cluster, verify scheduler access,
worker-to-CJ routing, and shared storage separately. A reachable login node or
a successful Docker launch establishes only part of that deployment.

Kubernetes sites
~~~~~~~~~~~~~~~~

Site IT follows the :doc:`Kubernetes task deployment guide
<../admin_guide/deployment/kubernetes_task_launcher>` to configure
``ClientK8sJobLauncher`` and ``K8sTaskLauncher`` at each site.

* **Placement.** Configure the namespace, coordinator image selection, worker
  image, service accounts, and resource defaults in the prepared site kit.
  CP uses Kubernetes API permissions to create and clean up workers.
* **Storage and identity.** Configure separate CP workspace and jobs PVCs in
  ``helm_chart/values.yaml``. Match the launcher PVC names, mount paths, and
  nonroot UID/GID in ``local/resources.json``. Verify concurrent access when
  CJ and workers can be scheduled on different nodes.
* **Dataset access.** Verify a real sample in a worker Pod using the intended
  image and UID/GID. A dataset mounted only in CJ also needs a worker mount.
  Site IT configures worker dataset PVCs and Secret references through the
  selected study in ``local/study_runtime.yaml``. With task-scoped execution,
  the worker receives the study datasets and Secrets.
* **Worker connectivity.** Allow worker-to-CJ Pod traffic on the dynamic Cell
  listener through cluster routing and NetworkPolicy. Workers also need
  access to the configured images and shared job artifacts.

Configure study-specific worker placement, labels, and image pull settings in
``studies.<study>.worker_pod_template``. The study's ``pod_template`` configures
CJ separately. Follow the backend guide's supported template fields and
launcher-owned security and workspace settings.

After changing the prepared kit, stage it with ``nvflare deploy k8s stage``
and apply the Helm upgrade. Verify the settings mounted in the running CP.

.. _researcher-selects-task-lifetime:

Researcher opts in to task-scoped execution
-------------------------------------------

1. Confirm with Site IT which sites support task-scoped execution, the
   approved study and images, and the worker-visible dataset paths.
2. Check :ref:`recipe_execution_lifetime` for supported recipes. Task workers
   support ``ClientAPIExecutor``, ``StatisticsExecutor``, and ``NPTrainer``.
   Client API scripts must use in-process execution
   (``launch_external_process=False`` when constructing a recipe).
3. Select task-scoped execution before exporting. For an existing recipe, use
   the common client configuration helper:

   .. code-block:: python

       recipe.add_client_config({"execution_lifetime": "task"})
       recipe.export("/tmp/task-jobs")

   Recipes listed with constructor support also accept
   ``execution_lifetime="task"`` directly. With the Job API, pass
   ``execution_lifetime="task"`` to ``FedJob`` or call
   ``job.set_execution_lifetime("task", target="site-1")`` for one site.
   Handwritten client configs set both ``"execution_lifetime": "task"`` and
   ``"format_version": 3`` at the top level of
   ``config/config_fed_client.json``. Recipe and Job API exports supply the
   format version automatically.

4. Size workers with portable ``resource_spec`` or native ``launcher_spec``
   compute fields. Use ``cj_resource_spec`` for CJ's separate budget. For
   example, merge these fields into the exported ``meta.json``:

   .. code-block:: json

       {
         "resource_spec": {
           "@default": {"num_of_cpus": 4, "memory": "8Gi", "num_of_gpus": 1},
           "server": {"num_of_cpus": 1, "memory": "2Gi", "num_of_gpus": 0}
         },
         "cj_resource_spec": {
           "@default": {"num_of_cpus": 1, "memory": "2Gi", "num_of_gpus": 0}
         }
       }

   Each worker requests four CPUs, 8 GiB, and one GPU. CJ requests one CPU,
   2 GiB, and zero GPUs. Set worker ``num_of_gpus`` to ``0`` for CPU compute.
   Size CJ for model transfer, filters, and result processing as well as
   coordination, especially when exchanging large models.
   A Process CJ has no enforced coordinator budget. Omit a nonzero
   ``cj_resource_spec`` for that site. Use site-specific entries when the
   federation has different coordinator types. Kubernetes jobs also need a
   CJ image from job metadata or the site's study settings.

5. Preserve the application state needed by the next worker and submit the
   exported job through the normal NVFlare CLI. Local simulation uses
   job-scoped execution. Sites that configure task workers can also run
   job-scoped applications through their job launcher.

SCAFFOLD workflows and cross-site evaluation that asks clients to submit local
models require job-scoped execution. FedCE also requires job-scoped execution
to retain local state. Worker component configs reject ``execution_scope`` and
``component_dependencies``. Evaluation of a server-provided global model is
supported. See the recipe compatibility table for additional restrictions.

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

Export, submit, and verify a small job
--------------------------------------

After Site IT enables both sites, use the
:github_nvflare_link:`Hello PyTorch example <examples/hello-world/hello-pt>`
from a checkout matching the deployed version. Install its declared
dependencies in the export environment and ensure the site runtimes contain
the application dependencies. From the example directory, export a
two-client, three-round job with synthetic data:

.. code-block:: bash

    export JOB_ROOT=/tmp/nvflare-task-jobs
    python job.py --export --export-dir "$JOB_ROOT" \
      --execution_lifetime task --dataset synthetic --n_clients 2 --num_rounds 3

Use the site's agreed resource budgets, study, and images before submission.
The example defaults to CPU computation. For CUDA qualification, use the
backend guide's GPU probe and verify actual CUDA work in each worker.

.. code-block:: bash

    export ADMIN_KIT=/path/to/admin/startup-kit
    export STUDY=default
    nvflare job submit -j "$JOB_ROOT/hello-pt" --study "$STUDY" --startup-kit "$ADMIN_KIT"
    export JOB_ID='job-id-from-submit'
    nvflare job wait "$JOB_ID" --study "$STUDY" --timeout 1800 --startup-kit "$ADMIN_KIT"
    nvflare job download "$JOB_ID" --study "$STUDY" -o "$JOB_ROOT/results" --startup-kit "$ADMIN_KIT"

Set ``STUDY`` to the study approved by Site IT. The value ``default`` selects
the default study.

Confirm ``FINISHED:COMPLETED``, contributions from both sites, the expected
round count, and a valid final model. Check restoration of local state on
successive training tasks. Then have Site IT verify worker release using
Slurm accounting or Kubernetes shutdown evidence, and run another allocation
to confirm capacity reuse. A successful training result and confirmed resource
release are separate observations.

If a worker cannot open data, check its resolved path, UID/GID, and mounts.
If it cannot connect to CJ, check the advertised address, dynamic listener,
and compute-node routing. If it stays queued, inspect scheduler admission,
resource requests, and queue deadlines. CP must stay alive through worker
cleanup. Follow the backend guide's reconciliation procedure after CP loss.

Monitor, abort, and recover
---------------------------

Use the same job ID, study, and admin kit to inspect logs or abort a run:

.. code-block:: bash

    nvflare job logs "$JOB_ID" --study "$STUDY" --site all --tail 200 --startup-kit "$ADMIN_KIT"
    nvflare job abort "$JOB_ID" --study "$STUDY" --startup-kit "$ADMIN_KIT"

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
