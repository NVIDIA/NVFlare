.. _slurm_task_launcher:

Slurm task execution
====================

This guide is for site operators enabling disposable CPU or GPU workers.
Start with :ref:`slurm_job_launcher` for provisioning, parent placement,
networking and ordinary job-lifetime execution. The Slurm CJ profile uses
``nvflare.app_opt.job_launcher.slurm.launcher.ClientSlurmJobLauncher``.
The deployed application's ``execution_lifetime`` selects the behavior:

* ``job`` runs computation in the resident Client Job (CJ) allocation.
* ``task`` keeps CJ for federation coordination and creates a separate Slurm
  allocation for each task attempt. The persistent Client Parent (CP) submits
  the workers and retains responsibility for their cleanup.

Applications must save and load optimizer, RNG and data-position state needed
across workers. The implementation uses the common task runtime. For design
and lifecycle details, see the
`Slurm launcher design <../../../design/slurm_job_launcher_design.md>`_.

CPU and GPU task profiles
-------------------------

Configure the resources each application needs; a site can run CPU-only tasks
without a GPU task profile. The task request selects resources independently
of the CJ: ``gpu_count=0`` submits ``--gres=none``; a positive count submits
``--gres=gpu:<count>`` and receives device visibility from that allocation.
Explicitly clearing GRES is limited to this task-capable profile. Existing
resident ``ClientSlurmJobLauncher``/``ServerSlurmJobLauncher`` behavior is
unchanged: portable zero GPU metadata adds no GRES option, and native
``gpus_per_node: 0`` remains invalid. Clusters without a GRES plugin have not
been qualified for the experimental task profile's ``--gres=none`` option.
CPU/memory requests, cancellation, immutable result handoff, receipt retention
and cleanup observation apply to both. Normal worker teardown releases its
allocation before result upload; unconfirmed release is reported separately
from the successful application result.

Native Slurm GPU admission does not depend on the Process backend's GPU
allocator. The existing CPU-only Process implementation is a base-revision
limitation, not the target resource scope for either backend. Process GPU work
is separate from this Slurm implementation. Supporting a GPU resource request
does not add multi-machine execution or a torchrun/DDP contract.

CP placement
~~~~~~~~~~~~

Run CP as a persistent service outside Slurm when possible. It must have
scheduler access and access to the shared workspace, and its configured
``parent_host`` must be reachable from CJ nodes. CP may also run inside a
Slurm allocation; ``SLURMD_NODENAME`` supplies the parent host when no explicit
``parent_host`` is configured. In either placement CP must outlive its CJs
and task cleanup. A CP allocation wall limit can interrupt that ownership;
this adapter does not recover owners after CP itself crashes.

CJ and compute resource budgets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Existing portable ``resource_spec`` and native Slurm ``launcher_spec`` fields
describe compute. With job lifetime they apply to the resident CJ. With task
lifetime they apply to each physical task allocation. A task-mode CJ uses
the separate ``cj_resource_spec`` budget instead of inheriting compute CPU,
memory or GPUs. Omitted CJ fields use the trusted site's ``cj_cpu_cores``
(default 1), ``cj_memory_mb`` (default 1024) and ``cj_gpu_count`` (default 0).
An explicitly requested CJ GPU is independent of task GPUs and remains held
for that CJ's lifetime. The site's CJ partition must support that request.

For example, a task application may supply::

    {
      "resource_spec": {
        "@default": {"num_of_cpus": 4, "memory": "4Gi", "num_of_gpus": 1}
      },
      "cj_resource_spec": {
        "@default": {"num_of_cpus": 1, "memory": "1Gi", "num_of_gpus": 0}
      }
    }

Shared export and server submission derive task sites from the actual client
configs, including mixed lifetimes and ``@ALL`` deployments. They add the
applicable CJ entries even when the application omits a budget. The shared
resolver merges ``@default``, ``@ALL`` and site-specific CJ fields; this
backend does not infer admission roles
from a supplied flag. CP and CJ validate the locally resolved lifetime
before application components start. Resident-job admission remains based
on its compute requirements.

Only the CJ budget enters long-lived admission. Compute CPU, memory and GPU
requests belong to each task's native allocation and are allocated by Slurm independently of the long-lived CJ budget. Every task allocation requests CPU and memory, including GPU
tasks; trusted task defaults are one CPU and 1024 MiB. Slurm allocates whole
CPU cores, so a fractional CJ CPU share rounds up to the next whole core.
Task CPU requests must be whole cores. Memory quantities convert to exact
MiB. This adapter rejects custom resource-manager requirements and positive
per-GPU memory requirements that it cannot enforce.

Native ``launcher_spec`` timing fields apply to both the CJ and its task
allocations: ``time`` is preserved for each allocation, and ``pending_timeout``
is bounded by the respective trusted site limit. Splitting CPU, memory and
GPU budgets does not discard the job timing policy.

Process CJ on a login node or submit host
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A trusted site can keep both CP and CJ on a login node or submit host while
running task workers in Slurm. Configure the existing
``nvflare.app_common.job_launcher.client_process_launcher.ClientProcessJobLauncher``
as the site's only client job launcher. The coordinator runtime is derived from
that component when CP and CJ load the site's task policy::

    {
      "components": [
        {
          "id": "job_launcher",
          "path": "nvflare.app_common.job_launcher.client_process_launcher.ClientProcessJobLauncher"
        }
      ],
      "task_execution": {
        "launcher": {
          "path": "nvflare.app_opt.job_launcher.slurm.task_launcher.SlurmTaskLauncher",
          "args": {
            "workspace_path": "/shared/site-1",
            "shared_filesystem": true,
            "cgroup_enforced": true,
            "worker_listener_host": "cp-host.example",
            "python_path": "/shared/runtime/bin/python",
            "cpu_cores": 2,
            "memory_mb": 4096,
            "gpu_count": 1
          }
        }
      }
    }

Merge these entries into the canonical site's ``local/resources.json``.
The application selects ``execution_lifetime: task`` as usual. The common CP
task runtime starts the real CJ process through that launcher and retains
Slurm submission, monitoring and cleanup through the task backend.
CJ's ``SlurmTaskLauncher`` requests each worker through CP. Configure
``sbatch_directives`` and scheduler executables on the task launcher for
the local cluster. The explicit listener host must be reachable from
compute nodes. CP, CJ and workers require the same canonical shared
workspace and the same installed NVFlare version.

This profile runs trusted code under the site's UID. It provides no
container isolation or enforced CPU/memory budget for CJ; nonzero
``cj_resource_spec`` budgets are rejected. Slurm still admits and tracks
each task allocation. Inherited federation-wide CJ budgets are subject to the
same rejection; jobs targeting this profile must omit nonzero CJ budgets.
Sites using ``ClientSlurmJobLauncher`` continue to require a Slurm CJ allocation.

Enabling task execution preserves existing job-lifetime applications, including
applications that omit ``execution_lifetime``. Those applications use the
ordinary job launcher's workspace, networking, study settings and image selection.

Docker CP and CJs with Slurm workers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An existing Docker CP can opt into task execution with Docker CJs and Slurm task
workers. CP remains a persistent Docker container on its user-defined network.
Job-lifetime applications continue to run in ordinary Docker CJs. For task-lifetime
applications, each CPU-only Docker CJ coordinates workers in separate Slurm
allocations. CP owns scheduler access and cleanup. A host Process CP with a Docker
CJ is outside this profile.

After preparing the client workspace, replace its job-launcher component in
the active ``local/resources.json`` with the component below. Keep the other
site components. Configure the task launcher in that same file with an explicit
``worker_listener_host``; its coordinator runtime follows the Docker launcher:

.. code-block:: json

    {
      "components": [
        {
          "id": "job_launcher",
          "path": "nvflare.app_opt.job_launcher.docker_launcher.ClientDockerJobLauncher",
          "args": {
            "workspace": "/shared/private/site-1",
            "network": "nvflare-network",
            "default_image": "registry.example/nvflare-coordinator:tested",
            "default_python_path": "/usr/local/bin/python"
          }
        }
      ],
      "task_execution": {
        "launcher": {
          "path": "nvflare.app_opt.job_launcher.slurm.task_launcher.SlurmTaskLauncher",
          "args": {
            "workspace_path": "/shared/private/site-1",
            "shared_filesystem": true,
            "cgroup_enforced": true,
            "worker_listener_host": "cp-host.example",
            "python_path": "/shared/env/bin/python",
            "cpu_cores": 4,
            "memory_mb": 4096,
            "gpu_count": 1,
            "sbatch_directives": {"account": "site-account", "partition": "gpu"}
          }
        }
      }
    }

This initial profile requires:

* A Linux Docker host and a persistent, nonroot Docker CP, using the prepared
  Docker workspace layout and ``NVFL_DOCKER_WORKSPACE`` host-path setting.
  CP's image needs the Docker SDK and Slurm client commands compatible with the
  cluster. Supply the cluster's client configuration and authentication socket
  through site-managed mounts; never embed scheduler credentials in the image.
  CP needs permission to use Docker and all four Slurm commands. Docker CJs need neither interface.
  The task backend requires a Unix-socket daemon endpoint and checks its Linux
  CPU-quota and memory-limit capabilities before creating the container.
* Exactly one ``ClientDockerJobLauncher`` in the canonical site file.
  The login node task profile applies to ``execution_lifetime="task"`` applications.
  Explicit per-site and legacy job Docker options, including
  image/entrypoint/device overrides, are rejected. Federation-wide
  ``launcher_spec["default"]["docker"]`` settings are ignored for this
  coordinator so a shared job can also target ordinary Docker sites.
  The coordinator image is site owned, contains this NVFlare version and the
  dependencies needed by federation filters and result handling, and does not
  embed scheduler or site credentials. Study environment/setup still belongs
  to the Slurm workers; study container images, mounts and secrets remain
  unsupported by the shared-path Slurm task profile.
  On a site serving both job lifetimes, keep the shared study file compatible
  with the Docker job launcher. Configure Slurm-only partition/setup defaults
  in ``task_execution.launcher.args``; the ordinary Docker launcher rejects
  Slurm-only keys in ``study_runtime.yaml``.
* A canonical shared workspace on the Docker daemon host and compute hosts,
  with coherent atomic file operations. Docker CP retains its ordinary internal
  ``/var/tmp/nvflare/workspace`` mount and also needs that workspace mounted at
  its canonical native path. Start the prepared client with
  ``NVFL_DOCKER_NATIVE_WORKSPACE=1 ./startup/start_docker.sh`` from the workspace
  to mount both views. Choose a native path that leaves the parent image's
  installation paths accessible. Site-managed startup must mount both views
  as well. CP binds the Slurm backend through
  the native view, without rewriting staged worker records. A task CJ receives a tmpfs
  root at that path, read-only ``local`` and permitted startup files, and only
  its own job directory as a persistent writable bind. Other job directories,
  startup private keys, scheduler sockets and the Docker socket are not mounted.
  Do not place scheduler credentials in ``local`` or permitted startup files.
  The existing per-job certificate requirement applies in secure mode.
* A user-defined Docker network for CP and ordinary job-mode CJs. Task-mode CJs
  use Linux host networking so Slurm workers can reach their dynamic listeners.
  CP obtains its own container's address on its configured Docker network and
  installs a per-container host entry for its site name in each task CJ. This
  preserves ordinary TCP/mTLS parent naming. CP must listen on its container
  interface, as configured by the prepared Docker runtime, rather than only on
  container loopback. ``worker_listener_host`` independently advertises the task CJ's
  compute-reachable host address. The firewall must permit these worker connections.
  Docker Desktop, shared-file parent transport and remote Docker daemons are
  unsupported in this profile. Host networking does not isolate network access;
  qualify it under the site's network and job-code trust policy.

The job's ``cj_resource_spec`` sizes each Docker coordinator independently of
compute workers and resident Docker defaults. Requested CPU and memory values
become Docker limits; omitted fields remain unspecified. These are job requests,
with no additional site ceiling or aggregate host admission in this profile.
Provision host capacity for the site's admitted jobs.

``default_job_container_kwargs`` continues to configure ordinary resident jobs,
including GPU runtime, IPC and shared-memory defaults. Task coordinators do not
inherit those defaults, including their security profiles. Coordinators always
use ``cap_drop: ["ALL"]`` and ``security_opt: ["no-new-privileges:true"]``.
Docker preserves fractional CPU shares as nanocpu quotas; a budget below
one nanocpu is rejected. CJ GPU and per-GPU memory requests are rejected. Slurm
tasks still require whole CPU cores and integer GPU counts.

CP installs the per-job Slurm backend before creating the Docker CJ and gives
CJ a job-scoped Cell capability. CJ sends only staged task identities and paths;
CP binds resources, invokes ``sbatch/squeue/sacct/scancel``, and retains cleanup
after CJ loss, cancellation or a lost reply. CP shutdown fences new launches,
keeps owners for in-flight coordinator creation, and stops late-created
coordinators. Its cleanup wait uses ``task_execution.finalization_timeout``;
a timeout signals pending cleanup to the shared client executor, which retains
registration, admission resources and credentials until cleanup is confirmed.
The task service continues physical cleanup for as long as CP remains alive;
late confirmation automatically finalizes the retained job once. The Docker CJ needs no
``SLURM_JOB_ID`` or Slurm child marker. The existing Slurm CJ profile still
requires them. Application success and scheduler-confirmed release remain
separate outcomes. Automatic CJ recovery is disabled, and parent-crash
recovery/adoption is unsupported: reconcile retained allocations before
restarting CP or resubmitting. Native workers retain the shared-UID trust
requirements described below; the Docker CJ filesystem view does not isolate
native worker code from other files accessible to that UID.

Qualify a new deployment with a small multi-round CUDA task job. Verify Docker
reports no device requests and the independent CPU/memory limits, CJ can read
only its job subtree and per-job credentials, and the worker can reach CJ's
listener. Retain task allocation/step accounting and demonstrate zero owned
GPU allocations between rounds, followed by a successful allocation on released
capacity. Also check queued/running cancellation and CJ loss. Mocked Docker API
tests do not establish these deployment properties.

Storage and recovery
---------------------

Native Slurm allocations share the site workspace under one UID. They require
trusted job code and do not enforce CP-private storage, per-job filesystem
isolation or scheduler-credential isolation. The Slurm CJ launcher warns at
startup; mTLS does not add filesystem isolation. The login node Docker profile
isolates the CJ filesystem view but keeps this native-worker trust requirement.

Keep required checkpoints and application state in the persistent job directory.
The common artifact store promotes opaque checkpoint state from verified
application completion. Unconfirmed native cleanup retains attempt payloads
and scheduler control records for investigation; it does not invalidate an
already verified result or checkpoint.

Resident ``job`` lifetime and native Slurm ``task`` execution use the common
automatic CJ recovery policy. In native Slurm task mode, eligible worker loss,
such as exceeding a Slurm time limit, can trigger a CJ restart. Before
starting a replacement, the live CP must confirm that the previous CJ exited
and all of its worker allocations have settled. An explicit job abort prevents
restart. On replacement, the application can restore its last committed
checkpoint. Resource measurements from an earlier CJ can be missing from the
final subtotal, which is then marked partial (see
:ref:`resource_statistics_reports`).

See :doc:`/design/client_job_recovery` for the common policy. Set
``NVFLARE_MAX_CJ_RESTART_FAILURES=0`` on CP, or pass
``max_cj_restart_failures=0`` through its Python ``--set`` arguments, to disable
automatic recovery. The budget counts consecutive failed starts and resets
when the CJ reaches READY.

The login node ``process`` and ``docker`` task profiles keep automatic CJ recovery
disabled in this initial implementation. CP continues cleanup while alive;
CP crash/restart adoption is not implemented for any Slurm profile. Persistent
files alone do not authorize automatic physical retry.

After an uncertain Docker coordinator create, CP looks for the generated
container name. It removes the container if it finds it. CP can also release
the job after a fresh ``NotFound`` response to a lookup started at least one
Docker client timeout after the create failed. A daemon or connection error
keeps cleanup pending. CP never sent a start request for this container. If it
appears after release, it is stopped and the site operator can remove it by the
name recorded in the CP log.

Manual cleanup after CP exits
-----------------------------

Before restarting a failed CP or resubmitting affected jobs, an operator must
reconcile its coordinators and worker allocations. Do not delete the workspace,
credentials or Slurm control records while cleanup is unconfirmed. This procedure
does not depend on an inventory command or automatic restart adoption.

1. Fence new starts at the affected site. Record the site workspace, operating
   UID, federation job IDs and the time range of the failed CP. Preserve its logs
   and ``.nvflare_slurm/tasks/*/identity.json`` and ``scheduler.jsonl`` files.
2. Match each worker's job/site/task/attempt identity to its control records.
   The attempt key is the last colon-separated field of ``execution_id`` in
   ``scheduler.jsonl``. Its scheduler name is ``nvfl-task-`` followed by the first
   48 characters of that key; its comment is ``nvfl-task:`` followed by the full
   key. **Do not use the control directory name:** it is a second hash of the key.

   If the journal is empty, recover the key from ``identity.json`` using the same
   ordered, compact JSON encoding as the launcher:

   .. code-block:: bash

      python - /path/to/control/identity.json <<'PY'
      import hashlib
      import json
      import sys

      with open(sys.argv[1], encoding="utf-8") as stream:
          record = json.load(stream)
      fields = ("job_id", "site_name", "task_id", "attempt_id")
      identity = [record[field] for field in fields]
      encoded = json.dumps(identity, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
      key = hashlib.sha256(encoded).hexdigest()
      print("name:", "nvfl-task-" + key[:48])
      print("comment:", "nvfl-task:" + key)
      PY

   Use the journal's allocation ID and cluster when available. An unresolved
   submission needs a scheduler search using the recovered name/comment, UID
   and submission time; absence of a recorded ID is not proof of non-submission.
   If identity and journal keys disagree, stop and investigate before cancelling.
3. Query the owning Slurm controller (``scontrol show job``) and accounting
   (``sacct``) for each matched allocation. Verify the UID, name/comment and
   submission time before cancelling that specific ID with ``scancel``. Query
   the recorded cluster when one is present. Inspect the allocation and all its
   batch, extern and application steps until terminal accounting is confirmed.
   An empty queue, a cancellation acknowledgement or unavailable accounting is
   insufficient evidence of release; ask the site's Slurm operators to reconcile
   missing evidence and confirm that owned compute processes/GPU use are gone.
4. Reconcile CJs separately: worker records do not inventory them. For a Process
   CJ, match the UID, full job ID, workspace and command in the process listing;
   terminate its verified process group and confirm that no members remain,
   including children of an exited leader. For a Docker CJ, use the same Docker
   daemon as CP, inspect its exact container ID/name, job command and workspace
   mounts, then stop/remove that container and confirm its absence. A saved PID
   or container-name prefix alone is insufficient ownership evidence. Native
   Slurm CJs and server allocations require their own allocation/step checks.
5. Retain a record of the matched identities, cancellation actions and final
   scheduler/process/container evidence. Only after every owned execution is
   confirmed absent should the site clear stale admission state, retire job
   credentials and restart CP. Ambiguous identity or release evidence requires
   operator investigation rather than automatic resubmission.

Live worker connections and credentials
---------------------------------------

Workers connect to their owning CJ's internal Cell listener before running
compute. The Slurm launcher advertises the CJ host from ``socket.getfqdn()``
by default. If that name is not routable from compute nodes, set the trusted
``task_execution.launcher.args.worker_listener_host`` to the CJ's reachable
host name or IP address. The listener uses its own dynamic port and inherits
the site's internal transport and connection security. Allow compute-node
connections to that host and port range. Wildcard addresses and URLs with
ports are rejected. Explicit loopback is suitable only for a qualification
deployment whose CJ and workers all share one host.

For mTLS, the bootstrap must contain a shared, readable root CA and both
client and server credential pairs. Both pairs must name this job's
``job_cert/job.crt`` and ``job_cert/job.key`` under its persistent run
directory. The launcher checks every path before submitting the worker;
workspace aliases are resolved before containment and job-path checks.
Private host paths, traversal outside the workspace, site-certificate
fallback and symlink credential files are rejected. A symlink used for the
workspace directory is permitted.
The worker joins the authenticated job Cell session and delivers analytics
live while the attempt is owned. Analytics are not spooled for post-exit
replay. Task inputs, results and checkpoints still use the shared artifact
store; worker diagnostic logs retain their separate collection path.

Shared filesystem and scheduler prerequisites
---------------------------------------------

The initial profile uses effective Slurm sandbox ``none``. CP, CPU CJ and
task allocations must share the same workspace and code/data paths. The
interpreter, Python dependencies and custom code must exist on the compute
host at the specified paths. Task cwd must be a canonical directory inside
the configured workspace. Local scratch, ephemeral allocation directories,
object-store mounts with different semantics and remapped containers are
outside this profile.

The artifact filesystem must support exclusive hardlink publication,
immutable mode-0600 files, atomic same-filesystem replacement and file and
directory ``fsync``. It must provide coherent visibility across the CJ and
compute hosts after publication. Checkpoints reuse the existing opaque
payload plus atomic manifest promotion; there is no additional state API.
Initialization exercises hardlinks, exclusive installation, replacement,
active-descriptor survival and fsync locally. This does **not** establish
cross-host coherence. Qualification must repeat these checks across hosts,
then read a real committed result and checkpoint after allocation teardown.

Slurm accounting and step records must be available. Task accounting checks
the submitter UID and attempt-derived job name; when the site stores job
comments (``AccountingStoreFlags=job_comment``), a different comment is also
rejected. Live queue and marker recovery still require the exact job comment.
Duplicate accounting identities are rejected rather than choosing a potentially
requeued or recycled job ID. Accounting permission, retention and update latency
must cover each task's full settlement window.

The site must enforce ``proctrack/cgroup`` and ``task/cgroup`` with the
required CPU/memory/device constraints. All worker descendants must remain
inside scheduler-owned cgroups. This is required for controller/accounting
evidence to establish whole-allocation settlement; a process-group-only
Slurm configuration is insufficient. ``shared_filesystem=True`` and
``cgroup_enforced=True`` are trusted operator attestations, not discovery or
changes to scheduler configuration. They must be checked against the actual
deployment before enabling this profile.

The controller reports ``COMPLETING`` while cleanup is in progress; the
adapter waits for disappearance and terminal accounting. See Slurm's
`job states <https://slurm.schedmd.com/job_state_codes.html>`_,
`accounting fields <https://slurm.schedmd.com/sacct.html>`_ and
`cgroup tracking <https://slurm.schedmd.com/cgroup_v2.html>`_.

Configure each client site
--------------------------

The site operator configures task execution in that client's prepared
workspace, not in the application job. After ``nvflare deploy prepare``, copy
``<client-workspace>/local/resources.json.default`` to
``<client-workspace>/local/resources.json`` and edit the copy. NVFlare reads
``resources.json`` when present, otherwise the ``.default`` file. Repeat for
each participating client site; paths, partitions and accounts can differ.
Running ``deploy prepare`` again regenerates the default and removes the
active copy, so reapply these site settings after redeployment.

Keep the generated ``ClientSlurmJobLauncher`` component; do not add another job
launcher. Its ``args`` control CJ placement and the default coordinator budget
(``cj_cpu_cores``, ``cj_memory_mb``, ``cj_gpu_count``). Add this top-level
``task_execution`` entry to the same file for task workers:

.. code-block:: json

    {
      "task_execution": {
        "settlement_timeout": 60,
        "poll_read_retry_timeout": 30,
        "launcher": {
          "path": "nvflare.app_opt.job_launcher.slurm.task_launcher.SlurmTaskLauncher",
          "args": {
            "workspace_path": "/shared/private/site-1",
            "shared_filesystem": true,
            "cgroup_enforced": true,
            "python_path": "/shared/env/bin/python",
            "cpu_cores": 4,
            "memory_mb": 4096,
            "gpu_count": 0,
            "sbatch_directives": {"account": "site-account", "partition": "task-compute"},
            "poll_interval": 10,
            "cancel_timeout": 120
          }
        }
      }
    }

Keep the rest of the generated ``resources.json`` content. The task launcher
must use the same ``workspace_path`` as the generated client job launcher;
its ``sbatch_directives`` can route workers to a different partition.

``task_execution.poll_read_retry_timeout`` controls how long the supervisor
tolerates consecutive ``EAGAIN``/``EWOULDBLOCK`` failures while polling task
progress and completion files. The default is 30 seconds; use a finite,
nonnegative value suited to the shared filesystem, or zero to disable retries
across polls. Each file open retains a fixed 250 ms retry-wait budget so the
supervisor can regain control for cancellation and task deadline checks.
A fully successful polling pass resets the grace period. Existing execution
deadlines continue to apply, and other file errors fail immediately.

The CP reads these trusted site settings, submits the CJ allocation, and owns
submission and cleanup of each task allocation. CJ uses a job-scoped proxy to
request tasks from CP; it does not need ``sbatch`` permission. The same site
file is visible to CJ so it can validate the job's resource binding. The
application job selects ``execution_lifetime="task"`` and requests compute
resources with ``resource_spec`` or ``launcher_spec``; it may set
``cj_resource_spec`` for the coordinator. The job cannot select a launcher
class, scheduler executable or site account.

The existing Slurm parent-listener/network configuration still applies.
Scheduler executable paths, when configured, must be available on CP.
The existing Slurm resolver locates CLI tools on CP when paths are omitted.
The worker interpreter must be available on compute hosts.
The CJ adapter reads the deployed application lifetime and preserves ordinary
resident-job behavior. In task lifetime it submits a separate CJ request
using its coordinator CPU/memory/GPU budget and the preserved timing policy.
With the default zero-GPU CJ it submits
explicit ``--gres=none`` and masks GPU visibility. Original compute metadata
remains intact for task admission.

Worker defaults come from the task launcher. Existing native
``launcher_spec["default"]["slurm"]`` and site overrides then determine
``gpus_per_node``, ``cpus_per_node``, ``mem_per_node``, time and pending timeout.
For example, ``launcher_spec["site-1"]["slurm"]={"gpus_per_node":1}`` requests
one task GPU; explicit zero overrides a GPU default. Portable CPU and memory
fields retain their usual mapping and conflict checks.

Portable and legacy compute GPU counts use the shared compute resolver;
normalized task metadata keeps them out of the whole-job CJ reservation.
Old, unnormalized task metadata that would reserve compute GPUs for the full
job fails closed and must be resubmitted through updated export/submission.
Native Slurm GPU metadata remains supported. Task and CJ capability checks
reject requirements that the selected runtime cannot enforce.

Results, cancellation and cleanup
----------------------------------

The worker publishes immutable completion after successful application
finalization and checkpoint staging. CJ validates completion identity and the
result payload before accepting it. A successful result remains successful
when Slurm cleanup cannot be confirmed. Missing or corrupt completion and
application failures remain execution failures; explicit user abort is honored.

After receiving a verified result, CJ uses
``task_execution.settlement_timeout`` as its cleanup confirmation budget;
control requests have their own bounded query timeout. It then
acknowledges computation to CP, which requests cancellation if the allocation
is still unsettled and continues cleanup in the background. The next assignment
can proceed while CP retains the old allocation's identity and replay fence.
An acknowledgement does not mark native cleanup settled.
If a completion request or reply is lost, CJ retains the notification and
retries it before requesting the next allocation. These control requests use
the configured query timeout; an unavailable CP prevents a new submission
without changing the already verified result. Closing admission requests
cancellation for every allocation even if its notification was lost.

Unconfirmed cleanup produces a warning and diagnostic with the execution ID.
Elapsed time, missing accounting and successful ``scancel`` acknowledgement
never become release proof. Confirmed release uses controller absence and
matching terminal allocation/step accounting. Report result success and cleanup
confirmation separately when investigating a run or demonstrating GPU reuse.

The client job handle preserves CJ's outcome and limits its task-owner join to
``ClientSlurmJobLauncher.task_shutdown_timeout`` (default 30 seconds).
``SYSTEM_END`` uses the same bounded budget. CP logs unresolved identities and
retains cleanup ownership while alive. Administrative investigation and native
cancellation use the site's Slurm tools; there is no operator-release file or
NVFlare override that declares an allocation released.

After CP loss or restart, inspect its retained attempt inventory from the same
site workspace::

    python -m nvflare.app_opt.job_launcher.slurm.task_inventory --workspace /path/to/site/workspace

The read-only command emits one JSON line per retained attempt, including the
job, site, task, attempt, execution ID, scheduler job name/comment, and last
recorded state. ``unconfirmed`` includes submissions with no returned allocation
ID and incomplete or damaged journals. ``confirmed_settled`` means the former CP
recorded native settlement; it is not a fresh scheduler query. No entry is
adopted or cancelled by this command. Keep the task directories until the
corresponding allocations have been reconciled.
The inventory covers task allocations only. CJ and server-job allocations use
the resident Slurm job launcher and require separate scheduler reconciliation.

For each unconfirmed entry, check the current queue under the submitting UID
using its exact scheduler name and comment. If it has an allocation ID, inspect
that ID with ``squeue`` and ``sacct --duplicates`` (including batch and other
steps). An unresolved ID needs a name/comment search and may require the site's
Slurm administrator to investigate delayed or missing accounting. Cancel only
an allocation whose ownership matches the retained identity, then recheck
controller disappearance and terminal allocation/step records. A successful
``scancel`` response, an empty queue, or elapsed time alone does not confirm GPU
release. If Slurm or accounting is unavailable, retain the inventory and
escalate through the site's normal incident process; CP restart does not adopt
these attempts or guarantee shutdown during the outage.

Recognized definite ``sbatch`` rejections fail promptly with scheduler text.
Site/Lua explanations may accompany a known rejection, including messages
printed at error level. Known resource validation errors and local errors such
as an unreadable batch script settle without an allocation. Unknown rejection
reasons, conflicting diagnostics, returned allocation IDs, lost replies and
transport timeouts retain native cleanup ownership. CP searches for an exact
name, UID and ownership-comment match and cancels it when identified. A
foreign-cluster response is cleaned up in the named cluster and never adopted
for execution.

Verification
-------------

Use the `Slurm qualification fixture <../../../../tests/integration_test/data/slurm_task_execution/README.md>`_
for CPU/GPU job/task exports, commands and evidence requirements. Local mocks
and CPU process tests do not qualify deployed scheduler behavior. Record the
application result, cleanup confirmation and capacity reuse as separate
observations. A result can pass while cleanup remains unconfirmed; a claim of
GPU release still needs Slurm evidence or a successful independent CUDA reuse.
