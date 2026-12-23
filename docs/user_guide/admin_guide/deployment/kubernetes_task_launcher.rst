Kubernetes task execution: deployment and operations
====================================================

This guide configures a Kubernetes site to run each assignment in a fresh CPU or
GPU worker Pod. For the researcher workflow, see :ref:`task_scoped_execution`.
The Client Parent (CP) starts and monitors Client Jobs (CJs).
Each task-mode CJ keeps federation communication, filters and result submission
resident; CP creates and cleans up its compute workers. Existing job mode keeps
compute inside CJ and remains the default.

The site chooses one matching Kubernetes CP/CJ/worker backend and owns images,
accounts, namespace and storage. Jobs supply separate resource budgets:

* ``resource_spec`` and native compute CPU/memory/GPU fields apply to workers in
  task mode and to CJ in job mode.
* ``cj_resource_spec`` applies only to task-mode coordinators. Site defaults are
  0.25 CPU, 512Mi and zero GPUs; explicit coordinator GPUs are independent.
* The site selects the worker image in its study runtime or ``task_execution``
  configuration. A job can override the CJ image, which otherwise comes from
  the study runtime.

Workers use their CJ's configured namespace. CP can share that namespace or use
a separate control namespace with explicit permissions and compatible storage.
There is no automatic namespace per job. The recommended storage profile uses a
private CP workspace PVC and a separate jobs PVC, with one job/site subPath per
CJ and its workers. Task mode requires durable storage; resident jobs stay
ephemeral unless ``persist_resident_workspaces`` is enabled explicitly.

Persistent CJs support `automatic CJ recovery <../../../design/client_job_recovery.md>`_
with the existing ``max_cj_restart_failures`` setting (default 3). Recovery waits
for confirmed CJ shutdown and settlement of every CP-owned worker before starting
a replacement on the same job/site subtree. It preserves checkpoints and avoids
repeating workspace download. Use updated images for both CP and CJ; older CJ
images do not write the workspace initialization record required for recovery.

Set ``NVFLARE_MAX_CJ_RESTART_FAILURES`` in CP's environment before startup;
``0`` disables recovery.

CJ and workers have no Kubernetes API token. CJ sends bounded commands to CP
using a per-job capability token; CP fixes the Pod manifest and admits one
unsettled attempt per job. Pod deletion alone does not prove settlement: CP uses
UID preconditions, a finalizer and container/sandbox shutdown evidence. API errors,
ambiguous creates or missing evidence retain ownership and prevent unsafe retry.
CP continues cleanup after CJ exits; CP restart adoption is not provided.

The `task execution design <../../../design/task_worker_lifecycle.md>`_ explains
the architecture and lifecycle. The configuration, storage assumptions, operational
limits and qualification steps needed to deploy this profile are included below.

Control-plane limits
--------------------

The normal job handle observes CJ lifecycle. A separate ten-second CJ observer
backs it up without using the shorter worker polling interval. CJ shutdown makes
bounded cleanup calls; CP keeps responsibility for unresolved workers.

CJ Pods also carry ``nvflare.nvidia.com/cj-settlement``. Both client and server
Kubernetes job handles use UID-preconditioned, graceful deletion and require
shutdown evidence for every admitted container and the sandbox. A DELETE reply
or API outage cannot complete cleanup. Disappearance of a Pod whose settlement
finalizer was verified is an explicit operator-release exception described below;
it is not shutdown evidence and cannot authorize automatic CJ restart. Each cleanup observation
wait is bounded to 60 seconds, with API requests bounded to at most 10 seconds;
the parent retains the handle and retries after that bound. Kubernetes SDK
transport retries are disabled so a request spends its timeout once. Healthy
execution can continue beyond this observation budget. Application return codes remain
separate from cleanup: successful completion stays successful while cleanup is
pending. Failed credential Secret deletion retains its exact name and UID for
retry; parent registration, admission resources and workspace-transfer authority
are released only after cleanup succeeds. A credential Secret write that
Kubernetes definitively rejects (for example 403 or 422) leaves no Secret to
clean up, so that launch fails and is released at once. Ordinary completion
retains the inert Pod for diagnostics after removing only the CJ settlement finalizer. Existing
server deployments must grant the parent service account ``patch`` on Pods; the
shipped server Helm Role includes it.

Admission must preserve the CJ settlement finalizer. The launcher checks the
created Pod response, including a Pod recovered after a lost create reply. If
admission stripped the finalizer, the launcher reports a launch failure, closes
task admission and requests UID-preconditioned cancellation. It retains the
handle, credentials and resources until shutdown and cleanup can be observed;
the admitted Pod may already have started before its create response arrived.

A Secret DELETE acknowledgement also does not finish credential cleanup: a
follow-up GET must show that the captured Secret UID is gone. A Secret finalizer
can keep cleanup pending. After observing the original Pod's shutdown and
releasing its settlement finalizer, the parent continues credential reconciliation
independently of any same-name replacement Pod, which it does not modify.
Deletion requests and observed Kubernetes state do not guarantee physical release;
missing or ambiguous shutdown evidence retains ownership for reconciliation
unless the protected Pod record is administratively released as described below.

CP retains attempt identities to fence delayed requests and lost replies. The
trusted task launcher ``max_attempts`` setting (positive integer, default 10,000)
bounds all retained identities per job, including locally rejected launches.
Unknown cancel-before-launch identities also have a limit of 128. Exceeding either
quota closes admission and cancels owned execution without evicting old fences.
Existing poll/cancel operations and CP cleanup remain available. Size the history
quota for the expected number of assignments; it does not provide automatic retry.

Do not clear an unresolved finalizer solely to remove a stuck Pod. Verify runtime
shutdown before operator reconciliation after CP loss, node loss or missing
settlement evidence. No timeout or subsequent 404 substitutes for that proof.

Site prerequisites
------------------

The recommended site profile uses two pre-provisioned claims: a private CP
workspace PVC and a separate jobs PVC shared by this site's CJs and task workers.
CP mounts the jobs PVC once at ``job_workspace_pvc_root``; each CJ/worker mounts
only its own job/site subtree. Never mount CP's private workspace claim in CJ or
worker Pods. This keeps the PVC count fixed as jobs and attempts increase.

Use an existing namespace and preapproved worker image. For pods on
different nodes the jobs volume must support the required concurrent access
(commonly RWX); an access-mode declaration alone does not establish filesystem
semantics. All bootstrap paths are absolute paths in the same explicitly
configured mount in both pods. Configure CP's ``job_workspace_pvc_root`` as its
explicit mount of ``job_workspace_pvc``. CP creates
``nvflare-tasks/<sha256(job,site)>`` with mode 0700 and verifies its numeric owner;
CJ and workers mount that subtree at the CJ's ``workspace_mount_path`` / worker's
``workspace_root``. Existing subtrees fail rather than being reset or adopted,
except when the running CP authorizes recovery of its confirmed previous CJ.
CP, CJ and workers must share the configured nonroot UID; configure matching
numeric groups and volume permissions. No chown or privileged helper is used.
The storage driver must permit these directory and fsGroup operations.

The shared UID is a site trust assumption: mode 0700 does not separate jobs
owned by that same UID. Cross-job filesystem isolation depends on kubelet's
subPath mount boundary and the storage driver. This profile does not allocate
per-job filesystem identities or claims. Keep Kubernetes nodes and storage
components maintained, and grant applications no path to the full jobs claim.
The persistent profile rejects duplicate jobs-claim volumes and extra workspace
mounts. Trusted Pod templates retain security settings such as seccomp profiles,
supplemental groups and a read-only container root filesystem, while the launcher
enforces nonroot IDs, no privilege escalation and dropped capabilities. The
persistent CJ profile requires one container, no init/ephemeral containers, and
no host PID/IPC/network sharing; a template with sidecars is rejected.

The resident workspace download stages ``local/`` and this job's files into the
subtree. The worker mounts ``local/`` read-only from that same subtree, protecting
canonical site policy against task writes. Both CJ and worker mount the existing
site startup Secret read-only at ``startup/``; the resident workspace download
excludes startup. The Secret construction already withholds site private keys.
Set optional ``startup_secret_name`` on ``ClientK8sJobLauncher`` (and the server
job launcher when sharing its namespace) to a DNS subdomain of at most 253
characters. CJ and task workers use that exact Secret; do not configure a second
name on the task launcher. The default is
``nvflare-job-startup-<normalized-participant>``. This public kit is separate
from CP's deployment-staged ``nvflare-startup-<normalized-participant>`` Secret,
which uses encoded keys projected into filenames and includes site private keys.
The launcher leaves that CP Secret unchanged. An override must name a dedicated
public job kit; do not point it at the CP deployment Secret. To retain an existing
launcher-created Secret with canonical filename keys, configure its old name
explicitly. Names must be unique per federation
and participant within a namespace; for example, use ``federation-a-site-1`` and
``federation-b-site-1`` when two federations both have ``site-1``.

Startup Secrets carry the label ``nvflare.nvidia.com/startup-federation``, a
base32-encoded SHA-256 fingerprint of ``rootCA.pem``. CP refuses to replace a
Secret whose federation identity differs, and pins replacement to the version
it read. Identical kits are reused, and concurrent updates re-read and revalidate
ownership up to three times. Legacy unlabeled Secrets are upgraded only after
their existing CA matches. For unsecured kits without a CA, identity is a digest of the public kit
payload. Trust-root rotation or an unsecured kit change requires a new Secret
name, or an intentional operator replacement after stopping existing consumers.
A conflict fails launch with a request to configure a unique name; it never
automatically deletes another kit. CP needs ``get`` on ``secrets`` to check
ownership when a name already exists.

Task pods receive no CJ bootstrap environment, Kubernetes API token or kubeconfig.
Authorized workers still share the job's filesystem identity and can read files
already present there; this profile does not create a separate filesystem trust
boundary for job credentials. Do not distribute a cluster-admin kubeconfig.

Task workers require a direct Cell connection to their CJ for live metrics. CP
injects ``NVFLARE_K8S_CJ_POD_IP`` from Kubernetes ``status.podIP``; the task launcher
advertises it with a dynamically selected CJ listener port. A job/template value
cannot override this downward-API field. Allow worker-to-CJ traffic on that port
in cluster routing and NetworkPolicy. This CellNet path requires IPv4 Pod
addresses; missing, loopback or unsupported addresses fail CJ startup.

The listener uses the site's internal scheme and connection security, including
mTLS when configured. The worker bootstrap supplies the per-job identity and
both client/server certificate-key pairs with their CA. Those files must be
readable at the same absolute paths in CJ and worker mounts; the shared jobs
workspace and startup Secret provide this layout. No site private key is needed.
Metrics are delivered while compute runs, with a 30-second reply timeout; a
rejected metric fails its attempt. Tracking-receiver exceptions are logged as in
resident job mode. Analytics no longer wait for settlement or replay from disk.

The CP JobLauncher needs its documented Pod/event/Secret permissions plus
``patch`` on ``pods`` and ``get`` on ``pods/log`` in the configured CJ/worker
namespace. The client Helm Role includes these permissions. CP may run in a
different namespace if the operator grants its account access to the target
namespace and supplies connectivity and storage. This does not create a new
namespace per job; all CJs and workers use the launcher's configured namespace.

CJ and worker service accounts need no Kubernetes API permissions. No CJ launch
Role or RoleBinding is needed. The task path creates no namespaces, claims,
accounts or Secrets; CP retains the resident launcher's existing startup and
per-job bootstrap Secrets. Pod construction is enforced by trusted CP code,
independently of admission policy. Do not mount a kubeconfig or an explicit
service-account token into CJ or worker Pods.

Configure worker ``image``, ``python_path``, ``environment``, ``run_as_user`` and
``run_as_group`` in trusted site policy. Worker resources default to the site's
``cpu_cores``, ``memory_mb`` and ``gpu_count``. The bound job overrides these with
its receiving-site portable resources or native ``launcher_spec[site]["k8s"]``
CPU/memory/GPU fields, using the existing default/site and legacy resolution
rules. Native CPU and memory quantities and distinct requests/limits are
preserved. Explicit ``num_of_gpus=0`` overrides a GPU site default. Nonzero GPU
counts become equal ``nvidia.com/gpu`` requests and limits; manual GPU visibility
settings remain forbidden. Namespace quotas/admission enforce site policy.
Private-image pull access belongs to the existing worker service account.

CJ and compute resources have separate lifetimes. In job mode the existing
``resource_spec`` and native launcher resource fields describe CJ, which runs
the computation. In task mode those same fields describe each compute worker;
``cj_resource_spec`` describes the persistent coordinator independently. A GPU
worker still needs CPU and memory in addition to its GPU. Native request/limit
fields keep their existing conflict rules and apply only to compute in task mode.

``cj_resource_spec`` is keyed by client site, with an optional ``@default``
block. It accepts ``num_of_cpus`` (including positive fractional shares),
``memory`` (Mi/Gi/Ti), ``num_of_gpus`` and ``mem_per_gpu_in_GiB``. Overrides are
merged per field. Missing CJ fields use the site's ``ClientK8sJobLauncher``
``cj_resources`` defaults: 0.25 CPU, 512Mi memory and zero GPUs. Configure these
for the site's model sizes, filters and result processing. CJ requests and
limits are equal in this profile. A positive explicit CJ GPU budget remains
independent of worker GPUs; zero-GPU CJs mask GPU visibility.

Export and submission derive task sites from the actual client configurations,
including mixed job/task deployments and ``@ALL``. They add an empty CJ entry
when no override was supplied; that entry selects site defaults. A supplied CJ
budget cannot mark a resident client as task based. Server admission reserves
only the CJ budget for those sites, leaving compute GPUs available to workers.
Kubernetes admits each worker's resource request and releases it only after
confirmed shutdown; the finalizer settlement rules are unchanged. CPU/memory
are enforced by Pod requests/limits, rather than by the FLARE GPU manager.
Kubernetes workers reject custom FLARE resource-manager requirements and
positive per-GPU memory reservations, which this Pod profile cannot enforce;
these requirements are never silently dropped when compute leaves CJ.
The separate Process backend retains its own capability and static GPU-device
assignment policy; Kubernetes defaults do not impose Process resource limits.

Queue waiting and startup use separate site-owned limits. ``queue_timeout``
defaults to ``null``: an unassigned task Pod may wait for CPU, memory or GPU
capacity while its CJ remains alive. A finite nonnegative value bounds that
queue wait; ``0`` fails immediately if the Pod is still unassigned. After a node
assignment is first observed, ``startup_timeout`` defaults to 120 seconds and
bounds startup until the Pod runs. Queue time does not consume that startup
budget. Invalid scheduling constraints and known image/container failures still
fail promptly. A timeout follows the existing cancellation and confirmed
settlement rules; it never authorizes bypassing the finalizer.

The common ``worker_timeout`` remains an overall physical-attempt budget,
including queue waiting, startup and execution. Give it enough time for expected
contention, or set it to ``null`` and rely on the job/task deadlines. Explicit
abort remains effective in every phase. Configure settlement bounds appropriate
to the termination grace period and storage driver. These task settings do not
change the job launcher's existing ``pending_timeout`` policy. A created CJ's
handle is handed to CP before the launcher waits for Running, so aborting an
unscheduled CJ deletes its Pod without waiting for that resource timeout.

For example, two CPU CJs can keep their jobs alive while their task Pods request
one GPU each from a cluster with one allocatable GPU. One worker runs and the
other queues; the GPU becomes reusable between task attempts, before CJ result
upload finishes. Kubernetes selects the next eligible Pod; this launcher does
not enforce alternating jobs. CPU/memory requests must also fit the CJs, parent
and worker. The two-job GPU-contention scenario requires cluster qualification.

Both portable ``resource_spec`` GPU requests and native ``launcher_spec`` GPU
requests are supported for workers. Do not specify both for the same resource.
Resubmit older persisted task jobs with portable GPUs so submission derives
their CJ admission entries. Old metadata that would still reserve compute GPUs
for the whole job is rejected before a CJ/task Pod is launched.

Configure the generated client chart's existing ``persistence.workspace`` claim
for private CP state, then enable its optional ``persistence.jobs`` mount before
installing/upgrading the CP Deployment. For site-1, merge these settings into
``helm_chart/values.yaml`` after ``nvflare deploy prepare``::

   persistence:
     workspace:
       claimName: site-1-cp
     jobs:
       claimName: site-1-jobs
       mountPath: /mnt/nvflare-jobs
   securityContext:
     runAsUser: 1000
     runAsGroup: 1000
     runAsNonRoot: true
     fsGroup: 1000

Keep the generated workspace ``volumeName`` and ``mountPath`` entries. Both
claims must already exist and permit the configured nonroot identity. The chart
rejects identical CP/jobs claim names and overlapping CP/jobs mount paths. It
does not create PVCs. Leave ``persistence.jobs.claimName`` null for deployments
without this optional storage profile. Give each client site its own pair of
claims. A PVC is namespaced: CP and its CJs/workers must be able to reference the
same jobs claim in the same namespace; a cross-namespace layout requires a
separately configured shared-filesystem arrangement.

Keep the existing ``ClientK8sJobLauncher`` component and add the job storage and
identity arguments shown below. Configure ``K8sTaskLauncher``
under ``task_execution.launcher`` and preserve the site's other components.
After ``nvflare deploy prepare``, put this task profile in the canonical
``local/resources.json`` override. Keep the generated
``local/resources.json.default`` when using the existing ``deploy k8 stage``
command, which identifies the prepared kit through that generated default.
These site-resource and chart-value settings are not additional ``prepare``
YAML keys. The launcher ``job_workspace_pvc`` and worker ``workspace_pvc`` must
both match ``persistence.jobs.claimName``; ``job_workspace_pvc_root`` must match
``persistence.jobs.mountPath``. Apply the override after preparation, then stage
both local files::

   {
     "components": [{
       "id": "k8s_job_launcher",
       "path": "nvflare.app_opt.job_launcher.k8s_launcher.ClientK8sJobLauncher",
       "args": {
         "config_file_path": null,
         "namespace": "site",
         "startup_secret_name": "federation-a-site-1",
         "job_workspace_pvc": "site-1-jobs",
         "job_workspace_pvc_root": "/mnt/nvflare-jobs",
         "persist_resident_workspaces": true,
         "workspace_mount_path": "/var/tmp/nvflare/workspace",
         "run_as_user": 1000,
         "run_as_group": 1000,
         "cj_resources": {"num_of_cpus": 0.25, "memory": "512Mi", "num_of_gpus": 0}
       }
     }],
     "task_execution": {
       "launcher": {
         "path": "nvflare.app_opt.task_launcher.k8s_launcher.K8sTaskLauncher",
         "args": {
           "namespace": "site",
           "image": "site-approved-worker:reviewed-source",
           "workspace_root": "/var/tmp/nvflare/workspace",
           "workspace_pvc": "site-1-jobs",
           "worker_service_account": "task-no-api",
           "run_as_user": 1000,
           "run_as_group": 1000,
           "cpu_cores": 1,
           "memory_mb": 512,
           "queue_timeout": null,
           "startup_timeout": 120
         }
       },
       "worker_timeout": 1800,
       "settlement_timeout": 60
     }
   }

The job retains its existing ``execution_lifetime="task"`` application flag.
Its ``meta.json`` can specify independent resource budgets and a CJ image override,
for example::

   {
     "resource_spec": {
       "@default": {"num_of_cpus": 2, "memory": "4Gi", "num_of_gpus": 1}
     },
     "cj_resource_spec": {
       "@default": {"num_of_cpus": 0.5, "memory": "1Gi", "num_of_gpus": 0}
     },
     "launcher_spec": {
       "site-1": {"k8s": {"image": "site-approved-cj:reviewed-source"}}
     }
   }

In task mode this requests 0.5 CPU and 1Gi for CJ, plus 2 CPUs, 4Gi and one GPU
while a compute worker runs. Use ``num_of_gpus=0`` in ``resource_spec`` for a CPU
worker. Native ``launcher_spec`` CPU/memory/GPU fields remain an alternative to
portable compute fields, including distinct native requests and limits. Jobs
can set the new field through ``meta_props`` or
``set_recipe_meta(recipe, JobMetaKey.CJ_RESOURCE_SPEC, ...)``. The same metadata
without a task-lifetime client must omit ``cj_resource_spec``; job mode keeps
its existing resource semantics.

To pick a different CJ image, set ``launcher_spec.<site>.k8s.image`` in
``meta.json`` for each Kubernetes client site that needs an override.
The example sets the image for ``site-1``. A shared image in
``launcher_spec.default.k8s.image`` also applies to Kubernetes server jobs.
A recipe can set the same metadata with
``set_recipe_meta(recipe, JobMetaKey.JOB_LAUNCHER_SPEC, launcher_spec)``.
When the job omits the image for a site, the CJ uses that site's
study ``container.image``.
If neither source specifies a CJ image, the launcher reports a configuration
error. Images must contain the same reviewed framework source and the required
application dependencies.

Task cleanup, CJ completion and CJ recovery require kubelet ``PodReadyToStartContainers`` teardown
evidence and terminal container statuses. The condition is
`enabled by default since Kubernetes 1.29 <https://kubernetes.io/blog/2023/12/19/pod-ready-to-start-containers-condition-now-in-beta/>`_.
If it is absent or disabled, cleanup cannot be confirmed and CJ recovery stops
after its cleanup timeout (60 seconds by default). Unsettled CJs and workers
remain owned by the parent for reconciliation. Disable admission-injected long-lived containers for the
qualified worker profile; the handle nevertheless checks every admitted main,
init and ephemeral container before cleanup. No force deletion, in-place
worker retry, Job controller or TTL deletion is used. See Kubernetes
`Pod lifecycle <https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/>`_
and `finalizers <https://kubernetes.io/docs/concepts/overview/working-with-objects/finalizers/>`_.

Single-Pod PyTorch DDP
----------------------

Client API tasks can run single-node ``torchrun`` with
``execution_mode="external_process"`` and ``launch_once=False``. Use a worker
image with PyTorch and NCCL, request the GPUs for one worker Pod, and set
``--nproc-per-node`` to the desired number of local ranks. The worker
selects a local rendezvous and disables automatic rank restarts. See the
`Client API task-worker design <../../../design/task_worker_lifecycle.md#client-api-task-workers>`_
for launch configuration and rank responsibilities.

On the cluster used for two-GPU validation, the default NCCL configuration
stalled. The successful run used NCCL over loopback sockets inside the worker
Pod. If the default transport stalls in a single-Pod run, the site can try the
following ``task_execution.launcher.args.environment`` values.

.. code-block:: json

   {
     "NCCL_SOCKET_IFNAME": "lo",
     "NCCL_P2P_DISABLE": "1",
     "NCCL_SHM_DISABLE": "1",
     "NCCL_IB_DISABLE": "1",
     "NCCL_CUMEM_HOST_ENABLE": "0"
   }

These settings are a site-specific fallback. The cause of the stall in the
default configuration remains unverified.

.. _kubernetes_task_study_runtime:

Per-study worker settings
-------------------------

Configure study datasets, secrets, environment, image, and worker Pod settings
in the site's ``local/study_runtime.yaml``:

.. code-block:: yaml

   format_version: 2
   studies:
     study-a:
       container:
         image: registry.example.com/site/training:2.10
       datasets:
         training:
           source: training-pvc
           mode: ro
       env:
         TRAINING_DIR: /data/study-a/training
       secret_env:
         API_TOKEN:
           source: study-credentials
           key: api-token
       secret_mounts:
         trust:
           source: study-trust
           mount_path: /var/run/study-trust
       pod_template: pod_specs/cpu-cj.yaml
       worker_pod_template:
         apiVersion: v1
         kind: Pod
         metadata:
           labels:
             workload: training
         spec:
           nodeSelector:
             pool: gpu
           tolerations:
             - key: dedicated
               operator: Equal
               value: gpu
               effect: NoSchedule

In task mode the client parent resolves these settings when launching the job
and applies them to each worker. Datasets mount at ``/data/<study>/<dataset>``
with the configured ``ro`` or ``rw`` access. A read-only dataset sets both
the PVC source and the container mount to read-only. Secret mounts are
read-only and ``secret_env`` uses Kubernetes Secret key references. The claims and Secrets
must exist in the worker namespace. Dataset claims must be separate from the
jobs PVC, and study mounts must be outside the workspace. For a private
registry, configure ``spec.imagePullSecrets`` in the worker template or set the
pull Secret on the worker service account.

Study image and environment entries override the defaults in
``task_execution.launcher.args``. In compute constructor arguments such as
``task_script_args``, a reference like ``{$TRAINING_DIR}`` to a study
``env`` variable resolves on the worker. For a value supplied by
``secret_env``, read it from the worker environment or use
``${secret:NAME}`` in Client API script arguments to resolve it when the
script starts. The script path and arguments used to configure shared
components must still resolve on the CJ.

``worker_pod_template`` accepts an inline Pod manifest or a YAML file path
relative to ``local/``. Use it to set Pod labels and annotations, placement
options such as ``nodeSelector``, ``affinity``, ``tolerations``, and
``topologySpreadConstraints``, or settings such as ``priorityClassName`` and
``imagePullSecrets``. Kubernetes validates the resulting Pod with strict field
validation.

The launcher supplies the worker's name, namespace, identity labels and
annotations, finalizer, service account, security settings, command, image,
resources, and restart policy. It rejects sidecars, init and ephemeral
containers, shared and host namespaces, host ports, direct node assignment,
probes, lifecycle hooks, and legacy security annotations. Configure mounts, environment, and Secret references
through the study runtime fields above. The launcher adds the job workspace
mounts and rejects volumes, mounts, and environment entries in the template.

The existing ``pod_template`` configures the CJ independently. Put environment
variables needed only by the CJ in that template. If it previously included
worker training mounts or Secret references directly, move them into
``datasets``, ``secret_mounts``, or ``secret_env``. Job-mode pods continue
to use the existing ``pod_template``.

The worker always starts with the site's
``task_execution.launcher.args.python_path`` (default ``/usr/local/bin/python``).
If a study overrides the worker image, that image must have an executable Python
with NVFlare installed at the configured path. For example, a site using
``/opt/conda/bin/python`` can set that path in its worker launcher settings and
use compatible images for all studies at the site. If the study image also runs
the CJ, its Python must match the CJ launcher's ``default_python_path`` or the
job's ``launcher_spec.<site>.k8s.python_path`` override.

Deployment readiness runbook
----------------------------

Complete these checks before submitting the first application job. Keep their
commands, rendered manifests, versions, image digests and results together as
one setup record. A running parent Pod alone does not establish readiness for
launching CJ and task Pods. These checks establish setup readiness; the full
application and resource-release qualification below remains separate.
Set the examples' ``NVFLARE_TEST_*`` variables to the actual namespace, parent
Pod, CP service account, workspace root, site name and worker image digest for
the participant being checked. Use the intended Kubernetes context throughout.

1. **Record the environment and exact source.** Confirm the node is ready and
   record the Kubernetes/container-runtime, NVIDIA driver, Container Toolkit,
   device-plugin and PyTorch/CUDA versions. Build the site and worker images
   from the same reviewed source, publish them, and record their registry
   digests. On a CPU-only host, GPU checks are inapplicable; CPU execution and
   the remaining readiness checks still apply. Useful inventory commands are::

      kubectl version -o yaml
      kubectl get nodes -o wide
      kubectl get nodes -o json

   For a GPU profile, the node's ``status.allocatable`` must advertise the
   requested ``nvidia.com/gpu`` capacity. Driver visibility on the host does
   not establish device-plugin registration or CUDA access inside a Pod.

2. **Verify the runtime used by the generated worker.** The worker uses the
   cluster default unless the template or site admission sets
   ``runtimeClassName``. Qualify GPU access with the runtime class the worker
   actually receives.

   In a K3s environment using the NVIDIA container runtime, the operator can
   configure the relevant GPU nodes' default runtime using ``default-runtime:
   nvidia`` in K3s configuration. Follow the platform's
   `NVIDIA runtime instructions <https://docs.k3s.io/advanced#nvidia-container-runtime>`_
   and retain the existing node configuration. After any runtime change,
   recheck node readiness and run a fresh Pod with the task profile's actual
   runtime selection. Record the admitted Pod specification. The CUDA check
   must allocate GPU memory, execute a kernel and synchronize successfully.
   Also check that the CPU profile observes zero CUDA devices in the same
   GPU-capable image.

3. **Prove image pulls through the Kubernetes runtime.** The shared manifest
   builder defaults to ``imagePullPolicy: Always`` for worker, CJ, and SJ Pods
   unless their template sets a pull policy. Building an image with Docker or importing it into containerd
   does not establish that a fresh generated Pod can pull it. Pin the registry
   digest in the job and site worker configuration; verify the exact reference
   from every eligible node, then launch a fresh smoke Pod using ``Always``.
   A smoke using ``Never`` or ``IfNotPresent`` does not check this path. See
   Kubernetes `image pull policy <https://kubernetes.io/docs/concepts/containers/images/#image-pull-policy>`_.

   For K3s, a node-side diagnostic is::

      sudo k3s crictl pull "$NVFLARE_TEST_IMAGE"

   Set ``NVFLARE_TEST_IMAGE`` to the exact registry digest. Configure any
   required node-side registry access using the platform's
   `private-registry configuration <https://docs.k3s.io/installation/private-registry>`_.
   Validate worker service-account pull references as well as parent/CJ pull
   references. A loopback registry is a single-node lab arrangement: on another
   node, ``127.0.0.1`` names that other node. A multi-node profile needs image
   access from every node on which its Pods can schedule.

   **Check the image selected for each role.** Parent images come from the
   Deployment/Helm configuration. The SJ/CJ launcher prefers the image in job
   metadata and falls back to the study's ``container.image``. The task worker
   launcher prefers the study image and falls back to
   ``task_execution.launcher.args.image``. Record the intended digest for each
   role. Include reset/redeployment templates when updating image settings.
   Inspect the actual parent references::

      kubectl -n "$NVFLARE_TEST_NAMESPACE" get deployments \
        -o 'custom-columns=NAME:.metadata.name,IMAGES:.spec.template.spec.containers[*].image'

   Compare the job metadata and actual mounted policy in every CP and fresh CJ;
   editing a host-side file alone does not update an already mounted kit.
   For a site without a study image override, this diagnostic checks the worker
   default against ``NVFLARE_TEST_IMAGE``. For a study that sets ``container.image``,
   check the actual worker Pod's image instead::

      kubectl -n "$NVFLARE_TEST_NAMESPACE" exec -i "$NVFLARE_TEST_CP_POD" -- \
        python - "$NVFLARE_TEST_WORKSPACE" "$NVFLARE_TEST_SITE" "$NVFLARE_TEST_IMAGE" <<'PY'
      import sys
      from nvflare.apis.workspace import Workspace
      from nvflare.private.fed.client.task_execution_policy import TaskExecutionPolicy
      workspace = Workspace(sys.argv[1], site_name=sys.argv[2])
      policy = TaskExecutionPolicy.from_workspace(workspace)
      print(workspace.get_resources_file_path(), policy.launcher.image, sep="\n")
      assert policy.launcher.image == sys.argv[3]
      PY

   Set the workspace and site variables to that participant's actual values;
   run the same check in the new CJ. Verify the active ConfigMap contents and
   rollout/mount behavior when replacing site policy. A successful SJ/CJ pull
   does not establish that task Pods use the intended image.

4. **Prepare Pod-reachable addresses and verify registration.** Start from
   Kubernetes-prepared runtime kits, for example::

      nvflare deploy prepare ./site-1 --output ./site-1-k8s --config k8s-site1.yaml

   Supply the site's normal ``runtime: k8s`` configuration file. Preparation
   configures internal parent communication for Kubernetes; inspect the
   federation startup addresses separately. A POC kit's ``localhost`` server
   address does not reach a server in another Pod. Use the actual Service
   address reachable from each participant's namespace, preserving the
   provisioned TLS identity and verification settings. Kubernetes documents
   `Service DNS names <https://kubernetes.io/docs/concepts/services-networking/dns-pod-service/>`_.

   For example, from a client parent Pod in the same namespace as the server
   Service, verify name resolution and the federation port::

      kubectl -n "$NVFLARE_TEST_NAMESPACE" exec "$NVFLARE_TEST_CP_POD" -- \
        python -c 'import socket; c=socket.create_connection(("nvflare-server",8002),timeout=5); print(c.getpeername()); c.close()'

   Substitute the configured Service and port. TCP connectivity is only a
   diagnostic: require successful authenticated client registration and an
   admin connection through its intended endpoint before job submission. A
   host-side admin may use a lab port-forward while in-cluster clients use
   Service DNS; those addresses serve different network locations.

5. **Verify storage, ownership and launch permissions.** Apply the matching
   task launcher pair shown above to each client's ``local/resources.json``
   override before staging the prepared kit. Preserve the generated default
   file and verify which file the running workspace selects. Confirm that the
   CP actually mounts its
   declared task PVC and that CP/CJ/workers use matching numeric identities.
   Exercise ``check_posix_storage`` on that mount as the configured nonroot
   user, then validate the CJ and worker mounts and the storage semantics below.
   Verify the existing service accounts' required access, including::

      kubectl -n "$NVFLARE_TEST_NAMESPACE" auth can-i create pods \
        --as="system:serviceaccount:$NVFLARE_TEST_NAMESPACE:$NVFLARE_TEST_CP_ACCOUNT"
      kubectl -n "$NVFLARE_TEST_NAMESPACE" auth can-i get pods/log \
        --as="system:serviceaccount:$NVFLARE_TEST_NAMESPACE:$NVFLARE_TEST_CP_ACCOUNT"

   These diagnostics require appropriate impersonation permission; otherwise
   have the operator verify access using the intended account. Check the full
   CP get/delete/patch permissions described above, plus its existing bootstrap
   permissions. Verify that CJ and worker accounts cannot create Pods and that
   their admitted manifests have no token mounts. An RBAC answer alone does not establish admission-policy or
   volume access.

6. **Run the CPU and GPU application baselines.** Inspect fresh smoke Pods for
   the same image reference, pull policy, runtime selection, service account,
   UID/GID, security context, mounts and resource requests used by the target
   execution profile. Record any differences. Require the CPU application to
   complete before the CUDA row, and compare task mode with ordinary resident
   mode. Verify the compute probe's real CPU/CUDA result, then exercise the
   cancellation, artifact/receipt and capacity-reuse cases below. Report a
   failed readiness check by its phase and exact command; preserve application
   failures against their exact candidate before testing a corrected candidate.

Common setup failures
^^^^^^^^^^^^^^^^^^^^^

.. list-table:: Diagnose setup before changing application code
   :header-rows: 1
   :widths: 28 38 34

   * - Symptom
     - Check
     - Required evidence
   * - Host GPU works, worker CUDA fails
     - Compare actual runtime selection and device-plugin allocation
     - Fresh Pod with the target runtime executes CUDA
   * - Local image works, generated Pod cannot start
     - Registry access, exact digest, pull policy and pull credentials
     - Fresh ``Always`` Pod starts from the intended image
   * - SJ/CJ start, task Pods hit ``ImagePullBackOff``
     - Compare job image metadata with active CP/CJ worker-image policy
     - Task policy uses its intended published digest
   * - Reset parents cannot restart after a working smoke
     - Check Deployment/Helm and reset templates for a stale image reference
     - New parent Pods pull their intended published image
   * - Clients cannot register
     - Startup endpoint, Service DNS, port and TLS identity
     - Authenticated registration and admin connectivity
   * - Worker cannot read or publish artifacts
     - PVC mount, numeric UID/GID, subtree ownership and storage operations
     - Nonroot storage probe and CJ/worker artifact visibility
   * - Pod creation or cleanup is forbidden
     - Actual service account, RBAC and namespace admission policy
     - Required operations work under the intended identity

Storage and retention verification
----------------------------------

``check_posix_storage`` checks local hard links, rename publication, file fsync,
directory fsync and reading an inode after unlinking its other name. The task
CP job launcher caches a successful probe of its trusted PVC root before CJ
starts; failed probes are retried on the next launch. CP does not run a storage
write probe inside a live job-controlled subtree. Per-attempt workspace, filesystem and identity checks still
run on every launch. The probe is a preflight, not certification of a storage
driver. Before deployment qualification, run it in both CJ and task images on
the chosen volume, and exercise cross-pod
visibility, exclusive creation, no-follow directory operations, file fsync,
atomic small-manifest replacement and crash durability. Attempt and checkpoint
directories must reside on the same filesystem. Do not disable task artifact validation
when any required operation is unsupported.

The backend deletes only its Pod. Immutable results, native checkpoint candidates
and worker file logs live on the PVC after removal. API logs are a bounded,
best-effort tail cached in the CP handle; they do not replace durable worker logs.
The existing result reader decodes the FOBS record and closes that record's
source file before returning to CJ. PyTorch tensor payloads may remain mapped
from adjacent files; the existing sender serializes those tensors individually.
Attempt tensor files remain until terminal receipt, and active POSIX mappings
survive unlink. Shared saved-result replay pins payloads while a reader decodes
or maps them; a concurrent terminal receipt defers cleanup until those readers
finish. A failed read retains the payload and diagnostics. Keep attempt payloads
while receipt is unknown or ``RETRY``. Finish any additional readers that reopen
storage paths before forwarding terminal ``RECEIVED``/``TASK_CLOSED`` into the
existing supervisor's cleanup path. Such lazy readers require explicit ownership;
the supervisor has no general reader-lease API. Failures and unresolved
settlement retain diagnostics and payloads. Checkpoint promotion continues to
use an opaque application file, immutable hard links and an atomic local manifest,
independently of server receipt or algorithm use.

Task workspaces and explicitly enabled persistent resident workspaces are
retained after CJ shutdown, including successful completion; there is no
automatic subtree garbage collector. Enabling resident persistence is therefore
a storage-retention decision. Budget capacity for accumulated checkpoints,
artifacts and workspaces, set storage alerts and define archival/deletion policy.
The resident default remains ephemeral even when a task jobs PVC is configured.
The operator owns archival and deletion under the site's retention policy. Before removing a subtree, confirm that the job is
closed, all CJ/task Pods and in-flight create requests are settled, and no
result/checkpoint readers or uploads still use its files. Retain failure and
unresolved-settlement evidence. Re-launching the same job/site while its subtree
exists raises ``ValueError`` and preserves the files; use a new job identity or
complete operator cleanup before reusing that identity.

A failed pre-create preparation or definitive API rejection (for example quota
403, name conflict 409 or invalid manifest 422) releases only the freshly reserved
empty directory, after checking that its inode has not changed. Nonempty directories
and replaced paths remain untouched.

A transport or server error during Pod creation starts a 60-second reconciliation
window while the handle retains ownership, reservations and credentials. A matching
launch annotation captures the admitted Pod UID and requires that Pod's shutdown
evidence. If no UID has been captured, a successful GET **started after the window**
that returns 404 or a foreign launch annotation closes the launch as a launch
exception, then retries normal credential cleanup before releasing ownership.
An early read that finishes after the window and API/network errors do not count
as absence. Each observation attempt remains bounded and the existing parent
monitor continues retries; the window does not restart on each attempt.

This finite reconciliation policy cannot rule out arbitrarily delayed admission.
A Pod appearing after the launch was closed requires operator reconciliation by
launch annotation and UID. The workspace subtree remains fenced, including after
post-window absence, so a new launch cannot reuse it automatically. A timeout or
404 never establishes shutdown of a Pod whose UID was already captured.

Persistent files and CJ resume
------------------------------

The shared jobs PVC preserves workspace files, committed checkpoints and task
artifacts after a task CJ Pod is removed, and after a resident CJ Pod is removed
when ``persist_resident_workspaces`` is enabled. Scratch files and container
logs outside that mount remain ephemeral. The existing CJ ephemeral-storage
request/limit (default 1Gi) continues to cover Pod-local storage; it does not
limit files on the PVC. Task workers currently set no explicit ephemeral-storage
request/limit, so namespace defaults and node eviction policy apply.

CP can replace a failed CJ after confirming shutdown of both CJ and its workers.
A worker crash without a committed result or application error also exits CJ
through this recovery path. Applications must save and restore their required
recovery state. Only the running CP may reuse its previous CJ's workspace;
unrelated launches still reject an existing job/site directory. The shutdown
upload remains in place for CP's result archive. Abrupt CJ loss preserves the
jobs-PVC files without depending on that upload running.

Stop a job with the FLARE abort command. When the owned Pod's shutdown evidence
is available, external CJ deletion, node drain, eviction or preemption is treated
as lost infrastructure rather than a user abort. The CJ finalizer preserves the
record while the parent observes shutdown; a replacement still requires confirmed
shutdown and the existing durable-workspace and task-settlement checks. External
disruption is recognized from a deletion timestamp, ``DisruptionTarget=True`` or
``Evicted``. Known application outcomes, including success, are preserved.

For hard node loss without kubelet shutdown evidence, a Kubernetes/node operator
can release the existing job without restarting the parent. This is the person
with cluster and node/runtime access, not a FLARE admin-console role. Preserve
the namespace, Pod name and exact UID, launch annotation, task owners and workspace
evidence. Independently verify that every container and sandbox for that UID has
stopped using the node's container runtime. If the node cannot be inspected, fence
it through the infrastructure provider (for example power it off) so the old
execution cannot continue. An unreachable node, timeout, DELETE reply, 404 or
empty GPU process listing alone does not provide that assurance.

After that verification, request deletion of the exact Pod UID and remove only
``nvflare.nvidia.com/cj-settlement`` from its finalizers. Use UID-preconditioned
deletion and a JSON Patch that tests ``metadata.uid`` and ``metadata.resourceVersion``
before replacing the finalizer list; retain every other finalizer. Re-read and
revalidate identity on conflict. Removing the finalizer while the original Pod
record still exists does not release the NVFlare job. Force-deletion alone does
not normally bypass finalizers.

If the live parent previously verified that finalizer on the owned UID, a later
404 or same-name replacement UID is accepted as administrative release. The
parent closes task admission, retries cleanup of the captured credential Secret
UID, and releases job ownership only after that Secret UID is gone. Failed
credential deletion retains ownership for retry. An unknown outcome becomes
``INFRASTRUCTURE_ERROR``, including after an abort request; an already observed
application outcome is preserved. Automatic CJ restart is disabled for this path.
CP continues to own and reconcile unsettled task workers independently. A
same-name replacement Pod or Secret is never modified. Workspaces and outstanding
result/checkpoint readers remain subject to the retention policy above.

This trusts finalizer removal as an operator decision; NVFlare cannot distinguish
deliberate release from accidental removal or prove physical CPU/GPU release.
Restrict finalizer mutation to trusted cluster administrators. If admission never
preserved the finalizer and protection was never verified, disappearance remains
unresolved and retains ownership. Automatic adoption after parent restart is
unsupported: after parent loss, operators must reconcile exact runtime and
credential identities themselves. There is no new FLARE release command or
confirmation API, and no elapsed-time release of a still-present protected Pod.

Local reproduction and deployment qualification
--------------------------------------------------

Run from the source checkout with test dependencies and the Kubernetes Python
client installed::

   python -m pytest -q tests/unit_test/app_opt/task_launcher
   python -m pytest -q tests/unit_test/app_opt/job_launcher/k8s_launcher_test.py
   python -m pytest -q tests/unit_test/private/fed/task_worker
   ./runtest.sh -s --skip-install

The adapter tests use a deterministic API model and real on-disk artifacts.
Helm-rendering tests verify separate CP/jobs claims, reject private-claim reuse
and overlapping mount paths, and preserve the default chart without a jobs
claim. Both client lifetimes test the shared per-job mount, with resident GPU
resources preserved and task-mode GPU admission delegated to workers. The
worker tests also run the unmodified NPTrainer in a real CPU interpreter and
check authorization before custom imports. They do not launch Kubernetes pods.

For studies with :ref:`kubernetes_task_study_runtime`, verify the worker can read
the configured dataset and Secret, and runs on the selected node pool. Inspect
both manifests to confirm the CJ has no study dataset or Secret entries and
that the worker's jobs PVC mount still uses the assigned job subPath.

With separately authorized infrastructure, qualify matching Kubernetes CP ->
CPU CJ -> disposable task pods using that
simple application and the separate CP/jobs PVC profile. Inspect actual mounts
and verify that deleting CJ preserves its committed checkpoint on the jobs PVC
while CJ/workers cannot see the private CP workspace. Record exact source/image digests and rendered manifests;
confirm each pod UID and native allocation. Exercise success, pending/running
cancellation, CJ death, lost Cell replies, cross-job capability rejection,
image/admission failure, eviction, API outage, missing shutdown
evidence and incomplete/corrupt artifacts. Verify validated output after removal,
checkpoint continuity, lost-receipt resubmission without compute, active-reader
retention and ordinary resident JobLauncher behavior. For GPU qualification,
queue another owned worker and record it obtaining the same released scheduler
capacity while the previous result upload remains deliberately blocked. Preserve
timestamps, container/sandbox observations, pod-removal evidence and GPU workload
identities. A submitted pod, visible GPU, successful delete response or unit-test
pass cannot substitute for these observations.
