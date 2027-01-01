
.. _collab_api:

Collaboration API (Technical Preview)
======================================

.. note::

   The Collaboration API ("Collab API") is a **Technical Preview** introduced
   in NVFlare 2.9.0. The API surface documented here may still change in a
   future release.

The Collab API lets you write a federated workflow as remote Python method
calls between server and client objects and among peer clients, instead of the
task/\ ``Shareable`` exchange used by the :ref:`Client API <client_api>` and
:ref:`Job Recipe API <job_recipe>`. A server method calls a decorated client
method as if it were local, and clients can call published methods on other
clients in the same way. Peer calls may be routed through a coordinator; this
programming model does not imply a direct network connection. Calls return
ordinary Python objects -- no manual ``Shareable``/``DXO``/``FLModel``
packing.

Use the Collab API when your workflow's control flow is naturally expressed
as calls and return values -- for example fan-out/fan-in patterns with custom
per-call logic, split learning, swarm learning with client-to-client calls,
or asynchronous aggregation. For standard FedAvg-shaped training, the
:ref:`Job Recipe API <job_recipe>` remains the simplest path.

Core Concepts
-------------

A Collab job defines a **server object** and a **client object**. Both are
plain Python classes (or plain module-level functions); NVFlare does not
require them to subclass anything.

Decorators
^^^^^^^^^^

* ``@collab.publish`` marks a method as remotely callable through a client
  proxy. It supports both server-to-client and client-to-client calls. Its
  parameters must be fixed (no ``*args``/``**kwargs``).
* ``@collab.main`` marks the server's single entry point. Every Collab
  server object or module must define exactly one.
* ``@collab.init`` / ``@collab.final`` mark methods to run once at object
  setup and teardown; see `Lifecycle Decorators`_ below.

Facade Members
^^^^^^^^^^^^^^

* ``collab.clients`` is a ``ProxyList``. Call a method directly to use default
  options (``collab.clients.train(weights)``), or call the ``ProxyList`` first
  to set options (``collab.clients(timeout=30).train(weights)``). Both forms
  call the named ``@collab.publish`` method on every client in parallel and
  return a result collection you can iterate as ``(client_id, result)`` pairs;
  a client that raises is recorded in ``client_results.failures`` (keyed by
  client ID) instead of failing the whole call.
* ``collab.site_name`` -- the current site's identity.
* ``collab.caller`` / ``collab.callee`` -- the site that invoked the current
  call, and the receiving app or named object at the current site. The callee
  is a fully qualified target such as ``site-1`` or ``site-1.selector``; it is
  not a downstream target.

  For example, inside a published method on the named ``selector`` object at
  ``site-1``:

  .. code-block:: python

     collab.caller     # "server"
     collab.callee     # "site-1.selector" (receiving object, not the method name)
     collab.site_name  # "site-1"

* ``collab.other_clients`` / ``collab.child_clients`` / ``collab.leaf_clients``
  -- site-topology lookups, for calls that fan out beyond the server.
* ``collab.get_app_prop()`` / ``collab.set_app_prop()`` -- per-site
  configuration.
* ``collab.get_prop()`` / ``collab.set_prop()`` -- sharing data within a
  single call context.

Lifecycle Decorators
^^^^^^^^^^^^^^^^^^^^

``@collab.init`` runs once after a site's Collab app is set up and before its
main or published methods are called. ``@collab.final`` runs during Collab app
teardown after normal execution or controlled end-run cleanup; a hard process
termination cannot guarantee that finalization code runs. A lifecycle method
may take no arguments or declare a ``context`` parameter to receive the active
Collab call context. The runtime invokes lifecycle methods on the primary
server/client object and on every named object registered through
``server_objects`` or ``client_objects``.

See the runnable :github_nvflare_link:`LLM SFT client
<examples/advanced/collab/pt_llm_sft/client.py>` for an ``@collab.init`` method
that prepares site-local data, model, trainer, dataloader, and optimizer once
before training calls begin.

A Minimal Example
------------------

This core pattern is derived from the runnable
:github_nvflare_link:`Hello FedAvg with the Collab API
<examples/hello-world/hello-collab>` example, reduced to the core Collab API
pattern. It uses a scalar toy update so the snippet is self-contained; replace
that line with application training. The linked example contains the complete
PyTorch model, data, and FedAvg implementation.

.. code-block:: python

   from nvflare.collab import CollabRecipe, collab
   from nvflare.recipe import SimEnv


   MIN_CLIENTS = 2


   class Trainer:
       # Publish this client method under the remote name "train".
       @collab.publish
       def train(self, weights=None):
           local_epochs = collab.get_app_prop("local_epochs", 5)
           # Replace this scalar update with application-specific local training.
           return (weights or 0.0) + local_epochs


   def aggregate(client_results):
       # Per-site call exceptions are available in client_results.failures.
       successful = list(dict(client_results).values())
       if len(successful) < MIN_CLIENTS:
           raise RuntimeError(f"only {len(successful)} client calls succeeded")
       # Equal averaging is sufficient for this scalar illustration. Real FedAvg
       # weights each update by the site's number of training examples.
       return sum(successful) / len(successful)


   class Coordinator:
       def __init__(self, num_rounds=3):
           self.num_rounds = num_rounds

       @collab.main
       def run(self):
           global_weights = 0.0
           for _round_num in range(self.num_rounds):
               # Invoke Trainer.train(global_weights) on every client. The
               # argument becomes `weights`; return values are collected by site.
               client_results = collab.clients.train(global_weights)
               global_weights = aggregate(client_results)
           return global_weights


   recipe = CollabRecipe(
       job_name="collab_core",
       server=Coordinator(),
       client=Trainer(),  # supplies the published train() method to each client
       min_clients=MIN_CLIENTS,
   )
   recipe.execute(SimEnv(num_clients=MIN_CLIENTS))

See the full, runnable example (real PyTorch model, per-site epoch
configuration, argument parsing) at the link above.

Server and client objects do not have to be classes -- ``@collab.main`` and
``@collab.publish`` also work on plain module-level functions. When
``server``/``client`` are omitted from ``CollabRecipe``, it uses the calling
module's own ``@collab.main``/``@collab.publish`` functions.

CollabRecipe
------------

``CollabRecipe`` is a :ref:`Recipe <recipe_api>` like any other: it exposes
``export()``/``execute()``, accepts the standard execution environments
(``SimEnv``, ``PocEnv``, ``ProdEnv`` from ``nvflare.recipe``), and returns the
same ``Run`` handle. Constructor arguments a user is expected to set:

* ``job_name`` -- the job's name.
* ``server`` / ``client`` -- the server and client objects (or ``None`` to
  auto-discover module-level ``@collab.main``/``@collab.publish``
  functions).
* ``min_clients`` -- minimum number of clients required for the job to start.
  It does not enforce a successful-response quorum for each group call; the
  application must check that, as ``aggregate`` does above.
* ``sync_task_timeout`` -- timeout, in seconds, for the startup client
  synchronization and setup tasks. It does not control remote method calls;
  set their ``timeout`` through the per-call options described below.
* ``server_objects`` / ``client_objects`` -- additional named objects (for
  example a model-selector or a strategy object) that a server or client
  method needs to call into beyond the main server/client object.

Because a Collab job runs your own server and client classes, it is
inherently bring-your-own-code (BYOC): ``CollabRecipe`` packages the objects'
source into the job automatically, and each receiving site must have BYOC
authorized.

Use ``recipe.set_per_site_config({site: {name: value}})`` (inherited from the
base ``Recipe``) to deliver different values to different clients; a client
reads its own value with ``collab.get_app_prop(name)``, as in the example
above. ``recipe.configured_sites()`` is also inherited from ``Recipe`` and
returns the site names supplied through per-site configuration. It does not
infer clients from an execution environment; when no per-site configuration
is set, provide ``num_clients`` or ``clients`` directly to ``SimEnv``.

Advanced Usage
--------------

``collab.clients.train(...)`` above uses default call behavior: call every
client, wait for every outcome, and return the successful results while
recording per-client failures in the result collection. Real workflows often
need more control over who is called and how the call behaves.

**Selecting clients**

* ``collab.get_clients(["site-1", "site-2"])`` calls out to a named subset
  instead of every client; it returns a ``ProxyList`` you call the same way
  as ``collab.clients``.
* Integer indexing such as ``collab.clients[0]`` returns an individual client
  proxy. A single proxy's method call goes to that one site only and returns
  its result directly -- no ``(site_name, result)`` collection to unwrap. A
  slice returns a plain Python list, not a callable ``ProxyList``; use
  ``collab.get_clients([...])`` for a callable subset.
* ``collab.other_clients``, ``collab.child_clients``, and
  ``collab.leaf_clients`` scope a call to a topology-based subset (see
  `Core Concepts`_ above); each also supports indexing into an individual
  proxy.

**Call options**

Both ``ProxyList`` (group calls) and an individual ``Proxy`` (single-site
calls) accept call options by calling them before the method name, for
example ``collab.clients(blocking=False, timeout=30).train(weights)``:

* ``blocking`` (group calls with ``expect_result=True``, default ``True``)
  -- ``True`` waits for all outcomes and response callbacks, then returns a
  re-iterable snapshot. ``False`` returns immediately with a live,
  single-pass result stream you iterate as results arrive. Exhaust the
  stream before treating its ``failures`` collection as complete.
* ``expect_result`` (default ``True``) -- ``False`` is fire-and-forget: the
  call returns ``None`` immediately without waiting on the remote method at
  all.
* ``timeout`` (default 60s) -- per-call result timeout in seconds. A method
  can still run or finish after the caller sees a timeout. See
  :ref:`collab_delivery_and_concurrency` for queue deadlines and retries.
* ``optional`` (default ``False``) -- for an individual ``Proxy`` call,
  ``True`` turns a failure into a logged warning and a ``None`` result instead
  of raising ``CollabCallError``. Group calls report per-site failures through
  the returned result collection as described below.
* ``secure`` (default ``False``) -- routes the call over point-to-point
  secure messaging; the site's Cell must be configured with certificates,
  or a secure call raises.
* ``target`` -- name of a specific collab object at the remote site to
  call, for a site that registers more than one (via
  ``server_objects``/``client_objects`` on ``CollabRecipe``).
* ``enable_tensor_disk_offload`` (keyword-only, default ``False``) --
  receive supported streamed PyTorch reply tensors in local temporary
  files. Set it on an individual proxy or a group before calling the method.
* ``parallel`` (group calls only, default unlimited) -- caps how many
  calls may be in flight for that group call at once.
* ``process_resp_cb`` (group calls only) -- a callback invoked as each
  response arrives, useful for streaming/in-time aggregation instead of
  waiting for the whole group. See the ``response_callbacks`` example
  below.

**Error handling**

An individual ``Proxy`` call failure raises ``CollabCallError`` (site,
function name, and cause) unless ``optional=True`` was set. A group call does
not raise for a per-site call failure: it returns the successful results and
records each failure in the result collection's ``failures`` dict (site name
to ``CollabCallError``). Callers must inspect ``failures`` and enforce their
required successful-response quorum before aggregating; ``aggregate`` above
shows the minimum quorum guard. A local job abort raises ``RunAborted`` while
waiting for a reply, including optional direct calls and live group results.

Eager response callbacks preserve the original exception in ``error.cause``.
Offloaded reply failures, including callback failures, preserve common local
cause types such as ``TimeoutError`` in a fresh exception with the original
message. Custom local errors on offloaded calls preserve their message and
``cause_type``. Remote errors retain the reported type and traceback text.

For a nonblocking group call, outcomes continue to populate the live stream
and its ``failures`` dict in the background. Iterate the stream to exhaustion
before inspecting the complete failure set or making a final aggregation
decision:

.. code-block:: python

   client_results = collab.clients(blocking=False).train(weights)
   valid = dict(client_results)  # drains the stream and waits for every outcome
   for client_id, error in client_results.failures.items():
       print(f"Warning: {client_id} failed: {error}")
   if not valid:
       raise RuntimeError("all client calls failed")

.. _collab_delivery_and_concurrency:

Delivery and Concurrency
-------------------------

Starting in NVFlare 2.10, Collab normally runs one delivery at a time per
receiving object. Published calls, including fire-and-forget notifications,
and group response callbacks share the object's queue. The runtime takes
queued work in submission order. Different objects and sites can run in
parallel. A bound callback uses the queue of the object it is bound to, and
a callable instance uses its own queue. A function or closure uses the
initiating object during a delivery and the site's primary object when
called from orchestration code such as ``@collab.main``.

**Re-entrancy while waiting.** A published method or response callback that
waits for a blocking Collab call, or advances a live result stream, can run
work needed by that wait inline. For example, a call that expects a result
from the same object in the same job cell can enter another published method
on that object before the outer handler returns. The waiting thread can
also run the group's response callbacks on that object. Unrelated calls
into the active object stay queued. A waiting thread can help an idle
callback receiver process its queue in order. Avoid circular blocking calls
between objects or sites and release locks that a nested call or callback
will need before waiting.

**Shared state.** Synchronize mutable state shared with other Collab
objects, lifecycle code such as ``@collab.main``, or threads you start.
Leave the object's data consistent before waiting so that a nested handler
can use it. With ``blocking=True`` and ``expect_result=True``, a group call
waits for its response callbacks to finish. The caller can then read state
written solely by those callbacks for that call.

**Timeouts.** For calls sent through CellNet that expect a result, the
receiver starts its own queue deadline using the finite ``timeout`` when
the decoded request reaches dispatch. It skips the method if that deadline
expires before delivery. The sender's wait can expire earlier. A method
may still execute, finish, or update state after the caller sees a timeout.
Collab discards late results for the timed-out call. A caller running a
same-object call inline may only observe the timeout once the method
returns. Fire-and-forget calls have no receiver queue deadline. Make
operations safe to repeat or check their outcome before retrying a
timed-out call.

Receive Tensor Replies on Disk
------------------------------

Set the option when the calling process would otherwise hold several
clients' tensor replies in memory. The published trainer can keep its
existing signature and return ordinary Python values. Request arguments
such as ``weights`` are still delivered eagerly.

.. code-block:: python

   replies = collab.clients(enable_tensor_disk_offload=True).train(weights)
   if replies.failures:
       raise next(iter(replies.failures.values()))
   for site, reply in replies:
       ref = reply["weights"]["layer.weight"]
       shape = ref.get_metadata().shape
       weight = ref.materialize()
       print(site, shape, weight.dtype)

The caller owns the downloaded files. A client can also pull from the server
with ``collab.server(enable_tensor_disk_offload=True).get_weights()`` or
call a reachable peer through ``collab.other_clients``. Select named objects
with ``target=`` as usual. The option requires a remote streamed reply and
``expect_result=True``. A group that contains the caller's own Cell is
rejected before dispatch. On a client, use ``collab.other_clients`` to
select remote peers.

A successful reply must contain at least one streamed PyTorch tensor.
Supported containers are dictionaries and ordered dictionaries with string
keys, lists, and tuples. Booleans, integers, floats, strings, and ``None``
can accompany the tensors. Replies containing eager tensors, NumPy arrays,
or custom objects fail through the usual call-error handling. Use a caller
version that provides the option. Older group proxies can accept that
keyword as callback data. With this option available,
``enable_tensor_disk_offload`` is reserved and other callback keyword
arguments are forwarded as usual.

Blocking group snapshots can be iterated more than once. A nonblocking group
still delivers each successful result once. The files are ready before a
response callback runs. All references backed by the same download share its
storage, including references kept by a callback. Drop consumed results and
references when you finish using them. NVFlare removes temporary files after
the last reader or outgoing transfer releases them.

Choose a disk-backed temporary directory with sufficient space at each
receiving site. With the local process launcher, a surviving client parent
can reclaim reply files after confirming the worker process group has exited.
Both processes must share the same workspace and temporary directory.
For Docker, Kubernetes, Slurm, simulators or jobs where the parent may also
be killed, use job-private temporary storage and arrange for its removal
after the workers have stopped.

See the :github_nvflare_link:`tensor reply offload example <examples/advanced/collab/tensor_reply_offload>`
for a two-field CPU run and a comparison with eager replies.

Versioning and Authorization
-----------------------------

The Collaboration API is new in NVFlare 2.9.0. Every site participating in a
Collab job -- server and all clients -- must run NVFlare 2.9.0 or newer:
Collab calls carry a versioned authorization envelope that only 2.9.0+ peers
produce and accept, so there is no mixed-version compatibility path for
Collab jobs specifically (other job types are unaffected).

.. _collab_api_limitations:

Limitations
-----------

As a Technical Preview, the Collab API has a smaller feature set than the
Client API / Job Recipe API path:

* **No mixed-version jobs.** See `Versioning and Authorization`_ above --
  every site must run 2.9.0 or newer.
* **BYOC authorization required.** ``CollabRecipe`` packages the supplied
  server, client, and named-object source into the job. Every receiving site
  must authorize BYOC for the submitting user or the job cannot run. See
  :ref:`BYOC authorization <troubleshooting_byoc>` for deployment details.
* **No task/result filter pipeline.** Standard NVFlare task and result
  filters (for example differential privacy or homomorphic encryption
  filters) attach to the ``Shareable``/``Task`` exchange, which Collab
  calls bypass entirely. Apply any needed data transformation explicitly
  inside your server/client methods instead.
* **Fixed client roster.** Collab setup captures all clients assigned to the
  running job and uses that set for the job's lifetime; clients cannot
  dynamically join or leave the roster mid-run. ``min_clients`` is only the
  minimum readiness threshold for starting the job and does not select the
  roster.
* **No automatic retry.** A failed individual call raises
  ``CollabCallError`` immediately (or returns ``None`` if ``optional=True``),
  while a failed group call records the per-site error in the result
  collection's ``failures`` dict. There is no built-in retry, backoff, or
  resume-from-checkpoint for a failed or interrupted call. Retry logic, if
  needed, is the application's responsibility.
* **``secure=True`` requires certificates.** A secure call needs the
  site's Cell configured with certificates; without that, the call raises
  rather than falling back to a non-secure transport.

FedBuff Training
----------------

Use ``FedBuffRecipe`` for reusable buffered training in actual client arrival
order. Supply a client, model loader and model operations, with an optional
observer for evaluation and artifacts; the recipe owns
assignment tracking, client dispatch and buffered weighted aggregation. Replies
enter one shared server queue directly from Collab callbacks; the workflow
consumes that queue to fill the aggregation buffer.

Three independent settings control scheduling:

* **Active clients** (``concurrency``): the maximum number of outstanding
  client training assignments. Each client has at most one.
* **Buffer size** (``buffer_size``): accepted client updates combined before
  publishing the next global model.
* **Minimum open slots** (``min_open_slots``): free assignment slots required
  before the server dispatches replacement work.

For example, ``concurrency=8``, ``buffer_size=4`` and ``min_open_slots=1``
keep up to eight assignments outstanding. Each accepted result frees a slot,
which is immediately refilled using the latest published model. Every four
accepted updates produce a new global model, while other clients can continue
training on earlier versions. Raising ``min_open_slots`` waits for more free
slots before refilling. Setting all three counts equal gives a synchronous
boundary: collect all client results, publish, then dispatch the next batch.

The FedBuff guide explains the relationship to the paper's terminology and
the configurable refill extension.
For controlled simulator participation and virtual-time execution, see
:ref:`Reproducible Simulation Plans <reproducible_simulation>`.

.. toctree::
   :maxdepth: 1

   fedbuff_recipe

Examples
--------

* :github_nvflare_link:`Hello FedAvg with the Collab API
  <examples/hello-world/hello-collab>` -- the minimal example above, complete
  and runnable.
* :github_nvflare_link:`Advanced Collab examples <examples/advanced/collab>`
  -- a guided learning path and grouped examples, including:

  * :github_nvflare_link:`simple_async <examples/advanced/collab/simple_async>`
    -- asynchronous MNIST training with nonblocking calls and immediate
    client refill.
  * :github_nvflare_link:`simple_split_learning
    <examples/advanced/collab/simple_split_learning>` -- split learning on
    MNIST, with a client-side bottom model and server-side top model
    exchanging activations and gradients directly.
  * :github_nvflare_link:`response_callbacks
    <examples/advanced/collab/response_callbacks>` -- in-time aggregation
    using a response callback within each round.
  * ``swarm`` -- decentralized swarm learning with client-to-client calls.
  * ``pt_cifar10`` -- synchronous PyTorch FedAvg, FedProx, and SCAFFOLD
    variants with direct client calls.
  * ``pt_async_cifar10`` -- asynchronous PyTorch CIFAR-10 training with
    prepared logical-client shards.
  * ``pt_llm_sft`` -- full-parameter Hugging Face SFT with frequent direct
    PyTorch tensor exchange and server-side FedAvg.

For the design rationale behind the API, see the
:github_nvflare_link:`Collab API design doc
<docs/design/collab_api_design.md>`; for a step-by-step migration from local
training code, see the
:github_nvflare_link:`migration tutorial
<docs/design/collab_api_migration_tutorial.md>`.
