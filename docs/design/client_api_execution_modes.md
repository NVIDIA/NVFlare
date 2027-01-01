# Client API Execution Modes

## Status

**Implemented architecture.**

This document records the architecture implemented for `ClientAPIExecutor`.

The currently available modes for **job lifetime** are:

| Mode | Backend | Trainer location | Availability |
|---|---|---|---|
| `in_process` | DataBus | Thread in the Client Job (CJ) process | Available |
| `external_process` | Cell | Trainer process/group launched by the CJ | Available |
| `attach` | Cell | Independently started and externally owned trainer | Available |

Execution mode describes how Client API code connects to its executor.
`execution_lifetime` describes how long compute stays alive. With task lifetime,
`in_process` runs the script on the task worker's main thread. In
`external_process` with `launch_once=False`, the task worker launches a Python
script or a single-node `torchrun` group. Both task paths stage results on disk.
Attach and job-long trainer sessions use job lifetime.
See [Client API task workers](task_worker_lifecycle.md#client-api-task-workers).

Job-mode external-process/Attach sessions currently use the transport paths
described below. Whether to retain, simplify or remove pass-through, including
in job mode, is an open design question. Direct task-worker computation does not
settle that choice; the worker's live metrics Cell channel is a separate concern.

## Goals and Boundaries

The trainer-facing API remains:

```python
import nvflare.client as flare

flare.init()
model = flare.receive()
result = train(model)
flare.send(result)
flare.shutdown()
```

The implemented architecture has these boundaries:

- `ClientAPIExecutor` selects one internal backend and drives only its
  `initialize` / `execute` / `finalize` lifecycle.
- `InProcessBackend` uses DataBus and runs the training script in the CJ process.
- `ExternalProcessBackend` runs Client API jobs in a launched subprocess and communicates
  with the trainer directly over Cell.
- `AttachBackend` communicates over Cell with an independently started trainer. Network Attach
  reuses the site's stable CP listener; protected shared-file Attach owns a job-local listener.
  The backend owns the protocol session, never the trainer process.
- Cell, FOBS, `ViaDownloader`, and `DownloadService` provide serialization, large-object
  transfer, progress, and terminal transfer status. The Client API does not add another
  payload wrapper or streaming protocol.
- Framework representation conversion is declared in `TASK_EXCHANGE` and performed at the
  trainer-side Client API receive/send boundary, not by the executor or Cell protocol.
- Job runtime placement remains the responsibility of `JobLauncherSpec`. Training-process
  launch inside the CJ is a separate lifecycle owned by `ExternalProcessBackend`.

## Execution Mode Selection

`ScriptRunner` constructs `ClientAPIExecutor` by default. The existing
`launch_external_process` flag selects the backend:

```python
ScriptRunner(script="train.py")  # ClientAPIExecutor(in_process)

ScriptRunner(
    script="train.py",
    launch_external_process=True,  # ClientAPIExecutor(external_process)
    command="python3 -u",
)
```

``execution_mode`` is also available on ``ScriptRunner`` as an explicit selector
for ``in_process`` and ``external_process``. For an independently managed
trainer, configure ``ClientAPIExecutor(execution_mode="attach", ...)`` directly.

For `external_process`, the resulting path is:

```text
ClientAPIExecutor
  -> ExternalProcessBackend (CJ)
  -> Cell request/reply + FOBS/ViaDownloader
  -> CellClientAPI (trainer)
```

For ``attach``, process and connection ownership differ, and the CJ is also the
payload trust boundary:

```text
ClientAPIExecutor
  -> AttachBackend (CJ session and materialization boundary)
  -> existing CP Cell route, or protected shared-file
  -> Cell request/reply + FOBS/ViaDownloader
  -> CellClientAPI (externally owned trainer)
```

See [Client API Attach Mode](client_api_attach_mode.md) for its CP route,
rendezvous, security, retry, and non-owning lifecycle contract.

## External Process Architecture

### Actors

- **CJ:** hosts `ClientAPIExecutor` and `ExternalProcessBackend`.
- **Trainer process/group:** runs the user's script or launch command. The backend launches this
  local process and, on POSIX systems, manages the process group created for it.
- **Control rank:** rank 0 is the Cell peer and calls the Client API. Other distributed ranks use
  their framework's own collectives.

Only one `ClientAPIExecutor` is configured for a client job. It routes all of its configured task
names through the selected backend.

This is a lifecycle/control-plane constraint, not an assumption that task routing alone serializes
the system. Every configured executor receives `START_RUN` before task routing begins; multiple
Client API executors would therefore initialize concurrently and collide on the in-process DataBus
binding or the shared CJ Cell protocol callbacks. Job construction and raw client-config loading
reject that configuration early instead of carrying a second runtime ownership guard.

### Launch and typed bootstrap

Before launching a trainer, `ExternalProcessBackend` writes a launch-scoped JSON bootstrap file.
The file is a typed rendezvous envelope, not a new transport or data plane. It contains the
metadata needed before a Cell session exists:

- bootstrap schema version and execution mode;
- Cell connect URL, CJ FQCN, and prescribed trainer FQCN;
- launch-scoped binding token;
- job and site identity;
- task-exchange and memory-management configuration needed by the trainer-side API.

It contains no task model, result payload, payload manifest, transfer state, site
authentication token, or token signature.

The writer creates an owner-only (`0600`) sibling temporary file and atomically installs it with
`os.replace`. Each launch gets a fresh filename, FQCN, and token. The backend passes the file path
through `NVFLARE_CLIENT_API_BOOTSTRAP`; an explicit `flare.init(config_file=...)` can also select
the Cell Client API from the typed `schema_version` / `execution_mode` envelope.

The bootstrap exists because the trainer must know how to create its Cell and reach the CJ before
the first Cell message can be exchanged. Once the Cell session is established, all task, result,
log, heartbeat, abort, and shutdown traffic uses Cell. The bootstrap file is not polled and is not
used for ongoing communication.

### Session and control protocol

The launched trainer reads the bootstrap, creates `CellClientAPI`, and sends `HELLO`. The backend
validates the launch identity, rank, protocol version, origin FQCN, job/site scope, and current
launch token before returning `HELLO_ACCEPTED` with the session and heartbeat policy. In a secure
FL job, that accepted reply also carries the site's `AUTH_TOKEN` and `AUTH_TOKEN_SIGNATURE`; the
trainer then installs the normal outgoing site authentication-header filters on its Cell and sends
`SESSION_READY`. The backend does not expose the trainer to task execution until that acknowledgement
arrives, so a streamed `TASK_READY` payload cannot trigger a server request before authentication is
installed. This mandatory acknowledgement is part of the initial Client API Cell protocol v1 contract.
The launch token only proves possession of this launch's bootstrap. It is not the FL authentication credential
and is never used as an auth header.

The managed trainer connects to the CJ's local listener with Cell transport security disabled.
Consequently, `HELLO_ACCEPTED` is authenticated by the launch token but its delegated site
credential is not TLS-encrypted on this same-host hop. Confidentiality relies on the host/OS trust
boundary and the owner-only launch bootstrap. Unlike the 2.8 external-process configuration, the
site credential is not written to the launch file. The scoped-identity work targeted for 2.10 also
removes this full bearer-token handoff.

The managed protocol assumes a trusted host for launch availability. A same-host process that can claim the
prescribed trainer FQCN can race the real trainer with a bogus token and cause that launch to fail.
The process cannot authenticate the session or access task/result data; this is a bounded launch
denial-of-service risk, not an authentication or data-disclosure bypass.

The implemented per-task exchange is:

```text
CJ -> trainer : TASK_READY(task_id, task_name, Shareable)
trainer -> CJ : TASK_ACCEPTED | TASK_FAILED

trainer -> CJ : RESULT_READY(task_id, Shareable)
CJ -> trainer : RESULT_ACCEPTED | RESULT_REJECTED
```

`TASK_ACCEPTED`/`TASK_FAILED` and `RESULT_ACCEPTED`/`RESULT_REJECTED` are Cell request replies.
LOG and HEARTBEAT use the same Cell connection. ABORT and SHUTDOWN provide task/session teardown.
The task ID correlates each single task/result delivery attempt.
External-process mode deliberately has no receiver-only dedup cache while its sender does not
retry. Attach mode adds sender retry, status recovery, and a bounded trainer-side task ledger
together so ambiguous delivery cannot execute a task twice.

There is no separate Client-API payload envelope, manifest, transfer ID, or payload-transfer
state machine layered over these messages.

### Secure trainer trust model for 2.9

The two Cell-based modes deliberately have different server-facing trust in 2.9:

- `external_process` uses a direct Cell session. After the CJ authenticates the launch-token
  `HELLO`, `HELLO_ACCEPTED` carries the site's `AUTH_TOKEN` and `AUTH_TOKEN_SIGNATURE`. The trainer
  installs the normal outgoing site auth-header filters. Its FQCN remains a descendant of the
  registered site/CJ FQCN so the server's current origin binding accepts the delegated token.
- `attach` follows the server-facing trust boundary of the 2.8 `IPCExchanger`/`IPCAgent` path. The
  independently owned trainer physically connects through the stable CP route and communicates at
  the application layer only with its CJ. It uses the site's provisioned client certificate for
  secure Cell identity, as IPCAgent did. The CJ materializes task and result payloads, and
  `SESSION_OPEN` never carries the site's authentication token or signature. Protected shared-file
  remains available when the trainer must have no network access.

The Attach protocol is Cell rather than the 2.8 IPC implementation, so the protocol is new while
the topology and server-facing trust boundary are equivalent. Only managed external-process mode
temporarily delegates the full site token in 2.9. Network Attach delegates the provisioned site
Cell certificate, which is also broad authority but does not authorize server requests. Replacing
both broad delegations, and enabling safe direct Attach pass-through, requires a short-lived scoped
trainer identity, `DownloadService` ACL enforcement, and revocation; that work is targeted for
2.10.

### Payload handling

The task/result `Shareable` is placed directly in the Cell request. Cell encodes the request with
FOBS. Small objects remain inline; large supported objects are represented by the existing
`ViaDownloader` decomposer and served through `DownloadService`.

```text
Shareable in Cell request
  -> FOBS encoding
  -> inline data or ViaDownloader reference
  -> Cell/DownloadService materialization at the consuming receiver
  -> request handler
```

The Client API supplies call-scoped FOBS context only to observe the actual transactions created
by that encode operation. It waits on those `DownloadService` transaction outcomes and uses
Cell's progress-aware request wait. It does not copy bytes, create a second reference format, or
maintain a parallel payload registry.

Task direction:

1. The CJ sends `TASK_READY` with the task `Shareable`.
2. Cell/FOBS materializes the request in the trainer process.
3. Only then does the trainer's `TASK_READY` handler validate and queue the task and return
   `TASK_ACCEPTED`.

Result direction for `external_process`:

1. The trainer sends `RESULT_READY` with ordinary per-message Cell pass-through enabled and declares the
   receiver identities supplied with the task. Those are the ultimate server/workflow receivers
   when the workflow supplies them.
2. Cell/FOBS invokes the CJ handler with inline values and/or lazy `ViaDownloader` references.
3. The CJ validates and stores that result, then returns `RESULT_ACCEPTED`; this acknowledges the
   envelope, not completion of every downstream tensor download.
4. `ClientRunner` passes the transport-delivered result to events, filters, and the workflow
   without adding automatic materialization or receiver rewriting. When lazy references remain
   unchanged, the server/workflow downloads directly from the trainer.
5. The trainer waits for the strict terminal outcome of every created `DownloadService`
   transaction before releasing its result resources or allowing a one-task process to exit.
   The last accepted receiver confirmation settles a completed transaction immediately; the
   waiter does not depend on the periodic expiration monitor noticing it. A receiver that does
   not provide terminal confirmation has no acknowledgement after its terminal serve, so that
   path remains monitor-settled: this preserves a post-reply interval before a one-shot producer
   can observe completion and tear down its Cell. If a receiver abandons a transfer after learning
   that the producer supports cancellation, it reports terminal failure back to the producer.
   That failure is applied to every ref for the same receiver in the transaction, allowing an
   accepted result source to settle promptly even if its enclosing CJ task has already returned.
   Before a one-task trainer closes its Cell, it sends a task-correlated source-settled
   acknowledgement to the CJ. This clears the conservative accepted-source latch without a stale
   message from an earlier task being able to clear a newer source.
6. The CJ monitors the owned trainer even after accepting a lazy result envelope. If that
   process group dies before source settlement (including SIGKILL or OOM exit), the CJ sends
   an acknowledged, task-scoped failure notice to the declared downstream receiver for the
   trainer-owned reference IDs. The receiver interrupts matching active downloads and retains
   a bounded tombstone for a notice that races download startup. Unrelated sources and refs keep
   their normal timeout/retry behavior. FedAvg targets its server job cell; Swarm uses the
   aggregation-client job cell stamped on the task. Once the envelope is accepted, source loss
   is run-fatal even when a controller's `min_responses` threshold could otherwise tolerate one
   missing client: downstream consumers may already hold references to that committed source,
   so the result cannot be safely withdrawn and reclassified as an ordinary missing response.

Pass-through always preserves the trainer's original FQCN and reference ID. The CJ may still be a
physical Cell routing hop for the result envelope and subsequent download messages, depending on
the topology, but it does not substitute itself as source, create a second CJ-owned
`DownloadService` transaction, or rewrite the receiver accounting. This is ordinary
`PASS_THROUGH`.

Result direction for `attach`:

1. The trainer sends `RESULT_READY` to its CJ without pass-through and declares the CJ as the
   `DownloadService` receiver.
2. Cell/FOBS fully materializes the result at the CJ before invoking the result handler.
3. The CJ validates and stores the concrete result, returns `RESULT_ACCEPTED`, and later returns the
   ordinary result through `ClientRunner`.
4. Sending a sufficiently large result onward can create a new CJ-owned `DownloadService`
   transaction. The attached trainer's source reference and server-facing authority do not cross
   the CJ boundary.

This follows the 2.8 `IPCExchanger`/`IPCAgent` containment model: the external trainer is not a
direct federation participant even though the trainer physically joins Cell through the CP.

In the task direction at the CJ entry point, the CJ decodes only the
`(SERVER_COMMAND, GET_TASK)` route lazily for the external-process executor. `ClientRunner`
passes that representation through its event/filter/executor sequence without adding a
materialization policy. Other topics on `SERVER_COMMAND` keep ordinary decoding. The trainer Cell
always materializes the task before its Client API handler runs.

### Process and session lifecycle

`launch_once=True` keeps one trainer process/session for the job. `launch_once=False` creates a
fresh launch-scoped bootstrap and process for each task. The existing `TASK_EXCHANGE.launch_once`
lifecycle bit is included in the bootstrap config. After the CJ accepts a per-task result envelope,
the trainer remains alive until its complete result-publication barrier settles: the
`RESULT_ACCEPTED` reply reaches `send()` and every actual receiver download, when present, reaches a
terminal outcome. It then closes its Cell synchronously, and the CJ reaps that natural process exit
asynchronously. A retired per-task session remains addressable by its launch-scoped FQCN/session ID
until that reaper finishes, so its heartbeat and `RESULT_SOURCE_SETTLED` acknowledgement remain
valid after the next task installs a new active launch. Normal job SHUTDOWN cancels an incoming task materialization but not an already
accepted result publication. If normal teardown finds such a publication still active, it asks the
trainer to stop and starts the natural-exit reaper. This also covers inline results, whose acceptance
reply can race END_RUN even though they create no download transaction. Teardown cannot safely
return with a daemon reaper because ClientRunner tears down streaming and the CJ Cell immediately
after END_RUN. A result transfer retains its own `DownloadService` idle/receiver policy, but that
longer data-transfer budget does not govern CJ process ownership. END_RUN uses a short acknowledged
SHUTDOWN request to sample send-barrier state throughout a session-scale cleanup interval. The
trainer publishes transfer-barrier completion before waiting for `RESULT_SOURCE_SETTLED`, and the
reaper makes a final SHUTDOWN probe at the deadline. Therefore a completed transfer is treated as
settled even if its separate settlement acknowledgement is delayed. With the defaults, the
live-source wait reserves the 5-second TERM grace and therefore ends after 25 seconds. The final
control probe may wait up to 5 seconds; if the source is still live, TERM grace may add another
5 seconds, for a 35-second maximum. Because a live reply can return immediately, settlement after
the 25-second wait is not guaranteed to be observed. Once a source is observed settled, its
configured natural-exit budget starts fresh and is followed by the same small TERM grace. A
run-abort-marked `ABORT_TASK`
latches aborted teardown even when `execute()` already returned the lazy result, sends ABORT
immediately, and bypasses the normal result-source drain interval. Task/workflow-only cancellation
sends ABORT without poisoning later tasks, and normal END_RUN carries no run-abort marker. Other
failure/teardown paths use the bounded SHUTDOWN/TERM/KILL sequence immediately. The result
download's receiver-cancellation handshake is independent of that task latch: it covers the case
where the nested workflow task was already cleared before graceful job teardown began. Normal
completion sends no cancellation and retains the accepted-result drain behavior.
For a per-task trainer whose accepted result already has a registered natural-exit reaper,
`END_RUN` joins that owner instead of racing it with another synchronous SHUTDOWN request.

Startup waits at most `launch_timeout` for the trainer to complete its HELLO handshake. The
default is 300 seconds; callers may explicitly use `None` when an unbounded wait is required. For
ordinary teardown without a live accepted result source, a `shutdown_timeout` of zero is kept as
zero and starts process-group termination immediately after the orderly SHUTDOWN notification. The
same setting also bounds the finalize execute-gate wait, supplies the accepted-source disconnect
grace, bounds the post-settlement process-group exit wait, and feeds the settled per-task reaper
budget. Zero skips the direct orderly-exit and finalize-gate waits, but the accepted-source
disconnect and post-settlement group-exit roles normalize it to the 30-second backend default. That
fallback also feeds the fixed 30-second settled-reaper budget, which reserves up to 5 seconds for
termination. This zero configuration is the live default for `ScriptRunner`.
The accepted-result reaper caps `stop_grace_period` at 5 seconds inside each phase's session-scale
bound, while ordinary forced teardown honors the full configured grace. An accepted result whose
publication is still live receives the live wait and final SHUTDOWN state probe described above. A
transition to settled starts a fresh post-settlement cleanup budget.

The backend starts the command in an owned process group on POSIX, monitors process-group exit and
the authenticated heartbeat lease, and rejects messages from stale sessions or unexpected Cell
origins. Its owner-only bootstrap also records the launching CJ process ID. After HELLO, an external
trainer watches that owner and terminates its isolated process group if the CJ disappears before
normal finalization can reap it. Attach mode never receives or watches a CJ process ID because the
attached process is externally owned. With a positive orderly-shutdown bound, shutdown sends a
bounded Cell request and charges its acknowledgement time against that bound; a zero bound keeps the
immediate fire-and-forget notification for ordinary teardown without a live accepted result. A live accepted-result publication
always uses a short, acknowledged SHUTDOWN request because the trainer cannot be force-stopped
before its send barrier settles; the source reaper retries transient control-path failures. Its
acknowledgement also
reports whether `send()` still owns that barrier. This state transition is serialized with
SHUTDOWN: once downstream transfer cleanup releases the barrier, the backend can learn that the
source is settled while the trainer is still waiting for the task-correlated settlement reply.
Either `send()` then sees the stop and closes after the reply, or the backend can safely stop the
persistent process without reporting the completed source as lost. A standard trainer loop also releases its Cell
synchronously when `receive()` or `is_running()` observes the shutdown (or abort), so existing
scripts do not need an explicit `flare.shutdown()` at loop exit. The backend then terminates any
surviving owned POSIX process group with a bounded soft/hard stop sequence. Because a directly launched trainer does not run under
`MainProcessMonitor`, its Cell Client API shutdown also retires process-global DownloadService
state, cancels active outgoing byte streams, drains the reliable retry scheduler and shared streaming
executors, and only then stops Cell transport; otherwise their non-daemon
pools can keep a completed one-shot or distributed worker process alive. That irreversible runtime
shutdown is specific to the dedicated Cell trainer process. In-process Client API contexts do not
retire those process-global services; a stopped context is evicted so a later job/session in the
same process can initialize a fresh one.

Process death after `RESULT_ACCEPTED` is also a terminal source event, not a healthy streaming
timeout. The CJ reports it over the download-service control route with bounded acknowledged
delivery. Every client job registers that receiver route before `START_RUN`, so a notice that
precedes its first lazy download is retained as a tombstone regardless of the learner backend.
A receiver validates that the reporting CJ is the direct parent of the failed trainer
FQCN, then aborts only the matching `(source FQCN, ref ID)` downloads. This converts downstream
materialization into the workflow's ordinary controlled task/error path instead of allowing each
request to spend the 600-second data timeout retrying an unreachable trainer. Once that failure
notification has settled, the CJ records the reportable external-process exception code and fails
the run through normal teardown. The trainer retries its task-correlated settlement acknowledgement
before a one-shot Cell closes; until the CJ receives that explicit acknowledgement, any process-group
exit remains fatal, including a launcher reporting rc=0 after a wrapped worker died. The CJ parent
sends the authenticated terminal outcome before client logout, so the server finishes the job as
`EXECUTION_EXCEPTION`. Explicit job abort and source failure use one serialized terminal
decision: an abort that wins first remains `ABORTED`, while an already-claimed source failure cannot
be reclassified by a later teardown signal.

SJ and CJ process teardown closes command admission, publishes workspace-transfer results while the
process-global F3 pools and Cell are still available, and then drains DownloadService, active byte
streams, the reliable-retry scheduler, and F3 callback executors. It next stops the Cell, gives
admitted command callbacks a bounded drain so blocked communication wakes, and only then closes
security services. This prevents queued streamed callbacks from entering a completed workflow or
writing a closed audit file without making job-end workspace archival depend on already-stopped
streaming pools.

`flare.init()` also binds its returned context to the calling thread. Client API calls without an
explicit `ctx` prefer that binding; an old stopped binding is retained as a tombstone rather than
falling through to a newer process-global default. This prevents an abandoned in-process trainer
thread from publishing into, or shutting down, a successor job after the DataBus owner has closed
its API. A genuinely unbound helper thread retains the compatibility fallback to the current
process default; ownership-sensitive helper work should pass an explicit `ctx`.

In `external_process` mode, launched `CellClientAPI` sessions register a `threading._register_atexit`
exit hook that shuts down active sessions when the main thread returns, before Python joins
non-daemon worker threads. A persistent (`launch_once=True`) or per-task external-process script
that returns or raises without re-entering `receive()`/`is_running()` therefore shuts down cleanly
without an explicit `flare.shutdown()` in a `finally` block; scripts that call `flare` from worker
threads must join those threads before the main thread returns. In `attach` mode, a persistent
(`launch_once=True`) script that returns or raises without re-entering `receive()`/`is_running()`
must still call `flare.shutdown()` in a `finally` block (and the same applies if an exit hook
cannot be registered), with the backend's bounded forced reaping as the safety net for launched
processes.

The trainer also monitors CJ heartbeat/Cell availability. A session failure unblocks Client API
calls rather than leaving the trainer waiting indefinitely.

## Parameter Representation and FULL/DIFF

The execution-mode architecture uses function-based format adaptation and has no pluggable
converter component or converter-object API.

`ScriptRunner` maps its framework setting to an explicit `params_exchange_format` and carries
that declaration, plus `server_expected_format`, through `ClientAPIExecutor` into
`TASK_EXCHANGE`. No framework is inferred from payload values and job construction does not
import PyTorch or TensorFlow.

The trainer-side Client API honors the declaration at its API boundary:

- receive: server representation -> framework-native `FLModel.params`;
- send: framework-native `FLModel.params` -> server representation.

The implementation is a small functional adapter with caller-owned state for PyTorch tensor
shapes and non-tensor entries. `RAW` explicitly means no representation adaptation. If either side of a declared pair
is `RAW`, conversion is a no-op and the payload passes unchanged; `RAW` is an adaptation off-switch,
not a concrete representation guarantee.

`params_transfer_type` is intentionally different from representation conversion. `FULL` versus
`DIFF` describes model state. It remains in the `ClientAPIExecutor` configuration, travels in the
trainer's task-exchange metadata, and is applied by the trainer-side Client API when preparing a
result. A DIFF is computed in the trainer-native representation before outgoing conversion.

CJ task-data/task-result filter ordering is unchanged. Site filters retain the existing contract
that they receive concrete payloads rather than transport-level `LazyDownloadRef` objects. In
external-process mode, an active filter chain therefore terminates pass-through and materializes
the payload in CJ before applying the filters. For server-to-trainer task data, CJ downloads and
filters the task before forwarding it to the trainer. For trainer-to-server task results, the
trainer routes the result back through CJ, where CJ downloads and filters it before forwarding it
to the server. With no active filters, both directions retain direct pass-through. Attach always
presents concrete task and result values at the CJ boundary, independent of event consumers or
whether the executor call is part of the active `ClientRunner` task.

This materialization preserves filter correctness but gives up the CJ memory benefit of
pass-through for the filtered direction. A quantization or compression filter can reduce the
onward network payload, but CJ has already materialized the input and may temporarily hold both
the input and filtered output. Jobs using site filters must size CJ memory accordingly. To preserve
the external-process memory boundary, perform the transformation in the trainer after
`flare.receive()` or before `flare.send()` instead of configuring a site filter.

Relocating content transformations from CJ filters to explicit send/receive endpoints is deferred
to a separate design and change. That work must first inventory the existing privacy, HE,
compression, selection, and blocking filters, including which side is trusted, which representation
each operation requires, and whether removing or blocking a lazy reference must explicitly abandon
its source transaction. This execution-mode change does not add a partial `supports_lazy_payload`
filter contract or streaming/per-tensor filter API.

Applications that need custom parameter transformation perform it explicitly after
``flare.receive()`` and before ``flare.send()``. Recipe and executor configuration deliberately
does not provide a custom converter plugin surface.

## In-Process Mode

`InProcessBackend` retains the established DataBus behavior:

```text
ClientAPIExecutor
  -> InProcessBackend
  -> DataBus
  -> InProcessClientAPI in the trainer thread
```

There is no bootstrap file, Cell connection, or subprocess lifecycle. The same trainer-side
format declaration/adaptation and `params_transfer_type` model-state rule apply to this new
execution-mode path.

## Analytics

The trainer sends LOG messages through its selected Client API backend. `ClientAPIExecutor` owns
the conversion to NVFlare analytics events:

- in-process logs arrive through DataBus;
- external-process logs arrive over the session Cell.

The external-process backend delivers analytics without a separate metrics transport.

Every mode fires a local event. Metrics leave the site only when the client has a
`ConvertToFedEvent` component, which experiment tracking adds.

## Validation

Validate at least:

- existing subprocess Client API examples;
- Python and `torchrun` launch commands;
- FULL and DIFF training;
- PyTorch/TensorFlow native-to-NumPy conversion where configured;
- LOG/analytics delivery;
- large tensor streaming and tensor disk offload;
- abort, timeout, trainer exit, CJ loss, and process-group cleanup;
- both `launch_once` policies.

## Implementation References

- `nvflare/app_common/executors/client_api_executor.py`
- `nvflare/app_common/executors/client_api/attach_backend.py`
- `nvflare/app_common/executors/client_api/cell_backend.py`
- `nvflare/app_common/executors/client_api/external_process_backend.py`
- `nvflare/app_common/executors/client_api/in_process_backend.py`
- `nvflare/client/cell/api.py`
- `nvflare/client/cell/attach.py`
- `nvflare/client/cell/attach_rendezvous.py`
- `nvflare/client/cell/attach_session.py`
- `nvflare/client/cell/bootstrap.py`
- `nvflare/client/cell/defs.py`
- `nvflare/client/converter_utils.py`
- `nvflare/job_config/script_runner.py`
- `nvflare/fuel/f3/cellnet/cell.py`
- `nvflare/fuel/utils/fobs/decomposers/via_downloader.py`
