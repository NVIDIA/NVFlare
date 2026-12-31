# Step-Level Sync for the Lightning Client API

Status: Implemented (PR #5700)
Author: Ruda Porto Filgueiras
Date: 2026-11-05, updated 2026-11-12

## Objective

Let one long `trainer.fit()` exchange the model with the server every N optimizer steps:

```python
import nvflare.client.lightning as flare

trainer = Trainer(strategy="ddp", devices=4, val_check_interval=10)
flare.patch(trainer, sync_every_n_steps=10)
trainer.fit(model, datamodule=dm)
```

| | Fit-per-round | N-steps-per-round |
| --- | --- | --- |
| One round is | One `trainer.fit()` call | N optimizer steps |
| Round starts | When `fit()` starts | After the new global model is loaded |
| Result sent | When `fit()` ends | After the Nth step |
| Next round | The script calls `fit()` again | Training keeps running; the callback loads the next global model |
| Round length | As many steps as the epochs need | N steps at every site |
| Training ends | When the script stops calling `fit()` | When the server stops sending training tasks |

At each sync, training pauses, sends the local model, loads the next global model in place and resumes with the
same optimizer, LR scheduler, AMP scaler and data position. Three hooks at the sync point let user code extend the
payload or react to a new global model without forking `FLCallback`.

Rounds of N steps are already possible with `Trainer(max_steps=N)` and one `fit()` per round. Step mode does not
aggregate more often; it makes frequent aggregation correct and cheap:

- **Data coverage.** Each round continues through the data. With one `fit()` per round, every round starts reading at
  the first batch, so data that is not reshuffled every epoch (streaming, `IterableDataset`, very large datasets)
  trains on the same first N batches each round.
- **Optimizer and LR schedule.** They carry on unchanged, with nothing to configure. Fit-per-round needs
  `RestoreState` and a schedule sized for the whole run.
- **Per-round cost.** No `fit()` start-up per round; this matters when it is expensive, for example with DataLoader
  workers.
- **Host memory.** Step mode avoids the `RestoreState` copy of the optimizer state (see [Memory](#memory)).

## Background

`FLCallback` (`nvflare/app_opt/lightning/api.py`) receives in `on_train_start` and sends in `on_train_end`, so one FL
round is one `fit()` call. The shortest natural round is one epoch.

For large models, one epoch is far too long a round. One workload that motivates this design trains a large model with
DDP on multi-GPU nodes: one epoch takes about 5 hours, and the clients sync every 10 optimizer steps, about every
11 minutes, which is some 25 rounds per epoch.

The only way to get short rounds today is `Trainer(max_steps=N)` with one `fit()` per round. Each `fit()` then:

| Effect | Consequence |
| --- | --- |
| Starts a new epoch from the first batch | Without shuffling, the same first N batches train every round and the rest of the data is never seen; with shuffling, epochs stop meaning a pass over the data |
| Rebuilds the optimizer and LR scheduler | State survives only through `RestoreState`, which keeps a host-memory `deepcopy` of all optimizer state for the whole job (for Adam, about twice the size of the weights) |
| Re-runs the per-fit setup | Dataloader workers, `setup`/`teardown`, and on GPU a round trip to CPU of the module (`pl_module.cpu()` before each send) and of the optimizer state (Lightning's teardown) |

Step-bounded rounds also hit a round-length bug (#5453), fixed in #5454.

## Goals

- `sync_every_n_steps` on `flare.patch()`; `None` keeps today's behaviour.
- Rounds of N optimizer steps inside one `fit()`, including across epoch boundaries and with gradient accumulation.
- No change to the optimizer, LR scheduler, AMP scaler, dataloader iterator or epoch counter at a sync.
- Validation configured on the trainer (`val_check_interval`, epoch end) keeps working and runs while the server
  aggregates.
- DDP: all ranks pause at the same step and hold identical weights after each sync.
- SCAFFOLD and FedProx work per sync as they work per round today.
- Three hooks at the sync point, in both modes.

## Non-Goals

- `train_with_evaluation` in step mode (see [`train_with_evaluation`](#train_with_evaluation)).
- Step sync across several `fit()` calls.
- Sharded strategies and strategies that keep a separate master copy of the weights (FSDP, DeepSpeed, Megatron). They
  are not supported by the patched path today either, and step mode adds a risk for them: it loads the global model
  into the module during `fit()`, and the load may not reach the optimizer's copy of the weights.
- Workload-specific behaviour: receive heartbeats, restart sentinels, payload dtype normalisation. The hooks let user
  code add these.

## Proposed API

```python
def patch(
    trainer: pl.Trainer,
    restore_state: bool = True,
    load_state_dict_strict: bool = True,
    update_fit_loop: bool = True,
    sync_every_n_steps: Optional[int] = None,
): ...
```

`sync_every_n_steps`:

- `None` (default): one round per `fit()`, as today.
- A positive `int`: a round ends every N optimizer steps (`trainer.global_step`), so gradient accumulation is handled
  and the count matches `NUM_STEPS_CURRENT_ROUND`. Anything else raises `ValueError` (`bool` included).

In step mode:

- The client script calls `fit()` once.
- The server's `num_rounds` decides how long training runs, as in fit-per-round mode. The trainer's `max_epochs`
  and `max_steps` do not bound it: step mode lifts both at `on_train_start`, epochs keep cycling the data, and `fit()`
  ends when a receive returns no training task. `update_fit_loop` has no effect.
- `restore_state` has no effect and `RestoreState` is not installed: the optimizer lives through the single `fit()`.
  With task lifetime (`launch_once=False`) each task runs the script again: `fit()` trains one round, the next
  receive returns no task, and the script exits. Every round starts with a fresh optimizer, so step mode gives no
  benefit over `max_steps=N` there; use job lifetime to keep optimizer state across rounds.
- With an external process, the script is still inside `fit()`, waiting in a receive, when the job ends. With the
  default `shutdown_timeout=0`, END_RUN terminates the trainer process group without waiting for an orderly exit, so
  DataLoader workers are killed and a traceback is logged. With `shutdown_timeout` set, the SHUTDOWN request makes the
  receive return no task, `fit()` returns and the script ends normally. In-process mode is not affected.
- `train_with_evaluation=True` on the client executor raises `ValueError` when `patch()` runs, pointing users to the FL
  hooks (`on_fl_model_loaded` and `on_fl_before_send`) for evaluating the received global model.
- A site that stops on its own (`EarlyStopping`, `max_time`, `trainer.should_stop`) sends its open round, which may be
  shorter than N steps, and leaves. A round with no optimizer step yet is not sent: it would carry the received model
  unchanged, which FedAvg would skip anyway, and SCAFFOLD cannot compute a control update from zero steps. The
  callback logs a warning instead. The server then handles the missing site as it handles any client that stops
  responding.
- A site that stops on its own right after a sync (`EarlyStopping` on the validation that follows it) has sent that
  round and leaves without answering later rounds. In the simulator (FedAvg recipe, 2 sites, external process), the
  next task sent to that site failed about 40 s later ("trainer process exited while TASK_READY was pending"), and
  the server aborted the job: "Cannot reach min_responses: remaining good clients (1) < min_responses (2)". The
  FedAvg recipe uses `min_clients` both as the number of sites sampled per round and as the minimum responses, so
  with `min_clients=1` the job finished only in runs where the stopped site was not sampled again (2 of 5). This is
  the same with the receive at batch end (#5700 as merged); it does not depend on when the receive happens.
- Every site reports `NUM_STEPS_CURRENT_ROUND = N`, so FedAvg weights sites equally per round, whatever their dataset
  size. Use `aggregation_weight` on the server for unequal weights.

## Sync Lifecycle

```text
fit() ─ on_train_start: rank 0 receives round 1 → broadcast (no training task → trainer.should_stop = True)
        ├─ on_train_batch_start: every rank loads the received model in place → start round
        ├─ batch … ─ on_train_batch_end: N steps since round start → finish round, rank 0 sends
        │      (validation from val_check_interval / epoch end runs here, on the local model,
        │       while the server aggregates)
        ├─ on_train_batch_start (or on_train_epoch_end after the epoch's last batch):
        │      rank 0 receives the next task → broadcast → load it in place → start round
        │      (no model → trainer.should_stop = True and skip the batch; a non-train task → the same,
        │       leave it pending)
        ├─ …
        └─ on_train_end: send the open round, if the trainer stopped itself
```

Rules:

1. **Sync condition.** At `on_train_batch_end`, the round finishes when
   `trainer.global_step - round_start_step == sync_every_n_steps`. With gradient accumulation this first holds on the
   batch that ran the optimizer step. A batch that takes the round past N steps (manual optimization with several
   optimizer steps per batch) raises `RuntimeError`, because the round can no longer end at N; N must then be a
   multiple of the steps per batch.
2. **Send at batch end, receive at the next batch start.**
   - The send happens at the end of the sync batch; the next receive at the start of the next batch. Validation and
     other callbacks in between (`val_check_interval`, epoch end, checkpoints) run while the server aggregates. The
     saving per sync followed by a validation is the validation time, while the aggregation takes longer. In-fit
     validation scores the site's own weights, not the new global model; that would be the same with a receive at
     batch end, since the received model is only loaded at the next batch start.
   - A sync on the last batch of an epoch receives at `on_train_epoch_end`, after the epoch-end validation and its
     checkpoint. Receiving at batch 0 of the next epoch instead would, at the end of the job, start an empty epoch:
     its epoch-end callbacks and epoch-interval LR schedulers would run once more. Epoch-end validation runs once.
   - If `trainer.should_stop` is already set when the round is sent (by the training step, a callback, or the
     validation after the sync), the callback does not receive, so `fit()` returns without waiting for the server's
     next task.
   - If no train task comes, the batch that started must not train. A callback cannot skip a batch, so the callback
     sets `trainer.should_stop` and makes the module's `on_train_batch_start` return `-1` once, and Lightning ends
     the epoch before the batch runs. Raising `StopIteration` from the callback would also work but relies on
     `TrainingEpochLoop.run` catching it, which Lightning does not document; a supported way for callbacks is
     requested in Lightning-AI/pytorch-lightning#22151.
   - Lightning still steps the LR schedulers for a batch skipped with `-1`, although no optimizer step ran, so a
     bounded scheduler (`OneCycleLR` sized for `num_rounds * N`) would raise and `fit()` would fail. The callback
     sets `trainer.strategy.lr_scheduler_configs` to copies with `interval="never"`, which Lightning never steps,
     so a checkpoint saved at that epoch end still holds the scheduler state. The epoch-interval update after the
     skip does not run either, so `ReduceLROnPlateau` is not asked for a metric the skipped validation never logged.
     The trade-off: a stop found at batch end still gets that last epoch-interval step, a stop at the server's end
     does not. `on_train_epoch_end` puts the originals back only when training goes on (a later callback cleared
     `should_stop`); otherwise `on_train_end` or `on_exception` does. Receiving in `on_validation_end`
     instead was considered: it avoids the skip only when a validation follows the sync, and a sync with no validation
     after it would still reach the skip.
   - Timing: a shutdown or a pending evaluate task is found one validation later than with a receive at batch end,
     and a validation that stops training (`EarlyStopping`) or raises does so before the next receive. The round was
     already sent, so the site leaves without taking the next task.
   - Under DDP every rank reaches the same receive hook at the same batch, so the broadcast stays aligned.
3. **The server's horizon.** `on_train_start` sets `fit_loop.max_epochs` and `epoch_loop.max_steps` to `-1`, and
   clears `min_epochs` and `min_steps`, which would otherwise keep Lightning from honouring the stop, so only the
   server ends a normal run. `on_train_end` and `on_exception` put the four limits back, so a later `fit()` on the
   same trainer starts from the user's values. Optimizers and schedulers are configured before `on_train_start`, so
   a schedule sized from the trainer's original limits keeps that shape. Step-counting schedulers (warmup and decay,
   `StepLR`) are unaffected; a scheduler sized from the run length (`OneCycleLR`, cosine with `T_max` from
   `estimated_stepping_batches`) must be sized for `num_rounds * sync_every_n_steps`. The callback cannot fix
   this, since the scheduler exists before the first receive, so it records the trainer's step budget at
   `on_train_start` and logs one warning when training passes it. A parameter that keeps the trainer's limits
   was considered and rejected: it brings back sites that leave before the server's last round. When the
   trainer stops for its own reason (`EarlyStopping`, `max_time`), `on_train_end` sends the open round.
4. **No send without a receive.** NVFlare rejects a send that no receive preceded. A round is open only between a
   receive that returned a train task and the next send; `on_train_end` sends only an open round.
5. **Receive results.**
   - A train task: load in place, start the next round.
   - No model (the server finished, or the job stopped): set `trainer.should_stop` and skip the batch (Rule 2); no
     round is open and no step is lost. The last validation, if one followed the last sync, has already run, and
     Lightning runs no extra one after the stop: when the last sync falls between validation intervals, the job ends
     without a final validation.
   - A non-train task (evaluate, submit model): stop the same way, without loading it or clearing the Client API
     cache. With `auto_validate=True` in the PyTorch recipe, the patched `fit()` answers pending validation
     requests after training. Set `evaluate_final_model=True` separately to request a final score.
     See [Final-model validation after Lightning step sync](lightning_post_fit_evaluation.md).
     By default the task stays pending for the application. A script can handle evaluation manually as follows.

     ```python
     trainer.fit(model, datamodule=dm)
     while True:
         evaluate = trainer.global_rank == 0 and flare.is_running() and flare.is_evaluate()
         if not trainer.strategy.broadcast(evaluate, src=0):
             break
         trainer.validate(model, datamodule=dm)
     ```

     The loop stops on any task that is not an evaluate task, because `validate()` answers only evaluate tasks and
     would otherwise get the same pending task again. Only rank 0 may call `is_evaluate()`, so rank 0 decides and
     broadcasts, and all ranks validate or leave together.
6. **In-place load.** The received weights go through the existing `_update_model` (key and shape checks, strict and
   non-strict loading) into the existing parameters with `load_state_dict`. No optimizer or loop state is touched.
7. **DDP.** All ranks evaluate the sync condition on the same `global_step`, so they reach the send and the receive
   at the same batch. Rank 0 exchanges tasks with the server. Both modes use the same
   [DDP weight synchronization](#ddp-weight-synchronization) when loading a global model.
8. **Payload.** Rank 0 sends a CPU copy of `pl_module.state_dict()` (`v.detach().to("cpu", copy=True)`), because
   training continues on the device after the send. The module stays on its device. Fit-per-round mode keeps
   `pl_module.cpu()`, so existing users see no change in where the module lives after `fit()`.
9. **Algorithms.** Each sync runs the existing `_AlgorithmHandlerManager.finish_round` (SCAFFOLD control diff, step
   count) before the send, and each receive runs `start_round`.
10. **Metadata.** `__fl_meta__` is read at every send, as at the end of `fit()` today, with the same conflict check
    against algorithm metadata.

## Hooks

Custom training code often has to act at the sync point:

| Need | When |
| --- | --- |
| Add exponential moving average (EMA) weights or other state to the outgoing payload | before send |
| Log drift between local and global weights | after receive, before load |
| Take entries that are not module weights (EMA) out of the payload and load them | after receive, before load |
| Refresh the EMA from the new global weights | after load |

Three hooks, defined as methods on any `pl.Callback` in `trainer.callbacks`, called when present:

| Hook | Arguments | Called | May |
| --- | --- | --- | --- |
| `on_fl_before_send(trainer, pl_module, fl_model)` | `fl_model` is `None` on ranks other than 0 | before every send | edit `fl_model.params` / `meta` |
| `on_fl_receive(trainer, pl_module, fl_model)` | the broadcast model | after receive, before load, once per received model | edit `fl_model` before NVFlare loads it |
| `on_fl_model_loaded(trainer, pl_module, fl_model)` | the loaded model | after load | read the loaded module |

- Called on every rank in the same order, so a hook may use collectives.
- Called in both modes. For an evaluation task, `on_fl_before_send` sees `fl_model.params=None` on rank 0.
  With automatic task handling, this hook runs after standalone validation finishes on every rank.
- Not called for an empty receive or for a non-train task left pending in step mode.
- Called in `trainer.callbacks` order.
- Hooks get a copy of the received model, so edits change what is loaded, not the model the Client API keeps as
  the baseline for DIFF transfers. When a callback defines `on_fl_receive` or `on_fl_model_loaded`, `meta` is
  deep-copied, so in-place edits of nested values (such as SCAFFOLD's control tensors) are safe. `params` is copied
  one level deep, except that with DIFF transfers rank 0 clones the tensors, so in-place edits are safe too. That
  clone costs M host memory per sync and is only paid when a hook could change the DIFF baseline.
- A model received by `trainer.validate()` before `fit()` runs the receive hooks once; `fit()` reuses it.

```python
class EMASync(pl.Callback):
    def on_fl_before_send(self, trainer, pl_module, fl_model):
        if fl_model is not None:
            fl_model.meta["ema"] = {k: v.cpu() for k, v in pl_module.ema.state_dict().items()}

    def on_fl_receive(self, trainer, pl_module, fl_model):
        self._global_ema = fl_model.meta.pop("ema", None)

    def on_fl_model_loaded(self, trainer, pl_module, fl_model):
        if self._global_ema is not None:
            pl_module.ema.load_state_dict(self._global_ema)


trainer = Trainer(strategy="ddp", devices=4, val_check_interval=10, callbacks=[EMASync()])
flare.patch(trainer, sync_every_n_steps=10)
trainer.fit(model, datamodule=dm)
```

The hooks expose the same points that `_AlgorithmHandlerManager` already uses internally for SCAFFOLD and FedProx.

### Alternatives considered

| Option | Pros | Cons |
| --- | --- | --- |
| **A. Methods on trainer callbacks (chosen)** | The Lightning way to add behaviour; several callbacks compose; no new `patch()` arguments; same duck typing as `__fl_meta__` | A misspelled hook name is silently ignored |
| B. Callables passed to `patch(...)` | Explicit in the signature | One function per hook; several consumers must be combined by hand |
| C. A separate callback class per mode | Each mode keeps only its own hooks; no mode checks; `patch()` picks the class, so a conflicting existing callback can be rejected | `isinstance(cb, FLCallback)` is False for the step callback; no known external use |
| Two hooks (merge `on_fl_receive` into `on_fl_model_loaded`) | Smaller surface | No way to log drift or take entries out of the payload before the load |

## `train_with_evaluation`

The internal executor setting `train_with_evaluation` requires a training reply to include metrics for the
incoming global model. The server can use them for model selection (`IntimeModelSelector` reads them as `INITIAL_METRICS`). In fit-per-round
mode they come from `trainer.validate()` before `fit()`. Step mode has no such call: in-fit validation evaluates the
local model, and `FLCallback` already keeps in-fit metrics out of these metrics. Running Lightning's validation loop
from inside `fit()` would rely on private Lightning internals and delay training by one validation pass per sync. Step
mode therefore raises `ValueError` for `train_with_evaluation=True`, directing users to evaluate the received global
model via the existing FL hooks (`on_fl_model_loaded` and `on_fl_before_send`).

For single-device and replicated DDP training (using a full, unsharded evaluation loader and a forward pass free of
distributed collectives), a `GlobalModelEval(pl.Callback)` can score the received global model on rank 0:

```python
class GlobalModelEval(pl.Callback):
    def __init__(self, val_loader):
        self.val_loader = val_loader  # independent dataset/loader from scheduled val_dataloaders
        self._metrics = None

    def on_fl_model_loaded(self, trainer, pl_module, fl_model):
        self._metrics = None
        if trainer.global_rank != 0 or not flare.is_train():
            return
        devices = [pl_module.device] if pl_module.device.type == "cuda" else []
        training_modes = {m: m.training for m in pl_module.modules()}
        pl_module.eval()
        try:
            with torch.no_grad(), torch.random.fork_rng(devices=devices):
                # Also save/restore Python, NumPy, MPS, or custom DataLoader generator RNGs if used,
                # and wrap the forward pass and loss in torch.autocast(...) if matching mixed-precision training.
                total_loss, total = 0.0, 0
                for x, y in self.val_loader:
                    x = x.to(device=pl_module.device, dtype=pl_module.dtype)
                    y = y.to(pl_module.device)
                    logits = pl_module(x)
                    loss = F.cross_entropy(logits, y, reduction="sum")
                    total_loss += loss.item()
                    total += y.size(0)
            self._metrics = {"val_loss": total_loss / total} if total else None
        finally:
            for m, mode in training_modes.items():
                m.training = mode

    def on_fl_before_send(self, trainer, pl_module, fl_model):
        if fl_model is not None and self._metrics is not None:
            fl_model.metrics = self._metrics
            self._metrics = None
```

Because `GlobalModelEval` reports `val_loss`, configure the server's model selector to match:

- For recipes (e.g., `FedAvgRecipe`): set `key_metric="val_loss"` and `key_metric_mode="min"` (the default
  `key_metric="accuracy"` ignores `val_loss`, and setting `key_metric="val_loss"` alone treats higher loss as better).
- For `IntimeModelSelector` directly: set `IntimeModelSelector(key_metric="val_loss", negate_key_metric=True)` (the
  selector defaults to `val_accuracy`).

Key considerations for this pattern:

- Check `flare.is_train()` on rank 0, since `on_fl_model_loaded` also fires for evaluate tasks and a pre-fit
  `validate()` can load the first training model before `fit()` starts.
- Preserve per-submodule training modes (`training_modes = {m: m.training for m in pl_module.modules()}` before
  `pl_module.eval()`, restoring each in `finally:`), use `torch.no_grad()`, preserve shared RNG streams (`torch.random.fork_rng(...)`, plus CUDA/MPS/Python/NumPy/DataLoader generator state if
  applicable), and use an independent validation dataset/loader instance so stateful datasets do not perturb scheduled
  validation.
- Wrap the forward pass and loss in `torch.autocast(...)` if matching mixed-precision training.
- Scoring time inside `on_fl_model_loaded` counts toward time-based `val_check_interval`; use batch- or epoch-based
  validation to keep cadence tied to training progress.

## Code Structure

One class per mode, on a shared base:

```text
_FLCallbackBase      receive, load and send; algorithm handlers; metadata; step counting;
                     validation hooks; on_fl_* hooks
FLCallback           fit-per-round: on_train_start, on_train_end, _set_next_round_budget;
                     pre-existing constructor and behaviour
_StepSyncFLCallback  N steps: on_train_start lifts the trainer's limits, on_train_batch_start,
                     on_train_batch_end, on_train_end; rank-0 CPU copy
```

1. `FLCallback` keeps its name, export, constructor (`rank`, `load_state_dict_strict`, `update_fit_loop`) and
   fit-per-round behaviour; the shared code moved to the base unchanged. A test pins its constructor and methods.
2. `_StepSyncFLCallback` takes `sync_every_n_steps` and rejects `train_with_evaluation` in its constructor.
3. `patch()` picks the class from `sync_every_n_steps`, finds an existing callback through the base class, and raises
   when `sync_every_n_steps` is given and the existing callback is not a step callback with the same N. It installs
   `RestoreState` only for `FLCallback`.
4. `_params_to_send` picks the payload per class: `pl_module.cpu().state_dict()` for `FLCallback`, a rank-0 CPU copy
   for step mode, `None` on other ranks.
5. `_send` calls `on_fl_before_send` on every rank and sends from rank 0; the training send and the metrics-only send
   of an evaluate task both go through it. `_load_received_model` wraps `_update_model` with `on_fl_receive` and
   `on_fl_model_loaded`.
6. `_call_fl_hooks` calls a hook on each callback in `trainer.callbacks` that defines it.

## Memory

Step mode saves host memory and can reduce training time when a new `fit()` is expensive to start.

- **Host memory:** no `RestoreState` copy of the optimizer state, which today is held per rank for the whole job.
  Adam keeps two state tensors per weight, so for Adam that copy is about twice the size of the weights, on every
  rank.
- **Time:** no move of the module and the optimizer state to CPU and back, and no per-`fit()` setup, at each round.
  In a simulator run with a 19M-parameter model and 20 rounds of 20 steps, this made no measurable difference with
  `num_workers=0`. With `num_workers=2`, each new `fit()` restarted the DataLoader workers, and fit-per-round took
  about four times as long.
- **GPU memory.** In step mode, the optimizer stays on the GPU during synchronization. Staging a serialized
  model on the same GPU can push peak usage beyond the memory needed for training.

Per sync, with M the size of the state dict:

| Phase | Step mode | Fit-per-round mode, today |
| --- | --- | --- |
| Send | Rank 0: a CPU copy, +M host memory until the send returns; GPU unchanged; other ranks: nothing | `pl_module.cpu()` on every rank moves the module to host memory; the next `fit()` moves it back |
| Receive (rank 0) | The received model, +M host memory, held in the Client API cache until the round is sent | Same |
| Replicated DDP load | Rank 0 loads the received weights. Peers receive tensors directly into module storage. | Same, including when `fit()` reapplies a model received during validation |
| Optimizer | Lives through the single `fit()` on the training device; no copy | Lightning's teardown moves the optimizer state to CPU at every `fit()` end, where `RestoreState` keeps a `deepcopy` for the whole job (about 2× the weights for Adam), restored to the device at the next `fit()` |
| FedProx | Keeps the global weights on the training device during each round (+M GPU), as today | Same |

Payload extras added through `on_fl_before_send` (EMA weights) add their own size to the send.

### DDP weight synchronization

Lightning's object broadcast pickles the entire `FLModel`. With NCCL, each rank stages the serialized bytes on
its GPU and each peer unpickles a second copy of the weights on the host. This can require a model-sized temporary
allocation on every GPU at a round boundary.

For standard multi-rank `DDPStrategy`, NVFlare separates receiving a task from loading it.

1. Rank 0 retains the received model and broadcasts the task header, all incoming keys and the proposed
   tensor layout. Immediately before the receive hooks, every rank checks its current hooks and local layout
   against those keys. This catches hooks added after prefetch and keys that only match on a peer. A single
   negative vote switches all ranks to the full payload before any weights change.
2. On unanimous agreement, rank 0 validates keys and shapes and calls `load_state_dict`. Each rank checks
   its local tensor layout. The ranks share a success flag before the first tensor collective so that a load
   failure on one rank stops the others from waiting for weights.
3. Rank 0 broadcasts each matching parameter and persistent buffer in place with `torch.distributed.broadcast`.
   A partial update leaves omitted local tensors alone. This costs one collective per nonempty tensor, which
   can add latency for models with many small tensors.

The full model still travels through the object broadcast if a callback on any rank implements `on_fl_receive`
or `on_fl_model_loaded`, if a module requires local loading via PyTorch load hooks, or if the incoming state
includes entries such as noncontiguous tensors or extra state that cannot be updated in place. Other strategies
keep their existing exchange. Metadata always uses object broadcast, so large entries such as SCAFFOLD global
controls still contribute to peak memory.

Rank 0 also tells peers whether the next Client API send is due for CUDA cache cleanup. When
`cuda_empty_cache=True` and `memory_gc_rounds` is positive, peers run cleanup at the same send interval
as rank 0, including sends that carry only evaluation metrics.

## User Documentation

The Lightning section of `docs/user_guide/data_scientist_guide/client_api_usage.rst` documents the parameter, the
`num_rounds` rule, the hooks, the evaluate loop after `fit()` and `shutdown_timeout` for an external process.

## Testing Plan

Unit tests in `tests/unit_test/app_opt/lightning/api_test.py`, with a real `pl.Trainer` on CPU and the Client API
mocked at the `receive`/`send` seam, as the existing `test_real_lightning_*` tests do. The `receive`/`send` mock
enforces NVFlare's exchange order: a send without a preceding receive fails.

| Expected outcome | Test |
| --- | --- |
| One `fit()` sends every N optimizer steps with `NUM_STEPS_CURRENT_ROUND == N`, including with gradient accumulation | count sends and step metadata |
| Each received model is what trains next | distinct weights per round, checked at the next batch |
| Optimizer, LR scheduler and data order carry over across syncs | same optimizer object and momentum buffers, `lr_scheduler.last_epoch`, uninterrupted sample sequence |
| The server decides how many rounds run, past the trainer's `max_epochs` and `max_steps` | rounds crossing epochs, epochs shorter than N, `max_steps` below the run |
| A trainer that stops itself sends its open round | `should_stop` mid-round |
| A round with no optimizer step is not sent | stop before the first step of a round |
| A trainer already stopping on a sync batch does not wait for the next task | `should_stop` set by an earlier callback |
| A later callback clearing `should_stop` neither crashes nor trains an unsent batch | `global_step` and final weights equal the sent round |
| Task lifetime: one task per process sends one round and returns | a single train task, then no task |
| The server's end stops `fit()` even when the trainer sets `min_steps` or `min_epochs` | server finishing below both minimums |
| Passing the trainer's own step budget logs one scheduler warning | warning count past `max_epochs` |
| The server finishing first stops training cleanly | `receive()` returns `None` |
| A bounded LR scheduler sized for the run survives a stop found at a batch start | `OneCycleLR` with a later callback clearing `should_stop` |
| Validation after a sync runs between send and receive on the sent weights, and the next batch trains the received model | call order, validation weights equal the sent snapshot |
| The server's end adds no optimizer step, send or validation | `global_step` and `training_step` calls `== k * N` after k rounds, validation count, scheduler steps |
| A last sync between validation intervals ends the job without a final validation | validation count |
| Epoch-interval schedulers do not step on the server's-end skip, and a checkpoint saved then keeps their state | `ReduceLROnPlateau` on `val_loss` and `StepLR`: `fit()` returns, `last_epoch` and LR unchanged; `last.ckpt` has `lr_schedulers` |
| A bounded scheduler sized for `num_rounds * N` survives the server's end, with validation after the last sync, elsewhere or not at all | `OneCycleLR(total_steps=num_rounds * N)`, `fit()` returns and the evaluate loop runs |
| A sync on an epoch's last batch receives after epoch-end validation, which runs once, and the end of the job adds no epoch | call order with epoch-end events, `current_epoch` |
| Evaluate and submit-model tasks found at the batch-start receive stay pending; the evaluate loop after `fit()` answers them | mid-epoch and epoch-end, then `trainer.validate()` |
| Validation that stops training (`EarlyStopping`) or raises prevents the next receive | call order, `global_step`, trainer limits restored |
| A non-train task mid-fit stops training and is handled by a later `trainer.validate()` | evaluate task after a sync |
| SCAFFOLD and FedProx produce per-sync metadata | existing algorithm fixtures in step mode |
| Hooks are called in order, once per received model, in both modes; edits take effect | recording callback; a hook that adds to `meta` and one that edits the received params |
| Invalid `sync_every_n_steps`, `train_with_evaluation` in step mode, and a conflicting existing callback are rejected | `ValueError` from `patch()` |
| `GlobalModelEval` hook pattern scores the received global weights before training and attaches `fl_model.metrics` | `on_fl_model_loaded` + `on_fl_before_send` unit test |
| Fit-per-round mode is unchanged | the existing tests; a test pins `FLCallback`'s constructor and methods |
| Under DDP, all ranks pause at the same step, hold identical weights after each sync, only rank 0 sends, no hang | 2-rank test in `tests/integration_test/fast/lightning_step_sync_ddp_test.py`: CPU with gloo, and GPU with NCCL when two GPUs are available |
| DDP synchronizes weights and a scalar buffer in place, and peers follow rank 0's cleanup interval | the same test checks object broadcasts and the step at which cleanup runs |
| Under DDP, the evaluate loop after `fit()` validates on all ranks and leaves on any other task | the same test, with a pending evaluate task and then a `submit_model` task |
| Under DDP, the batch-start and epoch-end receives keep ranks aligned, with no extra optimizer step on any rank | the same test with `val_check_interval`, sync at epoch end and mid-epoch |

## Follow-ups

- A `--sync_every_n_steps` flag in `examples/advanced/multi-gpu/lightning/client.py`, and a simulator run that records
  peak GPU memory per sync.
- A warning in the fit-per-round docs that `max_steps` rounds without per-epoch reshuffling train on the same first
  N batches every round.
- In fit-per-round mode, a fit that reaches `on_train_end` with zero optimizer steps sends the module's current
  state with `NUM_STEPS_CURRENT_ROUND=0` and no generated algorithm update (buffers such as BatchNorm running
  statistics may have changed, and FedAvg-family aggregation skips the reply); with settings such as
  `limit_train_batches=0`, Lightning bypasses both training hooks and the task can remain pending (#5748).
- A supported way for a callback to skip the current batch (Lightning-AI/pytorch-lightning#22151).
- Strategies with a separate master copy of the weights (FSDP, DeepSpeed, Megatron): load the global model through
  the strategy.
