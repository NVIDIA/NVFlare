# Final-model validation after Lightning step sync

## What the job author sets

In `job.py`, set both options on the PyTorch recipe to score the final aggregate with
the Lightning module's existing validation code.

```python
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe

recipe = FedAvgRecipe(
    model=model,
    min_clients=2,
    num_rounds=2,
    train_script="client.py",
    key_metric="accuracy",
    evaluate_final_model=True,
    auto_validate=True,
)
```

- `evaluate_final_model` controls **when the server asks for a score**. After the last
  aggregation, the server sends the final model for evaluation. This option already exists.
- `auto_validate` controls **who answers**. Lightning step sync can run validation for the
  script after training. Enabling this option alone schedules no evaluation.

Both default to `False`. For a FedAvg job with no other validation requests, the combinations are

| `evaluate_final_model` | `auto_validate` | What happens after the last training update |
| --- | --- | --- |
| `False` | `False` | Training ends without a final score. |
| `False` | `True` | No request arrives. Lightning skips standalone validation. |
| `True` | `False` | The server requests a score. The client script must answer it. |
| `True` | `True` | The server requests a score. Lightning runs validation and returns metrics. |

The same option is available on the PyTorch FedProx, FedCE, FedOpt, SCAFFOLD, Cyclic and
FedAvg with HE recipes. Only the Lightning step-sync client acts on it.

## What the client author writes

The step-sync training code in `client.py` stays the same.

```python
from pytorch_lightning import Trainer
import nvflare.client.lightning as flare

trainer = Trainer()
flare.patch(trainer, sync_every_n_steps=100)
trainer.fit(model, datamodule=dm)
```

For standard DDP, change the constructor to `Trainer(devices=2, strategy="ddp")`.
Keep the module's ordinary `validation_step()`. Log scalar metrics at epoch scope, using
`sync_dist=True` for scalar values that Lightning should reduce across ranks. The server's
`key_metric` must match a logged key. For fit-per-round scripts, leave `auto_validate` off
and keep the explicit validation and training calls. Enabling it without step sync raises
an error at patch time.

With `auto_validate=True`, the client checks the validation setup at the start of `fit()`,
even if the server never asks for a score. Every rank needs a `validation_step()`
implementation, a configured validation data source and `limit_val_batches > 0`.
A missing prerequisite raises `ValueError` before the first step-sync receive or optimizer step.
The check uses Lightning's `Trainer.enable_validation` and does not run a sample batch.
An empty loader or missing logged metrics can only be detected when validation runs.

## Why a separate request is needed

In this two-round job, the server sends the initial weights and then the first aggregate.
Each client trains on both models. The second aggregate exists only after the clients have
sent their last updates. Even a Lightning validation pass on the last training batch measures
local weights. The server needs to send the final aggregate back to get a score for it.

A Lightning callback can already run a PyTorch evaluation in `on_fl_model_loaded` and
attach its score in `on_fl_before_send`. In this example those hooks can report scores
for the initial model and first aggregate with the two training updates. The final
aggregate arrives separately. Step sync leaves that validation request pending until
the client handles it.

One option is to run `trainer.validate()` from the script after training. In DDP, rank 0
can inspect the request and broadcast the decision so every rank enters validation together.
With `auto_validate=True`, FLARE coordinates that step and reuses the module's
`validation_step()`. The existing per-round callback can continue to score training inputs.

## From the recipe through the Client API

The two settings take different paths and meet when a client receives the final model.

1. **Client configuration.** The PyTorch recipe passes `auto_validate` through `ScriptRunner`
   to `ClientAPIExecutor`. The executor copies the value to `ClientAPIBackendContext`.
   In process, `build_task_metadata()` includes it in the task metadata. For an external
   trainer, `CellBackendBase._task_exchange_config()` includes it in the launch configuration.
2. **Client initialization.** During `flare.patch()`, `_FLCallbackBase` reads
   `get_config()["TASK_EXCHANGE"].get("auto_validate", False)`. In attach mode, only rank 0
   receives the configuration through `SESSION_OPEN`. At fit start rank 0 broadcasts its setting.
   When enabled, ranks check validation readiness together so a misconfigured peer cannot
   leave other ranks waiting for weights. A missing key on rank 0 keeps manual handling.
3. **Server request.** With `evaluate_final_model=True`, the workflow calls
   `ModelController.evaluate_final_global_model()` after aggregation.
   `broadcast_final_model()` sends the existing `validate` task with the final weights.
4. **Client reply.** On rank 0 the Client API recognizes that task through `is_evaluate()`.
   Step sync shares the decision across ranks and retains the pending model. After training
   finishes, all ranks call `trainer.validate()`. Rank 0 sends a single `FLModel(metrics=...)`.
   The existing `train` task and its reply stay unchanged.

## One call from the application

The public call to `fit()` wraps Lightning's own fit. The wrapper can call `trainer.validate()`
after the training loop and teardown finish. At that point Lightning can run its full standalone
validation lifecycle, including data setup, TorchMetrics, epoch hooks and distributed reduction.
There is no nested validation loop, second trainer or extra snapshot of the local model.

For a site selected in both rounds, the sequence below assumes 100 optimizer steps per round.

| Task | What happens on each rank | Reply from rank 0 | Optimizer steps so far |
| --- | --- | --- | --- |
| Train on initial model | Load and train | First update | 100 |
| Train on first aggregate | Load and continue the same fit | Second update | 200 |
| Validate final aggregate | End training, load aggregate, validate | Metrics only | 200 |
| Shutdown | Return control to the script | None | 200 |

1. The normal step-sync receive already tells every rank which task stopped training. The
   Client API keeps that task cached on rank 0. A shutdown, a local stop before a receive, or
   a task other than evaluation requires no further polling.
2. After a successful fit, every rank enters standalone validation for a pending evaluation.
   The wrapper passes the model explicitly so Lightning does not select a checkpoint. It reuses
   the fit's data module, explicit validation loaders or the module's own validation loader.
   A data module must also prepare validation data in `setup("validate")`.
3. The existing validation callback loads the cached task's weights and captures the current
   validation metrics. The wrapper defers the reply until all ranks finish validation and
   teardown. The existing send hook runs on every rank. Rank 0 sends one metrics-only reply
   after all ranks report that the hook succeeded. The hook must preserve a nonempty metrics
   dictionary and leave the parameters unset.
4. After clearing the completed task, rank 0 waits for the next task or shutdown. It broadcasts
   whether to validate again. The first task of another kind stays cached for the caller.
   No additional training round starts automatically.

## Failure and state boundaries

- Training errors and skipped fits take precedence. A missing model payload, skipped validation,
  empty metrics or validation exception prevents a successful reply for that task. The client
  surfaces the failure. The server can exclude an incomplete final evaluation from model
  selection while keeping saved checkpoints. Runtime failures can also abort the job.
- Ranks check for errors between validation, sending and receiving the next task. If a worker
  fails inside a Lightning or application collective, recovery still depends on the process
  group and its timeout. Standard DDP keeps the same workers alive between calls. Spawn and
  fork strategies lose the worker that holds the pending task and are rejected at patch time.
- The module keeps the last evaluated weights. Restore a
  training checkpoint before saving or testing the local model if those weights are needed.
  The client avoids retaining an extra full model to undo validation.

## Scope and verification

This feature handles an explicit request after training. It leaves Lightning's scheduled local
validation unchanged. Scoring the incoming global model **before** each training round is
separate work. Existing FL hooks can supply those scores. Use the same metric definitions
for comparable scores. Standalone Lightning validation needs no extra method or annotation.

Single-device tests exercise setup errors, data sources, missing metrics, shutdown and task ownership.
Two-rank Gloo tests check a disabled validation loader on rank 1, distinct scores for consecutive models,
an unchanged step count and a pending submit request. A two-site FedAvg simulator run can
verify the server path by checking that `metrics_summary.json` lists both sites under
`final_model_evaluation` and identifies the last aggregate as the best model when it is
the only candidate.
