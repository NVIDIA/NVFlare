# Global model evaluation with Lightning step sync

A site can log accuracy every epoch and still have no score for the model the server sent.
Lightning validates the local weights it has at the scheduled time. When a new federated
round begins, the site needs to measure the incoming weights **before** the next optimizer
step. The server can also send weights to score without asking the site to train.

## What changes for the user

A step-sync client can already run a PyTorch evaluation loop in `on_fl_model_loaded` and
attach the result to the training update in `on_fl_before_send`. A separate validation
request stops training and remains pending. The model-load hook runs once validation
loads those weights. It cannot start that validation itself. A manual script can check
`flare.is_running()` and `flare.is_evaluate()` and call `trainer.validate()` after training.

Both patterns remain available. To let FLARE handle global evaluation, set one client
option on the PyTorch recipe in `job.py`. It defaults to `False`.

```python
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe

recipe = FedAvgRecipe(
    model=model,
    min_clients=2,
    num_rounds=2,
    train_script="client.py",
    key_metric="accuracy",
    auto_validate=True,
)
```

The option is also available on PyTorch FedProx, FedCE, FedOpt, SCAFFOLD, Cyclic and
FedAvg with HE recipes. The example uses one ordinary Lightning Trainer in `client.py`.

```python
from pytorch_lightning import Trainer
import nvflare.client.lightning as flare

trainer = Trainer()
flare.patch(trainer, sync_every_n_steps=100)
trainer.fit(model, datamodule=dm)
```

To score each incoming model, the user's LightningModule needs just the metric calculation
and access to validation data. Here the module predicts class logits and the targets are
integer class labels.

```python
def compute_metrics(self, batch):
    x, y = batch
    logits = self(x)
    return {"accuracy": (logits.argmax(dim=1) == y).float().mean()}
```

If an existing method has another name, mark it with `@flare.compute_metrics`.
The decorator returns the original method. A conventional name needs no decorator.
The method returns scalar batch means. It must leave optimizer state, gradients, local
TorchMetrics objects and application counters alone. FLARE calls it directly on evaluation
batches, with gradients disabled, using the existing model in evaluation mode.

| Module with `auto_validate=True` | Before local training | Separate evaluation request |
| --- | --- | --- |
| `compute_metrics(batch)` or a decorated method | Score the incoming weights | Use the same method |
| Both a scorer and `validation_step()` | Use the scorer | Use the scorer |
| Only `validation_step()` | Keep existing manual callbacks | Run standalone `trainer.validate()` |
| Neither, and no explicit evaluator | Fail at fit startup | No training begins |

Lightning still owns scheduled local validation, including sanity checks, early stopping
and checkpoint selection. If desired, `validation_step()` can call the same method and pass
its results to `self.log_dict()`. A module with only the scoring method needs no Lightning
validation loop. Lightning may log that it skips local validation.

## Selecting the scorer and data

1. A full-dataset `evaluator(model, dataloader)` passed to `flare.patch()` takes precedence.
   It receives an iterable of device-ready batches. Use a fresh accumulator per call and
   return finite scalar metrics. This supports scores such as AUROC that cannot be recovered
   from batch means. An explicit evaluator opts into scoring incoming weights. Automatic
   handling of separate requests still requires the recipe option.
2. In step sync, FLARE looks for `compute_metrics(batch)`, then one marked method across
   the class hierarchy. Aliases count once and an override hides its base method. Invalid
   signatures or ambiguous names raise an error before the first optimizer step.
3. Supply a single validation DataLoader through `fit()`, the data module or the module.
   Pass `eval_dataloader=loader` to `flare.patch()` to keep global scoring independent
   of Lightning's validation lifecycle. This loader takes priority. The scorer can use
   `compute_metrics(batch)` or a separate `evaluator` without starting `trainer.validate()`
   or invoking validation setup and teardown. Keep explicit loaders usable until `fit()`
   returns. Use an independent dataset for mutable state, persistent workers or random
   transforms with their own generators. FLARE does not copy the dataset.
4. Without a scorer, automatic handling needs native Lightning validation on every rank.
   FLARE checks `validation_step()`, a validation source and positive `limit_val_batches`.
   A data module must also support `setup("validate")`. Log scalar epoch metrics under the
   keys expected by the server. An empty pass or missing metrics fails at validation time.

Fit-per-round clients leave `auto_validate` off. They can keep calling `trainer.validate()`
before each `fit()` and for standalone requests. If they pass an explicit full-dataset
evaluator, it supplies the federated scores. Supply its data to `fit()` or use a dedicated
`eval_dataloader`. Explicit Lightning validation still runs local hooks and logging. The
patched `validate()` retains the original loader for the evaluator before Lightning replaces
its sampler in DDP. A dedicated `eval_dataloader` takes precedence.

## From the recipe to the reply

1. The recipe passes `auto_validate` through `ScriptRunner` and `ClientAPIExecutor` into
   `ClientAPIBackendContext`. In-process task metadata and the external trainer configuration
   carry the same value in `TASK_EXCHANGE`. The callback reads it during `flare.patch()`.
   Only rank zero receives the settings in attach mode. Ranks agree at the start of fit.
2. The internal executor setting `train_with_evaluation` requires an incoming score on a
   training reply. In step sync this also enables scoring and requires a scorer. The public
   recipe option can enable scoring without changing the task name or requiring metrics
   from existing clients that only implement standalone validation.
3. Prefetch leaves the current weights alone. After the received weights are loaded and
   any model-load hooks finish, FLARE evaluates the model before local optimization.
   With 100 steps per round, the score at step 0 travels with the update at step 100.
   The client sends the score at step 100 with the next update at step 200. Only the
   scalar results need to survive the training round. The original parameters for DIFF
   transfer remain intact. A cancelled round must leave no score for a later fit.
4. A standalone evaluation request ends step sync. The Client API keeps the request
   pending. After Lightning completes training and teardown, the patched `fit()` reuses
   the same module and scoring path. For native validation, the wrapper calls the public
   `trainer.validate()` with the model and validation source. For a scorer, it restores
   the device for evaluation and returns the module to its previous device afterward.
   The scorer remembers which object supplied `val_dataloader()`. For each request,
   it calls `setup("validate")` on that data module or Lightning module, gets a fresh
   loader and calls `teardown("validate")` even on scoring failure. Explicit loaders
   remain caller-owned. Every rank must finish cleanup before the reply.
5. Each successful standalone evaluation sends one metrics-only reply. Send hooks can
   add metrics and must preserve automatically computed scores. Repeated requests run in
   order. On shutdown the wrapper returns. A different task stays pending for the caller.

## Isolation and distributed execution

The scorer uses the complete evaluation loader, independently of Lightning's validation
schedule or local batch limits. It preserves per-module training flags and the default
Python, NumPy, CPU and local-device random streams. Inputs follow the trainer's precision
policy and are moved directly to the model device. Put validation preprocessing in the data
pipeline, since training batch transfer hooks may add augmentation. Use the same data,
precision and metric definitions to compare incoming and standalone scores.

For batch scoring in standard DDP with persistent ranks, supply an unsharded sequential DataLoader without
`drop_last`. Each rank processes a disjoint strided subset. Ranks exchange counts and
weighted sums after the local pass. This avoids sampler padding and gives each sample equal
weight, even when some ranks receive fewer samples or none. Full-dataset evaluators run
on rank zero with the entire loader. Custom batching must cover each sample exactly once.
Set the process group timeout above the longest expected full pass since peers wait for the
score. Keep model forwards and scoring functions free of collectives. Errors are coordinated between stages. A failure inside a collective remains
subject to process group timeouts. Spawn and fork strategies cannot retain the pending task.

No extra model replica or model snapshot is needed. We avoid nesting Lightning validation
inside an active fit, which interfered with checkpoint callbacks and logged training metrics
in [earlier experiments](https://github.com/NVIDIA/NVFlare/pull/5849#issuecomment-7570744018).
Calling arbitrary `validation_step()` methods directly can mutate local metric state and
miss epoch hooks. A built-in evaluator would have to infer batch structure and averaging
rules. The application supplies those semantics.

## Example use case for the final aggregate

The model produced by the last aggregation exists only after clients send their updates.
To include it in model selection, set `evaluate_final_model=True` on the same recipe.
This independent server option defaults to `False`. It sends a separate validation
request. With automatic handling off, the script must answer the request itself.

| Server request | Model scored with the example scorer | Reply | Optimizer steps so far |
| --- | --- | --- | --- |
| Train round 0 | Initial global model | Score and local update | 100 |
| Train round 1 | First aggregate | Score and local update | 200 |
| Validate | Second aggregate | Metrics only | 200 |

The module retains the last evaluated weights. Restore a checkpoint if the application needs
its prior local weights. If the server receives incomplete final evaluation results, it can
exclude the final aggregate from model selection while retaining saved checkpoints.
