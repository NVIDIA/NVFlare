# Answering evaluation tasks after Lightning step sync

## Why a separate task is needed

In a two-round FedAvg job, the server sends the initial weights and then the first aggregate.
Each client trains on both models. The second aggregate exists only after the clients have
sent their last updates. Even a Lightning validation pass on the last training batch measures
local weights. The server needs to send the final aggregate back to get a score for it.

The server can already request that score with `evaluate_final_model=True`. Cross-site evaluation
can also send several models to a client for scoring. A step-sync script has had to keep running
after training, check the pending task on rank 0 and broadcast the decision to all ranks. Exiting
too early loses the score. Entering validation on just one rank can leave its peers waiting.

## Client contract

The client author opts in once. The same script works for a training-only run, a final evaluation,
or several consecutive validation tasks.

```python
from pytorch_lightning import Trainer
import nvflare.client.lightning as flare

trainer = Trainer()
flare.patch(trainer, sync_every_n_steps=100, handle_evaluation_tasks=True)
trainer.fit(model, datamodule=dm)
```

For standard DDP, change the constructor to `Trainer(devices=2, strategy="ddp")`.
Keep the module's ordinary `validation_step()`. Log scalar metrics at epoch scope, using
`sync_dist=True` for scalar values that Lightning should reduce across ranks. The server's
`key_metric` must match a logged key. For example, a PyTorch FedAvg recipe can request the
last score with these settings.

```python
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe

recipe = FedAvgRecipe(
    model=model,
    min_clients=2,
    num_rounds=2,
    train_script="client.py",
    key_metric="accuracy",
    evaluate_final_model=True,
)
```

The two switches are independent. Both default to `False`. The recipe decides whether to send
a final validation task. The client option decides who answers evaluation tasks. With the client
option off, the application retains the existing manual loop. Fit-per-round scripts keep their
existing validation and training calls.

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
| Validate another model | Load supplied weights and validate again | Metrics only | 200 |
| Submit model or another train task | Return control to the script with the task pending | None from the wrapper | 200 |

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
- The module keeps the last evaluated weights, which can belong to another site. Restore a
  training checkpoint before saving or testing the local model if those weights are needed.
  The client avoids retaining an extra full model to undo validation.

## Scope and verification

This feature handles explicit evaluation requests. Scoring each global model **before** local
training during a continuous fit is separate work. Step sync still rejects
`train_with_evaluation=True`. Users can keep existing FL hooks for per-round scores and should
use the same metric definition for comparable final scores. No extra method or annotation is
required for standalone Lightning validation.

For a future per-round scorer, the proposed lookup checks for a conventional
`compute_metrics(batch)` method first. Only if that method is absent would FLARE look for a
single method marked with a decorator such as `@flare.compute_metrics`. This would let a
module share one calculation between its own `validation_step()` and per-round scoring
without renaming an existing method. Neither lookup nor decorator is part of this change.

Single-device tests exercise data sources, missing metrics, shutdown and task ownership.
Two-rank Gloo tests check distinct scores for consecutive models, a failure on rank 1,
an unchanged step count and a pending submit request. A two-site FedAvg simulator run can
verify the server path by checking that `metrics_summary.json` lists both sites under
`final_model_evaluation` and identifies the last aggregate as the best model when it is
the only candidate.
