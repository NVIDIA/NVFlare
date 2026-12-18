# Track experiments with the Collab API

Two CPU clients train one shared number over six rounds. Record the training
settings, compare losses across sites and save a note about the method.
The example uses the Collab and Recipe APIs with TensorBoard, MLflow or
offline Weights & Biases (W&B). It needs no dataset, GPU or account.

## Install

In a fresh virtual environment, install NVFlare with the tracking backends
and download the example.

```bash
python -m pip install "nvflare[TRACKING]"
nvflare examples get collab-experiment-tracking
cd collab-experiment-tracking
```

For a source checkout, start at the repository root. To run just the
default example, you can install with `python -m pip install -e . tensorboard`.

```bash
python -m pip install -e ".[TRACKING]"
cd examples/advanced/collab/experiment_tracking
```

## Code Structure

- [workload.py](workload.py) defines the trainer and coordinator.
- [job.py](job.py) configures the receivers and starts the simulator.

## Data

Each client has one synthetic training label. The recipe sets `target_value`
to **1** for `site-1` and **5** for `site-2`.

## Model

The shared prediction starts at zero. Each client moves it halfway toward
its label. Averaging the two updates moves the prediction halfway toward 3
each round.

## Client Code

[Trainer.train](workload.py) records the settings once and logs the squared
error before each update.

```python
if step == 0:
    collab.log_params({"objective": "squared_error", "update_fraction": 0.5})
    log_run_info("trainer", "Measure squared error before each update.")
loss = (prediction - target) ** 2
collab.log_scalar("train/loss", loss, step=step)
return (prediction + target) / 2, loss
```

The [run information helper](workload.py) writes text for TensorBoard and
MLflow and adds a role tag for MLflow.

```python
def log_run_info(role, description):
    tracker = collab.get_app_prop("tracker")
    if tracker in ("mlflow", "tensorboard"):
        collab.log_text(description, "notes/method.txt")
    if tracker == "mlflow":
        collab.set_tag("role", role)
```

## Server-Side Workflow

[Coordinator.run](workload.py) records the round count and a note about
averaging. It calls both trainers, checks their replies and computes the
mean and range of their losses. The coordinator logs each series explicitly.

```python
prediction = sum(weight for weight, _ in updates) / len(updates)
losses = [loss for _, loss in updates]
collab.log_metric("federated/mean_loss", sum(losses) / len(losses), step=step)
collab.log_metrics({"min_loss": min(losses), "max_loss": max(losses)}, step=step)
```

## Job Recipe Code

[The recipe](job.py) passes the receiver choice directly to the tracking helper.

```python
add_experiment_tracking(recipe, args.tracker, tracking_config=config, client_metrics=args.client_metrics)
```

| `--client-metrics` | Where this example records experiment data |
| --- | --- |
| `server` (default) | A receiver on the FLARE server records each client's analytics and the coordinator's own records. |
| `client` | Each client's receiver records its own analytics. This job has no server receiver. |

Either receiver can use a remote tracking service. The server choice
forwards **all standard analytics events** from the selected clients,
including text, parameters and events from other writers. Existing routes
stay active with either choice. Both modes return each loss to the
coordinator in the training reply so it can calculate the mean.

## Run Job

Run one of these commands from this folder.

```bash
python job.py
python job.py --tracker mlflow --client-metrics server
python job.py --tracker mlflow --client-metrics client
python job.py --tracker wandb
```

## Output

The simulator prints its workspace, normally
`/tmp/nvflare/simulation/collab_<tracker>_<client_metrics>`.

- **TensorBoard** — Run the printed `tensorboard --logdir=...` command.
  In Scalars, compare the two `train/loss` series. With a server receiver,
  look for the coordinator's mean and the `metrics_min_loss` and
  `metrics_max_loss` runs. In Text, open `notes/method.txt`.
- **MLflow** — Run the printed `mlflow ui --backend-store-uri ...` command.
  Open the experiment and check each run's parameters, metrics, `role` tag
  and `notes/method.txt` artifact. The server choice produces three runs in
  one database. The client choice produces one database per client.
- **W&B** — The example prints the offline run directories. W&B records
  parameters and metrics in the history. Its FLARE receiver skips text and
  MLflow tags. Leave `WANDB_DIR` unset to separate the sites' outputs.

At step 0 the two losses are **1 and 25**, so the mean is **13**. By step 5
the mean is about **4.009**.

## Customize the Run

Use `python job.py --help` to see both choices. Try changing the two
`target_value` settings in [job.py](job.py) and compare the resulting curves.

## Export and Deploy

Run `python job.py --export --export-dir ./fl_job` to inspect the generated
apps. Match the configured site names to the deployment. Each site must
authorize bring-your-own-code (BYOC). Install the selected backend at each
receiver and follow the [deployment guide](https://nvflare.readthedocs.io/en/main/real_world_fl.html)
for an existing FLARE project. Keep credentials out of the exported job.

## Next Steps

See the [Collab tracking guide](https://nvflare.readthedocs.io/en/main/programming_guide/experiment_tracking/experiment_tracking_collab.html)
for supported record types, site selection and advanced receiver configurations.
