# Track client losses and their mean with the Collab API

Two CPU clients train one shared number for six rounds. Compare their losses with the
coordinator's mean in TensorBoard, MLflow or Weights & Biases (W&B). The same
Collab API calls work with all three. No dataset, GPU or account is required.

## Install

In a fresh virtual environment, install NVFlare with all three tracking
backends and download the example.

```bash
python -m pip install "nvflare[TRACKING]"
nvflare examples get collab-experiment-tracking
cd collab-experiment-tracking
```

For a source checkout, run these commands from the repository root.
For just the default example, use `python -m pip install -e . tensorboard`
for the installation step.

```bash
python -m pip install -e ".[TRACKING]"
cd examples/advanced/collab/experiment_tracking
```

## Code Structure

- [workload.py](workload.py) defines the trainer and coordinator.
- [job.py](job.py) configures the recipe and starts the simulator.

## Data and Model

Each client has one synthetic training label, stored in the example's
`target_value` property. Site 1 tries to predict **1** and site 2 tries to
predict **5**. Starting from zero, each client moves the shared prediction
halfway toward its label. The server averages the updates, moving the
prediction halfway toward 3 each round.

## Client Code

In [Trainer.train](workload.py), each client logs the squared error **before**
the update. It also returns the loss so the coordinator can compute the mean.
Returning the updated prediction creates no metric for it.

```python
@collab.publish
def train(self, prediction, step):
    target = collab.get_app_prop("target_value")
    loss = (prediction - target) ** 2
    collab.log_scalar("train/loss", loss, step=step)
    return (prediction + target) / 2, loss
```

## Server-Side Workflow

In [Coordinator.run](workload.py), `collab.clients.train(prediction, step)` calls
both sites. After checking both replies, the coordinator computes its own series.

```python
prediction = sum(weight for weight, _ in updates) / len(updates)
mean_loss = sum(loss for _, loss in updates) / len(updates)
collab.log_scalar("federated/mean_loss", mean_loss, step=step)
```

## Job Recipe Code

[The recipe](job.py) assigns a target to each site, selects the receiver and
runs `recipe.execute(SimEnv(clients=recipe.configured_sites()))`.

```python
recipe = CollabRecipe(
    job_name=f"collab_{args.tracker}_{args.placement}", client=Trainer(), server=Coordinator(), min_clients=2
)
recipe.set_per_site_config({"site-1": {"target_value": 1.0}, "site-2": {"target_value": 5.0}})
```

For the default placement, the tracking setup in your own recipe can be as short as

```python
from nvflare.recipe import add_experiment_tracking

add_experiment_tracking(recipe, "tensorboard", forward_client_metrics=True)
```

On a Collab recipe, this forwards the selected clients' `collab.log_scalar`
events to subscribed server receivers. Existing analytics routes remain
active. Share only metrics approved for the destination. This example also
returns the losses in training replies so the coordinator can compute their mean.

## Run Job

Run a command from this folder and wait for the simulation to finish.

```bash
python job.py
python job.py --tracker mlflow
python job.py --tracker wandb
```

| Default | Value |
| --- | --- |
| Tracker | TensorBoard |
| Placement | `central` |
| Clients | `site-1` and `site-2` |
| Rounds | 6, numbered 0 through 5 |

## Output

The simulator prints its workspace, normally
`/tmp/nvflare/simulation/collab_<tracker>_<placement>`.

- **TensorBoard** — Run the printed `tensorboard --logdir=...` command. Open
  Scalars and select both client runs for `train/loss`. The server writes to
  `server/simulate_job/tb_events/`.
- **MLflow** — Run the printed `mlflow ui --backend-store-uri ...` command.
  Open the job's experiment and compare the three runs. The simulator uses
  `server/simulate_job/mlflow.db`.
- **W&B** — The example uses offline mode and prints the output directories.
  Leave `WANDB_DIR` unset to keep each receiver's files in its own `wandb/`
  directory under the simulator workspace.

At step 0 the two losses are **1 and 25**, and the mean is **13**. By step 5
the mean is about **4.009**.

## Customize the Run

| `--placement` | What the server records | What each client records locally |
| --- | --- | --- |
| `central` | Both losses and their mean | Nothing |
| `server` | Only the mean | Nothing |
| `clients` | Nothing | Its own loss |
| `both` | Both losses and their mean | Its own loss |

Try `python job.py --tracker mlflow --placement clients`. Each client gets its
own database. Use `python job.py --help` for all options.

## Export and Deploy

Run `python job.py --export --export-dir ./fl_job` to inspect the generated
apps before deployment. Match the two configured names to the actual sites
before export. Each site must authorize bring-your-own-code (BYOC). Install
the selected backend at each receiver and follow the [deployment guide](https://nvflare.readthedocs.io/en/main/real_world_fl.html)
for an existing FLARE project. Keep credentials out of the exported job.

## Next Steps

Add `collab.log_scalar` to a published method in your own workflow. Choose
where to record that metric with the [Collab tracking guide](https://nvflare.readthedocs.io/en/main/programming_guide/experiment_tracking/experiment_tracking_collab.html).
